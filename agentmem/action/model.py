# Modified from RLinf.
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""EVA-native PI0 and PI0.5 implementation, modified from RLinf."""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


from . import modules


def _str_to_dtype(dtype_str: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "mp_bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[dtype_str]


def posemb_sincos_2d(h: int, w: int, width: int, temperature: float = 10000.0) -> torch.Tensor:
    """2D sine-cosine positional embedding following MoCo v3 logic."""
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")

    assert width % 4 == 0, "Width must be multiple of 4 for sincos posemb"
    omega = torch.arange(width // 4) / (width // 4 - 1)
    omega = 1.0 / (temperature**omega)

    y = torch.einsum("m,d->md", y.flatten().float(), omega)
    x = torch.einsum("m,d->md", x.flatten().float(), omega)

    pe = torch.cat([torch.sin(x), torch.cos(x), torch.sin(y), torch.cos(y)], dim=1)
    return pe[None, :, :]  # (1, h*w, width)


class MlpBlock(nn.Module):
    """Transformer MLP / feed-forward block."""

    def __init__(self, dim: int, mlp_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        mlp_dim = mlp_dim or 4 * dim
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, dim)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class Encoder1DBlock(nn.Module):
    """Single transformer encoder block (MHSA + MLP)."""

    def __init__(self, dim: int, num_heads: int, mlp_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp = MlpBlock(dim, mlp_dim, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to norm weight dtype for FSDP1 mixed precision compatibility
        norm_dtype = self.norm1.weight.dtype
        y = self.norm1(x.to(norm_dtype))
        y, _ = self.attn(y, y, y)
        y = self.dropout1(y)
        x = x + y

        y = self.norm2(x.to(norm_dtype))
        y = self.mlp(y)
        y = self.dropout2(y)
        x = x + y
        return x


class Encoder(nn.Module):
    """Transformer encoder stack."""

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        mlp_dim: int | None = None,
        dropout: float = 0.0,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList([Encoder1DBlock(dim, num_heads, mlp_dim, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.gradient_checkpointing = use_gradient_checkpointing
        # Whether the activation checkpoint uses reentrant autograd. Configurable
        # via Pi0.gradient_checkpointing_enable(gradient_checkpointing_kwargs=...).
        self.gradient_checkpointing_use_reentrant = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = cast(
                    torch.Tensor,
                    torch.utils.checkpoint.checkpoint(
                        layer,
                        x,
                        use_reentrant=self.gradient_checkpointing_use_reentrant,
                    ),
                )
            else:
                x = layer(x)
        x = self.norm(x.to(self.norm.weight.dtype))
        return x


class SigLIPViT(nn.Module):
    """SigLIP Vision Transformer used by PI.

    Mimics JAX behavior: stem + pos_embed run in float32, then cast to dtype_mm for encoder.
    """

    def __init__(
        self,
        width: int,
        depth: int,
        mlp_dim: int,
        num_heads: int,
        patch_size: tuple[int, int],
        pool_type: str = "none",
        num_classes: int = 0,
        use_gradient_checkpointing: bool = False,
        dtype_mm: str = "float32",
    ):
        super().__init__()
        self.width = width
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.patch_size = patch_size
        self.pool_type = pool_type
        self.dtype_mm = _str_to_dtype(dtype_mm) if isinstance(dtype_mm, str) else dtype_mm

        # Patch embedding (Conv2d)
        self.stem = nn.Conv2d(
            3,
            self.width,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding=0,
            bias=True,
        )

        # Positional embedding — stored as learnable parameter (matching JAX)
        # For 224x224 input with patch_size=16: 14x14 patches = 256 tokens
        # For 224x224 input with patch_size=14: 16x16 patches = 256 tokens
        num_patches = (224 // self.patch_size[0]) * (224 // self.patch_size[1])
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches, self.width))

        # Encoder
        self.encoder = Encoder(
            dim=self.width,
            depth=self.depth,
            num_heads=self.num_heads,
            mlp_dim=self.mlp_dim,
            dropout=0.0,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )

        # Output head: projects width -> num_classes (used when num_classes matches PaliGemma width)
        if num_classes > 0:
            self.head = nn.Linear(self.width, num_classes)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        else:
            self.head = None

        # CLS token for pool_type="tok"
        if pool_type == "tok":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.width))

        # MAP head for pool_type="map"
        if pool_type == "map":
            self.map_head = MAPHead(self.width, self.num_heads, self.mlp_dim)

        # Determine expected input size for pos emb
        # Default input is 224x224, so features = 14x14 with patch_size=16
        self._init_weights()

    def _init_weights(self):
        # Initialize patch embedding
        nn.init.xavier_uniform_(self.stem.weight)
        if not hasattr(self, "_pos_emb_cache"):
            self._pos_emb_cache = {}

    def _get_pos_emb(self, h: int, w: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Get or compute positional embeddings for given feature map size."""
        key = (h, w)
        if key not in self._pos_emb_cache:
            pe = posemb_sincos_2d(h, w, self.width)
            self._pos_emb_cache[key] = pe
        return self._pos_emb_cache[key].to(dtype=dtype, device=device)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Forward pass.

        Args:
            image: (B, H, W, 3) in [-1, 1] float32

        Returns:
            tokens: (B, num_patches, width) - all patch tokens when pool_type="none"
            _: placeholder for compatibility (None)
        """
        # --- Stem + pos_embed in float32 (matching JAX) ---
        # image is (B, H, W, C) -> (B, C, H, W) for Conv2d
        x = image.permute(0, 3, 1, 2).float()

        # Patch extraction in float32 — use explicit F.conv2d because FSDP2 may
        # cast stem parameters to bfloat16, but JAX stem always runs in float32.
        x = F.conv2d(
            x,
            self.stem.weight.float(),
            self.stem.bias.float() if self.stem.bias is not None else None,
            stride=self.stem.stride,
            padding=self.stem.padding,
        )  # (B, width, h, w)
        B, C, h, w = x.shape
        x = x.reshape(B, C, h * w).permute(0, 2, 1)  # (B, h*w, width)

        # Add position embedding in float32
        x = x + self.pos_embedding.float()

        if self.pool_type == "tok":
            cls_tokens = self.cls_token.float().expand(B, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)

        # --- Cast to model dtype for encoder (matching JAX x.astype(self.dtype_mm)) ---
        x = x.to(self.dtype_mm)

        # Encoder
        x = self.encoder(x)

        if self.pool_type == "map":
            x = self.map_head(x)
        elif self.pool_type == "gap":
            x = x.mean(dim=1)
        elif self.pool_type == "tok":
            x = x[:, 0]
        # pool_type == "none": keep all tokens

        # Apply output head projection (no tanh — JAX num_classes head doesn't apply activation)
        if self.head is not None:
            x = self.head(x)

        return x, None


class MAPHead(nn.Module):
    """Multihead Attention Pooling head."""

    def __init__(self, dim: int, num_heads: int, mlp_dim: int | None = None):
        super().__init__()
        self.probe = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.xavier_uniform_(self.probe)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MlpBlock(dim, mlp_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        probe = self.probe.expand(B, -1, -1)
        x, _ = self.attn(probe, x, x)
        y = self.norm(x)
        x = x + self.mlp(y)
        return x[:, 0]


@dataclasses.dataclass
class Pi0Config:
    """Internal PI architecture configuration."""

    dtype: str = "bfloat16"
    paligemma_variant: modules.Variant = "gemma_2b"
    action_expert_variant: modules.Variant = "gemma_300m"
    siglip_config: dict[str, Any] = dataclasses.field(
        default_factory=lambda: {
            "width": 1152,
            "depth": 27,
            "mlp_dim": 4304,
            "num_heads": 16,
            "patch_size": (14, 14),
        }
    )
    action_dim: int = 32
    action_horizon: int = 50
    pi05: bool = False


def make_attn_mask(input_mask: torch.Tensor, mask_ar: torch.Tensor) -> torch.Tensor:
    """Create attention mask from input mask and autoregressive mask.

    Tokens can attend to valid input tokens which have a cumulative mask_ar
    smaller or equal to theirs.

    Args:
        input_mask: bool[B, N] - true if token is valid
        mask_ar: bool[N] - true where next token starts a new autoregressive block
    """
    mask_ar = mask_ar.expand(input_mask.shape[0], -1)
    cumsum = torch.cumsum(mask_ar.int(), dim=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return torch.logical_and(attn_mask, valid_mask)


@torch.compile(mode="max-autotune")
def posemb_sincos(
    pos: torch.Tensor,
    embedding_dim: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    """Sine-cosine positional embedding for scalar positions.

    Args:
        pos: (B,) float positions
        embedding_dim: output dimension (must be even)

    Returns:
        (B, embedding_dim) positional embedding
    """
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = torch.linspace(0.0, 1.0, embedding_dim // 2, device=pos.device, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = torch.einsum("i,j->ij", pos.float(), 1.0 / period * 2 * torch.pi)
    # Match JAX which keeps posemb in float32. However, PT Linear does not support
    # mixed float32/bf16 matmul, so cast back to the model's embed_dtype.
    # The caller should upcast to float32 if needed for high-precision ops.
    return torch.cat([torch.sin(sinusoid_input), torch.cos(sinusoid_input)], dim=-1).to(pos.dtype)


class Pi0(nn.Module):
    """Pi0 flow matching model for continuous action generation."""

    def __init__(self, config: Pi0Config):
        super().__init__()
        self.pi05 = config.pi05
        self.embed_dtype = _str_to_dtype(config.dtype)
        self._config = config
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        paligemma_config = modules.get_config(config.paligemma_variant)
        action_expert_config = modules.get_config(config.action_expert_variant)

        # Gemma LLM with dual experts
        # Expert 0 (PaliGemma) uses regular RMSNorm; Expert 1 (Action Expert) may use adaRMS
        adarms = [False, config.pi05]
        self.llm = modules.Module(
            configs=[paligemma_config, action_expert_config],
            embed_dtype=config.dtype,
            adarms=adarms,
            use_gradient_checkpointing=False,
        )

        # SigLIP vision encoder
        self.img = SigLIPViT(
            **config.siglip_config,
            pool_type="none",
            num_classes=paligemma_config.width,
            use_gradient_checkpointing=False,
            dtype_mm=config.dtype,
        )

        action_expert_width = action_expert_config.width

        # Action input projection
        self.action_in_proj = nn.Linear(config.action_dim, action_expert_width)

        if config.pi05:
            self.time_mlp_in = nn.Linear(action_expert_width, action_expert_width)
            self.time_mlp_out = nn.Linear(action_expert_width, action_expert_width)
        else:
            self.state_proj = nn.Linear(config.action_dim, action_expert_width)
            self.action_time_mlp_in = nn.Linear(2 * action_expert_width, action_expert_width)
            self.action_time_mlp_out = nn.Linear(action_expert_width, action_expert_width)

        # Action output projection
        self.action_out_proj = nn.Linear(action_expert_width, config.action_dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize projection weights."""
        nn.init.normal_(self.action_in_proj.weight, std=0.02)
        nn.init.zeros_(self.action_in_proj.bias)
        nn.init.normal_(self.action_out_proj.weight, std=0.02)
        nn.init.zeros_(self.action_out_proj.bias)

        if self.pi05:
            nn.init.normal_(self.time_mlp_in.weight, std=0.02)
            nn.init.zeros_(self.time_mlp_in.bias)
            nn.init.normal_(self.time_mlp_out.weight, std=0.02)
            nn.init.zeros_(self.time_mlp_out.bias)
        else:
            nn.init.normal_(self.state_proj.weight, std=0.02)
            nn.init.zeros_(self.state_proj.bias)
            nn.init.normal_(self.action_time_mlp_in.weight, std=0.02)
            nn.init.zeros_(self.action_time_mlp_in.bias)
            nn.init.normal_(self.action_time_mlp_out.weight, std=0.02)
            nn.init.zeros_(self.action_time_mlp_out.bias)

    def embed_prefix(
        self,
        images: torch.Tensor,
        image_masks: torch.Tensor,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed the prefix (images + language).

        Args:
            images: Float32 image batches `[B, V, H, W, 3]` in `[-1, 1]`.
            image_masks: View-validity masks `[B, V]`.
            tokenized_prompt: PaliGemma token ids `[B, T]`.
            tokenized_prompt_mask: Prompt-validity mask `[B, T]`.

        Returns:
            tokens: (B, S, emb_dim) embedded tokens
            input_mask: (B, S) mask of valid tokens
            ar_mask: (S,) autoregressive mask (all False for prefix)
        """
        tokens = []
        input_mask = []
        ar_mask = []

        if images.ndim != 5:
            raise ValueError(f"images must have shape [B, V, H, W, C], got {tuple(images.shape)}")
        if image_masks.shape != images.shape[:2]:
            raise ValueError(
                f"image_masks must match images [B, V], got {tuple(image_masks.shape)} and {tuple(images.shape)}"
            )

        # Embed each ordered EVA view through SigLIP.
        for view_index in range(images.shape[1]):
            image = images[:, view_index]
            image_tokens, _ = self.img(image)  # (B, num_patches, width)
            tokens.append(image_tokens)

            # Image tokens use bidirectional attention
            input_mask.append(einops.repeat(image_masks[:, view_index], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]

        # Add language tokens
        tokenized_inputs = self.llm.embed(tokenized_prompt)
        tokens.append(tokenized_inputs)
        input_mask.append(tokenized_prompt_mask)
        ar_mask += [False] * tokenized_inputs.shape[1]

        tokens = torch.cat(tokens, dim=1)
        input_mask = torch.cat(input_mask, dim=1)
        ar_mask = torch.tensor(ar_mask, device=tokens.device)
        return tokens, input_mask, ar_mask

    def embed_suffix(
        self,
        state: torch.Tensor,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Embed the suffix (state + noisy actions + time embedding).

        Args:
            state: Padded robot state `[B, action_dim]`.
            noisy_actions: (B, action_horizon, action_dim)
            timestep: (B,) float timestep values

        Returns:
            tokens: (B, S, emb_dim)
            input_mask: (B, S)
            ar_mask: (S,)
            adarms_cond: (B, emb_dim) or None
        """
        input_mask = []
        tokens = []

        B = noisy_actions.shape[0]

        # Cast to embed_dtype to ensure consistency between training and inference
        # (during training FSDP2 casts forward inputs, but inference may pass float32).
        noisy_actions = noisy_actions.to(self.embed_dtype)
        timestep = timestep.to(self.embed_dtype)

        if not self.pi05:
            # Add a single state token
            state_token = self.state_proj(state.to(self.embed_dtype))[:, None, :]
            tokens.append(state_token)
            input_mask.append(torch.ones(B, 1, dtype=torch.bool, device=state_token.device))

        # Embed actions
        action_tokens = self.action_in_proj(noisy_actions)

        # Time embedding
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)

        if self.pi05:
            # Time MLP for adaRMS conditioning
            time_emb = self.time_mlp_in(time_emb)
            time_emb = F.silu(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = F.silu(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # Mix timestep + action through MLP
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = torch.cat([action_tokens, time_tokens], dim=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = F.silu(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None

        tokens.append(action_expert_tokens)
        input_mask.append(
            torch.ones(
                action_expert_tokens.shape[:2],
                dtype=torch.bool,
                device=action_expert_tokens.device,
            )
        )

        tokens = torch.cat(tokens, dim=1)
        input_mask = torch.cat(input_mask, dim=1)

        # Build ar_mask with correct length matching input_mask.shape[1]
        ar_mask = torch.zeros(input_mask.shape[1], dtype=torch.bool, device=tokens.device)
        if not self.pi05:
            ar_mask[:2] = True
        else:
            ar_mask[0] = True

        return tokens, input_mask, ar_mask, adarms_cond

    def compute_loss(
        self,
        images: torch.Tensor,
        image_masks: torch.Tensor,
        state: torch.Tensor,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.Tensor,
        actions: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        knowledge_isolation: bool = False,
    ) -> torch.Tensor:
        """Compute flow matching loss.

        Args:
            images: Image batches `[B, V, H, W, 3]` in `[-1, 1]`.
            image_masks: View-validity masks `[B, V]`.
            state: Padded robot state `[B, action_dim]`.
            tokenized_prompt: Prompt token ids `[B, L]`.
            tokenized_prompt_mask: Valid-token masks `[B, L]`.
            actions: Normalized targets `[B, action_horizon, action_dim]`.
            rng: Optional generator for flow noise.
            noise: Optional fixed noise with the same shape as actions.
            time: Optional flow interpolation times `[B]`.
            knowledge_isolation: Stop flow gradients through the VLM cache.

        Returns:
            loss: (B, action_horizon) per-timestep MSE loss
        """
        B = actions.shape[0]
        device = actions.device

        embed_dtype = self.embed_dtype
        state = state.to(dtype=embed_dtype)
        actions = actions.to(dtype=embed_dtype)
        dtype = actions.dtype

        # Sample noise and time (or use provided values for reproducibility)
        if noise is None:
            noise = torch.randn(actions.shape, device=device, dtype=dtype, generator=rng)
        else:
            noise = noise.to(dtype=dtype)
        if time is None:
            time = (
                torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
                .sample((B,))
                .to(device=device, dtype=dtype)
            )
            time = time * 0.999 + 0.001
        else:
            time = time.to(dtype=dtype)
        time_expanded = time[:, None, None]

        # Flow matching interpolation
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        if knowledge_isolation:
            with torch.no_grad():
                _, prefix_mask, kv_cache = self.build_prefix_cache(
                    images,
                    image_masks,
                    tokenized_prompt,
                    tokenized_prompt_mask,
                )
            suffix_out = self.run_suffix(state, x_t, time, kv_cache, prefix_mask)
            v_t = self.action_out_proj(suffix_out)
            return torch.mean(torch.square(v_t - u_t), dim=-1)

        # One forward pass for prefix + suffix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(
            images,
            image_masks,
            tokenized_prompt,
            tokenized_prompt_mask,
        )
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(state, x_t, time)

        input_mask = torch.cat([prefix_mask, suffix_mask], dim=1)
        ar_mask = torch.cat([prefix_ar_mask, suffix_ar_mask], dim=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = torch.cumsum(input_mask.int(), dim=1) - 1

        _, suffix_out = self.llm(
            [prefix_tokens, suffix_tokens],
            positions=positions,
            mask=attn_mask,
            adarms_cond=[None, adarms_cond],
        )[0]

        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        return torch.mean(torch.square(v_t - u_t), dim=-1)

    def compute_fast_loss(
        self,
        images: torch.Tensor,
        image_masks: torch.Tensor,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.Tensor,
        token_ar_mask: torch.Tensor,
        token_loss_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
        """Compute FAST loss and return the detached-ready VLM conditioning cache.

        Args:
            images: Image batches `[B, V, H, W, 3]`.
            image_masks: Boolean view masks `[B, V]`.
            tokenized_prompt: Prefix and FAST postfix ids `[B, L]`.
            tokenized_prompt_mask: Valid-token mask `[B, L]`.
            token_ar_mask: Prefix-LM block mask `[B, L]`.
            token_loss_mask: Supervised postfix mask `[B, L]`.

        Returns:
            Scalar cross-entropy loss, token accuracy, FM-visible prefix mask
            `[B, S-1]`, and the per-layer VLM KV cache.
        """
        tokens, input_mask, image_ar_mask = self.embed_prefix(
            images,
            image_masks,
            tokenized_prompt,
            tokenized_prompt_mask,
        )
        image_token_count = tokens.shape[1] - tokenized_prompt.shape[1]
        ar_mask = torch.cat(
            [
                image_ar_mask[:image_token_count].expand(token_ar_mask.shape[0], -1),
                token_ar_mask,
            ],
            dim=1,
        )
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = torch.cumsum(input_mask.int(), dim=1) - 1
        outputs, kv_cache = self.llm(
            [tokens[:, :-1], None],
            positions=positions[:, :-1],
            mask=attn_mask[:, :-1, :-1],
        )
        targets = tokenized_prompt[:, 1:]
        target_mask = token_loss_mask[:, 1:]
        text_hidden = outputs[0][:, -targets.shape[1] :]
        selected_logits = self.llm.embedder.decode(text_hidden[target_mask]).float()
        selected_targets = targets[target_mask]
        loss = F.cross_entropy(selected_logits, selected_targets)
        accuracy = (selected_logits.argmax(dim=-1) == selected_targets).float().mean()
        image_loss_mask = torch.zeros(
            token_loss_mask.shape[0],
            image_token_count,
            dtype=torch.bool,
            device=token_loss_mask.device,
        )
        full_loss_mask = torch.cat([image_loss_mask, token_loss_mask], dim=1)
        prefix_mask = input_mask[:, :-1] & ~full_loss_mask[:, :-1]
        return loss, accuracy, prefix_mask, kv_cache

    def compute_loss_from_prefix_cache(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        prefix_mask: torch.Tensor,
        kv_cache: tuple,
        *,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute flow loss from a detached VLM cache.

        Args:
            state: Padded state `[B, action_dim]`.
            actions: Normalized action chunks `[B, T, action_dim]`.
            prefix_mask: FM-visible cache positions `[B, S]`.
            kv_cache: Per-layer PaliGemma K/V tensors of sequence length `S`.
            rng: Optional noise generator.
            noise: Optional fixed flow noise shaped like `actions`.
            time: Optional fixed flow time `[B]`.

        Returns:
            Per-action-step flow matching MSE `[B, T]`.
        """
        batch_size = actions.shape[0]
        state = state.to(dtype=self.embed_dtype)
        actions = actions.to(dtype=self.embed_dtype)
        if noise is None:
            noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype, generator=rng)
        else:
            noise = noise.to(dtype=actions.dtype)
        if time is None:
            time = (
                torch.distributions.Beta(torch.tensor(1.5), torch.tensor(1.0))
                .sample((batch_size,))
                .to(device=actions.device, dtype=actions.dtype)
            )
            time = time * 0.999 + 0.001
        else:
            time = time.to(dtype=actions.dtype)
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        target_velocity = noise - actions
        suffix_out = self.run_suffix(state, x_t, time, kv_cache, prefix_mask)
        pred_velocity = self.action_out_proj(suffix_out)
        return torch.mean(torch.square(pred_velocity - target_velocity), dim=-1)

    def build_prefix_cache(
        self,
        images: torch.Tensor,
        image_masks: torch.Tensor,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """Embed prefix tokens and run one LLM pass to build the KV cache.

        The caller is responsible for providing transform-prepared tensors.

        Returns:
            prefix_out:  (B, prefix_len, paligemma_width) paligemma-side hidden states.
            prefix_mask: (B, prefix_len) bool mask of valid prefix positions.
            kv_cache:    per-layer KV cache to feed into subsequent suffix passes.
        """
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(
            images,
            image_masks,
            tokenized_prompt,
            tokenized_prompt_mask,
        )
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = torch.cumsum(prefix_mask.int(), dim=1) - 1
        outputs, kv_cache = self.llm(
            [prefix_tokens, None],
            positions=positions,
            mask=prefix_attn_mask,
        )
        return outputs[0], prefix_mask, kv_cache

    def run_suffix(
        self,
        state: torch.Tensor,
        x_t: torch.Tensor,
        t_tensor: torch.Tensor,
        kv_cache: tuple,
        prefix_mask: torch.Tensor,
    ) -> torch.Tensor:
        """One suffix forward pass (action expert) given the prefix KV cache.

        Args:
            state: Padded robot state `[B, action_dim]`.
            x_t: Noisy actions `[B, action_horizon, action_dim]`.
            t_tensor: Flow times `[B]`.
            kv_cache: Per-layer prefix key/value tensors.
            prefix_mask: Visible prefix positions `[B, prefix_len]`.

        Returns:
            Action-expert hidden states `[B, action_horizon, action_expert_width]`.
        """
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(state, x_t, t_tensor)
        suffix_len = suffix_tokens.shape[1]
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_to_suffix_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_len)
        full_attn_mask = torch.cat([prefix_to_suffix_mask, suffix_attn_mask], dim=-1)
        suffix_positions = torch.sum(prefix_mask, dim=-1)[:, None] + torch.cumsum(suffix_mask.int(), dim=-1) - 1
        outputs, _ = self.llm(
            [None, suffix_tokens],
            positions=suffix_positions,
            mask=full_attn_mask,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        return outputs[1][:, -self.action_horizon :]

    def velocity_from_suffix(self, suffix_out_act: torch.Tensor) -> torch.Tensor:
        """Project action-expert hidden states to a velocity prediction v_t."""
        return self.action_out_proj(suffix_out_act)

    def sample_actions(
        self,
        images: torch.Tensor,
        image_masks: torch.Tensor,
        state: torch.Tensor,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.Tensor,
        *,
        num_steps: int = 10,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample actions using Euler ODE solver.

        Args:
            images: Float32 image batches `[B, V, H, W, 3]` in `[-1, 1]`.
            image_masks: View-validity masks `[B, V]`.
            state: Padded robot state `[B, action_dim]`.
            tokenized_prompt: PaliGemma token ids `[B, T]`.
            tokenized_prompt_mask: Prompt-validity mask `[B, T]`.
            num_steps: number of ODE solver steps
            noise: optional initial noise of shape (B, action_horizon, action_dim)
            rng: random generator

        Returns:
            actions: (B, action_horizon, action_dim)
        """
        dt = -1.0 / num_steps
        B = state.shape[0]
        device = state.device
        state = state.to(self.embed_dtype)

        if noise is None:
            noise = torch.randn(B, self.action_horizon, self.action_dim, device=device, generator=rng)

        _, prefix_mask, kv_cache = self.build_prefix_cache(
            images,
            image_masks,
            tokenized_prompt,
            tokenized_prompt_mask,
        )

        x_t = noise
        t = 1.0

        # Euler integration
        while t >= -dt / 2:
            t_tensor = torch.full((B,), t, device=device, dtype=torch.float32)
            suffix_out_act = self.run_suffix(state, x_t, t_tensor, kv_cache, prefix_mask)
            v_t = self.velocity_from_suffix(suffix_out_act)
            x_t = x_t + dt * v_t
            t = t + dt

        return x_t

    def forward(
        self,
        images: torch.Tensor,
        image_masks: torch.Tensor,
        state: torch.Tensor,
        tokenized_prompt: torch.Tensor,
        tokenized_prompt_mask: torch.Tensor,
        actions: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Default forward computes loss."""
        return self.compute_loss(
            images,
            image_masks,
            state,
            tokenized_prompt,
            tokenized_prompt_mask,
            actions,
            rng=rng,
            noise=noise,
            time=time,
        )

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict | None = None):
        """Enable gradient checkpointing for memory efficiency.

        Args:
            gradient_checkpointing_kwargs: Optional kwargs forwarded to the activation
                checkpoint. Currently honors ``use_reentrant`` (default ``False``), so
                the FSDP ``gradient_checkpointing_use_reentrant`` setting is respected.
        """
        kwargs = dict(gradient_checkpointing_kwargs or {})
        use_reentrant = kwargs.pop("use_reentrant", False)
        self.llm.gradient_checkpointing = True
        self.llm.gradient_checkpointing_use_reentrant = use_reentrant
        self.img.encoder.gradient_checkpointing = True
        self.img.encoder.gradient_checkpointing_use_reentrant = use_reentrant

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing (used by the eval / no-recompute path)."""
        self.llm.gradient_checkpointing = False
        self.img.encoder.gradient_checkpointing = False

