"""Single-device Agent service for the frozen four-benchmark protocols."""

import argparse
import base64
import io
import json
import time
import uuid
from contextlib import nullcontext
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image
from peft import PeftModel
from qwen_vl_utils import fetch_image, vision_process
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from .minimal_symbolic import MinimalSymbolicStream
from .streaming import SubtaskRecorder, make_messages
from .validation import parse_response, validate_output


def generate_validated(generate, messages, images, max_tokens, validate):
    """Generate at most three responses, correcting format errors before retrying.

    Args:
        generate: Model generation callable returning text and input token count.
        messages: Original chat messages; never modified in place.
        images: Images corresponding to the unchanged observation window.
        max_tokens: Output token budget per attempt.
        validate: Callable returning a validated output or raising a format error.

    Returns:
        Validated output or error dict, and the attempt records.
    """
    attempts = []
    error = None
    for attempt in range(3):
        prompt = deepcopy(messages)
        if error is not None:
            instruction = (
                f"Generation attempt {attempt + 1}/3. Previous generation failed validation: {error}. "
                "Return only a valid JSON object matching the required schema. "
                "Hint labels must be grasp_target, place_target, or move_target. "
                "Do not add markdown fences or explanations."
            )
            prompt.append({'role': 'user', 'content': instruction})
        response, tokens = generate(prompt, images, max_tokens)
        record = {'attempt': attempt + 1, 'response': response, 'prompt_tokens': tokens}
        try:
            result = validate(response)
        except (ValueError, KeyError, TypeError) as exc:
            error = str(exc)
            record['error'] = error
            attempts.append(record)
        else:
            attempts.append(record)
            return result, attempts
    return {'error': error}, attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--trace', type=Path)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    vision_process.IMAGE_MAX_TOKEN_NUM = config['image_max_tokens']
    processor = AutoProcessor.from_pretrained(config['adapter'], local_files_only=True)
    patch_size = processor.image_processor.patch_size
    model = AutoModelForImageTextToText.from_pretrained(config['model_path'], dtype=torch.bfloat16,
                                                       attn_implementation='sdpa', local_files_only=True)
    model = PeftModel.from_pretrained(model, config['adapter']).eval().to(args.device)
    torch.manual_seed(42)
    states = {}

    def decode(encoded):
        return Image.open(io.BytesIO(base64.b64decode(encoded))).convert('RGB')

    def generate(messages, images, max_tokens):
        if images is None:
            images = []
            for message in messages:
                content = message['content']
                if isinstance(content, list):
                    for part in content:
                        if part['type'] == 'image_url':
                            images.append(part['image_url']['url'])
                        elif part['type'] == 'video_url':
                            raise ValueError('Frozen integrated16 protocol expects streamed reference images')
        images = [fetch_image({'image': image}, image_patch_size=patch_size) for image in images]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        text = text.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
        inputs = processor(text=[text], images=images, return_tensors='pt').to(args.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, use_cache=True,
                                       eos_token_id=processor.tokenizer.eos_token_id,
                                       pad_token_id=processor.tokenizer.pad_token_id)
        return processor.tokenizer.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip(), int(inputs.input_ids.shape[1])

    with args.trace.open('a', buffering=1) if args.trace else nullcontext(None) as trace:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200); self.end_headers(); self.wfile.write(b'healthy')

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                start = time.monotonic()
                attempts = []
                if config['benchmark'] == 'robomme':
                    response, tokens = generate(payload['messages'], None, payload['max_tokens'])
                    result = {'id': 'chatcmpl-' + uuid.uuid4().hex,
                              'choices': [{'message': {'content': response}}],
                              'usage': {'prompt_tokens': tokens}}
                else:
                    state = states.setdefault(payload.get('session_id', 'default'), {})
                    if payload.get('reset'):
                        state.clear()
                        if config['benchmark'] == 'libero_mem':
                            state.update(recorder=SubtaskRecorder(), past=[])
                        else:
                            state.update(stream=MinimalSymbolicStream(payload['goal'], config['benchmark'], payload['task']), images={})
                        result = {'reset': True}
                    elif config['benchmark'] == 'libero_mem':
                        current = [decode(x) for x in payload['images']]
                        messages = make_messages(payload['goal'], 'execution', state['recorder'].snapshot(),
                                                 ['execution'] * len(state['past']), len(current), None)
                        messages[0]['content'] = config['system_prompt']
                        def validate_libero(response):
                            result, error = parse_response(response, len(current), 'steering_json')
                            if error:
                                raise ValueError(error)
                            return result
                        result, attempts = generate_validated(generate, messages, state['past'] + current, 256, validate_libero)
                        if 'error' not in result:
                            state['recorder'].update('execution', result)
                            state['past'].extend(current[i-1] for i in sorted(set(result['keyframe_positions'])))
                            if len(state['past']) > 24:
                                state['past'] = state['past'][:1] + state['past'][-23:]
                    else:
                        stream = state['stream']
                        for index, encoded in zip(payload['frame_indices'], payload['images']):
                            state['images'][index] = decode(encoded)
                        messages, indices = stream.messages(payload['endpoint'])
                        assert stream.current == payload['frame_indices']
                        result, attempts = generate_validated(
                            generate, messages, [state['images'][i] for i in indices], 512,
                            lambda response: validate_output(response, len(stream.current), stream.recorder.symbolic),
                        )
                        if 'error' not in result:
                            stream.commit(result)
                        state['images'] = {i: state['images'][i] for i in stream.past if i in state['images']}
                if trace is not None:
                    trace.write(json.dumps({'request': payload, 'result': result, 'attempts': attempts, 'seconds': time.monotonic()-start}) + '\n')
                data = json.dumps(result).encode()
                self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        print('VLM_READY', flush=True)
        HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
