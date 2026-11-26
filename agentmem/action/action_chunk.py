"""Action chunking for robot trajectories.

Provides chunk operations for sequences of robot poses:
- Relative chunking: all poses relative to first pose
- Delta chunking: each pose relative to previous pose
- Inverse operations to recover absolute poses
"""

from typing import Generic, Sequence, TypeVar

import numpy as np
from numpy.typing import NDArray

from .pose import EndEffectorPose, JointPose, Pose

PoseT = TypeVar("PoseT", bound=Pose)


class ActionChunk(Generic[PoseT]):
    """
    Base class for action chunking operations.

    Provides relative/delta computation with respect to a reference frame.
    """

    def __init__(self, poses: Sequence[PoseT]) -> None:
        """
        Args:
            poses: Sequence of Pose objects
        """
        if not poses:
            raise ValueError("ActionChunk must contain at least one pose")
        self._poses: list[PoseT] = list(poses)

    @property
    def poses(self) -> list[PoseT]:
        return self._poses.copy()

    @property
    def num_poses(self) -> int:
        return len(self._poses)

    def relative_chunking(self, reference_frame: PoseT | None = None) -> "ActionChunk[PoseT]":
        """
        Compute relative action chunk with respect to a reference frame.

        All poses become relative to the reference (first pose if None).

        Args:
            reference_frame: Reference pose. If None, uses first pose.

        Returns:
            New ActionChunk where all poses are relative to reference.
        """
        if not self._poses:
            return self.__class__([])

        ref = reference_frame if reference_frame is not None else self._poses[0]
        relative_poses: list[PoseT] = [pose - ref for pose in self._poses]
        return self.__class__(relative_poses)

    def delta_chunking(self, reference_frame: PoseT | None = None) -> "ActionChunk[PoseT]":
        """
        Compute delta action chunk where each pose is relative to previous pose.

        If reference_frame is provided, first delta is from reference to first pose.
        Otherwise first delta is identity/zero.

        Args:
            reference_frame: Optional reference for first delta.

        Returns:
            New ActionChunk where each pose is delta from previous.
        """
        if not self._poses:
            return self.__class__([])

        delta_poses: list[PoseT] = []
        prev = reference_frame if reference_frame is not None else self._poses[0]

        for current in self._poses:
            delta: PoseT = current - prev
            delta_poses.append(delta)
            prev = current

        return self.__class__(delta_poses)

    def to_absolute_chunking(self, reference_frame: PoseT) -> "ActionChunk[PoseT]":
        """
        Convert relative chunk to absolute by applying on reference frame.

        This is the inverse of relative_chunking().

        Args:
            reference_frame: Reference pose to apply relative poses on top of.

        Returns:
            New ActionChunk with absolute poses.
        """
        raise NotImplementedError("Subclasses must implement to_absolute_chunking")

    def __len__(self) -> int:
        return len(self._poses)

    def __getitem__(self, index: int) -> PoseT:
        return self._poses[index]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(num_poses={len(self._poses)})"


class JointActionChunk(ActionChunk[JointPose]):
    """Action chunk in joint space."""

    def __init__(self, poses: Sequence[JointPose]) -> None:
        if poses and not all(isinstance(p, JointPose) for p in poses):
            raise TypeError("All poses must be JointPose")
        super().__init__(poses)

    def to_array(self) -> NDArray[np.float64]:
        """Convert to array of joint values (N, num_joints)."""
        return np.array([pose.joints for pose in self._poses])

    def to_absolute_chunking(self, reference_frame: JointPose) -> "JointActionChunk":
        """Convert relative joint chunk to absolute."""
        if not self._poses:
            return JointActionChunk([])

        absolute_poses: list[JointPose] = []
        for relative in self._poses:
            absolute_joints = reference_frame.joints + relative.joints
            absolute_poses.append(JointPose(joints=absolute_joints, joint_names=reference_frame.joint_names))
        return JointActionChunk(absolute_poses)

    @classmethod
    def from_array(cls, array: NDArray[np.float64], joint_names: list[str] | None = None) -> "JointActionChunk":
        """Create from array (N, num_joints)."""
        poses = [JointPose(joints=row, joint_names=joint_names) for row in array]
        return cls(poses)


class EndEffectorActionChunk(ActionChunk[EndEffectorPose]):
    """Action chunk in Cartesian space."""

    def __init__(self, poses: Sequence[EndEffectorPose]) -> None:
        if poses and not all(isinstance(p, EndEffectorPose) for p in poses):
            raise TypeError("All poses must be EndEffectorPose")
        super().__init__(poses)

    def to_homogeneous_matrices(self) -> NDArray[np.float64]:
        """Convert to array of homogeneous matrices (N, 4, 4)."""
        return np.array([pose.homogeneous for pose in self._poses])

    def to_translation_rotvec(self) -> NDArray[np.float64]:
        """Convert to array of xyz + rotvec (N, 6)."""
        translations = np.array([pose.translation for pose in self._poses])
        rotations = np.array([pose.rotvec for pose in self._poses])
        return np.concatenate([translations, rotations], axis=1)

    def to_translation_rot6d(self) -> NDArray[np.float64]:
        """Convert to array of xyz + rot6d (N, 9)."""
        translations = np.array([pose.translation for pose in self._poses])
        rotations = np.array([pose.rot6d for pose in self._poses])
        return np.concatenate([translations, rotations], axis=1)

    def to_absolute_chunking(self, reference_frame: EndEffectorPose) -> "EndEffectorActionChunk":
        """Convert relative EE chunk to absolute by composing with reference."""
        if not self._poses:
            return EndEffectorActionChunk([])

        T_ref = reference_frame.homogeneous
        absolute_poses: list[EndEffectorPose] = []

        for relative in self._poses:
            T_relative = relative.homogeneous
            T_absolute = T_ref @ T_relative
            absolute_poses.append(EndEffectorPose(homogeneous=T_absolute))

        return EndEffectorActionChunk(absolute_poses)

    @classmethod
    def from_xyz_rotvec(cls, array: NDArray[np.float64]) -> "EndEffectorActionChunk":
        """Create from xyz_rotvec array (N, 6)."""
        poses = [EndEffectorPose(translation=row[:3], rotation=row[3:6], rotation_type="rotvec") for row in array]
        return cls(poses)

    @classmethod
    def from_xyz_rot6d(cls, array: NDArray[np.float64]) -> "EndEffectorActionChunk":
        """Create from xyz_rot6d array (N, 9)."""
        poses = [EndEffectorPose(translation=row[:3], rotation=row[3:9], rotation_type="rot6d") for row in array]
        return cls(poses)
