"""Frame roles for causal tracking with held-out map evaluation."""
from dataclasses import dataclass


@dataclass(frozen=True)
class FrameRoles:
    track: bool
    map: bool
    keyframe: bool


def frame_roles(frame_index: int, stride: int, offset: int) -> FrameRoles:
    if stride <= 0:
        raise ValueError("holdout stride must be positive")
    if not 0 <= offset < stride:
        raise ValueError("holdout offset must be in [0, stride)")
    held_out = frame_index % stride == offset
    return FrameRoles(track=True, map=not held_out, keyframe=not held_out)
