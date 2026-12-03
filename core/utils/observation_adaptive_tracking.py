"""Observation-driven controls for online RGB-D camera tracking."""

from __future__ import annotations

import math


def observation_score(raw_depth: float, raw_rgb: float, rgb_weight: float = 0.5) -> float:
    """Comparable raw RGB-D score that excludes reliability and motion priors."""
    return float(raw_depth) + float(rgb_weight) * float(raw_rgb)


def adaptive_motion_scale(iteration: int, *, warmup_iters: int, deviation: float,
                          deviation_scale: float, minimum: float = 0.1) -> float:
    """Relax the velocity prior during warm-up and when observations pull away."""
    if iteration < warmup_iters:
        return 0.0
    scale = 1.0 / (1.0 + max(float(deviation), 0.0) / max(float(deviation_scale), 1e-12))
    return max(float(minimum), min(1.0, scale))


class ObservationAdaptiveStopper:
    """Stop only when raw observation and pose updates have both stabilized."""

    def __init__(self, *, min_iters: int = 8, patience: int = 2,
                 residual_relative_delta: float = 0.002,
                 translation_delta: float = 0.001,
                 rotation_delta_deg: float = 0.05):
        self.min_iters = int(min_iters)
        self.patience = int(patience)
        self.residual_relative_delta = float(residual_relative_delta)
        self.translation_delta = float(translation_delta)
        self.rotation_delta_deg = float(rotation_delta_deg)
        self.best_score = math.inf
        self.stable_count = 0

    def update(self, iterations: int, score: float, translation_increment: float,
               rotation_increment_deg: float) -> bool:
        score = float(score)
        materially_better = score < self.best_score * (1.0 - self.residual_relative_delta)
        if materially_better:
            self.best_score = score
        pose_stable = (float(translation_increment) <= self.translation_delta
                       and float(rotation_increment_deg) <= self.rotation_delta_deg)
        observation_stable = not materially_better
        if iterations >= self.min_iters and observation_stable and pose_stable:
            self.stable_count += 1
        else:
            self.stable_count = 0
        return self.stable_count >= self.patience
