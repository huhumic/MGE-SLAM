"""Causal long-horizon drift detection for online RGB-D tracking."""

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np


@dataclass
class LongHorizonGuard:
    """Detect persistent map disagreement after substantial camera motion."""

    enabled: bool = False
    window: int = 48
    minimum_frames: int = 256
    minimum_path: float = 120.0
    minimum_mean_step: float = 0.4
    depth_residual_threshold: float = 1.5
    high_residual_fraction: float = 0.65
    activate_for: int = 24
    cooldown: int = 24
    step_window: int = 64
    step_baseline_frames: int = 256
    step_inflation_ratio: float = 0.0
    minimum_recent_step: float = 0.0
    action: str = "enable_local_reference"
    path_length: float = 0.0
    active_remaining: int = 0
    cooldown_remaining: int = 0
    residuals: deque = field(default_factory=deque)
    recent_steps: deque = field(default_factory=deque)
    baseline_steps: list = field(default_factory=list)
    activation_count: int = 0
    frames_seen: int = 0

    @classmethod
    def from_config(cls, config: Dict[str, Any] | None):
        cfg = config or {}
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            window=max(4, int(cfg.get("window", 48))),
            minimum_frames=max(1, int(cfg.get("minimum_frames", 256))),
            minimum_path=max(0.0, float(cfg.get("minimum_path", 120.0))),
            minimum_mean_step=max(
                0.0, float(cfg.get("minimum_mean_step", 0.4))),
            depth_residual_threshold=max(
                0.0, float(cfg.get("depth_residual_threshold", 1.5))),
            high_residual_fraction=float(cfg.get("high_residual_fraction", 0.65)),
            activate_for=max(1, int(cfg.get("activate_for", 24))),
            cooldown=max(0, int(cfg.get("cooldown", 24))),
            step_window=max(4, int(cfg.get("step_window", 64))),
            step_baseline_frames=max(
                4, int(cfg.get("step_baseline_frames", 256))),
            step_inflation_ratio=max(
                0.0, float(cfg.get("step_inflation_ratio", 0.0))),
            minimum_recent_step=max(
                0.0, float(cfg.get("minimum_recent_step", 0.0))),
            action=str(cfg.get("action", "enable_local_reference")),
        )

    @property
    def active(self) -> bool:
        return self.enabled and self.active_remaining > 0

    def update(self, frame: int, translation_step: float,
               depth_residual: float) -> bool:
        """Consume a completed frame and decide the state for the next frame."""
        if not self.enabled:
            return False
        self.frames_seen = max(self.frames_seen, frame + 1)
        if np.isfinite(translation_step):
            step = max(0.0, float(translation_step))
            self.path_length += step
            self.recent_steps.append(step)
            while len(self.recent_steps) > self.step_window:
                self.recent_steps.popleft()
            if frame < self.step_baseline_frames:
                self.baseline_steps.append(step)
        if np.isfinite(depth_residual):
            self.residuals.append(float(depth_residual))
            while len(self.residuals) > self.window:
                self.residuals.popleft()

        if self.active_remaining > 0:
            self.active_remaining -= 1
            if self.active_remaining == 0:
                self.cooldown_remaining = self.cooldown
            return self.active
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return False

        enough_history = len(self.residuals) == self.window
        persistent_fraction = (sum(
            value >= self.depth_residual_threshold for value in self.residuals
        ) / len(self.residuals)) if self.residuals else 0.0
        residual_trigger = (
            frame + 1 >= self.minimum_frames
            and self.path_length >= self.minimum_path
            and self.path_length / max(self.frames_seen - 1, 1)
                >= self.minimum_mean_step
            and enough_history
            and persistent_fraction >= self.high_residual_fraction
        )
        baseline_step = (float(np.median(self.baseline_steps))
                         if self.baseline_steps else 0.0)
        recent_step = (float(np.median(self.recent_steps))
                       if len(self.recent_steps) == self.step_window else 0.0)
        motion_trigger = (
            self.step_inflation_ratio > 0.0
            and frame + 1 >= max(self.minimum_frames,
                                 self.step_baseline_frames)
            and self.path_length >= self.minimum_path
            and len(self.recent_steps) == self.step_window
            and baseline_step > 0.0
            and recent_step >= self.minimum_recent_step
            and recent_step >= baseline_step * self.step_inflation_ratio
        )
        should_activate = residual_trigger or motion_trigger
        if should_activate:
            self.active_remaining = self.activate_for
            self.activation_count += 1
        return self.active

    def snapshot(self) -> Dict[str, Any]:
        values = list(self.residuals)
        return {
            "active": self.active,
            "path_length": self.path_length,
            "frames_seen": self.frames_seen,
            "mean_translation_step": self.path_length / max(
                self.frames_seen - 1, 1),
            "window_count": len(values),
            "window_median_depth_residual": (
                float(np.median(values)) if values else None),
            "active_remaining": self.active_remaining,
            "cooldown_remaining": self.cooldown_remaining,
            "activation_count": self.activation_count,
            "action": self.action,
            "baseline_median_translation_step": (
                float(np.median(self.baseline_steps))
                if self.baseline_steps else None),
            "recent_median_translation_step": (
                float(np.median(self.recent_steps))
                if self.recent_steps else None),
            "residuals": values,
            "recent_steps": list(self.recent_steps),
            "baseline_steps": list(self.baseline_steps),
        }

    def restore(self, state: Dict[str, Any] | None) -> None:
        """Restore causal state at a frame-boundary checkpoint."""
        if not state:
            return
        self.path_length = float(state.get("path_length", 0.0))
        self.frames_seen = int(state.get("frames_seen", 0))
        self.active_remaining = int(state.get("active_remaining", 0))
        self.cooldown_remaining = int(state.get("cooldown_remaining", 0))
        self.activation_count = int(state.get("activation_count", 0))
        self.residuals = deque(
            (float(value) for value in state.get("residuals", [])),
            maxlen=self.window)
        self.recent_steps = deque(
            (float(value) for value in state.get("recent_steps", [])),
            maxlen=self.step_window)
        self.baseline_steps = [
            float(value) for value in state.get("baseline_steps", [])]
