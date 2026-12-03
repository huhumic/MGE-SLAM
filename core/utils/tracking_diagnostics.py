"""Opt-in scalar diagnostics for online camera tracking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _scalar(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "numel") and value.numel() != 1:
        raise ValueError("tracking diagnostics only accepts scalar tensors")
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    raise TypeError(f"unsupported diagnostic value: {type(value)!r}")


def _scalar_dict(values: dict[str, Any]) -> dict[str, Any]:
    return {key: _scalar(value) for key, value in values.items()}


class TrackingDiagnostics:
    """Collect one frame of scalar iteration data and append it as JSONL."""

    def __init__(self, output_path: str | Path, enabled: bool = False):
        self.output_path = Path(output_path)
        self.enabled = bool(enabled)
        self._frame: dict[str, Any] | None = None

    def start_frame(self, frame_index: int, initial: dict[str, Any] | None = None) -> None:
        if not self.enabled:
            return
        if self._frame is not None:
            raise RuntimeError("cannot start a frame while another frame is active")
        self._frame = {
            "frame": int(frame_index),
            "initial": _scalar_dict(initial or {}),
            "iterations": [],
        }

    def record_iteration(self, iteration: int, values: dict[str, Any]) -> None:
        if not self.enabled:
            return
        if self._frame is None:
            raise RuntimeError("cannot record without an active frame")
        self._frame["iterations"].append({"iteration": int(iteration), **_scalar_dict(values)})

    def finish_frame(self, iterations: int, stop_reason: str, tracking_seconds: float) -> None:
        if not self.enabled:
            return
        if self._frame is None:
            raise RuntimeError("cannot finish without an active frame")
        self._frame["summary"] = {
            "iterations": int(iterations),
            "stop_reason": str(stop_reason),
            "tracking_seconds": float(tracking_seconds),
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a") as stream:
            stream.write(json.dumps(self._frame, separators=(",", ":")) + "\n")
        self._frame = None
