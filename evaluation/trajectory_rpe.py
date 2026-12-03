"""Relative pose error for C3VD W2C trajectories.

The input contains one flattened 4x4 world-to-camera matrix per line.  C3VD
translations are metric millimetres.  RPE is intentionally evaluated without
an additional similarity fit so that local scale drift remains observable.
"""
from pathlib import Path

import numpy as np


def read_w2c(path):
    path = Path(path)
    first_line = path.open().readline()
    delimiter = "," if "," in first_line else None
    values = np.loadtxt(path, dtype=np.float64, delimiter=delimiter)
    values = np.atleast_2d(values)
    if values.shape[1] != 16:
        raise ValueError(f"expected flattened 4x4 poses, got {values.shape}")
    poses = values.reshape(-1, 4, 4)
    if not np.isfinite(poses).all():
        raise ValueError("trajectory contains non-finite values")
    return poses


def _rotation_angle_deg(rotation):
    cosine = np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def rpe(gt_w2c, est_w2c, delta=1):
    gt_w2c = np.asarray(gt_w2c, dtype=np.float64)
    est_w2c = np.asarray(est_w2c, dtype=np.float64)
    if gt_w2c.shape != est_w2c.shape or gt_w2c.ndim != 3:
        raise ValueError(f"trajectory shape mismatch: {gt_w2c.shape}, {est_w2c.shape}")
    if delta < 1 or len(gt_w2c) <= delta:
        raise ValueError(f"invalid delta {delta} for {len(gt_w2c)} poses")
    translation = []
    rotation = []
    for index in range(len(gt_w2c) - delta):
        gt_relative = gt_w2c[index + delta] @ np.linalg.inv(gt_w2c[index])
        est_relative = est_w2c[index + delta] @ np.linalg.inv(est_w2c[index])
        error = np.linalg.inv(gt_relative) @ est_relative
        translation.append(np.linalg.norm(error[:3, 3]))
        rotation.append(_rotation_angle_deg(error[:3, :3]))
    translation = np.asarray(translation)
    rotation = np.asarray(rotation)
    return {
        "delta_frames": int(delta),
        "pairs": int(len(translation)),
        "translation_rmse_mm": float(np.sqrt(np.mean(translation ** 2))),
        "translation_mean_mm": float(np.mean(translation)),
        "rotation_rmse_deg": float(np.sqrt(np.mean(rotation ** 2))),
        "rotation_mean_deg": float(np.mean(rotation)),
    }


def evaluate_files(gt_path, est_path, deltas=(1, 8)):
    gt = read_w2c(gt_path)
    est = read_w2c(est_path)
    return {f"delta_{delta}": rpe(gt, est, delta) for delta in deltas}

