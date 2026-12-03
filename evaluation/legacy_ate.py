"""Historical W2C-translation ATE; retained NumPy transcription of the Lu evaluator.

Mean rigidly aligned point error, not trajectory RMSE.
"""
import numpy as np

def lu_align(model: np.ndarray, data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Literal NumPy equivalent of LumenGSLAM pose_handling.align."""
    model_zerocentered = model - model.mean(1).reshape((3, -1))
    data_zerocentered = data - data.mean(1).reshape((3, -1))
    w = np.zeros((3, 3))
    for column in range(model.shape[1]):
        w += np.outer(model_zerocentered[:, column], data_zerocentered[:, column])
    u, _, vh = np.linalg.svd(w.transpose())
    s = np.identity(3)
    if np.linalg.det(u) * np.linalg.det(vh) < 0:
        s[2, 2] = -1
    rot = u @ s @ vh
    trans = data.mean(1).reshape((3, -1)) - rot @ model.mean(1).reshape((3, -1))
    aligned = rot @ model + trans
    error = np.sqrt(np.sum((aligned - data) ** 2, axis=0))
    return rot, trans, error

def lu_evaluate_ate(gt_w2c: np.ndarray, est_w2c: np.ndarray) -> float:
    """Literal LumenGSLAM metric: mean aligned W2C translation error."""
    if gt_w2c.shape != est_w2c.shape or gt_w2c.ndim != 3 or gt_w2c.shape[1:] != (4, 4):
        raise ValueError(f"trajectory mismatch: gt={gt_w2c.shape}, est={est_w2c.shape}")
    if len(gt_w2c) < 3:
        raise ValueError("Lu ATE requires at least three corresponding poses")
    if not np.isfinite(gt_w2c).all() or not np.isfinite(est_w2c).all():
        raise ValueError("trajectory contains NaN/Inf; refusing silent frame removal")
    _, _, error = lu_align(gt_w2c[:, :3, 3].T, est_w2c[:, :3, 3].T)
    return float(error.mean())
