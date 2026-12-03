"""Differentiable surface normals from projective RGB-D depth."""
import torch
import torch.nn.functional as F


def depth_normal_consistency(predicted_depth, target_depth, intrinsics, valid_mask,
                             discontinuity_ratio=0.08):
    height, width = predicted_depth.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=predicted_depth.device, dtype=predicted_depth.dtype),
        torch.arange(width, device=predicted_depth.device, dtype=predicted_depth.dtype),
        indexing='ij')
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    def points(depth):
        z = depth[0]
        return torch.stack(((xx - cx) * z / fx, (yy - cy) * z / fy, z), dim=0)

    def normals(depth):
        xyz = points(depth)
        dx = xyz[:, 1:-1, 2:] - xyz[:, 1:-1, :-2]
        dy = xyz[:, 2:, 1:-1] - xyz[:, :-2, 1:-1]
        return F.normalize(torch.cross(dx, dy, dim=0), dim=0, eps=1e-6)

    pred_n, target_n = normals(predicted_depth), normals(target_depth)
    center = target_depth[:, 1:-1, 1:-1].clamp_min(1e-5)
    max_jump = torch.maximum(
        torch.abs(target_depth[:, 1:-1, 2:] - target_depth[:, 1:-1, :-2]),
        torch.abs(target_depth[:, 2:, 1:-1] - target_depth[:, :-2, 1:-1]))
    valid = (valid_mask[:, 1:-1, 1:-1] & (max_jump <= float(discontinuity_ratio) * center))[0]
    if not valid.any():
        return predicted_depth.sum() * 0.0
    cosine = (pred_n * target_n.detach()).sum(dim=0).clamp(-1.0, 1.0)
    return (1.0 - cosine[valid]).mean()
