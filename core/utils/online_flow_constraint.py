"""Causal sparse optical-flow constraints for online RGB-D tracking."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _gray_u8(image):
    array = image.detach().cpu().permute(1, 2, 0).numpy()
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)


def _sample(image, uv):
    height, width = image.shape[-2:]
    grid = torch.stack((2.0 * uv[:, 0] / max(width - 1, 1) - 1.0,
                        2.0 * uv[:, 1] / max(height - 1, 1) - 1.0), dim=1)
    return F.grid_sample(image.reshape(1, 1, height, width), grid.reshape(1, -1, 1, 2),
                         mode='bilinear', padding_mode='zeros', align_corners=True).reshape(-1)


def prepare_causal_flow(previous_image, current_image, previous_depth, current_depth,
                        max_corners=900, fb_threshold=1.25, min_distance=7):
    """Match only the previous and current frames with an LK forward/backward check."""
    gray0, gray1 = _gray_u8(previous_image), _gray_u8(current_image)
    points0 = cv2.goodFeaturesToTrack(gray0, maxCorners=int(max_corners), qualityLevel=0.01,
                                      minDistance=int(min_distance), blockSize=7)
    if points0 is None:
        return None
    kwargs = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    points1, ok1, _ = cv2.calcOpticalFlowPyrLK(gray0, gray1, points0, None, **kwargs)
    if points1 is None:
        return None
    points0_back, ok0, _ = cv2.calcOpticalFlowPyrLK(gray1, gray0, points1, None, **kwargs)
    if points0_back is None:
        return None
    fb_error = np.linalg.norm(points0_back - points0, axis=2)[:, 0]
    source, target = points0[:, 0], points1[:, 0]
    height, width = gray0.shape
    keep = ((ok1[:, 0] > 0) & (ok0[:, 0] > 0) & np.isfinite(fb_error)
            & (fb_error <= float(fb_threshold))
            & (target[:, 0] >= 0) & (target[:, 0] <= width - 1)
            & (target[:, 1] >= 0) & (target[:, 1] <= height - 1))
    source, target = source[keep], target[keep]
    if len(source) < 30:
        return None
    device = previous_depth.device
    uv0 = torch.as_tensor(source, device=device, dtype=torch.float32)
    uv1 = torch.as_tensor(target, device=device, dtype=torch.float32)
    depth0, depth1 = _sample(previous_depth, uv0), _sample(current_depth, uv1)
    valid = torch.isfinite(depth0) & torch.isfinite(depth1) & (depth0 > 1e-5) & (depth1 > 1e-5)
    if int(valid.sum()) < 30:
        return None
    return {'uv0': uv0[valid], 'uv1': uv1[valid],
            'depth0': depth0[valid], 'depth1': depth1[valid]}


def causal_flow_loss(flow_data, intrinsics, previous_w2c, current_w2c,
                     depth_relative_threshold=0.20, huber_delta=1.5):
    uv0, uv1 = flow_data['uv0'], flow_data['uv1']
    depth0, depth1 = flow_data['depth0'], flow_data['depth1']
    ones = torch.ones_like(depth0)
    pixels = torch.stack((uv0[:, 0], uv0[:, 1], ones), dim=1)
    xyz0 = (torch.linalg.inv(intrinsics) @ pixels.T).T * depth0[:, None]
    world = (torch.linalg.inv(previous_w2c) @ torch.cat((xyz0, ones[:, None]), dim=1).T).T
    xyz1 = (current_w2c @ world.T).T[:, :3]
    z = xyz1[:, 2]
    projected_h = (intrinsics @ xyz1.T).T
    projected = projected_h[:, :2] / projected_h[:, 2:3].clamp_min(1e-6)
    depth_gate = torch.abs(z.detach() - depth1) <= float(depth_relative_threshold) * depth1.clamp_min(1e-5)
    valid = torch.isfinite(projected).all(dim=1) & torch.isfinite(z) & (z > 1e-5) & depth_gate
    if int(valid.sum()) < 20:
        return projected.sum() * 0.0, int(valid.sum())
    residual = projected[valid] - uv1[valid]
    return F.huber_loss(residual, torch.zeros_like(residual), delta=float(huber_delta), reduction='mean'), int(valid.sum())


def causal_static_mask(flow_data, intrinsics, previous_w2c, current_w2c, image_shape,
                       residual_scale_px=3.0, minimum=0.15, coarse_cell=16):
    """Turn rigid-compensated flow residuals into a detached soft static mask."""
    uv0, uv1, depth0 = flow_data['uv0'], flow_data['uv1'], flow_data['depth0']
    ones = torch.ones_like(depth0)
    pixels = torch.stack((uv0[:, 0], uv0[:, 1], ones), dim=1)
    xyz0 = (torch.linalg.inv(intrinsics) @ pixels.T).T * depth0[:, None]
    world = (torch.linalg.inv(previous_w2c) @ torch.cat((xyz0, ones[:, None]), dim=1).T).T
    xyz1 = (current_w2c @ world.T).T[:, :3]
    projected_h = (intrinsics @ xyz1.T).T
    projected = projected_h[:, :2] / projected_h[:, 2:3].clamp_min(1e-6)
    residual = torch.linalg.norm(projected.detach() - uv1, dim=1)
    score = torch.exp(-(residual / float(residual_scale_px)).square()).clamp_min(float(minimum))

    height, width = image_shape
    cell = max(4, int(coarse_cell))
    coarse_h, coarse_w = (height + cell - 1) // cell, (width + cell - 1) // cell
    x = (uv1[:, 0] / cell).long().clamp(0, coarse_w - 1)
    y = (uv1[:, 1] / cell).long().clamp(0, coarse_h - 1)
    flat_index = y * coarse_w + x
    sums = score.new_zeros(coarse_h * coarse_w)
    counts = score.new_zeros(coarse_h * coarse_w)
    sums.scatter_add_(0, flat_index, score)
    counts.scatter_add_(0, flat_index, torch.ones_like(score))
    coarse = torch.where(counts > 0, sums / counts.clamp_min(1.0), torch.ones_like(sums))
    coarse = coarse.reshape(1, 1, coarse_h, coarse_w)
    mask = F.interpolate(coarse, size=(height, width), mode='bilinear', align_corners=False)
    return mask.reshape(1, height, width).detach()
