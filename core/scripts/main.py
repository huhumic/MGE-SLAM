import argparse
import os
import shutil
import sys
import time
from importlib.machinery import SourceFileLoader

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, _BASE_DIR)

print("System Paths:")
for p in sys.path:
    print(p)

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from datasets.gradslam_datasets import (
    load_dataset_config,
    EndoSLAMDataset,
    C3VDDataset,
    ScaredDataset,
)
from utils.common_utils import seed_everything, save_params_ckpt, save_params, save_means3D
from utils.eval_helpers import report_progress, eval_save
from utils.keyframe_selection import (
    keyframe_selection_overlap, keyframe_selection_distance,
    local_window_schedule, hybrid_window_schedule, inject_historical_anchors,
    should_insert_keyframe,
)
from utils.recon_helpers import setup_camera, energy_mask
from utils.slam_helpers import (
    transformed_params2rendervar, transformed_params2depthplussilhouette,
    transform_to_frame, l1_loss_v1, matrix_to_quaternion
)
from utils.slam_external import calc_ssim, build_rotation, prune_gaussians, densify
from utils.vis_utils import plot_video
from utils.time_helper import Timer
from utils.temporal_pose_candidate import (
    accept_temporal_candidate, make_temporal_candidate, temporal_energy,
)
from utils.stage_profiler import StageProfiler
from utils.reliability import robust_reliability
from utils.candidate_gaussians import CandidateGaussianBank
from utils.tracking_diagnostics import TrackingDiagnostics
from utils.long_horizon_guard import LongHorizonGuard
from utils.observation_adaptive_tracking import (
    ObservationAdaptiveStopper,
    adaptive_motion_scale,
    observation_score,
)
from utils.observation_support import masked_mean_or_zero, observation_is_valid
from utils.holdout_protocol import frame_roles
from utils.online_flow_constraint import prepare_causal_flow, causal_flow_loss, causal_static_mask
from utils.radial_appearance import apply_radial_appearance
from utils.surface_normals import depth_normal_consistency

from diff_gaussian_rasterization import GaussianRasterizer as Renderer



def get_dataset(config_dict, basedir, sequence, **kwargs):
    if config_dict["dataset_name"].lower() in ["endoslam_unity"]:
        return EndoSLAMDataset(config_dict, basedir, sequence, **kwargs)
    elif config_dict["dataset_name"].lower() in ["c3vd"]:
        return C3VDDataset(config_dict, basedir, sequence, **kwargs)
    elif config_dict["dataset_name"].lower() in ["scared"]:
        return ScaredDataset(config_dict, basedir, sequence, **kwargs)
    else:
        raise ValueError(f"Unknown dataset name {config_dict['dataset_name']}")


def get_pointcloud(color, depth, intrinsics, w2c, transform_pts=True, 
                   mask=None, compute_mean_sq_dist=False, mean_sq_dist_method="projective"):
    width, height = color.shape[2], color.shape[1]
    CX = intrinsics[0][2]
    CY = intrinsics[1][2]
    FX = intrinsics[0][0]
    FY = intrinsics[1][1]

    # Compute indices of pixels
    x_grid, y_grid = torch.meshgrid(torch.arange(width).cuda().float(),
                                    torch.arange(height).cuda().float(),
                                    indexing='xy')
    xx = (x_grid - CX)/FX
    yy = (y_grid - CY)/FY
    xx = xx.reshape(-1)
    yy = yy.reshape(-1)
    depth_z = depth[0].reshape(-1)

    # Initialize point cloud
    pts_cam = torch.stack((xx * depth_z, yy * depth_z, depth_z), dim=-1)
    if transform_pts:
        pix_ones = torch.ones(height * width, 1).cuda().float()
        pts4 = torch.cat((pts_cam, pix_ones), dim=1)
        c2w = torch.inverse(w2c)
        pts = (c2w @ pts4.T).T[:, :3]
    else:
        pts = pts_cam

    # Compute mean squared distance for initializing the scale of the Gaussians
    if compute_mean_sq_dist:
        if mean_sq_dist_method == "projective":
            # Projective Geometry (this is fast, farther -> larger radius)
            scale_gaussian = depth_z / ((FX + FY)/2)
            mean3_sq_dist = scale_gaussian**2
        else:
            raise ValueError(f"Unknown mean_sq_dist_method {mean_sq_dist_method}")
    
    # Colorize point cloud
    cols = torch.permute(color, (1, 2, 0)).reshape(-1, 3) # (C, H, W) -> (H, W, C) -> (H * W, C)
    point_cld = torch.cat((pts, cols), -1)
    # Image.fromarray(np.uint8((torch.permute(color, (1, 2, 0)) * mask.reshape(320, 320, 1)).detach().cpu().numpy()*255), 'RGB').save('gaussian.png')

    # Select points based on mask
    if mask is not None:
        point_cld = point_cld[mask]
        if compute_mean_sq_dist:
            mean3_sq_dist = mean3_sq_dist[mask]

    if compute_mean_sq_dist:
        return point_cld, mean3_sq_dist
    else:
        return point_cld


def initialize_params(init_pt_cld, num_frames, mean3_sq_dist, use_simplification=True):
    num_pts = init_pt_cld.shape[0]
    means3D = init_pt_cld[:, :3] # [num_gaussians, 3]
    unnorm_rots = np.tile([1, 0, 0, 0], (num_pts, 1)) # [num_gaussians, 3]
    logit_opacities = torch.zeros((num_pts, 1), dtype=torch.float, device="cuda")
    params = {
        'means3D': means3D,
        'rgb_colors': init_pt_cld[:, 3:6],
        'unnorm_rotations': unnorm_rots,
        'logit_opacities': logit_opacities,
        'log_scales': torch.tile(torch.log(torch.sqrt(mean3_sq_dist))[..., None], (1, 1 if use_simplification else 3)),
    }
    if not use_simplification:
        params['feature_rest'] = torch.zeros(num_pts, 45) # set SH degree 3 fixed

    # Initialize a single gaussian trajectory to model the camera poses relative to the first frame
    cam_rots = np.tile([1, 0, 0, 0], (1, 1))
    cam_rots = np.tile(cam_rots[:, :, None], (1, 1, num_frames))
    params['cam_unnorm_rots'] = cam_rots
    params['cam_trans'] = np.zeros((1, 3, num_frames))
    params['appearance_radial'] = np.zeros((3, 2))
    params['appearance_bias'] = np.zeros(3)
    # Camera-fixed low-frequency illumination field.  Its LR is zero unless a
    # high-capacity appearance candidate explicitly enables it.
    params['appearance_gain_grid'] = np.zeros((3, 8, 8))
    params['appearance_bias_grid'] = np.zeros((3, 8, 8))

    for k, v in params.items():
        # Check if value is already a torch tensor
        if not isinstance(v, torch.Tensor):
            params[k] = torch.nn.Parameter(torch.tensor(v).cuda().float().contiguous().requires_grad_(True))
        else:
            params[k] = torch.nn.Parameter(v.cuda().float().contiguous().requires_grad_(True))

    variables = {'max_2D_radius': torch.zeros(params['means3D'].shape[0]).cuda().float(),
                 'means2D_gradient_accum': torch.zeros(params['means3D'].shape[0]).cuda().float(),
                 'denom': torch.zeros(params['means3D'].shape[0]).cuda().float(),
                 'timestep': torch.zeros(params['means3D'].shape[0]).cuda().float(),
                 # Frozen online pose observations.  Opt-in local BA may move a
                 # replayed pose, but these snapshots keep that correction local
                 # and prevent an old keyframe from dragging the full trajectory.
                 'pose_anchor_rots': torch.zeros_like(params['cam_unnorm_rots']).detach(),
                 'pose_anchor_trans': torch.zeros_like(params['cam_trans']).detach(),
                 'pose_anchor_valid': torch.zeros(num_frames, dtype=torch.bool, device='cuda')}

    return params, variables


def initialize_optimizer(params, lrs_dict):
    lrs = lrs_dict
    param_groups = [{'params': [v], 'name': k, 'lr': lrs.get(k, 0.0)} for k, v in params.items() if k != 'feature_rest']
    if 'feature_rest' in params:
        param_groups.append({'params': [params['feature_rest']], 'name': 'feature_rest', 'lr': lrs['rgb_colors'] / 20.0})
    return torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)


def initialize_first_timestep(dataset, num_frames, scene_radius_depth_ratio, mean_sq_dist_method, densify_dataset=None, use_simplification=True):
    # Get RGB-D Data & Camera Parameters
    color, depth, intrinsics, pose = dataset[0]

    # Process RGB-D Data
    color = color.permute(2, 0, 1) / 255 # (H, W, C) -> (C, H, W)
    depth = depth.permute(2, 0, 1) # (H, W, C) -> (C, H, W)
    
    # Process Camera Parameters
    intrinsics = intrinsics[:3, :3]
    w2c = torch.linalg.inv(pose)

    # Setup Camera
    cam = setup_camera(color.shape[2], color.shape[1], intrinsics.cpu().numpy(), w2c.detach().cpu().numpy(), use_simplification=use_simplification)

    if densify_dataset is not None:
        # Get Densification RGB-D Data & Camera Parameters
        color, depth, densify_intrinsics, _ = densify_dataset[0]
        color = color.permute(2, 0, 1) / 255 # (H, W, C) -> (C, H, W)
        depth = depth.permute(2, 0, 1) # (H, W, C) -> (C, H, W)
        densify_intrinsics = densify_intrinsics[:3, :3]
        densify_cam = setup_camera(color.shape[2], color.shape[1], densify_intrinsics.cpu().numpy(), w2c.detach().cpu().numpy())
    else:
        densify_intrinsics = intrinsics

    # Get Initial Point Cloud (PyTorch CUDA Tensor)

    mask = (depth > 0) & energy_mask(color) # Mask out invalid depth values
    # Image.fromarray(np.uint8(mask[0].detach().cpu().numpy()*255), 'L').save('mask.png')
    mask = mask.reshape(-1)
    init_pt_cld, mean3_sq_dist = get_pointcloud(color, depth, densify_intrinsics, w2c, 
                                                mask=mask, compute_mean_sq_dist=True, 
                                                mean_sq_dist_method=mean_sq_dist_method)

    # Initialize Parameters
    params, variables = initialize_params(init_pt_cld, num_frames, mean3_sq_dist, use_simplification)

    # Initialize an estimate of scene radius for Gaussian-Splatting Densification
    variables['scene_radius'] = torch.max(depth)/scene_radius_depth_ratio # NOTE: change_here

    if densify_dataset is not None:
        return params, variables, intrinsics, w2c, cam, densify_intrinsics, densify_cam
    else:
        return params, variables, intrinsics, w2c, cam


def get_loss(params, curr_data, variables, iter_time_idx, loss_weights, use_sil_for_loss, 
             sil_thres, use_l1,ignore_outlier_depth_loss, tracking=False, 
             mapping=False, do_ba=False, plot_dir=None, visualize_tracking_loss=False,
             tracking_iteration=None, reliability_config=None, motion_prior_config=None,
             mapping_regularization_config=None, flow_config=None, appearance_config=None):
    global w2cs, w2ci
    # Initialize Loss Dictionary
    losses = {}

    if tracking:
        # Get current frame Gaussians, where only the camera pose gets gradient
        transformed_pts = transform_to_frame(params, iter_time_idx, 
                                             gaussians_grad=False,
                                             camera_grad=True)
    elif mapping:
        if do_ba: # Bundle Adjustment
            # Get current frame Gaussians, where both camera pose and Gaussians get gradient
            transformed_pts = transform_to_frame(params, iter_time_idx,
                                                 gaussians_grad=True,
                                                 camera_grad=True)
        else:
            # Get current frame Gaussians, where only the Gaussians get gradient
            transformed_pts = transform_to_frame(params, iter_time_idx,
                                                 gaussians_grad=True,
                                                 camera_grad=False)
    else:
        # Get current frame Gaussians, where only the Gaussians get gradient
        transformed_pts = transform_to_frame(params, iter_time_idx,
                                             gaussians_grad=True,
                                             camera_grad=False)

    # Initialize Render Variables
    rendervar = transformed_params2rendervar(params, transformed_pts)
    depth_sil_rendervar = transformed_params2depthplussilhouette(params, curr_data['w2c'],
                                                                 transformed_pts)
    
    # Visualize the Rendered Images
    # online_render(curr_data, iter_time_idx, rendervar, dev_use_controller=False)
        
    # RGB Rendering
    rendervar['means2D'].retain_grad()
    im, radius, _ = Renderer(raster_settings=curr_data['cam'])(**rendervar)
    # Mapping-only appearance keeps the camera objective tied to the raw
    # observation while still allowing the map renderer to model endoscopic
    # radial illumination. Evaluation/non-tracking renders keep the model.
    use_appearance = (appearance_config and appearance_config.get('enabled', False)
                      and (not tracking
                           or appearance_config.get('apply_in_tracking', True)))
    raw_im = im
    if use_appearance:
        im = apply_radial_appearance(im, params)
    decoupled_appearance = bool(
        mapping and use_appearance
        and appearance_config.get('decouple_geometry', False))
    variables['means2D'] = rendervar['means2D'] # Gradient only accum from colour render for densification


    # Depth & Silhouette Rendering
    depth_sil, _, _ = Renderer(raster_settings=curr_data['cam'])(**depth_sil_rendervar)
    depth = depth_sil[0, :, :].unsqueeze(0)
    silhouette = depth_sil[1, :, :]
    presence_sil_mask = (silhouette > sil_thres)
    depth_sq = depth_sil[2, :, :].unsqueeze(0)
    uncertainty = depth_sq - depth**2
    uncertainty = uncertainty.detach()

    # Mask with valid depth values (accounts for outlier depth values)
    nan_mask = (~torch.isnan(depth)) & (~torch.isnan(uncertainty))
    bg_mask = energy_mask(curr_data['im'])
    if ignore_outlier_depth_loss:
        depth_error = torch.abs(curr_data['depth'] - depth) * (curr_data['depth'] > 0)
        mask = (depth_error < 20*depth_error.mean())
        mask = mask & (curr_data['depth'] > 0)
    else:
        mask = (curr_data['depth'] > 0)
    mask = mask & nan_mask & bg_mask
    # Optional held-out spatial support used only when comparing completed
    # pose candidates.  Tracking optimization never receives this mask; it
    # therefore acts as an online cross-validation split rather than another
    # hand-tuned residual weight.
    evaluation_mask = curr_data.get('evaluation_mask')
    if evaluation_mask is not None:
        mask = mask & evaluation_mask.to(device=mask.device, dtype=torch.bool)
    # Mask with presence silhouette mask (accounts for empty space)
    if tracking and use_sil_for_loss:
        mask = mask & presence_sil_mask

    reliability = None
    reliability_warmup = (reliability_config or {}).get('warmup_iters', 0)
    capture_iteration = (reliability_config or {}).get('capture_iteration')
    reliability_ready = tracking_iteration is None or tracking_iteration >= reliability_warmup
    if capture_iteration is not None:
        reliability_ready = tracking_iteration == capture_iteration
    if (tracking and reliability_config and reliability_config.get('enabled', False)
            and reliability_ready):
        cached_idx = variables.get('tracking_reliability_time_idx', -1)
        refresh_every = int(reliability_config.get('refresh_every', 0) or 0)
        refresh_due = (refresh_every > 0 and tracking_iteration is not None
                       and tracking_iteration >= reliability_warmup
                       and (tracking_iteration - reliability_warmup) % refresh_every == 0)
        if cached_idx != iter_time_idx or refresh_due:
            rgb_error = torch.abs(curr_data['im'] - im).mean(dim=0, keepdim=True)
            depth_error = torch.abs(curr_data['depth'] - depth)
            reliability = robust_reliability(
                rgb_error, depth_error, uncertainty, silhouette.unsqueeze(0), mask,
                minimum=reliability_config.get('minimum', 0.05),
                scale=reliability_config.get('scale', 3.0))
            variables['tracking_reliability'] = reliability
            variables['tracking_reliability_time_idx'] = iter_time_idx
        else:
            reliability = variables['tracking_reliability']
        if not reliability_config.get('apply_to_tracking', True):
            reliability = None

    if (tracking and flow_config and flow_config.get('mask_enabled', False)
            and curr_data.get('flow') and iter_time_idx > 0):
        previous_q = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx - 1].detach(), dim=1)
        previous_t = params['cam_trans'][..., iter_time_idx - 1].detach()
        current_q = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx], dim=1)
        current_t = params['cam_trans'][..., iter_time_idx]
        previous_w2c = torch.eye(4, device=current_t.device, dtype=current_t.dtype)
        current_w2c = torch.eye(4, device=current_t.device, dtype=current_t.dtype)
        previous_w2c[:3, :3], previous_w2c[:3, 3] = build_rotation(previous_q), previous_t
        current_w2c[:3, :3], current_w2c[:3, 3] = build_rotation(current_q), current_t
        static_mask = causal_static_mask(
            curr_data['flow'], curr_data['intrinsics'], previous_w2c, current_w2c,
            curr_data['im'].shape[-2:], residual_scale_px=flow_config.get('mask_scale_px', 3.0),
            minimum=flow_config.get('mask_minimum', 0.15),
            coarse_cell=flow_config.get('mask_coarse_cell', 16))
        reliability = static_mask if reliability is None else reliability * static_mask

    mapping_reliability = None
    if mapping and reliability_config and reliability_config.get('enabled', False):
        mapping_reliability = curr_data.get('reliability')

    # Depth loss
    if use_l1:
        mask = mask.detach()
        if tracking:
            depth_residual = torch.abs(curr_data['depth'] - depth)
            losses['depth'] = ((depth_residual * reliability)[mask].sum()
                               if reliability is not None else depth_residual[mask].sum())
        else:
            depth_residual = torch.abs(curr_data['depth'] - depth)
            if mapping_reliability is not None:
                weighted = depth_residual * mapping_reliability
                losses['depth'] = weighted[mask].sum() / mapping_reliability[mask].sum().clamp_min(1e-6)
            else:
                losses['depth'] = depth_residual[mask].mean()

    # Dual-reference camera tracking.  The persistent Gaussian map provides
    # global registration, while the previous raw RGB-D frame provides a local
    # motion cue that cannot contain accumulated map error.  Only the current
    # camera receives gradients; the previous pose and both observations are
    # frozen, preserving a strictly causal online pipeline.
    dual_cfg = (motion_prior_config or {}).get('dual_reference', {})
    frame_depth_valid_count = 0
    # Tracking adaptive-budget is optional.  When it is disabled there is no
    # per-frame risk label, so use the same conservative fallback as the other
    # tracking policies below.  Leaving this as None silently disabled every
    # dual-reference variant whose allowed risks were medium/high.
    dual_risk = variables.get('tracking_budget_risk', 'high')
    dual_allowed_risks = dual_cfg.get('risks')
    guard_active = variables.get('long_horizon_guard_active', False)
    guard_action = variables.get(
        'long_horizon_guard_action', 'enable_local_reference')
    dual_active = (dual_allowed_risks is None
                   or dual_risk in dual_allowed_risks
                   or (guard_active
                       and guard_action == 'enable_local_reference'))
    if guard_active and guard_action == 'force_map_reanchor':
        dual_active = False
    dual_activation_iter = int(dual_cfg.get('activation_iter', 0))
    dual_active = (dual_active and tracking_iteration is not None
                   and tracking_iteration >= dual_activation_iter)
    dual_end_iter = dual_cfg.get('end_iter')
    dual_end_by_risk = dual_cfg.get('end_iter_by_risk', {})
    if dual_risk in dual_end_by_risk:
        dual_end_iter = dual_end_by_risk[dual_risk]
    if dual_end_iter is not None:
        dual_active = dual_active and tracking_iteration < int(dual_end_iter)
    dual_frame_every_by_risk = dual_cfg.get('frame_every_by_risk', {})
    dual_frame_every = max(1, int(
        dual_frame_every_by_risk.get(dual_risk,
                                     dual_cfg.get('frame_every', 1))))
    if dual_frame_every > 1:
        # Keep scheduled map re-anchors during normal tracking, but let the
        # local reference recover the camera when the map renders no support.
        force_local_recovery = variables.get(
            'force_local_reference_recovery', False)
        dual_active = dual_active and (
            iter_time_idx % dual_frame_every != 0 or force_local_recovery)
    if (tracking and dual_cfg.get('enabled', False) and dual_active
            and iter_time_idx > 0
            and curr_data.get('previous_im') is not None):
        stride = max(2, int(dual_cfg.get('stride', 8)))
        previous_depth = curr_data['previous_depth'][..., ::stride, ::stride]
        previous_im = curr_data['previous_im'][..., ::stride, ::stride]
        height, width = curr_data['depth'].shape[-2:]
        yy = torch.arange(0, height, stride, device=previous_depth.device,
                          dtype=previous_depth.dtype)
        xx = torch.arange(0, width, stride, device=previous_depth.device,
                          dtype=previous_depth.dtype)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing='ij')
        fx, fy = curr_data['intrinsics'][0, 0], curr_data['intrinsics'][1, 1]
        cx, cy = curr_data['intrinsics'][0, 2], curr_data['intrinsics'][1, 2]
        z = previous_depth[0]
        points_previous = torch.stack(
            ((grid_x - cx) * z / fx, (grid_y - cy) * z / fy, z,
             torch.ones_like(z)), dim=0).reshape(4, -1)
        previous_time_idx = int(curr_data.get(
            'previous_time_idx', iter_time_idx - 1))
        previous_q = F.normalize(
            params['cam_unnorm_rots'][..., previous_time_idx].detach(), dim=1)
        previous_t = params['cam_trans'][..., previous_time_idx].detach()
        current_q = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx], dim=1)
        current_t = params['cam_trans'][..., iter_time_idx]
        # The local frame constraint can be restricted to translation.  This
        # decouples its useful metric displacement cue from rotation, which is
        # better anchored by the persistent Gaussian map in our screening.
        if not dual_cfg.get('update_rotation', True):
            current_q = current_q.detach()
        if not dual_cfg.get('update_translation', True):
            current_t = current_t.detach()
        previous_w2c = torch.eye(4, device=z.device, dtype=z.dtype)
        current_w2c = torch.eye(4, device=z.device, dtype=z.dtype)
        previous_w2c[:3, :3], previous_w2c[:3, 3] = build_rotation(previous_q), previous_t
        current_w2c[:3, :3], current_w2c[:3, 3] = build_rotation(current_q), current_t
        points_current = current_w2c @ torch.linalg.solve(previous_w2c, points_previous)
        projected_z = points_current[2].clamp_min(1e-6)
        projected_x = fx * points_current[0] / projected_z + cx
        projected_y = fy * points_current[1] / projected_z + cy
        sample_grid = torch.stack(
            (2.0 * projected_x / max(width - 1, 1) - 1.0,
             2.0 * projected_y / max(height - 1, 1) - 1.0), dim=-1
        ).reshape(1, previous_depth.shape[-2], previous_depth.shape[-1], 2)
        sampled_depth = F.grid_sample(
            curr_data['depth'].unsqueeze(0), sample_grid, mode='bilinear',
            padding_mode='zeros', align_corners=True).squeeze(0).reshape(-1)
        sampled_im = F.grid_sample(
            curr_data['im'].unsqueeze(0), sample_grid, mode='bilinear',
            padding_mode='zeros', align_corners=True).squeeze(0).reshape(3, -1)
        valid = ((z.reshape(-1) > 0) & (projected_z > 0)
                 & (sampled_depth > 0)
                 & (projected_x >= 0) & (projected_x <= width - 1)
                 & (projected_y >= 0) & (projected_y <= height - 1))
        # Reject occlusions and incorrect cross-frame correspondences before
        # they can steer the camera.  The test is detached because it is a
        # causal validity decision, not an objective to optimize through.
        consistency_ratio = dual_cfg.get('depth_consistency_ratio')
        if consistency_ratio is not None:
            detached_delta = torch.abs(sampled_depth - projected_z).detach()
            consistency_limit = (
                float(dual_cfg.get('depth_consistency_abs', 0.5))
                + float(consistency_ratio) * sampled_depth.detach().abs())
            valid = valid & (detached_delta <= consistency_limit)
        minimum_points = int(dual_cfg.get('minimum_points', 1))
        frame_depth_valid_count = int(valid.sum().item())
        if frame_depth_valid_count >= minimum_points:
            depth_delta = sampled_depth[valid] - projected_z[valid]
            # Robust local-frame correspondence: large residuals are usually
            # caused by occlusion, specular boundaries or non-rigid tissue.
            # Select the inlier set using detached residuals so this remains a
            # causal data decision rather than a differentiable loophole.
            trim_quantile = dual_cfg.get('residual_trim_quantile')
            if trim_quantile is not None and depth_delta.numel() > 1:
                detached_residual = depth_delta.detach().abs()
                spatial_grid = int(dual_cfg.get('spatial_trim_grid', 0))
                if spatial_grid > 1:
                    # Preserve image-wide leverage: trim outliers within each
                    # spatial cell instead of globally deleting difficult
                    # peripheral/edge regions that constrain long-baseline
                    # rotation and translation.
                    valid_x = projected_x[valid].detach()
                    valid_y = projected_y[valid].detach()
                    cell_x = torch.clamp(
                        (valid_x * spatial_grid / max(width, 1)).long(),
                        0, spatial_grid - 1)
                    cell_y = torch.clamp(
                        (valid_y * spatial_grid / max(height, 1)).long(),
                        0, spatial_grid - 1)
                    cell_ids = cell_y * spatial_grid + cell_x
                    keep = torch.zeros_like(detached_residual, dtype=torch.bool)
                    minimum_cell_points = int(dual_cfg.get(
                        'minimum_cell_points', 6))
                    for cell_id in torch.unique(cell_ids):
                        in_cell = cell_ids == cell_id
                        if int(in_cell.sum().item()) < minimum_cell_points:
                            keep |= in_cell
                        else:
                            limit = torch.quantile(
                                detached_residual[in_cell], float(trim_quantile))
                            keep |= in_cell & (detached_residual <= limit)
                    depth_delta = depth_delta[keep]
                else:
                    trim_limit = torch.quantile(
                        detached_residual, float(trim_quantile))
                    depth_delta = depth_delta[detached_residual <= trim_limit]
            losses['frame_depth'] = F.smooth_l1_loss(
                depth_delta, torch.zeros_like(depth_delta),
                beta=float(dual_cfg.get('depth_huber', 1.0)))
            if dual_cfg.get('support_confidence_weighting', False):
                valid_ratio = valid.float().mean().detach()
                target_ratio = float(dual_cfg.get(
                    'support_confidence_target', 0.35))
                support_confidence = (valid_ratio / max(target_ratio, 1e-6)).clamp(0.0, 1.0)
                losses['frame_depth'] = losses['frame_depth'] * support_confidence
                variables['dual_reference_support'] = float(valid_ratio.item())
            if dual_cfg.get('use_rgb', True):
                colour_delta = (sampled_im[:, valid]
                                - previous_im.reshape(3, -1)[:, valid])
                losses['frame_rgb'] = torch.sqrt(
                    colour_delta.square()
                    + float(dual_cfg.get('rgb_eps', 1e-3)) ** 2).mean()

    # Online-only geometric regularization.  This is evaluated during every
    # mapping update and does not introduce a post-run refinement stage.
    depth_gradient_cfg = (mapping_regularization_config or {}).get('depth_gradient', {})
    if (mapping or tracking) and depth_gradient_cfg.get('enabled', False):
        gt_depth = curr_data['depth']
        scales = depth_gradient_cfg.get('scales', [1])
        charbonnier_eps = float(depth_gradient_cfg.get('charbonnier_eps', 0.0))
        discontinuity_ratio = depth_gradient_cfg.get('discontinuity_ratio')
        edge_boost = float(depth_gradient_cfg.get('edge_boost', 0.0))
        terms = []
        for scale in scales:
            scale = int(scale)
            if scale > 1:
                pred_s = F.avg_pool2d(depth, scale, stride=scale)
                gt_s = F.avg_pool2d(gt_depth, scale, stride=scale)
                mask_s = F.avg_pool2d(mask.float(), scale, stride=scale) > 0.999
            else:
                pred_s, gt_s, mask_s = depth, gt_depth, mask
            pred_dx = pred_s[..., :, 1:] - pred_s[..., :, :-1]
            pred_dy = pred_s[..., 1:, :] - pred_s[..., :-1, :]
            gt_dx = gt_s[..., :, 1:] - gt_s[..., :, :-1]
            gt_dy = gt_s[..., 1:, :] - gt_s[..., :-1, :]
            valid_x = mask_s[..., :, 1:] & mask_s[..., :, :-1]
            valid_y = mask_s[..., 1:, :] & mask_s[..., :-1, :]
            if discontinuity_ratio is not None:
                rx = torch.minimum(gt_s[..., :, 1:].abs(), gt_s[..., :, :-1].abs())
                ry = torch.minimum(gt_s[..., 1:, :].abs(), gt_s[..., :-1, :].abs())
                valid_x = valid_x & (gt_dx.abs() <= float(discontinuity_ratio) * rx.clamp_min(1e-6))
                valid_y = valid_y & (gt_dy.abs() <= float(discontinuity_ratio) * ry.clamp_min(1e-6))
            for residual, target_gradient, valid in (
                    (pred_dx - gt_dx, gt_dx, valid_x),
                    (pred_dy - gt_dy, gt_dy, valid_y)):
                if not valid.any():
                    continue
                if charbonnier_eps > 0.0:
                    penalty = torch.sqrt(residual.square() + charbonnier_eps ** 2) - charbonnier_eps
                else:
                    penalty = residual.abs()
                if edge_boost > 0.0:
                    reference = target_gradient.abs()[valid]
                    normalizer = reference.detach().mean().clamp_min(1e-6)
                    weights = 1.0 + edge_boost * (reference / normalizer).clamp_max(2.0)
                    terms.append((penalty[valid] * weights).sum() / weights.sum().clamp_min(1e-6))
                else:
                    terms.append(penalty[valid].mean())
        if terms:
            losses['depth_gradient'] = sum(terms) / len(terms)
    normal_cfg = (mapping_regularization_config or {}).get('surface_normal', {})
    if mapping and normal_cfg.get('enabled', False):
        losses['surface_normal'] = depth_normal_consistency(
            depth, curr_data['depth'], curr_data['intrinsics'], mask,
            discontinuity_ratio=normal_cfg.get('discontinuity_ratio', 0.08))
    # RGB Loss
    if tracking and (use_sil_for_loss or ignore_outlier_depth_loss):
        color_mask = torch.tile(mask, (3, 1, 1))
        color_mask = color_mask.detach()
        color_residual = torch.abs(curr_data['im'] - im)
        losses['im'] = ((color_residual * reliability.tile(3, 1, 1))[color_mask].sum()
                        if reliability is not None else color_residual[color_mask].sum())
    elif tracking:
        losses['im'] = torch.abs(curr_data['im'] - im).sum()
    else:
        if decoupled_appearance:
            losses['im'] = (0.8 * l1_loss_v1(raw_im, curr_data['im'])
                            + 0.2 * (1.0 - calc_ssim(raw_im, curr_data['im'])))
            appearance_im = apply_radial_appearance(raw_im.detach(), params)
            losses['appearance_im'] = (
                0.8 * l1_loss_v1(appearance_im, curr_data['im'])
                + 0.2 * (1.0 - calc_ssim(appearance_im, curr_data['im'])))
        else:
            transient_cfg = (appearance_config or {}).get('transient_decomposition', {})
            if mapping and transient_cfg.get('enabled', False):
                # Endoscopic highlights and exposure changes are observation
                # transients, not stable surface colour.  Estimate a detached
                # robust support mask from the current residual and brightness;
                # geometry/colour are optimized only through persistent support.
                pixel_residual = torch.abs(curr_data['im'] - im).mean(dim=0, keepdim=True)
                residual_scale = torch.quantile(
                    pixel_residual.detach().flatten(),
                    float(transient_cfg.get('residual_quantile', 0.60))).clamp_min(1e-4)
                robust_scale = float(transient_cfg.get('robust_scale', 2.5)) * residual_scale
                robust_weight = 1.0 / (1.0 + (pixel_residual.detach() / robust_scale).square())
                brightness = curr_data['im'].detach().amax(dim=0, keepdim=True)
                threshold = float(transient_cfg.get('highlight_threshold', 0.90))
                highlight = ((brightness - threshold) / max(1.0 - threshold, 1e-4)).clamp(0.0, 1.0)
                support = robust_weight * (1.0 - float(
                    transient_cfg.get('highlight_suppression', 0.65)) * highlight)
                support = support.clamp_min(float(transient_cfg.get('minimum_weight', 0.10)))
                weighted_l1 = (torch.abs(curr_data['im'] - im) * support).sum() / (
                    3.0 * support.sum().clamp_min(1e-6))
                losses['im'] = (float(transient_cfg.get('l1_weight', 0.85)) * weighted_l1
                                + float(transient_cfg.get('ssim_weight', 0.15))
                                * (1.0 - calc_ssim(im, curr_data['im'])))
            else:
                losses['im'] = 0.8 * l1_loss_v1(im, curr_data['im']) + 0.2 * (1.0 - calc_ssim(im, curr_data['im']))

    # Historical-anchor local BA: replayed keyframes can jointly correct pose
    # and map, while a soft tether to the pose observed online prevents global
    # drift or retrospective overfitting.
    anchor_cfg = (mapping_regularization_config or {}).get('pose_anchor', {})
    if (mapping and do_ba and anchor_cfg.get('enabled', False)
            and variables['pose_anchor_valid'][iter_time_idx]):
        current_t = params['cam_trans'][..., iter_time_idx]
        anchor_t = variables['pose_anchor_trans'][..., iter_time_idx]
        current_q = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx], dim=1)
        anchor_q = F.normalize(variables['pose_anchor_rots'][..., iter_time_idx], dim=1)
        losses['anchor_trans'] = torch.mean((current_t - anchor_t) ** 2)
        losses['anchor_rot'] = 1.0 - torch.abs((current_q * anchor_q).sum(dim=1)).mean()

    # Constant-velocity prior only regularizes the current camera.  Previous
    # poses are detached, so the online tracker cannot rewrite its history.
    if (tracking and motion_prior_config and motion_prior_config.get('enabled', False)
            and iter_time_idx >= 2):
        current_t = params['cam_trans'][..., iter_time_idx]
        previous_t = params['cam_trans'][..., iter_time_idx - 1].detach()
        previous2_t = params['cam_trans'][..., iter_time_idx - 2].detach()
        predicted_t = 2.0 * previous_t - previous2_t
        losses['motion_trans'] = torch.mean((current_t - predicted_t) ** 2)

        current_q = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx], dim=1)
        previous_q = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx - 1].detach(), dim=1)
        previous2_q = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx - 2].detach(), dim=1)
        previous2_q = torch.where((previous_q * previous2_q).sum(dim=1, keepdim=True) < 0,
                                  -previous2_q, previous2_q)
        predicted_q = F.normalize(2.0 * previous_q - previous2_q, dim=1)
        losses['motion_rot'] = 1.0 - torch.abs((current_q * predicted_q).sum(dim=1)).mean()

    # Soft relative translation factors transfer the frontend's strong local
    # motion while the rendered Gaussian map remains the absolute anchor.
    external_relative_cfg = curr_data.get('external_relative_factor_config', {})
    external_relative_targets = curr_data.get('external_relative_targets', [])
    external_relative_risk = variables.get('tracking_budget_risk', 'high')
    allowed_relative_risks = external_relative_cfg.get('risks')
    if (tracking and external_relative_targets
            and (allowed_relative_risks is None
                 or external_relative_risk in allowed_relative_risks)):
        current_q = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx], dim=1)
        current_t = params['cam_trans'][..., iter_time_idx]
        current_w2c = torch.eye(4, device=current_t.device, dtype=current_t.dtype)
        current_w2c[:3, :3] = build_rotation(current_q)
        current_w2c[:3, 3] = current_t
        external_terms = []
        for external_target in external_relative_targets:
            external_ref_idx = int(external_target['reference_time_idx'])
            reference_q = F.normalize(
                params['cam_unnorm_rots'][..., external_ref_idx].detach(), dim=1)
            reference_t = params['cam_trans'][..., external_ref_idx].detach()
            reference_w2c = torch.eye(
                4, device=current_t.device, dtype=current_t.dtype)
            reference_w2c[:3, :3] = build_rotation(reference_q)
            reference_w2c[:3, 3] = reference_t
            relative_w2c = current_w2c @ torch.linalg.inv(reference_w2c)
            target_translation = external_target['translation'].to(
                device=current_t.device, dtype=current_t.dtype)
            external_terms.append(F.smooth_l1_loss(
                relative_w2c[:3, 3], target_translation,
                beta=float(external_relative_cfg.get('huber_beta', 0.10))))
        if external_terms:
            losses['external_rel_trans'] = sum(external_terms) / len(external_terms)

    if tracking and flow_config and flow_config.get('enabled', False) and curr_data.get('flow'):
        previous_idx = iter_time_idx - 1
        previous_q = F.normalize(params['cam_unnorm_rots'][..., previous_idx].detach(), dim=1)
        previous_t = params['cam_trans'][..., previous_idx].detach()
        current_q = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx], dim=1)
        current_t = params['cam_trans'][..., iter_time_idx]
        previous_w2c = torch.eye(4, device=current_t.device, dtype=current_t.dtype)
        current_w2c = torch.eye(4, device=current_t.device, dtype=current_t.dtype)
        previous_w2c[:3, :3] = build_rotation(previous_q)
        previous_w2c[:3, 3] = previous_t
        current_w2c[:3, :3] = build_rotation(current_q)
        current_w2c[:3, 3] = current_t
        losses['flow'], flow_valid = causal_flow_loss(
            curr_data['flow'], curr_data['intrinsics'], previous_w2c, current_w2c,
            depth_relative_threshold=flow_config.get('depth_relative_threshold', 0.20),
            huber_delta=flow_config.get('huber_delta', 1.5))

    if appearance_config and appearance_config.get('enabled', False):
        losses['appearance_reg'] = (params['appearance_radial'].square().mean()
                                    + params['appearance_bias'].square().mean()
                                    + params.get('appearance_gain_grid', torch.zeros((), device=im.device)).square().mean()
                                    + params.get('appearance_bias_grid', torch.zeros((), device=im.device)).square().mean())

    motion_scale = 1.0
    adaptive_motion = (motion_prior_config or {}).get('adaptive', {})
    if (tracking and adaptive_motion.get('enabled', False)
            and 'motion_trans' in losses and 'motion_rot' in losses):
        translation_deviation = torch.sqrt(losses['motion_trans'].detach().clamp_min(0.0))
        rotation_deviation = torch.sqrt((2.0 * losses['motion_rot'].detach()).clamp_min(0.0))
        normalized_deviation = torch.maximum(
            translation_deviation / adaptive_motion.get('translation_scale', 0.01),
            rotation_deviation / adaptive_motion.get('rotation_scale_rad', 0.02))
        motion_scale = adaptive_motion_scale(
            tracking_iteration or 0,
            warmup_iters=adaptive_motion.get('warmup_iters', 4),
            deviation=float(normalized_deviation.item()), deviation_scale=1.0,
            minimum=adaptive_motion.get('minimum', 0.1))
    weighted_losses = {
        k: v * loss_weights[k] * (motion_scale if k in ('motion_trans', 'motion_rot') else 1.0)
        for k, v in losses.items()
    }
    loss = sum(weighted_losses.values())

    # These detached scalar summaries are consumed only when opt-in tracking
    # diagnostics are enabled.  They never enter the optimization objective.
    if tracking:
        raw_depth_mean, valid_depth_count = masked_mean_or_zero(depth_residual, mask)
        raw_rgb_mean, valid_rgb_count = masked_mean_or_zero(color_residual, color_mask)
        weighted_losses['_diag_motion_scale'] = depth_residual.new_tensor(motion_scale).detach()
        weighted_losses['_diag_raw_depth_mean'] = raw_depth_mean.detach()
        weighted_losses['_diag_raw_rgb_mean'] = raw_rgb_mean.detach()
        weighted_losses['_diag_valid_depth_count'] = depth_residual.new_tensor(valid_depth_count).detach()
        weighted_losses['_diag_valid_rgb_count'] = color_residual.new_tensor(valid_rgb_count).detach()
        weighted_losses['_diag_frame_depth_valid_count'] = depth_residual.new_tensor(
            frame_depth_valid_count).detach()
        if reliability is not None:
            weighted_losses['_diag_weighted_depth_mean'] = (
                (depth_residual * reliability)[mask].sum()
                / reliability[mask].sum().clamp_min(1e-6)).detach()
            tiled_reliability = reliability.tile(3, 1, 1)
            weighted_losses['_diag_weighted_rgb_mean'] = (
                (color_residual * tiled_reliability)[color_mask].sum()
                / tiled_reliability[color_mask].sum().clamp_min(1e-6)).detach()
            valid_reliability = reliability[mask]
            weighted_losses['_diag_reliability_mean'] = (
                valid_reliability.mean().detach() if valid_depth_count else reliability.new_zeros(()))
            weighted_losses['_diag_reliability_median'] = (
                valid_reliability.median().detach() if valid_depth_count else reliability.new_zeros(()))
            weighted_losses['_diag_reliability_low_fraction'] = (
                (valid_reliability < 0.25).float().mean().detach()
                if valid_depth_count else reliability.new_zeros(()))
        else:
            weighted_losses['_diag_weighted_depth_mean'] = weighted_losses['_diag_raw_depth_mean']
            weighted_losses['_diag_weighted_rgb_mean'] = weighted_losses['_diag_raw_rgb_mean']

    seen = radius > 0
    variables['max_2D_radius'][seen] = torch.max(radius[seen], variables['max_2D_radius'][seen])
    variables['seen'] = seen
    weighted_losses['loss'] = loss

    return loss, variables, weighted_losses


def initialize_new_params(new_pt_cld, mean3_sq_dist, use_simplification):
    num_pts = new_pt_cld.shape[0]
    means3D = new_pt_cld[:, :3] # [num_gaussians, 3]
    unnorm_rots = np.tile([1, 0, 0, 0], (num_pts, 1)) # [num_gaussians, 3]
    logit_opacities = torch.ones((num_pts, 1), dtype=torch.float, device="cuda") * 0.5
    params = {
        'means3D': means3D,
        'rgb_colors': new_pt_cld[:, 3:6],
        'unnorm_rotations': unnorm_rots,
        'logit_opacities': logit_opacities,
        'log_scales': torch.tile(torch.log(torch.sqrt(mean3_sq_dist))[..., None], (1, 1 if use_simplification else 3)),
    }
    if not use_simplification:
        params['feature_rest'] = torch.zeros(num_pts, 45) # set SH degree 3 fixed
    for k, v in params.items():
        # Check if value is already a torch tensor
        if not isinstance(v, torch.Tensor):
            params[k] = torch.nn.Parameter(torch.tensor(v).cuda().float().contiguous().requires_grad_(True))
        else:
            params[k] = torch.nn.Parameter(v.cuda().float().contiguous().requires_grad_(True))

    return params


def add_new_gaussians(params, variables, curr_data, sil_thres, time_idx, mean_sq_dist_method,
                      use_simplification=True, reliability_threshold=None,
                      candidate_bank=None, immediate_threshold=None):
    # Silhouette Rendering
    transformed_pts = transform_to_frame(params, time_idx, gaussians_grad=False, camera_grad=False)
    depth_sil_rendervar = transformed_params2depthplussilhouette(params, curr_data['w2c'],
                                                                 transformed_pts)
    depth_sil, _, _ = Renderer(raster_settings=curr_data['cam'])(**depth_sil_rendervar)
    silhouette = depth_sil[1, :, :]
    non_presence_sil_mask = (silhouette < sil_thres)
    # Check for new foreground objects by using GT depth
    gt_depth = curr_data['depth'][0, :, :]
    render_depth = depth_sil[0, :, :]
    depth_error = torch.abs(gt_depth - render_depth) * (gt_depth > 0)
    non_presence_depth_mask = (render_depth > gt_depth) * (depth_error > 20*depth_error.mean())
    # Determine non-presence mask
    non_presence_mask = non_presence_sil_mask | non_presence_depth_mask
    # Flatten mask
    non_presence_mask = non_presence_mask.reshape(-1)

    # Get the new frame Gaussians based on the Silhouette
    if torch.sum(non_presence_mask) > 0:
        # Get the new pointcloud in the world frame
        curr_cam_rot = torch.nn.functional.normalize(params['cam_unnorm_rots'][..., time_idx].detach())
        curr_cam_tran = params['cam_trans'][..., time_idx].detach()
        curr_w2c = torch.eye(4).cuda().float()
        curr_w2c[:3, :3] = build_rotation(curr_cam_rot)
        curr_w2c[:3, 3] = curr_cam_tran
        valid_depth_mask = (curr_data['depth'][0, :, :] > 0) & (curr_data['depth'][0, :, :] < 1e10)
        non_presence_mask = non_presence_mask & valid_depth_mask.reshape(-1)
        valid_color_mask = energy_mask(curr_data['im']).squeeze()
        non_presence_mask = non_presence_mask & valid_color_mask.reshape(-1)        
        if reliability_threshold is not None and curr_data.get('reliability') is not None:
            reliable = curr_data['reliability'][0] >= reliability_threshold
            non_presence_mask = non_presence_mask & reliable.reshape(-1)
        new_pt_cld, mean3_sq_dist = get_pointcloud(curr_data['im'], curr_data['depth'], curr_data['intrinsics'], 
                                    curr_w2c, mask=non_presence_mask, compute_mean_sq_dist=True,
                                    mean_sq_dist_method=mean_sq_dist_method)
        if candidate_bank is not None:
            reliability = curr_data.get('reliability')
            confidence = (reliability[0].reshape(-1)[non_presence_mask]
                          if reliability is not None else
                          torch.ones(new_pt_cld.shape[0], device=new_pt_cld.device))
            candidate_bank.confirm_nearest(new_pt_cld[:, :3], confidence, time_idx)
            committed = candidate_bank.advance(time_idx)
            immediate = (confidence >= immediate_threshold if immediate_threshold is not None
                         else torch.zeros_like(confidence, dtype=torch.bool))
            pending = ~immediate
            candidate_bank.add(new_pt_cld[pending, :3], new_pt_cld[pending, 3:6],
                               confidence[pending], time_idx, mean3_sq_dist[pending])
            published_cloud = new_pt_cld[immediate]
            published_scale = mean3_sq_dist[immediate]
            if committed is not None:
                committed_cloud = torch.cat((committed.points, committed.colors), dim=1)
                published_cloud = torch.cat((published_cloud, committed_cloud), dim=0)
                published_scale = torch.cat((published_scale, committed.mean_sq_dist), dim=0)
            if published_cloud.numel() == 0:
                return params, variables
            new_pt_cld, mean3_sq_dist = published_cloud, published_scale
        new_params = initialize_new_params(new_pt_cld, mean3_sq_dist, use_simplification)
        for k, v in new_params.items():
            params[k] = torch.nn.Parameter(torch.cat((params[k], v), dim=0).requires_grad_(True))
        num_pts = params['means3D'].shape[0]
        variables['means2D_gradient_accum'] = torch.zeros(num_pts, device="cuda").float()
        variables['denom'] = torch.zeros(num_pts, device="cuda").float()
        variables['max_2D_radius'] = torch.zeros(num_pts, device="cuda").float()
        new_timestep = time_idx*torch.ones(new_pt_cld.shape[0],device="cuda").float()
        variables['timestep'] = torch.cat((variables['timestep'], new_timestep),dim=0)
    return params, variables


def initialize_camera_pose(params, curr_time_idx, forward_prop,
                           forward_prop_guard=None):
    with torch.no_grad():
        if curr_time_idx > 1 and forward_prop:
            # Initialize the camera pose for the current frame based on a constant velocity model
            # Rotation
            prev_rot1 = F.normalize(params['cam_unnorm_rots'][..., curr_time_idx-1].detach())
            prev_rot2 = F.normalize(params['cam_unnorm_rots'][..., curr_time_idx-2].detach())
            new_rot = F.normalize(prev_rot1 + (prev_rot1 - prev_rot2))
            params['cam_unnorm_rots'][..., curr_time_idx] = new_rot.detach()
            # Translation
            prev_tran1 = params['cam_trans'][..., curr_time_idx-1].detach()
            prev_tran2 = params['cam_trans'][..., curr_time_idx-2].detach()
            translation_delta = prev_tran1 - prev_tran2
            guard = forward_prop_guard or {}
            if guard.get('enabled', False) and curr_time_idx >= 3:
                # A single bad pose otherwise becomes the next frame's full
                # constant-velocity initialization and can amplify itself for
                # the rest of a long sequence.  Bound only the extrapolated
                # increment using older, already accepted causal motion.
                window = max(2, int(guard.get('history', 16)))
                history_end = curr_time_idx - 1
                history_start = max(1, history_end - window)
                historical_steps = []
                for history_idx in range(history_start, history_end):
                    historical_steps.append(torch.linalg.norm(
                        params['cam_trans'][..., history_idx].detach()
                        - params['cam_trans'][..., history_idx - 1].detach()))
                if historical_steps:
                    baseline = torch.median(torch.stack(historical_steps))
                    maximum = torch.maximum(
                        baseline * float(guard.get('ratio', 3.0)),
                        baseline.new_tensor(float(guard.get('minimum', 0.0))))
                    step_norm = torch.linalg.norm(translation_delta)
                    if step_norm > maximum and step_norm > 0:
                        translation_delta = translation_delta * (maximum / step_norm)
            new_tran = prev_tran1 + translation_delta
            params['cam_trans'][..., curr_time_idx] = new_tran.detach()
        else:
            # Initialize the camera pose for the current frame
            params['cam_unnorm_rots'][..., curr_time_idx] = params['cam_unnorm_rots'][..., curr_time_idx-1].detach()
            params['cam_trans'][..., curr_time_idx] = params['cam_trans'][..., curr_time_idx-1].detach()
    
    return params


def convert_params_to_store(params):
    params_to_store = {}
    for k, v in params.items():
        if isinstance(v, torch.Tensor):
            params_to_store[k] = v.detach().clone()
        else:
            params_to_store[k] = v
    return params_to_store


def rgbd_slam(config: dict):
    # timer = Timer()
    # timer.start()
    
    # Print Config
    print("Loaded Config:")
    if "use_depth_loss_thres" not in config['tracking']:
        config['tracking']['use_depth_loss_thres'] = False
        config['tracking']['depth_loss_thres'] = 100000
    if "visualize_tracking_loss" not in config['tracking']:
        config['tracking']['visualize_tracking_loss'] = False
    if "reliability" not in config['tracking']:
        config['tracking']['reliability'] = {"enabled": False}
    if "reliability" not in config['mapping']:
        config['mapping']['reliability'] = {"enabled": False}
    if "quality_replay" not in config['mapping']:
        config['mapping']['quality_replay'] = {"enabled": False}
    if "depth_gradient" not in config['mapping']:
        config['mapping']['depth_gradient'] = {"enabled": False}
    if "surface_normal" not in config['mapping']:
        config['mapping']['surface_normal'] = {"enabled": False}
    if "memory_gate" not in config['mapping']:
        config['mapping']['memory_gate'] = {"enabled": False}
    if "online_flow" not in config['tracking']:
        config['tracking']['online_flow'] = {"enabled": False}
    if "appearance" not in config:
        config['appearance'] = {"enabled": False}
    if "diagnostics" not in config['tracking']:
        config['tracking']['diagnostics'] = {"enabled": False}
    print(f"{config}")

    # Create Output Directories
    output_dir = os.path.join(config["workdir"], config["run_name"])
    eval_dir = os.path.join(output_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    stage_profiler = StageProfiler(config.get("profile_stages", False))
    tracking_diagnostics = TrackingDiagnostics(
        os.path.join(output_dir, "tracking_diagnostics.jsonl"),
        enabled=config['tracking']['diagnostics'].get('enabled', False))
    long_horizon_guard = LongHorizonGuard.from_config(
        config['tracking'].get('long_horizon_guard'))

    # Get Device
    device = torch.device(config["primary_device"])

    # Load Dataset
    print("Loading Dataset ...")
    dataset_config = config["data"]
    if 'distance_keyframe_selection' not in config:
        config['distance_keyframe_selection'] = False
    if config['distance_keyframe_selection']:
        print("Using CDF Keyframe Selection. Note that \'mapping window size\' is useless.")
        if 'distance_current_frame_prob' not in config:
            config['distance_current_frame_prob'] = 0.5
    if 'gaussian_simplification' not in config:
        config['gaussian_simplification'] = True # simplified in paper
    if not config['gaussian_simplification']:
        print("Using Full Gaussian Representation, which may cause unstable optimization if not fully optimized.")
    if "gradslam_data_cfg" not in dataset_config:
        gradslam_data_cfg = {}
        gradslam_data_cfg["dataset_name"] = dataset_config["dataset_name"]
    else:
        gradslam_data_cfg = load_dataset_config(dataset_config["gradslam_data_cfg"])
    if "train_or_test" not in dataset_config:
        dataset_config["train_or_test"] = 'all'
    if "preload" not in dataset_config:
        dataset_config["preload"] = False
    if "ignore_bad" not in dataset_config:
        dataset_config["ignore_bad"] = False
    if "use_train_split" not in dataset_config:
        dataset_config["use_train_split"] = True
    if "densification_image_height" not in dataset_config:
        dataset_config["densification_image_height"] = dataset_config["desired_image_height"]
        dataset_config["densification_image_width"] = dataset_config["desired_image_width"]
        seperate_densification_res = False
    else:
        if dataset_config["densification_image_height"] != dataset_config["desired_image_height"] or \
            dataset_config["densification_image_width"] != dataset_config["desired_image_width"]:
            seperate_densification_res = True
        else:
            seperate_densification_res = False
    if "tracking_image_height" not in dataset_config:
        dataset_config["tracking_image_height"] = dataset_config["desired_image_height"]
        dataset_config["tracking_image_width"] = dataset_config["desired_image_width"]
        seperate_tracking_res = False
    else:
        if dataset_config["tracking_image_height"] != dataset_config["desired_image_height"] or \
            dataset_config["tracking_image_width"] != dataset_config["desired_image_width"]:
            seperate_tracking_res = True
        else:
            seperate_tracking_res = False
    continuous_holdout = bool(dataset_config.get("continuous_holdout", False))
    online_split = "all" if continuous_holdout else dataset_config["train_or_test"]
    # Validate the protocol once before constructing datasets.
    if continuous_holdout:
        frame_roles(0, dataset_config.get("holdout_stride", 8),
                    dataset_config.get("holdout_offset", 7))
    # Poses are relative to the first frame
    dataset = get_dataset(
        config_dict=gradslam_data_cfg,
        basedir=dataset_config["basedir"],
        sequence=(dataset_config["sequence"] if gradslam_data_cfg["dataset_name"].lower() == "scared"
                  else os.path.basename(dataset_config["sequence"])),
        start=dataset_config["start"],
        end=dataset_config["end"],
        stride=dataset_config["stride"],
        desired_height=dataset_config["desired_image_height"],
        desired_width=dataset_config["desired_image_width"],
        device=device,
        relative_pose=True,
        ignore_bad=dataset_config["ignore_bad"],
        use_train_split=dataset_config["use_train_split"],
        train_or_test=online_split,
        holdout_stride=dataset_config.get("holdout_stride", 8),
        holdout_offset=dataset_config.get("holdout_offset", 7)
    )
    num_frames = dataset_config["num_frames"]
    if num_frames == -1:
        num_frames = len(dataset)

    if dataset_config["train_or_test"] == 'train' and not continuous_holdout: # legacy split mode
        eval_dataset = get_dataset(
            config_dict=gradslam_data_cfg,
            basedir=dataset_config["basedir"],
            sequence=(dataset_config["sequence"] if gradslam_data_cfg["dataset_name"].lower() == "scared"
                      else os.path.basename(dataset_config["sequence"])),
            start=dataset_config["start"],
            end=dataset_config["end"],
            stride=dataset_config["stride"],
            desired_height=dataset_config["desired_image_height"], # if you eval, you should keep reso as raw image.
            desired_width=dataset_config["desired_image_width"],
            device=device,
            relative_pose=True,
            ignore_bad=dataset_config["ignore_bad"],
            use_train_split=dataset_config["use_train_split"],
            train_or_test='test',
            holdout_stride=dataset_config.get("holdout_stride", 8),
            holdout_offset=dataset_config.get("holdout_offset", 7)
        )
    # Init seperate dataloader for densification if required
    if seperate_densification_res:
        densify_dataset = get_dataset(
            config_dict=gradslam_data_cfg,
            basedir=dataset_config["basedir"],
            sequence=(dataset_config["sequence"] if gradslam_data_cfg["dataset_name"].lower() == "scared"
                      else os.path.basename(dataset_config["sequence"])),
            start=dataset_config["start"],
            end=dataset_config["end"],
            stride=dataset_config["stride"],
            desired_height=dataset_config["densification_image_height"],
            desired_width=dataset_config["densification_image_width"],
            device=device,
            relative_pose=True,
            preload = dataset_config["preload"],
            ignore_bad=dataset_config["ignore_bad"],
            use_train_split=dataset_config["use_train_split"],
            train_or_test=online_split,
            holdout_stride=dataset_config.get("holdout_stride", 8),
            holdout_offset=dataset_config.get("holdout_offset", 7)
        )
        # Initialize Parameters, Canonical & Densification Camera parameters
        params, variables, intrinsics, first_frame_w2c, cam, \
            densify_intrinsics, densify_cam = initialize_first_timestep(dataset, num_frames,
                                                                        config['scene_radius_depth_ratio'],
                                                                        config['mean_sq_dist_method'],
                                                                        densify_dataset=densify_dataset, 
                                                                        use_simplification=config['gaussian_simplification'])                                                                                                                  
    else:
        # Initialize Parameters & Canoncial Camera parameters
        params, variables, intrinsics, first_frame_w2c, cam = initialize_first_timestep(dataset, num_frames, 
                                                                                        config['scene_radius_depth_ratio'],
                                                                                        config['mean_sq_dist_method'], 
                                                                                        use_simplification=config['gaussian_simplification'])
    
    # Init seperate dataloader for tracking if required
    if seperate_tracking_res:
        tracking_dataset = get_dataset(
            config_dict=gradslam_data_cfg,
            basedir=dataset_config["basedir"],
            sequence=(dataset_config["sequence"] if gradslam_data_cfg["dataset_name"].lower() == "scared"
                      else os.path.basename(dataset_config["sequence"])),
            start=dataset_config["start"],
            end=dataset_config["end"],
            stride=dataset_config["stride"],
            desired_height=dataset_config["tracking_image_height"],
            desired_width=dataset_config["tracking_image_width"],
            device=device,
            relative_pose=True,
            preload = dataset_config["preload"],
            ignore_bad=dataset_config["ignore_bad"],
            use_train_split=dataset_config["use_train_split"],
            train_or_test=online_split,
            holdout_stride=dataset_config.get("holdout_stride", 8),
            holdout_offset=dataset_config.get("holdout_offset", 7)
        )
        tracking_color, _, tracking_intrinsics, _ = tracking_dataset[0]
        tracking_color = tracking_color.permute(2, 0, 1) / 255 # (H, W, C) -> (C, H, W)
        tracking_intrinsics = tracking_intrinsics[:3, :3]
        tracking_cam = setup_camera(tracking_color.shape[2], tracking_color.shape[1], 
                                    tracking_intrinsics.cpu().numpy(), first_frame_w2c.detach().cpu().numpy(), 
                                    use_simplification=config['gaussian_simplification'])
    
    # Initialize list to keep track of Keyframes
    keyframe_list = []
    keyframe_time_indices = []
    candidate_cfg = config.get('candidate_map', {})
    candidate_bank = (CandidateGaussianBank(
        min_hits=candidate_cfg.get('min_hits', 2),
        commit_confidence=candidate_cfg.get('commit_confidence', 0.65),
        max_age=candidate_cfg.get('max_age', 8),
        merge_radius=candidate_cfg.get('merge_radius', 0.25))
        if candidate_cfg.get('enabled', False) else None)
    
    # Init Variables to keep track of ground truth poses and runtimes
    gt_w2c_all_frames = []
    tracking_iter_time_sum = 0
    tracking_iter_time_count = 0
    mapping_iter_time_sum = 0
    mapping_iter_time_count = 0
    tracking_frame_time_sum = 0
    tracking_frame_time_count = 0
    mapping_frame_time_sum = 0
    mapping_frame_time_count = 0
    adaptive_budget_counts = {'low': 0, 'medium': 0, 'high': 0}
    tracking_early_stop_iters = []
    mapping_early_stop_iters = []

    # Optional external online trajectory. This allows a replacement RGB-D
    # frontend to drive the Gaussian mapper without running a second tracker.
    # Poses are metric, first-frame-relative W2C matrices, one per input frame.
    external_w2c = None
    external_pose_path = config['tracking'].get('external_pose_path')
    external_pose_mode = config['tracking'].get('external_pose_mode', 'fixed')
    external_pose_blend = float(config['tracking'].get('external_pose_blend', 1.0))
    external_pose_gate = config['tracking'].get('external_pose_gate', {})
    external_motion_translation = None
    external_motion_rotation_deg = None
    if external_pose_mode not in ('fixed', 'initialize'):
        raise ValueError(f"unknown external_pose_mode: {external_pose_mode}")
    if not 0.0 <= external_pose_blend <= 1.0:
        raise ValueError("external_pose_blend must be in [0, 1]")
    if external_pose_path:
        external_w2c = np.loadtxt(external_pose_path, delimiter=',').reshape(-1, 4, 4)
        if len(external_w2c) != num_frames:
            raise ValueError(
                f"external trajectory has {len(external_w2c)} poses, expected {num_frames}")
        if not np.isfinite(external_w2c).all():
            raise ValueError("external trajectory contains non-finite values")
        external_motion_translation = np.zeros(len(external_w2c), dtype=np.float64)
        external_motion_rotation_deg = np.zeros(len(external_w2c), dtype=np.float64)
        for external_idx in range(1, len(external_w2c)):
            external_delta = external_w2c[external_idx] @ np.linalg.inv(
                external_w2c[external_idx - 1])
            external_motion_translation[external_idx] = np.linalg.norm(
                external_delta[:3, 3])
            external_cos = np.clip(
                (np.trace(external_delta[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
            external_motion_rotation_deg[external_idx] = np.degrees(
                np.arccos(external_cos))
        print(f"Loaded {len(external_w2c)} external W2C poses from {external_pose_path}")

    # Optional native descriptor-geometric frontend.  Unlike an imported
    # trajectory, this executes MASt3R matching and metric RGB-D registration
    # online, then lets the Gaussian renderer refine the resulting pose.
    descriptor_frontend_cfg = config['tracking'].get('descriptor_frontend', {})
    descriptor_frontend = None
    descriptor_frontend_pose = None
    descriptor_frontend_gate = descriptor_frontend_cfg.get(
        'observation_gate', {})

    def initialize_descriptor_frontend():
        adapter_path = os.path.join(
            _BASE_DIR, '..', '..', 'third_party', 'EndoMD-SLAM',
            'utils', 'mast3r_tracking_adapter.py')
        adapter_module = SourceFileLoader(
            'native_mast3r_tracking_adapter', adapter_path).load_module()
        frontend = adapter_module.MASt3RTrackerAdapter(
            device=torch.device(device),
            mast3r_config_path=descriptor_frontend_cfg.get('config_path'),
            retrieval_k=int(descriptor_frontend_cfg.get('retrieval_k', 10)),
            retrieval_min_thresh=float(descriptor_frontend_cfg.get(
                'retrieval_min_thresh', 1e-3)),
            reloc_min_match_frac=float(descriptor_frontend_cfg.get(
                'reloc_min_match_frac', 0.15)),
            reloc_max_candidates=int(descriptor_frontend_cfg.get(
                'reloc_max_candidates', 0)),
            metric_pose_min_points=int(descriptor_frontend_cfg.get(
                'metric_pose_min_points', 500)),
            img_size=int(descriptor_frontend_cfg.get('img_size', 512)),
            transient_weighting_enabled=False)
        print("Initialized native MASt3R RGB-D descriptor frontend")
        return frontend

    # With no observation gate, preserve the original eager behaviour.  A
    # gated frontend is loaded only after a causal observation statistic asks
    # for it; no dataset identity is consulted.
    if (descriptor_frontend_cfg.get('enabled', False)
            and not descriptor_frontend_gate.get('enabled', False)):
        descriptor_frontend = initialize_descriptor_frontend()

    # Load Checkpoint
    if config['load_checkpoint']:
        checkpoint_time_idx = config['checkpoint_time_idx']
        print(f"Loading Checkpoint for Frame {checkpoint_time_idx}")
        ckpt_path = os.path.join(config['workdir'], config['run_name'], f"params{checkpoint_time_idx}.npz")
        params = dict(np.load(ckpt_path, allow_pickle=True))
        params = {k: torch.tensor(params[k]).cuda().float().requires_grad_(True) for k in params.keys()}
        variables['max_2D_radius'] = torch.zeros(params['means3D'].shape[0]).cuda().float()
        variables['means2D_gradient_accum'] = torch.zeros(params['means3D'].shape[0]).cuda().float()
        variables['denom'] = torch.zeros(params['means3D'].shape[0]).cuda().float()
        variables['timestep'] = torch.zeros(params['means3D'].shape[0]).cuda().float()
        # Load the keyframe time idx list
        keyframe_time_indices = np.load(os.path.join(config['workdir'], config['run_name'], f"keyframe_time_indices{checkpoint_time_idx}.npy"))
        keyframe_time_indices = keyframe_time_indices.tolist()
        # Update the ground truth poses list
        for time_idx in range(checkpoint_time_idx):
            # Load RGBD frames incrementally instead of all frames
            color, depth, _, gt_pose = dataset[time_idx]
            # Process poses
            gt_w2c = torch.linalg.inv(gt_pose)
            gt_w2c_all_frames.append(gt_w2c)
            # Initialize Keyframe List
            if time_idx in keyframe_time_indices:
                # Get the estimated rotation & translation
                curr_cam_rot = F.normalize(params['cam_unnorm_rots'][..., time_idx].detach())
                curr_cam_tran = params['cam_trans'][..., time_idx].detach()
                curr_w2c = torch.eye(4).cuda().float()
                curr_w2c[:3, :3] = build_rotation(curr_cam_rot)
                curr_w2c[:3, 3] = curr_cam_tran
                # Initialize Keyframe Info
                color = color.permute(2, 0, 1) / 255
                depth = depth.permute(2, 0, 1)
                curr_keyframe = {'id': time_idx, 'est_w2c': curr_w2c, 'color': color, 'depth': depth}
                # Add to keyframe list
                keyframe_list.append(curr_keyframe)
    else:
        checkpoint_time_idx = 0
    
    # timer.lap("all the config")
    
    # Iterate over Scan
    # Complete frame-boundary recovery; native NPZ exports omit auxiliary state.
    import sys as _checkpoint_sys
    _checkpoint_sys.path.append(os.path.abspath(os.path.join(_BASE_DIR, '..', 'tools')))
    import frame_checkpoint as _frame_checkpoint
    _resume_state = _frame_checkpoint.load(config, output_dir)
    _resume_next = 0
    if _resume_state is not None:
        _resume_runtime = _resume_state['runtime']
        if 'params' in _resume_runtime: params = _resume_runtime['params']
        if 'variables' in _resume_runtime: variables = _resume_runtime['variables']
        if 'keyframe_list' in _resume_runtime: keyframe_list = _resume_runtime['keyframe_list']
        if 'keyframe_time_indices' in _resume_runtime: keyframe_time_indices = _resume_runtime['keyframe_time_indices']
        if 'gt_w2c_all_frames' in _resume_runtime: gt_w2c_all_frames = _resume_runtime['gt_w2c_all_frames']
        if 'exp_list' in _resume_runtime: exp_list = _resume_runtime['exp_list']
        if 'exp' in _resume_runtime: exp = _resume_runtime['exp']
        if 'adaptive_budget_counts' in _resume_runtime: adaptive_budget_counts = _resume_runtime['adaptive_budget_counts']
        if 'tracking_early_stop_iters' in _resume_runtime: tracking_early_stop_iters = _resume_runtime['tracking_early_stop_iters']
        if 'mapping_early_stop_iters' in _resume_runtime: mapping_early_stop_iters = _resume_runtime['mapping_early_stop_iters']
        if 'candidate_bank' in _resume_runtime: candidate_bank = _resume_runtime['candidate_bank']
        if 'descriptor_frontend_pose' in _resume_runtime: descriptor_frontend_pose = _resume_runtime['descriptor_frontend_pose']
        if 'tracking_iter_time_sum' in _resume_runtime: tracking_iter_time_sum = _resume_runtime['tracking_iter_time_sum']
        if 'tracking_iter_time_count' in _resume_runtime: tracking_iter_time_count = _resume_runtime['tracking_iter_time_count']
        if 'mapping_iter_time_sum' in _resume_runtime: mapping_iter_time_sum = _resume_runtime['mapping_iter_time_sum']
        if 'mapping_iter_time_count' in _resume_runtime: mapping_iter_time_count = _resume_runtime['mapping_iter_time_count']
        if 'tracking_frame_time_sum' in _resume_runtime: tracking_frame_time_sum = _resume_runtime['tracking_frame_time_sum']
        if 'tracking_frame_time_count' in _resume_runtime: tracking_frame_time_count = _resume_runtime['tracking_frame_time_count']
        if 'mapping_frame_time_sum' in _resume_runtime: mapping_frame_time_sum = _resume_runtime['mapping_frame_time_sum']
        if 'mapping_frame_time_count' in _resume_runtime: mapping_frame_time_count = _resume_runtime['mapping_frame_time_count']
        long_horizon_guard.restore(variables.get('long_horizon_guard'))
        _resume_next = _resume_state['next_frame']
        _frame_checkpoint.restore_rng(_resume_state['rng'])
        del _resume_state, _resume_runtime
    else:
        _resume_next = checkpoint_time_idx
    checkpoint_time_idx = _resume_next
    for time_idx in tqdm(range(_resume_next, num_frames)):
        variables['current_observation_valid'] = True
        roles = (frame_roles(time_idx, dataset_config.get("holdout_stride", 8),
                             dataset_config.get("holdout_offset", 7))
                 if continuous_holdout else None)
        
        # timer.lap("iterating over frame "+str(time_idx), 0)
        
        print() # always show global iteration
        stage_profiler.start("data")
        # Load RGBD frames incrementally instead of all frames
        color, depth, _, gt_pose = dataset[time_idx]
        # Process poses
        gt_w2c = torch.linalg.inv(gt_pose)
        # Process RGB-D Data
        color = color.permute(2, 0, 1) / 255
        depth = depth.permute(2, 0, 1)
        gt_w2c_all_frames.append(gt_w2c)
        curr_gt_w2c = gt_w2c_all_frames
        # Optimize only current time step for tracking
        iter_time_idx = time_idx
        # Initialize Mapping Data for selected frame
        curr_data = {'cam': cam, 'im': color, 'depth': depth, 'id': iter_time_idx, 'intrinsics': intrinsics, 
                     'w2c': first_frame_w2c, 'iter_gt_w2c_list': curr_gt_w2c}
        
        # Initialize Data for Tracking
        if seperate_tracking_res:
            tracking_color, tracking_depth, _, _ = tracking_dataset[time_idx]
            tracking_color = tracking_color.permute(2, 0, 1) / 255
            tracking_depth = tracking_depth.permute(2, 0, 1)
            tracking_curr_data = {'cam': tracking_cam, 'im': tracking_color, 'depth': tracking_depth, 'id': iter_time_idx,
                                  'intrinsics': tracking_intrinsics, 'w2c': first_frame_w2c, 'iter_gt_w2c_list': curr_gt_w2c}
        else:
            tracking_curr_data = curr_data

        descriptor_frontend_pose = None
        descriptor_frontend_reliable = descriptor_frontend is None
        observed_depth = tracking_curr_data['depth']
        observed_depth_valid = (
            torch.isfinite(observed_depth) & (observed_depth > 0))
        valid_depth_fraction = float(observed_depth_valid.float().mean().item())
        variables['current_valid_depth_fraction'] = valid_depth_fraction
        if (descriptor_frontend_cfg.get('enabled', False)
                and descriptor_frontend is None
                and descriptor_frontend_gate.get('enabled', False)):
            activate_below = float(descriptor_frontend_gate.get(
                'valid_depth_fraction_below', 0.0))
            if valid_depth_fraction < activate_below:
                print(
                    "Descriptor frontend observation gate triggered at frame "
                    f"{time_idx}: valid_depth_fraction="
                    f"{valid_depth_fraction:.6f} < {activate_below:.6f}"
                )
                descriptor_frontend = initialize_descriptor_frontend()
        if descriptor_frontend is not None:
            frontend_rgb = tracking_curr_data['im'].permute(1, 2, 0).detach().cpu().numpy()
            frontend_output = descriptor_frontend.track(
                frame_id=time_idx, rgb_hwc_01=frontend_rgb,
                depth_chw=tracking_curr_data['depth'],
                intrinsics=tracking_curr_data['intrinsics'])
            if frontend_output.pose_is_reliable:
                descriptor_frontend_pose = frontend_output.w2c.detach()
                descriptor_frontend_reliable = True
        flow_cfg = config['tracking'].get('online_flow', {})
        dual_reference_cfg = config['tracking'].get('motion_prior', {}).get(
            'dual_reference', {})
        # This is the state produced by completed earlier frames.  The current
        # observation cannot activate its own correction, keeping the policy
        # strictly causal.
        variables['long_horizon_guard_active'] = long_horizon_guard.active
        variables['long_horizon_guard_action'] = long_horizon_guard.action
        if time_idx > 0 and (flow_cfg.get('enabled', False)
                             or dual_reference_cfg.get('enabled', False)):
            reference_lag = max(1, int(dual_reference_cfg.get(
                'reference_lag', 1)))
            anchor_every = int(dual_reference_cfg.get('anchor_every', 0))
            anchor_lag = max(1, int(dual_reference_cfg.get(
                'anchor_lag', reference_lag)))
            if anchor_every > 0 and time_idx % anchor_every == 0:
                reference_lag = anchor_lag
            reference_time_idx = max(0, time_idx - reference_lag)
            previous_sample = (tracking_dataset[reference_time_idx]
                               if seperate_tracking_res else dataset[reference_time_idx])
            previous_color, previous_depth = previous_sample[0], previous_sample[1]
            previous_color = previous_color.permute(2, 0, 1) / 255
            previous_depth = previous_depth.permute(2, 0, 1)
            if dual_reference_cfg.get('enabled', False):
                tracking_curr_data['previous_im'] = previous_color
                tracking_curr_data['previous_depth'] = previous_depth
                tracking_curr_data['previous_time_idx'] = reference_time_idx
        # Keep a learned/frontend trajectory as a causal relative-motion cue
        # without allowing its accumulated absolute drift to own the map pose.
        external_relative_cfg = config['tracking'].get(
            'external_relative_factor', {})
        if (time_idx > 0 and external_w2c is not None
                and external_relative_cfg.get('enabled', False)):
            external_relative_targets = []
            for external_lag in external_relative_cfg.get('lags', [1]):
                external_lag = max(1, int(external_lag))
                external_ref_idx = time_idx - external_lag
                if external_ref_idx < 0:
                    continue
                external_delta = (external_w2c[time_idx]
                                  @ np.linalg.inv(external_w2c[external_ref_idx]))
                external_relative_targets.append({
                    'reference_time_idx': external_ref_idx,
                    'translation': torch.as_tensor(
                        external_delta[:3, 3],
                        device=tracking_curr_data['depth'].device,
                        dtype=tracking_curr_data['depth'].dtype)})
            tracking_curr_data['external_relative_targets'] = external_relative_targets
            tracking_curr_data['external_relative_factor_config'] = external_relative_cfg
        if time_idx > 0 and flow_cfg.get('enabled', False):
            tracking_curr_data['flow'] = prepare_causal_flow(
                previous_color, tracking_curr_data['im'], previous_depth,
                tracking_curr_data['depth'], max_corners=flow_cfg.get('max_corners', 900),
                fb_threshold=flow_cfg.get('fb_threshold', 1.25),
                min_distance=flow_cfg.get('min_distance', 7))
        stage_profiler.stop("data")

        # Optimization Iterations
        num_iters_mapping = config['mapping']['num_iters']
        
        # Initialize the camera pose for the current frame
        if time_idx > 0:
            params = initialize_camera_pose(
                params, time_idx,
                forward_prop=config['tracking']['forward_prop'],
                forward_prop_guard=config['tracking'].get('forward_prop_guard'))

        if time_idx > 0 and descriptor_frontend_pose is not None:
            # MASt3R supplies only the online coarse pose.  The existing
            # Gaussian RGB-D optimization below remains the final estimator.
            with torch.no_grad():
                rotation_blend = float(descriptor_frontend_cfg.get(
                    'rotation_blend', 1.0))
                translation_blend = float(descriptor_frontend_cfg.get(
                    'translation_blend', 1.0))
                base_rotation = build_rotation(F.normalize(
                    params['cam_unnorm_rots'][..., time_idx].detach(), dim=1))
                mixed_rotation = (
                    (1.0 - rotation_blend) * base_rotation
                    + rotation_blend * descriptor_frontend_pose[:3, :3])
                u, _, vh = torch.linalg.svd(mixed_rotation)
                projected_rotation = u @ vh
                if torch.linalg.det(projected_rotation) < 0:
                    u[:, -1] *= -1
                    projected_rotation = u @ vh
                params['cam_unnorm_rots'][..., time_idx] = matrix_to_quaternion(
                    projected_rotation.unsqueeze(0))
                params['cam_trans'][..., time_idx] = (
                    (1.0 - translation_blend)
                    * params['cam_trans'][..., time_idx].detach()
                    + translation_blend * descriptor_frontend_pose[:3, 3])

        # An external frontend can either own the final pose (fixed), or only
        # initialize it before map-aware photometric/depth refinement.
        use_external_pose = time_idx > 0 and external_w2c is not None
        if use_external_pose and external_pose_gate.get('enabled', False):
            gate_warmup = int(external_pose_gate.get('warmup_frames', 8))
            gate_history = int(external_pose_gate.get('history', 32))
            history_start = max(1, time_idx - gate_history)
            prior_translation = external_motion_translation[history_start:time_idx]
            prior_rotation = external_motion_rotation_deg[history_start:time_idx]
            if time_idx < gate_warmup or len(prior_translation) == 0:
                use_external_pose = False
            else:
                translation_threshold = max(
                    float(external_pose_gate.get('min_translation', 0.20)),
                    float(np.median(prior_translation))
                    * float(external_pose_gate.get('translation_ratio', 2.0)))
                rotation_threshold = max(
                    float(external_pose_gate.get('min_rotation_deg', 0.18)),
                    float(np.median(prior_rotation))
                    * float(external_pose_gate.get('rotation_ratio', 2.0)))
                translation_trigger = (
                    external_motion_translation[time_idx] > translation_threshold)
                rotation_trigger = (
                    external_motion_rotation_deg[time_idx] > rotation_threshold)
                use_external_pose = translation_trigger or rotation_trigger
                if use_external_pose:
                    print(
                        "External pose gate triggered at frame "
                        f"{time_idx}: translation="
                        f"{external_motion_translation[time_idx]:.4f}/"
                        f"{translation_threshold:.4f}, rotation="
                        f"{external_motion_rotation_deg[time_idx]:.4f}/"
                        f"{rotation_threshold:.4f}")

        if use_external_pose:
            with torch.no_grad():
                rel_w2c = torch.as_tensor(external_w2c[time_idx], device='cuda', dtype=torch.float32)
                if external_pose_blend < 1.0:
                    # Retain a conservative share of the render tracker's
                    # constant-velocity proposal. Project the linear rotation
                    # blend back onto SO(3), then refine it using the normal
                    # map-aware tracking loop below.
                    base_rot = build_rotation(F.normalize(
                        params['cam_unnorm_rots'][..., time_idx].detach()))
                    mixed_rot = ((1.0 - external_pose_blend) * base_rot
                                 + external_pose_blend * rel_w2c[:3, :3])
                    u, _, vh = torch.linalg.svd(mixed_rot)
                    projected_rot = u @ vh
                    if torch.linalg.det(projected_rot) < 0:
                        u[:, -1] *= -1
                        projected_rot = u @ vh
                    rel_w2c = rel_w2c.clone()
                    rel_w2c[:3, :3] = projected_rot
                    rel_w2c[:3, 3] = (
                        (1.0 - external_pose_blend)
                        * params['cam_trans'][..., time_idx].detach()
                        + external_pose_blend * rel_w2c[:3, 3])
                params['cam_unnorm_rots'][..., time_idx] = matrix_to_quaternion(
                    rel_w2c[:3, :3].unsqueeze(0))
                params['cam_trans'][..., time_idx] = rel_w2c[:3, 3]

        # timer.lap("initialized data", 1)

        # Tracking
        stage_profiler.start("tracking")
        tracking_start_time = time.time()
        if time_idx > 0 and use_external_pose and external_pose_mode == 'fixed':
            pass
        elif time_idx > 0 and not config['tracking']['use_gt_poses']:
            # Reset Optimizer & Learning Rates for tracking
            optimizer = initialize_optimizer(params, config['tracking']['lrs'])
            # Keep Track of Best Candidate Rotation & Translation
            candidate_cam_unnorm_rot = params['cam_unnorm_rots'][..., time_idx].detach().clone()
            candidate_cam_tran = params['cam_trans'][..., time_idx].detach().clone()
            current_min_loss = float(1e20)
            # Tracking Optimization
            iter = 0
            do_continue_slam = False
            tracking_early_stop = config['tracking'].get('early_stopping', {})
            observation_adaptive = config['tracking'].get('observation_adaptive', {})
            observation_adaptive_enabled = observation_adaptive.get('enabled', False)
            candidate_score_mode = config['tracking'].get(
                'candidate_score_mode',
                'observation' if observation_adaptive_enabled else 'objective')
            if candidate_score_mode not in ('observation', 'objective'):
                raise ValueError(f"Unknown candidate score mode: {candidate_score_mode}")
            observation_stopper = (ObservationAdaptiveStopper(
                min_iters=observation_adaptive.get('min_iters', 8),
                patience=observation_adaptive.get('patience', 2),
                residual_relative_delta=observation_adaptive.get('residual_relative_delta', 0.002),
                translation_delta=observation_adaptive.get('translation_delta', 0.001),
                rotation_delta_deg=observation_adaptive.get('rotation_delta_deg', 0.05),
            ) if observation_adaptive_enabled else None)
            tracking_best_loss = float('inf')
            tracking_stale_iters = 0
            adaptive_budget = config['tracking'].get('adaptive_budget', {})
            adaptive_budget_enabled = adaptive_budget.get('enabled', False)
            num_iters_tracking = (adaptive_budget.get('max_iters', config['tracking']['num_iters'])
                                  if adaptive_budget_enabled else config['tracking']['num_iters'])
            tracking_diagnostics.start_frame(time_idx, {
                'initial_translation_step': torch.linalg.norm(
                    params['cam_trans'][..., time_idx]
                    - params['cam_trans'][..., time_idx - 1]),
            })
            tracking_stop_reason = 'max_iters'
            progress_bar = tqdm(range(num_iters_tracking), desc=f"Tracking Time Step: {time_idx}")
            while True:
                iter_start_time = time.time()
                diagnostics_enabled = tracking_diagnostics.enabled
                pose_update_needed = diagnostics_enabled or observation_adaptive_enabled
                if pose_update_needed:
                    pre_translation = params['cam_trans'][..., time_idx].detach().clone()
                    pre_rotation = F.normalize(
                        params['cam_unnorm_rots'][..., time_idx].detach(), dim=1).clone()
                # Optional coarse-to-fine objective curriculum.  Early
                # iterations are geometry dominated to enter the correct pose
                # basin; late iterations restore photometric emphasis for
                # rendering fidelity.  This changes the optimization path,
                # rather than merely selecting a different fixed weighting.
                tracking_loss_weights = config['tracking']['loss_weights']
                objective_staging = config['tracking'].get('objective_staging', {})
                if objective_staging.get('enabled', False):
                    tracking_loss_weights = dict(tracking_loss_weights)
                    geometry_iters = int(objective_staging.get('geometry_iters', 0))
                    appearance_iters = int(objective_staging.get('appearance_iters', 0))
                    if iter < geometry_iters:
                        tracking_loss_weights['im'] *= float(
                            objective_staging.get('geometry_rgb_scale', 0.20))
                        tracking_loss_weights['depth'] *= float(
                            objective_staging.get('geometry_depth_scale', 1.50))
                    elif (appearance_iters > 0
                          and iter >= max(num_iters_tracking - appearance_iters, 0)):
                        tracking_loss_weights['im'] *= float(
                            objective_staging.get('appearance_rgb_scale', 1.50))
                        tracking_loss_weights['depth'] *= float(
                            objective_staging.get('appearance_depth_scale', 0.50))
                # Loss for current frame
                loss, variables, losses = get_loss(params, tracking_curr_data, variables, iter_time_idx, tracking_loss_weights,
                                                   config['tracking']['use_sil_for_loss'], config['tracking']['sil_thres'],
                                                   config['tracking']['use_l1'], config['tracking']['ignore_outlier_depth_loss'], tracking=True, 
                                                   plot_dir=eval_dir, visualize_tracking_loss=config['tracking']['visualize_tracking_loss'],
                                                   tracking_iteration=iter,
                                                   reliability_config=config['tracking']['reliability'],
                                                   motion_prior_config=config['tracking'].get('motion_prior'),
                                                   flow_config=config['tracking'].get('online_flow'),
                                                   mapping_regularization_config=config['tracking'],
                                                   appearance_config=config.get('appearance'))
                valid_depth_count = int(losses['_diag_valid_depth_count'].item())
                if not observation_is_valid(valid_depth_count):
                    variables['current_observation_valid'] = False
                    variables['force_local_reference_recovery'] = True
                    dual_cfg = config['tracking'].get(
                        'motion_prior', {}).get('dual_reference', {})
                    dual_enabled = (
                        dual_cfg.get('enabled', False)
                        and time_idx > 0
                        and curr_data.get('previous_depth') is not None)
                    activation_iter = int(dual_cfg.get('activation_iter', 0))
                    local_valid_count = int(losses[
                        '_diag_frame_depth_valid_count'].item())
                    minimum_points = int(dual_cfg.get('minimum_points', 1))
                    waiting_for_local = dual_enabled and iter < activation_iter
                    local_reference_valid = (
                        dual_enabled and 'frame_depth' in losses
                        and local_valid_count >= minimum_points)
                    if waiting_for_local:
                        tracking_stop_reason = 'empty_map_waiting_for_local_reference'
                    elif local_reference_valid:
                        tracking_stop_reason = 'local_reference_only_recovery'
                    else:
                        candidate_cam_unnorm_rot = params['cam_unnorm_rots'][..., time_idx - 1].detach().clone()
                        candidate_cam_tran = params['cam_trans'][..., time_idx - 1].detach().clone()
                        tracking_stop_reason = 'empty_map_and_local_observation_hold_previous_pose'
                        progress_bar.update(1)
                        break
                else:
                    variables['current_observation_valid'] = True
                    variables['force_local_reference_recovery'] = False
                # Optional gradient arbitration between the persistent-map
                # objective and the raw previous-frame depth objective.  When
                # their pose gradients conflict, project the local gradient
                # onto the map-neutral subspace (or discard it).  This keeps
                # useful local motion without letting it contaminate global
                # registration.
                arbitration = config['tracking'].get('gradient_arbitration', {})
                arbitration_risks = arbitration.get('risks', ['medium', 'high'])
                use_arbitration = (
                    arbitration.get('enabled', False)
                    and 'frame_depth' in losses
                    and variables.get('tracking_budget_risk', 'high') in arbitration_risks)
                if use_arbitration:
                    pose_tensors = [params['cam_unnorm_rots'], params['cam_trans']]
                    local_objective = losses['frame_depth']
                    map_objective = loss - local_objective
                    map_grads = torch.autograd.grad(
                        map_objective, pose_tensors, retain_graph=True,
                        allow_unused=True)
                    local_grads = torch.autograd.grad(
                        local_objective, pose_tensors, retain_graph=True,
                        allow_unused=True)
                    loss.backward()
                    selected_components = arbitration.get(
                        'components', ['rotation', 'translation'])
                    conflict_mode = arbitration.get('conflict_mode', 'project')
                    local_scale = float(arbitration.get('local_scale', 1.0))
                    for name, tensor, map_grad, local_grad in zip(
                            ('rotation', 'translation'), pose_tensors,
                            map_grads, local_grads):
                        if (name not in selected_components or map_grad is None
                                or local_grad is None):
                            continue
                        dot = (map_grad * local_grad).sum()
                        adjusted_local = local_grad
                        if dot < 0:
                            if conflict_mode == 'discard':
                                adjusted_local = torch.zeros_like(local_grad)
                            else:
                                adjusted_local = local_grad - (
                                    dot / map_grad.square().sum().clamp_min(1e-12)
                                ) * map_grad
                        tensor.grad = map_grad + local_scale * adjusted_local
                    variables['gradient_arbitration_active'] = True
                else:
                    loss.backward()
                # Optional block-coordinate pose solver.  The default tracker
                # updates translation and rotation together at every step.
                # For endoscopic motion this can let a photometric rotation
                # error pull translation into a bad basin (and vice versa).
                # The staged solver first locks rotation, then solves both,
                # and can reserve the final iterations for rotation only.
                pose_staging = config['tracking'].get('pose_staging', {})
                if pose_staging.get('enabled', False):
                    translation_only_iters = int(
                        pose_staging.get('translation_only_iters', 0))
                    rotation_only_iters = int(
                        pose_staging.get('rotation_only_iters', 0))
                    final_translation_only_iters = int(
                        pose_staging.get('final_translation_only_iters', 0))
                    final_translation_lr_scale = float(
                        pose_staging.get('final_translation_lr_scale', 1.0))
                    if iter < translation_only_iters:
                        rotation_grad = params['cam_unnorm_rots'].grad
                        if rotation_grad is not None:
                            rotation_grad.zero_()
                    elif (final_translation_only_iters > 0
                          and iter >= max(num_iters_tracking - final_translation_only_iters, 0)):
                        rotation_grad = params['cam_unnorm_rots'].grad
                        if rotation_grad is not None:
                            rotation_grad.zero_()
                        translation_grad = params['cam_trans'].grad
                        if translation_grad is not None:
                            translation_grad.mul_(final_translation_lr_scale)
                    elif (rotation_only_iters > 0
                          and iter >= max(num_iters_tracking - rotation_only_iters, 0)):
                        translation_grad = params['cam_trans'].grad
                        if translation_grad is not None:
                            translation_grad.zero_()
                # Optimizer Update
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    if pose_update_needed:
                        post_translation = params['cam_trans'][..., time_idx].detach()
                        post_rotation = F.normalize(
                            params['cam_unnorm_rots'][..., time_idx].detach(), dim=1)
                        rotation_dot = torch.abs((pre_rotation * post_rotation).sum(dim=1)).clamp(0.0, 1.0)
                        diagnostic_values = {
                            key.removeprefix('_diag_'): value
                            for key, value in losses.items() if key.startswith('_diag_')
                        }
                        diagnostic_values.update({
                            'total_loss': loss,
                            'translation_increment': torch.linalg.norm(
                                post_translation - pre_translation),
                            'rotation_increment_deg': torch.rad2deg(
                                2.0 * torch.acos(rotation_dot)).mean(),
                            'motion_translation_loss': losses.get('motion_trans', 0.0),
                            'motion_rotation_loss': losses.get('motion_rot', 0.0),
                        })
                        if diagnostics_enabled:
                            tracking_diagnostics.record_iteration(iter, diagnostic_values)
                    # Save the best candidate rotation & translation
                    candidate_score = (observation_score(
                        losses['_diag_raw_depth_mean'].item(),
                        losses['_diag_raw_rgb_mean'].item(),
                        rgb_weight=observation_adaptive.get('rgb_weight', 0.5))
                        if candidate_score_mode == 'observation' else loss)
                    if candidate_score < current_min_loss:
                        current_min_loss = candidate_score
                        # Keep the post-update candidate.  EndoGSLAM's loss is
                        # measured before optimizer.step(), but the accepted
                        # camera state has historically been the resulting
                        # update.  Saving the pre-step pose caused long runs to
                        # repeatedly select the motion prior and drift badly.
                        candidate_cam_unnorm_rot = params['cam_unnorm_rots'][..., time_idx].detach().clone()
                        candidate_cam_tran = params['cam_trans'][..., time_idx].detach().clone()
                    # Report Progress
                    if config['report_iter_progress']:
                        report_progress(params, tracking_curr_data, iter+1, progress_bar, iter_time_idx, sil_thres=config['tracking']['sil_thres'], tracking=True)
                    else:
                        progress_bar.update(1)
                # Update the runtime numbers
                iter_end_time = time.time()
                tracking_iter_time_sum += iter_end_time - iter_start_time
                tracking_iter_time_count += 1
                # Check if we should stop tracking
                iter += 1
                if observation_adaptive_enabled:
                    raw_score = observation_score(
                        losses['_diag_raw_depth_mean'].item(),
                        losses['_diag_raw_rgb_mean'].item(),
                        rgb_weight=observation_adaptive.get('rgb_weight', 0.5))
                    if observation_stopper.update(
                            iter, raw_score,
                            diagnostic_values['translation_increment'].item(),
                            diagnostic_values['rotation_increment_deg'].item()):
                        tracking_early_stop_iters.append(iter)
                        tracking_stop_reason = 'observation_adaptive_stop'
                        break
                elif tracking_early_stop.get('enabled', False):
                    loss_value = float(loss.detach().item())
                    relative_delta = tracking_early_stop.get('relative_delta', 0.001)
                    if loss_value < tracking_best_loss * (1.0 - relative_delta):
                        tracking_best_loss = loss_value
                        tracking_stale_iters = 0
                    else:
                        tracking_stale_iters += 1
                    if (iter >= tracking_early_stop.get('min_iters', 8)
                            and tracking_stale_iters >= tracking_early_stop.get('patience', 3)):
                        tracking_early_stop_iters.append(iter)
                        tracking_stop_reason = 'early_stop'
                        break
                # Choose the frame budget from the initial RGB-D/map agreement.
                # Reliability is captured once for the frame, so this decision
                # adds no renderer pass and keeps runtime savings measurable.
                if adaptive_budget_enabled and iter == 1:
                    reliability_map = variables.get('tracking_reliability')
                    reliability_score = (float(reliability_map.detach().mean().item())
                                         if reliability_map is not None else 0.0)
                    high_threshold = adaptive_budget.get('high_reliability', 0.70)
                    low_threshold = adaptive_budget.get('low_reliability', 0.45)
                    if reliability_score >= high_threshold:
                        num_iters_tracking = adaptive_budget.get('min_iters', 8)
                        tracking_risk = 'low'
                    elif reliability_score >= low_threshold:
                        num_iters_tracking = adaptive_budget.get('nominal_iters', 12)
                        tracking_risk = 'medium'
                    else:
                        num_iters_tracking = adaptive_budget.get('max_iters', 18)
                        tracking_risk = 'high'
                    observation_risk = tracking_risk

                    # Reliability alone misses fast but well-textured turns.
                    # Escalate the budget using the last measured camera motion;
                    # this is available before optimizing the current frame and
                    # therefore costs no extra render or synchronization.
                    if time_idx >= 2 and adaptive_budget.get('motion_aware', False):
                        previous_q = F.normalize(
                            params['cam_unnorm_rots'][..., time_idx - 1].detach(), dim=1)
                        previous2_q = F.normalize(
                            params['cam_unnorm_rots'][..., time_idx - 2].detach(), dim=1)
                        quat_dot = torch.abs((previous_q * previous2_q).sum(dim=1)).clamp(0.0, 1.0)
                        rotation_step_deg = float(
                            torch.rad2deg(2.0 * torch.acos(quat_dot)).mean().item())
                        translation_step = float(torch.linalg.norm(
                            params['cam_trans'][..., time_idx - 1].detach()
                            - params['cam_trans'][..., time_idx - 2].detach()).item())
                        if (rotation_step_deg >= adaptive_budget.get('high_rotation_deg', float('inf'))
                                or translation_step >= adaptive_budget.get('high_translation', float('inf'))):
                            tracking_risk = 'high'
                            num_iters_tracking = adaptive_budget.get('max_iters', 18)
                        elif (rotation_step_deg >= adaptive_budget.get('medium_rotation_deg', float('inf'))
                              or translation_step >= adaptive_budget.get('medium_translation', float('inf'))):
                            if tracking_risk == 'low':
                                tracking_risk = 'medium'
                                num_iters_tracking = adaptive_budget.get('nominal_iters', 12)
                        variables['tracking_rotation_step_deg'] = rotation_step_deg
                        variables['tracking_translation_step'] = translation_step
                    variables['tracking_budget_risk'] = tracking_risk
                    variables['tracking_observation_risk'] = observation_risk
                    variables['tracking_reliability_score'] = reliability_score
                    adaptive_budget_counts[tracking_risk] += 1
                if iter == num_iters_tracking:
                    if losses['depth'] < config['tracking']['depth_loss_thres'] and config['tracking']['use_depth_loss_thres']:
                        break
                    elif config['tracking']['use_depth_loss_thres'] and not do_continue_slam:
                        do_continue_slam = True
                        progress_bar = tqdm(range(num_iters_tracking), desc=f"Tracking Time Step: {time_idx}")
                        num_iters_tracking = 2*num_iters_tracking
                    else:
                        break

            progress_bar.close()
            tracking_diagnostics.finish_frame(
                iter, tracking_stop_reason, time.time() - tracking_start_time)
            # Copy over the best candidate rotation & translation
            with torch.no_grad():
                params['cam_unnorm_rots'][..., time_idx] = candidate_cam_unnorm_rot
                params['cam_trans'][..., time_idx] = candidate_cam_tran
            # Failure-triggered multi-start recovery.  A sudden observation
            # residual spike starts short pose-only optimizations from several
            # causal motion hypotheses.  The persistent map is frozen, and only
            # the best render-validated pose is committed to history.
            recovery_cfg = config['tracking'].get('failure_recovery', {})
            if (recovery_cfg.get('enabled', False) and time_idx >= 2
                    and variables.get('current_observation_valid', True)):
                raw_tracking_score = observation_score(
                    losses['_diag_raw_depth_mean'].item(),
                    losses['_diag_raw_rgb_mean'].item(),
                    rgb_weight=recovery_cfg.get('rgb_weight', 0.5))
                recovery_ema = variables.get('tracking_recovery_score_ema')
                if recovery_ema is None:
                    recovery_ema = raw_tracking_score
                recovery_ratio = raw_tracking_score / max(float(recovery_ema), 1e-8)
                should_recover = (
                    time_idx >= int(recovery_cfg.get('warmup_frames', 8))
                    and recovery_ratio >= float(recovery_cfg.get('trigger_ratio', 1.6)))
                if should_recover:
                    with torch.no_grad():
                        optimized_t = params['cam_trans'][..., time_idx].detach().clone()
                        optimized_q = F.normalize(
                            params['cam_unnorm_rots'][..., time_idx].detach(), dim=1).clone()
                        previous_t = params['cam_trans'][..., time_idx - 1].detach().clone()
                        previous2_t = params['cam_trans'][..., time_idx - 2].detach().clone()
                        previous_q = F.normalize(
                            params['cam_unnorm_rots'][..., time_idx - 1].detach(), dim=1).clone()
                        previous2_q = F.normalize(
                            params['cam_unnorm_rots'][..., time_idx - 2].detach(), dim=1).clone()
                        _, _, velocity_t, velocity_q = make_temporal_candidate(
                            optimized_t, optimized_q, previous_t, previous_q,
                            previous2_t, previous2_q, prediction_blend=1.0)
                        _, half_q, _, _ = make_temporal_candidate(
                            optimized_t, optimized_q, previous_t, previous_q,
                            previous2_t, previous2_q, prediction_blend=0.5)
                        half_t = previous_t + 0.5 * (previous_t - previous2_t)
                    recovery_starts = [
                        ('optimized', optimized_t, optimized_q),
                        ('stationary', previous_t, previous_q),
                        ('half_velocity', half_t, half_q),
                        ('velocity', velocity_t, velocity_q),
                    ]
                    recovery_lrs = dict(config['tracking']['lrs'])
                    lr_scale = float(recovery_cfg.get('lr_scale', 0.5))
                    recovery_lrs['cam_unnorm_rots'] *= lr_scale
                    recovery_lrs['cam_trans'] *= lr_scale
                    recovery_best_score = float('inf')
                    recovery_best_name = 'optimized'
                    recovery_best_t, recovery_best_q = optimized_t, optimized_q
                    recovery_scores = {}
                    for recovery_name, start_t, start_q in recovery_starts:
                        with torch.no_grad():
                            params['cam_trans'][..., time_idx] = start_t
                            params['cam_unnorm_rots'][..., time_idx] = start_q
                        recovery_optimizer = initialize_optimizer(params, recovery_lrs)
                        branch_best_score = float('inf')
                        branch_best_t, branch_best_q = start_t, start_q
                        for recovery_iter in range(int(recovery_cfg.get('num_iters', 6))):
                            recovery_loss, variables, recovery_losses = get_loss(
                                params, tracking_curr_data, variables, iter_time_idx,
                                config['tracking']['loss_weights'],
                                config['tracking']['use_sil_for_loss'],
                                config['tracking']['sil_thres'], config['tracking']['use_l1'],
                                config['tracking']['ignore_outlier_depth_loss'], tracking=True,
                                tracking_iteration=recovery_iter,
                                reliability_config=config['tracking']['reliability'],
                                motion_prior_config=config['tracking'].get('motion_prior'),
                                flow_config=config['tracking'].get('online_flow'),
                                mapping_regularization_config=config['tracking'],
                                appearance_config=config.get('appearance'))
                            recovery_loss.backward()
                            recovery_optimizer.step()
                            recovery_optimizer.zero_grad(set_to_none=True)
                            branch_score = observation_score(
                                recovery_losses['_diag_raw_depth_mean'].item(),
                                recovery_losses['_diag_raw_rgb_mean'].item(),
                                rgb_weight=recovery_cfg.get('rgb_weight', 0.5))
                            if branch_score < branch_best_score:
                                branch_best_score = branch_score
                                branch_best_t = params['cam_trans'][..., time_idx].detach().clone()
                                branch_best_q = F.normalize(
                                    params['cam_unnorm_rots'][..., time_idx].detach(), dim=1).clone()
                        recovery_scores[recovery_name] = float(branch_best_score)
                        if branch_best_score < recovery_best_score:
                            recovery_best_score = branch_best_score
                            recovery_best_name = recovery_name
                            recovery_best_t, recovery_best_q = branch_best_t, branch_best_q
                    with torch.no_grad():
                        params['cam_trans'][..., time_idx] = recovery_best_t
                        params['cam_unnorm_rots'][..., time_idx] = recovery_best_q
                    variables['tracking_recovery_selected'] = recovery_best_name
                    variables['tracking_recovery_scores'] = recovery_scores
                    variables['tracking_recovery_triggered'] = True
                else:
                    variables['tracking_recovery_triggered'] = False
                # Outliers do not redefine the normal residual baseline.
                if not should_recover:
                    ema_decay = float(recovery_cfg.get('ema_decay', 0.95))
                    recovery_ema = (ema_decay * float(recovery_ema)
                                    + (1.0 - ema_decay) * raw_tracking_score)
                variables['tracking_recovery_score_ema'] = float(recovery_ema)
                variables['tracking_recovery_ratio'] = float(recovery_ratio)
            # Render-validated pose hypotheses are deliberately independent of
            # learned descriptors.  They compare the optimized pose against a
            # stationary hypothesis and a constant-velocity hypothesis on the
            # frozen map, then commit only the lowest RGB-D observation score.
            hypothesis_cfg = config['tracking'].get('pose_hypotheses', {})
            hypothesis_risk = variables.get('tracking_budget_risk', 'high')
            hypothesis_risks = hypothesis_cfg.get(
                'risks', ['low', 'medium', 'high'])
            if (hypothesis_cfg.get('enabled', False) and time_idx >= 2
                    and variables.get('current_observation_valid', True)
                    and hypothesis_risk in hypothesis_risks):
                optimized_t = params['cam_trans'][..., time_idx].detach().clone()
                optimized_q = F.normalize(
                    params['cam_unnorm_rots'][..., time_idx].detach(), dim=1).clone()
                previous_t = params['cam_trans'][..., time_idx - 1].detach().clone()
                previous2_t = params['cam_trans'][..., time_idx - 2].detach().clone()
                previous_q = F.normalize(
                    params['cam_unnorm_rots'][..., time_idx - 1].detach(), dim=1).clone()
                previous2_q = F.normalize(
                    params['cam_unnorm_rots'][..., time_idx - 2].detach(), dim=1).clone()
                _, _, predicted_t, predicted_q = make_temporal_candidate(
                    optimized_t, optimized_q, previous_t, previous_q,
                    previous2_t, previous2_q, prediction_blend=1.0)
                hypotheses = [('optimized', optimized_t, optimized_q)]
                if hypothesis_cfg.get('include_stationary', True):
                    hypotheses.append(('stationary', previous_t, previous_q))
                if hypothesis_cfg.get('include_velocity', True):
                    hypotheses.append(('velocity', predicted_t, predicted_q))
                best_name, best_t, best_q = hypotheses[0]
                best_score = float('inf')
                hypothesis_scores = {}
                for hypothesis_name, hypothesis_t, hypothesis_q in hypotheses:
                    with torch.no_grad():
                        params['cam_trans'][..., time_idx] = hypothesis_t
                        params['cam_unnorm_rots'][..., time_idx] = hypothesis_q
                    hypothesis_loss, variables, hypothesis_losses = get_loss(
                        params, tracking_curr_data, variables, iter_time_idx,
                        config['tracking']['loss_weights'],
                        config['tracking']['use_sil_for_loss'],
                        config['tracking']['sil_thres'], config['tracking']['use_l1'],
                        config['tracking']['ignore_outlier_depth_loss'], tracking=True,
                        tracking_iteration=None, reliability_config={'enabled': False},
                        motion_prior_config=None, flow_config=None,
                        appearance_config=config.get('appearance'))
                    hypothesis_score = observation_score(
                        hypothesis_losses['_diag_raw_depth_mean'].item(),
                        hypothesis_losses['_diag_raw_rgb_mean'].item(),
                        rgb_weight=hypothesis_cfg.get('rgb_weight', 0.5))
                    hypothesis_scores[hypothesis_name] = float(hypothesis_score)
                    if hypothesis_score < best_score:
                        best_score = hypothesis_score
                        best_name, best_t, best_q = (
                            hypothesis_name, hypothesis_t.clone(), hypothesis_q.clone())
                    del hypothesis_loss, hypothesis_losses
                # Avoid switching for numerical noise; the alternative must
                # improve the frozen-map score by the configured margin.
                optimized_score = hypothesis_scores['optimized']
                margin = float(hypothesis_cfg.get('minimum_improvement', 0.0))
                if best_name != 'optimized' and best_score > optimized_score - margin:
                    best_name, best_t, best_q = 'optimized', optimized_t, optimized_q
                # The local-depth c204 branch already provides strong metric
                # translation.  Alternative temporal hypotheses can therefore
                # contribute only their orientation, avoiding the ATE damage
                # observed when c212 replaced both pose components.
                if hypothesis_cfg.get('rotation_only', False):
                    best_t = optimized_t
                with torch.no_grad():
                    params['cam_trans'][..., time_idx] = best_t
                    params['cam_unnorm_rots'][..., time_idx] = best_q
                variables['pose_hypothesis_selected'] = best_name
                variables['pose_hypothesis_scores'] = hypothesis_scores
            temporal_cfg = config['tracking'].get('temporal_consensus', {})
            temporal_risk = variables.get('tracking_budget_risk', 'high')
            allowed_risks = temporal_cfg.get('risks', ['medium', 'high'])
            if (temporal_cfg.get('enabled', False) and time_idx >= 2
                    and variables.get('current_observation_valid', True)
                    and temporal_risk in allowed_risks
                    and time_idx % max(int(temporal_cfg.get('every', 1)), 1) == 0):
                with torch.no_grad():
                    obs_translation = params['cam_trans'][..., time_idx].detach().clone()
                    obs_quaternion = F.normalize(
                        params['cam_unnorm_rots'][..., time_idx].detach(), dim=1).clone()
                    previous_translation = params['cam_trans'][..., time_idx - 1].detach()
                    previous2_translation = params['cam_trans'][..., time_idx - 2].detach()
                    previous_quaternion = F.normalize(
                        params['cam_unnorm_rots'][..., time_idx - 1].detach(), dim=1)
                    previous2_quaternion = F.normalize(
                        params['cam_unnorm_rots'][..., time_idx - 2].detach(), dim=1)
                    (consensus_translation, consensus_quaternion,
                     predicted_translation, predicted_quaternion) = make_temporal_candidate(
                        obs_translation, obs_quaternion,
                        previous_translation, previous_quaternion,
                        previous2_translation, previous2_quaternion,
                        prediction_blend=temporal_cfg.get('prediction_blend', 0.2))
                    # Translation and rotation need not share the same temporal
                    # correction.  Rendering already gives strong metric
                    # translation on RGB-D; quaternion extrapolation is where
                    # temporal support is most useful.  A rotation-only mode
                    # preserves the observed translation while stabilizing the
                    # orientation trajectory.
                    if temporal_cfg.get('rotation_only', False):
                        consensus_translation = obs_translation
                    observation_energy = temporal_energy(
                        obs_translation, obs_quaternion,
                        predicted_translation, predicted_quaternion,
                        rotation_weight=temporal_cfg.get('rotation_weight', 0.01))
                    candidate_energy = temporal_energy(
                        consensus_translation, consensus_quaternion,
                        predicted_translation, predicted_quaternion,
                        rotation_weight=temporal_cfg.get('rotation_weight', 0.01))
                candidate_poses = [
                    ('joint', consensus_translation, consensus_quaternion)]
                if temporal_cfg.get('component_search', False):
                    candidate_poses.extend([
                        ('translation', consensus_translation, obs_quaternion),
                        ('rotation', obs_translation, consensus_quaternion)])
                accepted = []
                candidate_scores = {}
                score_curr_data = tracking_curr_data
                validation_mask = None
                validation_grid = int(temporal_cfg.get('validation_grid', 0))
                if validation_grid > 1:
                    score_curr_data = dict(tracking_curr_data)
                    score_height, score_width = tracking_curr_data['depth'].shape[-2:]
                    validation_y = torch.arange(
                        score_height, device=tracking_curr_data['depth'].device)
                    validation_x = torch.arange(
                        score_width, device=tracking_curr_data['depth'].device)
                    validation_y, validation_x = torch.meshgrid(
                        validation_y, validation_x, indexing='ij')
                    cell_height = max(score_height // validation_grid, 1)
                    cell_width = max(score_width // validation_grid, 1)
                    validation_mask = (((validation_y // cell_height)
                                        + (validation_x // cell_width)
                                        + time_idx) % 2 == 0).unsqueeze(0)
                    score_curr_data['evaluation_mask'] = validation_mask
                    # Score the unmodified observation pose on exactly the
                    # same held-out pixels used for all alternative candidates.
                    with torch.no_grad():
                        params['cam_trans'][..., time_idx] = obs_translation
                        params['cam_unnorm_rots'][..., time_idx] = obs_quaternion
                    validation_loss, variables, validation_losses = get_loss(
                        params, score_curr_data, variables, iter_time_idx,
                        config['tracking']['loss_weights'],
                        config['tracking']['use_sil_for_loss'],
                        config['tracking']['sil_thres'], config['tracking']['use_l1'],
                        config['tracking']['ignore_outlier_depth_loss'], tracking=True,
                        tracking_iteration=None, reliability_config={'enabled': False},
                        motion_prior_config=None, flow_config=None,
                        appearance_config=config.get('appearance'))
                    validation_observation_score = observation_score(
                        validation_losses['_diag_raw_depth_mean'].item(),
                        validation_losses['_diag_raw_rgb_mean'].item(),
                        rgb_weight=observation_adaptive.get('rgb_weight', 0.5))
                    del validation_loss, validation_losses
                else:
                    validation_observation_score = current_min_loss
                for component_name, component_t, component_q in candidate_poses:
                    component_energy = temporal_energy(
                        component_t, component_q,
                        predicted_translation, predicted_quaternion,
                        rotation_weight=temporal_cfg.get('rotation_weight', 0.01))
                    with torch.no_grad():
                        params['cam_trans'][..., time_idx] = component_t
                        params['cam_unnorm_rots'][..., time_idx] = component_q
                    # Frozen-map scoring makes component selection causal and
                    # prevents this arbitration from updating the map itself.
                    component_loss, variables, component_losses = get_loss(
                        params, score_curr_data, variables, iter_time_idx,
                        config['tracking']['loss_weights'],
                        config['tracking']['use_sil_for_loss'],
                        config['tracking']['sil_thres'], config['tracking']['use_l1'],
                        config['tracking']['ignore_outlier_depth_loss'], tracking=True,
                        tracking_iteration=None, reliability_config={'enabled': False},
                        motion_prior_config=None, flow_config=None,
                        appearance_config=config.get('appearance'))
                    component_score = observation_score(
                        component_losses['_diag_raw_depth_mean'].item(),
                        component_losses['_diag_raw_rgb_mean'].item(),
                        rgb_weight=observation_adaptive.get('rgb_weight', 0.5))
                    candidate_scores[component_name] = float(component_score)
                    if accept_temporal_candidate(
                            validation_observation_score, component_score,
                            observation_energy, component_energy,
                            score_tolerance=temporal_cfg.get('score_tolerance', 0.015),
                            minimum_energy_reduction=temporal_cfg.get(
                                'minimum_energy_reduction', 0.10)):
                        accepted.append((float(component_score), component_name,
                                         component_t, component_q,
                                         component_energy))
                    del component_loss, component_losses
                accepted_consensus = bool(accepted)
                if accepted_consensus:
                    (consensus_score, selected_component,
                     selected_t, selected_q, candidate_energy) = min(
                        accepted, key=lambda item: item[0])
                    with torch.no_grad():
                        params['cam_trans'][..., time_idx] = selected_t
                        params['cam_unnorm_rots'][..., time_idx] = selected_q
                else:
                    consensus_score = candidate_scores['joint']
                    selected_component = 'observation'
                    candidate_energy = observation_energy
                    with torch.no_grad():
                        params['cam_trans'][..., time_idx] = obs_translation
                        params['cam_unnorm_rots'][..., time_idx] = obs_quaternion
                variables['temporal_consensus_accepted'] = accepted_consensus
                variables['temporal_consensus_component'] = selected_component
                variables['temporal_consensus_component_scores'] = candidate_scores
                variables['temporal_consensus_score'] = float(consensus_score)
                variables['temporal_consensus_energy_before'] = float(observation_energy.item())
                variables['temporal_consensus_energy_after'] = float(candidate_energy.item())
            # A lightweight observation-conditioned motion guard.  It is
            # dormant on dense observations and only limits a sustained pose
            # jump when depth support is incomplete.  The threshold is derived
            # from the trajectory's own recent steps, so it contains no
            # dataset identity, GT, or learned external model.
            motion_guard = config['tracking'].get('observation_motion_guard', {})
            if motion_guard.get('enabled', False) and time_idx >= int(
                    motion_guard.get('warmup_frames', 32)):
                history_size = max(5, int(motion_guard.get('history_frames', 32)))
                history_start = max(1, time_idx - history_size)
                history_trans = params['cam_trans'][..., history_start - 1:time_idx]
                history_steps = torch.linalg.norm(
                    history_trans[..., 1:] - history_trans[..., :-1], dim=1).reshape(-1)
                positive_steps = history_steps[history_steps > 1e-9]
                if positive_steps.numel() >= 5:
                    median_step = float(torch.median(positive_steps).item())
                    previous_t = params['cam_trans'][..., time_idx - 1].detach()
                    current_t = params['cam_trans'][..., time_idx].detach()
                    step_vector = current_t - previous_t
                    current_step = float(torch.linalg.norm(step_vector).item())
                    step_ratio = current_step / max(median_step, 1e-9)
                    incomplete_observation = (
                        valid_depth_fraction < float(motion_guard.get(
                            'valid_depth_fraction_below', 0.95)))
                    anomalous_step = step_ratio >= float(
                        motion_guard.get('trigger_ratio', 2.0))
                    streak = int(variables.get('observation_motion_guard_streak', 0))
                    streak = streak + 1 if incomplete_observation and anomalous_step else 0
                    patience = max(1, int(motion_guard.get('patience', 2)))
                    last_trigger = int(variables.get(
                        'observation_motion_guard_last_trigger', -1000000))
                    cooldown_frames = max(0, int(motion_guard.get(
                        'cooldown_frames', 0)))
                    trigger_count = int(variables.get(
                        'observation_motion_guard_trigger_count', 0))
                    # A causal correction budget prevents repeated clipping
                    # from turning a short observation failure into long-term
                    # trajectory bias.  The allowance grows with sequence
                    # length and therefore does not depend on dataset identity.
                    budget_fraction = float(motion_guard.get(
                        'maximum_trigger_fraction', 1.0))
                    minimum_budget = max(0, int(motion_guard.get(
                        'minimum_trigger_budget', 0)))
                    trigger_budget = max(
                        minimum_budget,
                        int((time_idx + 1) * budget_fraction))
                    cooldown_ready = time_idx - last_trigger > cooldown_frames
                    budget_ready = trigger_count < trigger_budget
                    triggered = streak >= patience and cooldown_ready and budget_ready
                    if triggered:
                        maximum_step = median_step * float(
                            motion_guard.get('maximum_ratio', 1.5))
                        scale = min(1.0, maximum_step / max(current_step, 1e-9))
                        with torch.no_grad():
                            params['cam_trans'][..., time_idx] = previous_t + scale * step_vector
                        print(f"[observation-motion-guard] frame={time_idx} "
                              f"valid_depth_fraction={valid_depth_fraction:.4f} "
                              f"step_ratio={step_ratio:.3f} scale={scale:.3f} "
                              f"count={trigger_count + 1}/{trigger_budget}")
                        trigger_count += 1
                        last_trigger = time_idx
                        # Require a fresh sustained anomaly after each
                        # correction instead of clipping every following frame.
                        streak = 0
                    variables['observation_motion_guard_streak'] = streak
                    variables['observation_motion_guard_triggered'] = triggered
                    variables['observation_motion_guard_step_ratio'] = step_ratio
                    variables['observation_motion_guard_last_trigger'] = last_trigger
                    variables['observation_motion_guard_trigger_count'] = trigger_count
                    variables['observation_motion_guard_trigger_budget'] = trigger_budget
            # Update the detector after the final causal pose is committed.
            # Its decision is consumed by the next frame only.
            with torch.no_grad():
                guard_step = float(torch.linalg.norm(
                    params['cam_trans'][..., time_idx]
                    - params['cam_trans'][..., time_idx - 1]).item())
            guard_depth_residual = float(
                losses['_diag_raw_depth_mean'].detach().item())
            long_horizon_guard.update(
                time_idx, guard_step, guard_depth_residual)
            variables['long_horizon_guard'] = long_horizon_guard.snapshot()
        elif time_idx > 0 and config['tracking']['use_gt_poses']:
            with torch.no_grad():
                # Get the ground truth pose relative to frame 0
                rel_w2c = curr_gt_w2c[-1]
                rel_w2c_rot = rel_w2c[:3, :3].unsqueeze(0).detach()
                rel_w2c_rot_quat = matrix_to_quaternion(rel_w2c_rot)
                rel_w2c_tran = rel_w2c[:3, 3].detach()
                # Update the camera parameters
                params['cam_unnorm_rots'][..., time_idx] = rel_w2c_rot_quat
                params['cam_trans'][..., time_idx] = rel_w2c_tran
        # Update the runtime numbers
        tracking_end_time = time.time()
        tracking_frame_time_sum += tracking_end_time - tracking_start_time
        tracking_frame_time_count += 1
        stage_profiler.stop("tracking")
        if (variables.get('tracking_reliability_time_idx', -1) == time_idx
                and 'tracking_reliability' in variables):
            curr_data['reliability'] = variables['tracking_reliability']
        # Snapshot the causal tracking estimate before any optional map-side BA.
        if not variables['pose_anchor_valid'][time_idx]:
            variables['pose_anchor_rots'][..., time_idx] = F.normalize(
                params['cam_unnorm_rots'][..., time_idx].detach(), dim=1)
            variables['pose_anchor_trans'][..., time_idx] = params['cam_trans'][..., time_idx].detach()
            variables['pose_anchor_valid'][time_idx] = True

        # A persistent map should not absorb a frame whose raw observation
        # residual suddenly departs from its recent history.  The reliability
        # field is mean-normalized, so the gate uses raw RGB-D agreement plus
        # the fraction of pixels receiving low robust weight.
        memory_gate = config['mapping'].get('memory_gate', {})
        allow_static_mapping = True
        if not variables.get('current_observation_valid', True):
            allow_static_mapping = False
            print(f"[observation] frame={time_idx} map write suspended: no valid depth correspondence")
        if (descriptor_frontend_cfg.get('protect_map_on_failure', False)
                and time_idx > 0 and not descriptor_frontend_reliable):
            allow_static_mapping = False
            print(f"[descriptor-frontend] frame={time_idx} map write suspended")
        if (memory_gate.get('enabled', False)
                and time_idx >= int(memory_gate.get('warmup_frames', 0))):
            raw_depth = float(losses.get('_diag_raw_depth_mean', 0.0))
            raw_rgb = float(losses.get('_diag_raw_rgb_mean', 0.0))
            raw_observation = observation_score(
                raw_depth, raw_rgb,
                rgb_weight=memory_gate.get('rgb_weight', 0.5))
            low_fraction = float(losses.get('_diag_reliability_low_fraction', 0.0))
            ema_decay = float(memory_gate.get('ema_decay', 0.90))
            baseline = variables.get('mapping_memory_observation_ema')
            if baseline is None:
                baseline = raw_observation
            residual_ratio = raw_observation / max(float(baseline), 1e-8)
            bad_frame = (
                residual_ratio > float(memory_gate.get('max_residual_ratio', 1.45))
                or low_fraction > float(memory_gate.get('max_low_fraction', 0.65)))
            bad_streak = int(variables.get('mapping_memory_bad_streak', 0))
            bad_streak = bad_streak + 1 if bad_frame else 0
            allow_static_mapping = not (
                bad_frame and bad_streak >= int(memory_gate.get('bad_patience', 1)))
            # Do not let a transient corruption immediately redefine normal.
            if not bad_frame:
                baseline = ema_decay * float(baseline) + (1.0 - ema_decay) * raw_observation
                variables['mapping_memory_last_reliable_frame'] = int(time_idx)
            variables['mapping_memory_observation_ema'] = float(baseline)
            variables['mapping_memory_bad_streak'] = int(bad_streak)
            variables['mapping_memory_residual_ratio'] = float(residual_ratio)
            variables['mapping_memory_low_fraction'] = float(low_fraction)
            variables['mapping_memory_allow_static'] = bool(allow_static_mapping)
            if not allow_static_mapping:
                print(f"[memory-gate] frame={time_idx} static map suspended "
                      f"ratio={residual_ratio:.3f} low_fraction={low_fraction:.3f}")

        # Couple mapping effort to the same observation risk used by tracking.
        # Stable frames receive a cheap update; uncertain frames retain enough
        # optimization to prevent the speed/accuracy collapse seen in v32.
        adaptive_mapping = config['mapping'].get('adaptive_budget', {})
        local_mapping = config['mapping'].get('local_window', {})
        if adaptive_mapping.get('enabled', False) and time_idx > 0:
            tracking_risk = (variables.get('tracking_budget_risk', 'high')
                             if adaptive_mapping.get('use_motion_risk', True)
                             else variables.get('tracking_observation_risk', 'high'))
            if tracking_risk == 'low':
                num_iters_mapping = adaptive_mapping.get('min_iters', 16)
            elif tracking_risk == 'medium':
                num_iters_mapping = adaptive_mapping.get('nominal_iters', 20)
            else:
                num_iters_mapping = adaptive_mapping.get('max_iters', 26)

        # timer.lap("tracking done", 2)

        # Densification & KeyFrame-based Mapping
        if ((time_idx == 0 or (time_idx+1) % config['map_every'] == 0)
                and (roles is None or roles.map)
                and allow_static_mapping):
            stage_profiler.start("map_prepare")
            # Densification
            if config['mapping']['add_new_gaussians'] and time_idx > 0:
                # Setup Data for Densification
                if seperate_densification_res:
                    # Load RGBD frames incrementally instead of all frames
                    densify_color, densify_depth, _, _ = densify_dataset[time_idx]
                    densify_color = densify_color.permute(2, 0, 1) / 255
                    densify_depth = densify_depth.permute(2, 0, 1)
                    densify_curr_data = {'cam': densify_cam, 'im': densify_color, 'depth': densify_depth, 'id': time_idx, 
                                 'intrinsics': densify_intrinsics, 'w2c': first_frame_w2c, 'iter_gt_w2c_list': curr_gt_w2c}
                else:
                    densify_curr_data = curr_data

                # delete floating gaussians
                # params, variables = remove_floating_gaussians(params, variables, densify_curr_data, time_idx)
                
                # Add new Gaussians to the scene based on the Silhouette
                params, variables = add_new_gaussians(params, variables, densify_curr_data, 
                                                      config['mapping']['sil_thres'], time_idx,
                                                      config['mean_sq_dist_method'], 
                                                      config['gaussian_simplification'],
                                                      config['mapping']['reliability'].get('insertion_threshold'),
                                                      candidate_bank,
                                                      candidate_cfg.get('immediate_threshold'))
                post_num_pts = params['means3D'].shape[0]
            
            if not config['distance_keyframe_selection']:
                with torch.no_grad():
                    # Get the current estimated rotation & translation
                    curr_cam_rot = F.normalize(params['cam_unnorm_rots'][..., time_idx].detach())
                    curr_cam_tran = params['cam_trans'][..., time_idx].detach()
                    curr_w2c = torch.eye(4).cuda().float()
                    curr_w2c[:3, :3] = build_rotation(curr_cam_rot)
                    curr_w2c[:3, 3] = curr_cam_tran
                    # Select Keyframes for Mapping
                    num_keyframes = config['mapping_window_size']-2
                    selected_keyframes = keyframe_selection_overlap(depth, curr_w2c, intrinsics, keyframe_list[:-1], num_keyframes)
                    selected_time_idx = [keyframe_list[frame_idx]['id'] for frame_idx in selected_keyframes]
                    if len(keyframe_list) > 0:
                        # Add last keyframe to the selected keyframes
                        selected_time_idx.append(keyframe_list[-1]['id'])
                        selected_keyframes.append(len(keyframe_list)-1)
                    # Add current frame to the selected keyframes
                    selected_time_idx.append(time_idx)
                    selected_keyframes.append(-1)
                    # Print the selected keyframes
                    print(f"\nSelected Keyframes at Frame {time_idx}: {selected_time_idx}")

            # Reset Optimizer & Learning Rates for Full Map Optimization
            optimizer = initialize_optimizer(params, config['mapping']['lrs']) 
            stage_profiler.stop("map_prepare")

            # timer.lap("Densification Done at frame "+str(time_idx), 3)

            # Mapping
            stage_profiler.start("mapping")
            mapping_start_time = time.time()
            if num_iters_mapping > 0:
                progress_bar = tqdm(range(num_iters_mapping), desc=f"Mapping Time Step: {time_idx}")
                
            actural_keyframe_ids = []
            mapping_early_stop = config['mapping'].get('early_stopping', {})
            mapping_loss_history = []
            mapping_stale_windows = 0
            for iter in range(num_iters_mapping):
                iter_start_time = time.time()
                if not config['distance_keyframe_selection']:
                    # Randomly select a frame until current time step amongst keyframes
                    rand_idx = np.random.randint(0, len(selected_keyframes))
                    selected_rand_keyframe_idx = selected_keyframes[rand_idx]
                    selected_keyframe_ids = selected_rand_keyframe_idx
                    actural_keyframe_ids.append(selected_rand_keyframe_idx)
                    if selected_rand_keyframe_idx == -1:
                        # Use Current Frame Data
                        iter_time_idx = time_idx
                        iter_color = color
                        iter_depth = depth
                        iter_reliability = curr_data.get('reliability')
                    else:
                        # Use Keyframe Data
                        iter_time_idx = keyframe_list[selected_rand_keyframe_idx]['id']
                        iter_color = keyframe_list[selected_rand_keyframe_idx]['color']
                        iter_depth = keyframe_list[selected_rand_keyframe_idx]['depth']
                        iter_reliability = keyframe_list[selected_rand_keyframe_idx].get('reliability')
                else:
                    if len(actural_keyframe_ids) == 0:
                        if (local_mapping.get('anchor_injection_every') is not None
                                and len(keyframe_list) > 0):
                            curr_position = params['cam_trans'][..., time_idx].detach().cpu()
                            base_schedule = keyframe_selection_distance(
                                time_idx, curr_position, keyframe_list,
                                config['distance_current_frame_prob'], num_iters_mapping)
                            actural_keyframe_ids = inject_historical_anchors(
                                base_schedule, keyframe_list,
                                every=local_mapping['anchor_injection_every'],
                                recent_exclusion=local_mapping.get('recent_exclusion', 6))
                        elif local_mapping.get('enabled', False):
                            schedule_fn = (hybrid_window_schedule
                                           if local_mapping.get('historical_every') is not None
                                           else local_window_schedule)
                            schedule_kwargs = dict(
                                window_size=local_mapping.get('window_size', 6),
                                current_every=local_mapping.get('current_every', 3))
                            if schedule_fn is hybrid_window_schedule:
                                schedule_kwargs['historical_every'] = local_mapping['historical_every']
                            actural_keyframe_ids = schedule_fn(
                                keyframe_list, num_iters_mapping, **schedule_kwargs)
                        elif len(keyframe_list) > 0:
                            curr_position = params['cam_trans'][..., time_idx].detach().cpu()
                            actural_keyframe_ids = keyframe_selection_distance(time_idx, curr_position, keyframe_list, config['distance_current_frame_prob'], num_iters_mapping)
                        else:
                            actural_keyframe_ids = [0] * num_iters_mapping
                        quality_replay = config['mapping'].get('quality_replay', {})
                        if quality_replay.get('enabled', False) and keyframe_list:
                            replay_every = max(1, int(quality_replay.get('every', 4)))
                            replay_count = max(1, int(quality_replay.get('top_k', 3)))
                            ranked = sorted(
                                range(len(keyframe_list)),
                                key=lambda idx: keyframe_list[idx].get('mapping_ema_loss', 0.0),
                                reverse=True)[:replay_count]
                            for slot in range(replay_every - 1, len(actural_keyframe_ids), replay_every):
                                actural_keyframe_ids[slot] = ranked[(slot // replay_every) % len(ranked)]
                        print(f"\nUsed Frames for mapping at Frame {time_idx}: {[keyframe_list[i]['id'] if i != len(keyframe_list) else 'curr' for i in actural_keyframe_ids]}")

                    selected_keyframe_ids = actural_keyframe_ids[iter]

                    if selected_keyframe_ids == len(keyframe_list):
                        # Use Current Frame Data
                        iter_time_idx = time_idx
                        iter_color = color
                        iter_depth = depth
                        iter_reliability = curr_data.get('reliability')
                    else:
                        # Use Keyframe Data
                        iter_time_idx = keyframe_list[selected_keyframe_ids]['id']
                        iter_color = keyframe_list[selected_keyframe_ids]['color']
                        iter_depth = keyframe_list[selected_keyframe_ids]['depth']
                        iter_reliability = keyframe_list[selected_keyframe_ids].get('reliability')
                    
                    
                iter_gt_w2c = gt_w2c_all_frames[:iter_time_idx+1]
                iter_data = {'cam': cam, 'im': iter_color, 'depth': iter_depth, 'id': iter_time_idx, 
                             'intrinsics': intrinsics, 'w2c': first_frame_w2c, 'iter_gt_w2c_list': iter_gt_w2c}
                if iter_reliability is not None:
                    iter_data['reliability'] = iter_reliability
                # Loss for current frame
                loss, variables, losses = get_loss(params, iter_data, variables, iter_time_idx, config['mapping']['loss_weights'],
                                                config['mapping']['use_sil_for_loss'], config['mapping']['sil_thres'],
                                                config['mapping']['use_l1'], config['mapping']['ignore_outlier_depth_loss'], mapping=True,
                                                do_ba=config['mapping'].get('pose_anchor', {}).get('enabled', False),
                                                reliability_config=config['mapping']['reliability'],
                                                   mapping_regularization_config=config['mapping'],
                                                   appearance_config=config.get('appearance'))
                # Backprop
                loss.backward()
                # Age-stratified map memory.  Mature Gaussians form a trusted
                # geometric core whose coordinates cannot be rewritten by a
                # single recent observation; the recent shell remains fully
                # plastic.  Appearance may stay adaptive so illumination can
                # change without dragging established geometry.
                trusted_core = config['mapping'].get('trusted_core', {})
                if trusted_core.get('enabled', False) and 'timestep' in variables:
                    mature = ((float(time_idx) - variables['timestep'])
                              >= float(trusted_core.get('maturity_frames', 12)))
                    protected_names = ['means3D', 'unnorm_rotations', 'log_scales']
                    if trusted_core.get('protect_opacity', False):
                        protected_names.append('logit_opacities')
                    if trusted_core.get('protect_appearance', False):
                        protected_names.extend(['rgb_colors', 'feature_rest'])
                    for parameter_name in protected_names:
                        parameter = params.get(parameter_name)
                        if (parameter is not None and parameter.grad is not None
                                and parameter.grad.shape[0] == mature.shape[0]):
                            parameter.grad[mature] = 0
                with torch.no_grad():
                    # Prune Gaussians
                    if config['mapping']['prune_gaussians']:
                        params, variables = prune_gaussians(
                            params, variables, optimizer, iter,
                            config['mapping']['pruning_dict'], current_frame=time_idx)
                    # Gaussian-Splatting's Gradient-based Densification
                    if config['mapping']['use_gaussian_splatting_densification']:
                        params, variables = densify(params, variables, optimizer, iter, config['mapping']['densify_dict'])
                    # Optimizer Update
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if selected_keyframe_ids not in (-1, len(keyframe_list)):
                        replay_cfg = config['mapping'].get('quality_replay', {})
                        if replay_cfg.get('enabled', False):
                            old = keyframe_list[selected_keyframe_ids].get('mapping_ema_loss')
                            value = float(loss.detach().item())
                            decay = float(replay_cfg.get('ema_decay', 0.8))
                            keyframe_list[selected_keyframe_ids]['mapping_ema_loss'] = (
                                value if old is None else decay * old + (1.0 - decay) * value)
                    # Report Progress
                    if config['report_iter_progress']:
                        report_progress(params, iter_data, iter+1, progress_bar, iter_time_idx, sil_thres=config['mapping']['sil_thres'], 
                                        mapping=True, online_time_idx=time_idx)
                    else:
                        progress_bar.update(1)
                # Update the runtime numbers
                iter_end_time = time.time()
                mapping_iter_time_sum += iter_end_time - iter_start_time
                mapping_iter_time_count += 1
                if mapping_early_stop.get('enabled', False):
                    mapping_loss_history.append(float(loss.detach().item()))
                    window = mapping_early_stop.get('window', 4)
                    completed_iters = iter + 1
                    if (completed_iters >= mapping_early_stop.get('min_iters', 16)
                            and len(mapping_loss_history) >= 2 * window
                            and completed_iters % window == 0):
                        previous_mean = float(np.mean(mapping_loss_history[-2 * window:-window]))
                        current_mean = float(np.mean(mapping_loss_history[-window:]))
                        relative_delta = mapping_early_stop.get('relative_delta', 0.002)
                        if current_mean < previous_mean * (1.0 - relative_delta):
                            mapping_stale_windows = 0
                        else:
                            mapping_stale_windows += 1
                        if mapping_stale_windows >= mapping_early_stop.get('patience_windows', 2):
                            mapping_early_stop_iters.append(completed_iters)
                            break
            if num_iters_mapping > 0:
                progress_bar.close()
            # Update the runtime numbers
            mapping_end_time = time.time()
            mapping_frame_time_sum += mapping_end_time - mapping_start_time
            mapping_frame_time_count += 1
            stage_profiler.stop("mapping")

            if time_idx == 0 or (time_idx+1) % config['report_global_progress_every'] == 0:
                try:
                    # Report Mapping Progress
                    progress_bar = tqdm(range(1), desc=f"Mapping Result Time Step: {time_idx}")
                    with torch.no_grad():
                        report_progress(params, curr_data, 1, progress_bar, time_idx, sil_thres=config['mapping']['sil_thres'], 
                                        mapping=True, online_time_idx=time_idx)
                    progress_bar.close()
                except:
                    ckpt_output_dir = os.path.join(config["workdir"], config["run_name"])
                    save_params_ckpt(params, ckpt_output_dir, time_idx)
                    print('Failed to evaluate trajectory.')
        
        # timer.lap('Mapping Done.', 4)
        
        stage_profiler.start("maintenance")
        adaptive_keyframes = config.get('adaptive_keyframes', {})
        insert_keyframe = ((time_idx == 0)
                           or ((time_idx + 1) % config['keyframe_every'] == 0)
                           or (time_idx == num_frames - 2))
        if memory_gate.get('enabled', False) and not allow_static_mapping:
            insert_keyframe = False
        if (descriptor_frontend_cfg.get('protect_map_on_failure', False)
                and time_idx > 0 and not descriptor_frontend_reliable):
            insert_keyframe = False
        if adaptive_keyframes.get('enabled', False) and time_idx > 0 and keyframe_list:
            with torch.no_grad():
                current_rot = F.normalize(params['cam_unnorm_rots'][..., time_idx].detach())
                current_pose = torch.eye(4, device=current_rot.device).float()
                current_pose[:3, :3] = build_rotation(current_rot)
                current_pose[:3, 3] = params['cam_trans'][..., time_idx].detach()
                reliability_map = curr_data.get('reliability')
                reliability_value = (float(reliability_map.mean().item())
                                     if reliability_map is not None else 1.0)
                insert_keyframe = should_insert_keyframe(
                    time_idx, keyframe_list[-1]['id'], current_pose,
                    keyframe_list[-1]['est_w2c'],
                    min_interval=adaptive_keyframes.get('min_interval', 4),
                    max_interval=adaptive_keyframes.get('max_interval', 16),
                    translation_threshold=adaptive_keyframes.get('translation_threshold', 0.15),
                    rotation_threshold_deg=adaptive_keyframes.get('rotation_threshold_deg', 0.4),
                    reliability=reliability_value,
                    min_reliability=adaptive_keyframes.get('min_reliability', 0.35))
                if time_idx == num_frames - 2:
                    insert_keyframe = True
        # Add frame to keyframe list
        if (insert_keyframe and (roles is None or roles.keyframe)
                and variables.get('current_observation_valid', True)
                and (not torch.isinf(curr_gt_w2c[-1]).any())
                and (not torch.isnan(curr_gt_w2c[-1]).any())):
            with torch.no_grad():
                # Get the current estimated rotation & translation
                curr_cam_rot = F.normalize(params['cam_unnorm_rots'][..., time_idx].detach())
                curr_cam_tran = params['cam_trans'][..., time_idx].detach()
                curr_w2c = torch.eye(4).cuda().float()
                curr_w2c[:3, :3] = build_rotation(curr_cam_rot)
                curr_w2c[:3, 3] = curr_cam_tran
                # Initialize Keyframe Info
                curr_keyframe = {'id': time_idx, 'est_w2c': curr_w2c, 'color': color, 'depth': depth,
                                 'reliability': curr_data.get('reliability'),
                                 'mapping_ema_loss': 0.0}
                # Add to keyframe list
                keyframe_list.append(curr_keyframe)
                keyframe_time_indices.append(time_idx)
        
        # Checkpoint every iteration
        if time_idx % config["checkpoint_interval"] == 0 and config['save_checkpoints']:
            ckpt_output_dir = os.path.join(config["workdir"], config["run_name"])
            save_params_ckpt(params, ckpt_output_dir, time_idx)
            np.save(os.path.join(ckpt_output_dir, f"keyframe_time_indices{time_idx}.npy"), np.array(keyframe_time_indices))
        

        _frame_checkpoint.save(config, output_dir, time_idx + 1, num_frames, locals())
        torch.cuda.empty_cache()
        stage_profiler.stop("maintenance")

    # timer.end()

    stage_profiler.write(os.path.join(output_dir, "stage_profile.json"), num_frames - checkpoint_time_idx)

    # Compute Average Runtimes
    if tracking_iter_time_count == 0:
        tracking_iter_time_count = 1
        tracking_frame_time_count = 1
    if mapping_iter_time_count == 0:
        mapping_iter_time_count = 1
        mapping_frame_time_count = 1
    tracking_iter_time_avg = tracking_iter_time_sum / tracking_iter_time_count
    tracking_frame_time_avg = tracking_frame_time_sum / tracking_frame_time_count
    mapping_iter_time_avg = mapping_iter_time_sum / mapping_iter_time_count
    mapping_frame_time_avg = mapping_frame_time_sum / mapping_frame_time_count
    print(f"\nAverage Tracking/Iteration Time: {tracking_iter_time_avg*1000} ms")
    print(f"Average Tracking/Frame Time: {tracking_frame_time_avg} s")
    print(f"Average Mapping/Iteration Time: {mapping_iter_time_avg*1000} ms")
    print(f"Average Mapping/Frame Time: {mapping_frame_time_avg} s")
    with open(os.path.join(output_dir, "runtimes.txt"), "w") as f:
        f.write(f"Average Tracking/Iteration Time: {tracking_iter_time_avg*1000} ms\n")
        f.write(f"Average Tracking/Frame Time: {tracking_frame_time_avg} s\n")
        f.write(f"Average Mapping/Iteration Time: {mapping_iter_time_avg*1000} ms\n")
        f.write(f"Average Mapping/Frame Time: {mapping_frame_time_avg} s\n")
        f.write(f"Frame Time: {tracking_frame_time_avg + mapping_frame_time_avg} s\n")
        if sum(adaptive_budget_counts.values()) > 0:
            f.write(f"Adaptive Budget Counts: {adaptive_budget_counts}\n")
        if tracking_early_stop_iters:
            f.write(f"Tracking Early Stop Mean Iterations: {np.mean(tracking_early_stop_iters)}\n")
            f.write(f"Tracking Early Stop Frames: {len(tracking_early_stop_iters)}\n")
        if mapping_early_stop_iters:
            f.write(f"Mapping Early Stop Mean Iterations: {np.mean(mapping_early_stop_iters)}\n")
            f.write(f"Mapping Early Stop Frames: {len(mapping_early_stop_iters)}\n")
    
    # Evaluate Final Parameters
    if not config.get("skip_final_eval", False):
        dataset = ([dataset, eval_dataset, 'C3VD']
                   if dataset_config["train_or_test"] == 'train' and not continuous_holdout
                   else dataset)
        with torch.no_grad():
            eval_save(dataset, params, eval_dir, sil_thres=config['mapping']['sil_thres'],
                    mapping_iters=config['mapping']['num_iters'], add_new_gaussians=config['mapping']['add_new_gaussians'],
                    holdout_stride=dataset_config.get("holdout_stride", 8),
                    holdout_offset=dataset_config.get("holdout_offset", 7),
                    render_holdout_only=continuous_holdout)

    # Add Camera Parameters to Save them
    params['timestep'] = variables['timestep']
    params['intrinsics'] = intrinsics.detach().cpu().numpy()
    params['w2c'] = first_frame_w2c.detach().cpu().numpy()
    params['org_width'] = dataset_config["desired_image_width"]
    params['org_height'] = dataset_config["desired_image_height"]
    params['gt_w2c_all_frames'] = []
    for gt_w2c_tensor in gt_w2c_all_frames:
        params['gt_w2c_all_frames'].append(gt_w2c_tensor.detach().cpu().numpy())
    params['gt_w2c_all_frames'] = np.stack(params['gt_w2c_all_frames'], axis=0)
    params['keyframe_time_indices'] = np.array(keyframe_time_indices)
    
    # Save Parameters
    save_params(params, output_dir)
    save_means3D(params['means3D'], output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("experiment", type=str, help="Path to experiment file")
    # parser.add_argument("--online_vis", action="store_true", help="Visualize mapping renderings while running")

    args = parser.parse_args()

    experiment = SourceFileLoader(
        os.path.basename(args.experiment), args.experiment
    ).load_module()

    # Prepare dir for visualization
    # if args.online_vis:
    #     vis_dir = './online_vis'
    #     os.makedirs(vis_dir, exist_ok=True)
    #     for filename in os.listdir(vis_dir):
    #         os.unlink(os.path.join(vis_dir, filename))

    # Set Experiment Seed
    seed_everything(seed=experiment.config['seed'])
    
    # Create Results Directory and Copy Config
    results_dir = os.path.join(
        experiment.config["workdir"], experiment.config["run_name"]
    )
    if not experiment.config['load_checkpoint']:
        os.makedirs(results_dir, exist_ok=True)
        shutil.copy(args.experiment, os.path.join(results_dir, "config.py"))

    rgbd_slam(experiment.config)
    
    if not experiment.config.get("skip_final_eval", False):
        plot_video(os.path.join(results_dir, 'eval', 'plots'), os.path.join('./experiments/', experiment.group_name, experiment.scene_name, 'keyframes'))
