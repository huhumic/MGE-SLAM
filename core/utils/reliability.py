import torch


def robust_reliability(rgb_error, depth_error, uncertainty, silhouette, valid_mask,
                       minimum=0.05, scale=3.0, eps=1e-6):
    """Build a detached, mean-preserving reliability field from existing renders."""
    valid_mask = valid_mask.bool()
    if not torch.any(valid_mask):
        return valid_mask.float()

    def cauchy(values):
        reference = torch.median(values[valid_mask]).clamp_min(eps)
        return 1.0 / (1.0 + (values / (scale * reference)) ** 2)

    rgb_weight = cauchy(rgb_error.detach())
    depth_weight = cauchy(depth_error.detach())
    uncertainty_weight = cauchy(uncertainty.detach().clamp_min(0.0))
    silhouette_weight = silhouette.detach().clamp(0.0, 1.0)
    weight = (rgb_weight * depth_weight * uncertainty_weight * silhouette_weight).sqrt()
    weight = weight.clamp_min(minimum) * valid_mask
    # Preserve the original summed-loss scale and therefore its learning rate.
    weight = weight / weight[valid_mask].mean().clamp_min(eps)
    return weight.detach()
