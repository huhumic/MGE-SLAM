"""Small camera-fixed appearance field shared by all online frames."""
import torch
import torch.nn.functional as F


def apply_radial_appearance(image, params):
    if 'appearance_radial' not in params or 'appearance_bias' not in params:
        return image
    height, width = image.shape[-2:]
    yy = torch.linspace(-1.0, 1.0, height, device=image.device, dtype=image.dtype)
    xx = torch.linspace(-1.0, 1.0, width, device=image.device, dtype=image.dtype)
    y, x = torch.meshgrid(yy, xx, indexing='ij')
    radius2 = (x.square() + y.square()).clamp_max(2.0)
    coefficients = 0.35 * torch.tanh(params['appearance_radial']).reshape(3, 2, 1, 1)
    log_gain = coefficients[:, 0] * radius2 + coefficients[:, 1] * radius2.square()
    bias = 0.08 * torch.tanh(params['appearance_bias']).reshape(3, 1, 1)
    if 'appearance_gain_grid' in params and 'appearance_bias_grid' in params:
        size = (height, width)
        grid_gain = F.interpolate(
            params['appearance_gain_grid'].unsqueeze(0), size=size,
            mode='bicubic', align_corners=False).squeeze(0)
        grid_bias = F.interpolate(
            params['appearance_bias_grid'].unsqueeze(0), size=size,
            mode='bicubic', align_corners=False).squeeze(0)
        log_gain = log_gain + 0.30 * torch.tanh(grid_gain)
        bias = bias + 0.06 * torch.tanh(grid_bias)
    return (image * torch.exp(log_gain) + bias).clamp(0.0, 1.0)
