"""Helpers for explicitly handling empty RGB-D observation masks."""

import torch


def masked_mean_or_zero(values: torch.Tensor, mask: torch.Tensor):
    count = int(mask.count_nonzero().item())
    if count == 0:
        return values.new_zeros(()), count
    return values[mask].mean(), count


def observation_is_valid(valid_count: int, minimum_valid: int = 1) -> bool:
    return int(valid_count) >= int(minimum_valid)
