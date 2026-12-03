import torch
import torch.nn.functional as F


def make_temporal_candidate(obs_translation, obs_quaternion,
                            previous_translation, previous_quaternion,
                            previous2_translation, previous2_quaternion,
                            prediction_blend=0.2):
    """Blend an observation pose toward a constant-velocity prediction."""
    blend = float(prediction_blend)
    predicted_translation = 2.0 * previous_translation - previous2_translation
    previous2_quaternion = torch.where(
        (previous_quaternion * previous2_quaternion).sum(dim=1, keepdim=True) < 0,
        -previous2_quaternion, previous2_quaternion)
    predicted_quaternion = F.normalize(
        2.0 * previous_quaternion - previous2_quaternion, dim=1)
    predicted_quaternion = torch.where(
        (obs_quaternion * predicted_quaternion).sum(dim=1, keepdim=True) < 0,
        -predicted_quaternion, predicted_quaternion)
    candidate_translation = torch.lerp(obs_translation, predicted_translation, blend)
    candidate_quaternion = F.normalize(
        torch.lerp(obs_quaternion, predicted_quaternion, blend), dim=1)
    return candidate_translation, candidate_quaternion, predicted_translation, predicted_quaternion


def temporal_energy(translation, quaternion,
                    predicted_translation, predicted_quaternion,
                    rotation_weight=0.01):
    translation_error = torch.linalg.norm(translation - predicted_translation)
    rotation_dot = torch.abs(
        (F.normalize(quaternion, dim=1) * F.normalize(predicted_quaternion, dim=1))
        .sum(dim=1)).clamp(0.0, 1.0)
    rotation_error = (2.0 * torch.acos(rotation_dot)).mean()
    return translation_error + float(rotation_weight) * rotation_error


def accept_temporal_candidate(observation_score, candidate_score,
                              observation_energy, candidate_energy,
                              score_tolerance=0.015,
                              minimum_energy_reduction=0.10):
    score_ok = float(candidate_score) <= float(observation_score) * (1.0 + float(score_tolerance))
    energy_ok = float(candidate_energy) <= float(observation_energy) * (
        1.0 - float(minimum_energy_reduction))
    return bool(score_ok and energy_ok)

