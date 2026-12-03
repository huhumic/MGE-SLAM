from dataclasses import dataclass

import torch


@dataclass
class CandidateBatch:
    points: torch.Tensor
    colors: torch.Tensor
    confidence: torch.Tensor
    hits: torch.Tensor
    first_frame: torch.Tensor
    last_frame: torch.Tensor
    mean_sq_dist: torch.Tensor


class CandidateGaussianBank:
    """Unpublished Gaussian observations awaiting multi-frame confirmation.

    Candidates are kept outside the renderer parameter set, so a single noisy
    RGB-D frame cannot affect the next tracking step.  Publication returns a
    batch that the SLAM loop may append to the stable Gaussian map.
    """

    def __init__(self, min_hits=2, commit_confidence=0.65, max_age=8,
                 merge_radius=0.25):
        self.min_hits = int(min_hits)
        self.commit_confidence = float(commit_confidence)
        self.max_age = int(max_age)
        self.merge_radius = float(merge_radius)
        self.batch = None

    def __len__(self):
        return 0 if self.batch is None else int(self.batch.points.shape[0])

    def _keys(self, points):
        vox = torch.round(points / self.merge_radius).to(torch.int64)
        # Three large odd constants give a stable 64-bit spatial hash. Hash
        # collisions are extraordinarily unlikely at the map sizes used here.
        return ((vox[:, 0] * 73856093) ^ (vox[:, 1] * 19349663)
                ^ (vox[:, 2] * 83492791))

    def add(self, points, colors, confidence, frame_idx, mean_sq_dist=None):
        if points.numel() == 0:
            return
        confidence = confidence.reshape(-1).detach()
        keep = confidence > 0
        points, colors, confidence = points[keep].detach(), colors[keep].detach(), confidence[keep]
        if mean_sq_dist is None:
            mean_sq_dist = torch.full_like(confidence, self.merge_radius ** 2)
        else:
            mean_sq_dist = mean_sq_dist.reshape(-1)[keep].detach()
        if points.numel() == 0:
            return
        keys = self._keys(points)
        # Keep one observation per voxel and do not duplicate a pending voxel.
        order = torch.argsort(keys)
        keys, points, colors = keys[order], points[order], colors[order]
        confidence, mean_sq_dist = confidence[order], mean_sq_dist[order]
        unique = torch.ones_like(keys, dtype=torch.bool)
        unique[1:] = keys[1:] != keys[:-1]
        keys, points, colors = keys[unique], points[unique], colors[unique]
        confidence, mean_sq_dist = confidence[unique], mean_sq_dist[unique]
        if self.batch is not None:
            existing = torch.sort(self._keys(self.batch.points)).values
            loc = torch.searchsorted(existing, keys)
            duplicate = (loc < existing.numel())
            duplicate[duplicate.clone()] &= existing[loc[duplicate]] == keys[duplicate]
            keep = ~duplicate
            points, colors, confidence = points[keep], colors[keep], confidence[keep]
            mean_sq_dist = mean_sq_dist[keep]
            if points.numel() == 0:
                return
        count = points.shape[0]
        incoming = CandidateBatch(
            points=points,
            colors=colors,
            confidence=confidence,
            hits=torch.ones(count, dtype=torch.long, device=points.device),
            first_frame=torch.full((count,), frame_idx, dtype=torch.long, device=points.device),
            last_frame=torch.full((count,), frame_idx, dtype=torch.long, device=points.device),
            mean_sq_dist=mean_sq_dist,
        )
        if self.batch is None:
            self.batch = incoming
            return
        for field in CandidateBatch.__dataclass_fields__:
            setattr(self.batch, field, torch.cat((getattr(self.batch, field), getattr(incoming, field))))

    def confirm_nearest(self, points, confidence, frame_idx):
        """Confirm candidates from independent observations in a later frame."""
        if self.batch is None or points.numel() == 0:
            return 0
        obs_keys = self._keys(points.detach())
        order = torch.argsort(obs_keys)
        obs_keys = obs_keys[order]
        candidate_keys = self._keys(self.batch.points)
        nearest_index = torch.searchsorted(obs_keys, candidate_keys).clamp_max(obs_keys.numel() - 1)
        matched = ((obs_keys[nearest_index] == candidate_keys)
                   & (self.batch.last_frame < frame_idx))
        if not torch.any(matched):
            return 0
        observed = confidence.reshape(-1).detach()[order[nearest_index[matched]]]
        old_hits = self.batch.hits[matched].float()
        self.batch.confidence[matched] = (
            self.batch.confidence[matched] * old_hits + observed
        ) / (old_hits + 1.0)
        self.batch.hits[matched] += 1
        self.batch.last_frame[matched] = frame_idx
        return int(matched.sum())

    def advance(self, frame_idx):
        """Publish mature candidates and retire stale candidates."""
        if self.batch is None:
            return None
        mature = ((self.batch.hits >= self.min_hits)
                  & (self.batch.confidence >= self.commit_confidence))
        expired = (frame_idx - self.batch.last_frame) > self.max_age
        committed = None
        if torch.any(mature):
            committed = CandidateBatch(**{
                field: getattr(self.batch, field)[mature]
                for field in CandidateBatch.__dataclass_fields__
            })
        keep = ~(mature | expired)
        if torch.any(keep):
            self.batch = CandidateBatch(**{
                field: getattr(self.batch, field)[keep]
                for field in CandidateBatch.__dataclass_fields__
            })
        else:
            self.batch = None
        return committed

