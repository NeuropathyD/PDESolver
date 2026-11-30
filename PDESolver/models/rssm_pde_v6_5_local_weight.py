"""The v6.5 architecture with target-derived local training weights only."""

import math

import torch

from models.rssm_pde_v6_5_comparison_base import RSSMPDEComparisonBase


@torch.no_grad()
def local_activity_weights(frames, temporal_weight=1.0, spatial_weight=1.0,
                           activity_cap=4.0, eps=1e-6):
    """B,T,C,H,W -> weights with spatial mean 1 for each sample/frame/channel.

    Input uses training-set channel normalization. Temporal differences span
    chunk boundaries. Non-wrapping spatial differences avoid imposing a
    periodic boundary on all datasets. No predictions enter these weights.
    Raw weights lie in [1, 1 + activity_cap], preserving background supervision.
    """
    if frames.ndim != 5:
        raise ValueError("Expected B,T,C,H,W frames")
    values = (temporal_weight, spatial_weight, activity_cap, eps)
    if not all(math.isfinite(v) for v in values) or min(values[:3]) < 0 or eps <= 0:
        raise ValueError("Weights/cap must be finite nonnegative; eps must be positive")
    temporal = torch.zeros_like(frames)
    temporal[:, 1:] = (frames[:, 1:] - frames[:, :-1]).abs()
    spatial = torch.zeros_like(frames)
    if frames.size(-1) > 1:
        dx = (frames[..., 1:] - frames[..., :-1]).abs()
        spatial[..., :-1] += 0.5 * dx
        spatial[..., 1:] += 0.5 * dx
    if frames.size(-2) > 1:
        dy = (frames[..., 1:, :] - frames[..., :-1, :]).abs()
        spatial[..., :-1, :] += 0.5 * dy
        spatial[..., 1:, :] += 0.5 * dy
    temporal = temporal / temporal.mean(dim=(-2, -1), keepdim=True).clamp_min(eps)
    spatial = spatial / spatial.mean(dim=(-2, -1), keepdim=True).clamp_min(eps)
    weights = 1.0 + (temporal_weight * temporal + spatial_weight * spatial).clamp(max=activity_cap)
    return weights / weights.mean(dim=(-2, -1), keepdim=True)


class RSSMPDEV65LocalWeightModel(RSSMPDEComparisonBase):
    """Separate experiment identity; inference/state_dict match the baseline."""

    @staticmethod
    def training_weights(frames, config):
        return local_activity_weights(
            frames,
            temporal_weight=config.get("local_temporal_weight", 1.0),
            spatial_weight=config.get("local_spatial_weight", 1.0),
            activity_cap=config.get("local_activity_cap", 4.0),
        )
