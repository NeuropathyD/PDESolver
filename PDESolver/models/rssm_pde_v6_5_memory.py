"""A single ConvGRU memory added to the otherwise unchanged v6.5 model."""

import torch.nn as nn

from models.rssm_pde_v6_5_comparison_base import RSSMPDEComparisonBase
from models.world import ConvGRUCell2d


class RSSMPDEV65MemoryModel(RSSMPDEComparisonBase):
    def __init__(self, *args, memory_channels=16, **kwargs):
        super().__init__(*args, **kwargs)
        if memory_channels < 1:
            raise ValueError("memory_channels must be positive")
        if self.latent_integrator != "rk2":
            raise ValueError("The controlled memory comparison uses rk2")
        self.memory_channels = int(memory_channels)
        self.memory = ConvGRUCell2d(self.latent_channels, self.memory_channels)
        self.memory_to_drift = nn.Conv2d(self.memory_channels, self.latent_channels, 1)
        # Start from the baseline vector field; learn a memory correction.
        nn.init.zeros_(self.memory_to_drift.weight)
        nn.init.zeros_(self.memory_to_drift.bias)

    def initial_rollout_state(self, observed_chunk):
        z = self.encode_z(observed_chunk)
        h = z.new_zeros(z.size(0), self.memory_channels, *z.shape[-2:])
        return z, h

    def advance_rollout_state(self, z, h):
        h_next = self.memory(z, h)
        correction = self.memory_to_drift(h_next)
        dt = self.latent_dt / self.latent_substeps
        for _ in range(self.latent_substeps):
            k1 = self.prior_dynamics(z) + correction
            k2 = self.prior_dynamics(z + 0.5 * dt * k1) + correction
            z = z + dt * k2
        return z, h_next

    def integrate_prior(self, z_prev):
        raise RuntimeError(
            "Memory rollout requires explicit (z, h). Use initial_rollout_state "
            "and advance_rollout_state, or the comparison trainer/evaluator."
        )
