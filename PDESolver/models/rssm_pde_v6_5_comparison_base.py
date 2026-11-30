"""Explicit rollout state API for controlled v6.5 comparisons.

States are passed by value: no hidden module caches, including during gradient
checkpoint recomputation. The baseline retains exactly the v6.4/v6.5 weights.
"""

from models.rssm_pde_v6_4 import RSSMPDEV64Model


class RSSMPDEComparisonBase(RSSMPDEV64Model):
    def initial_rollout_state(self, observed_chunk):
        z = self.encode_z(observed_chunk)
        return z, self._empty_h_like(z)

    def advance_rollout_state(self, z, h):
        z_next, _ = self.integrate_prior(z)
        return z_next, h

    def decode_rollout_state(self, z, h):
        return self.decode_parts(z)
