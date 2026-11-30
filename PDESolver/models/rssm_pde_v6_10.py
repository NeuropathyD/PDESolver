"""Zero-initialized memory as a frame-held forcing of the FNO vector field.

a_t = Attention(s_t, m_t) is read once per frame, then held fixed (not detached)
through all RK2 stages: ds/dtau = f(s) + a_t. Memory updates only after a complete
frame, through the inherited explicit rollout-state API. No new parameters.
"""

from models.rssm_pde_v6_9 import RSSMPDEV69Model


class RSSMPDEV610Model(RSSMPDEV69Model):
    def __init__(self, *args, memory_output_init="zero", **kwargs):
        if memory_output_init != "zero":
            raise ValueError("v6.10 uses zero-initialized memory output")
        super().__init__(*args, memory_output_init="zero", **kwargs)

    def read_memory_correction(self, short, memory):
        # Same readout as v6.9, without adding it to the physical state.
        query = self.query_projection(self.query_norm(short.flatten(2).transpose(1, 2)))
        tokens = self.memory_norm(self.memory_projection(memory.flatten(2).transpose(1, 2)))
        attended, _ = self.memory_attention(query, tokens, tokens, need_weights=False)
        return self.attention_to_short(attended).transpose(1, 2).reshape_as(short)

    def integrate_prior(self, short, memory=None):
        if memory is None:
            raise ValueError("v6.10 requires explicit long-term memory for prediction")
        correction = self.read_memory_correction(short, memory)
        sub_dt = self.latent_dt / float(self.latent_substeps)
        state = short
        drift = None
        for _ in range(self.latent_substeps):
            k1 = self.prior_dynamics(state) + correction
            midpoint = state + 0.5 * sub_dt * k1
            drift = self.prior_dynamics(midpoint) + correction
            state = state + sub_dt * drift
        return state, drift
