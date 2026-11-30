"""Explicit short-term state and recurrent long-term attention memory.

s_t = E(x_t), x_recon = D(s_t)
u_t = s_t + scale * CrossAttention(Q=s_t, K=m_t, V=m_t)
s_prior[t+1] = RK2_FNO(u_t)
m[t+1] = ConvGRU(pool(s_prior[t+1]), m_t)

Memory consists of a small spatial grid of vectors. It is updated once after
each physical frame (or chunk, if explicitly configured), never at RK stages.
All state is explicit so checkpoint recomputation cannot update hidden caches.
"""

import torch
from torch import nn
from torch.nn import functional as F

from models.rssm_pde_v6_5_comparison_base import RSSMPDEComparisonBase
from models.world import ConvGRUCell2d


class RSSMPDEV68Model(RSSMPDEComparisonBase):
    def __init__(self, *args, memory_channels=16, memory_grid=4,
                 memory_attention_heads=4, memory_fusion_scale=0.1,
                 memory_attention_dim=None, **kwargs):
        super().__init__(*args, **kwargs)
        if memory_channels < 1 or memory_grid < 2:
            raise ValueError("memory_channels >= 1 and memory_grid >= 2 are required")
        attention_dim = self.latent_channels if memory_attention_dim is None else int(memory_attention_dim)
        if attention_dim < 1 or memory_attention_heads < 1 or attention_dim % memory_attention_heads:
            raise ValueError("memory_attention_dim must be positive and divisible by memory_attention_heads")
        if self.latent_integrator != "rk2":
            raise ValueError("v6.8 uses RK2 after attention fusion")
        self.memory_channels = int(memory_channels)
        self.memory_grid = int(memory_grid)
        self.memory_attention_dim = attention_dim
        self.memory_fusion_scale = float(memory_fusion_scale)
        self.memory = ConvGRUCell2d(self.latent_channels, self.memory_channels)
        self.memory_projection = nn.Linear(self.memory_channels, attention_dim)
        self.query_norm = nn.LayerNorm(self.latent_channels)
        self.memory_norm = nn.LayerNorm(attention_dim)
        self.memory_attention = nn.MultiheadAttention(
            attention_dim, memory_attention_heads, dropout=0.0, batch_first=True)
        # Identity adapters preserve v6.8 weights, initialization order and outputs.
        self.query_projection = (nn.Identity() if attention_dim == self.latent_channels
                                 else nn.Linear(self.latent_channels, attention_dim))
        self.attention_to_short = (nn.Identity() if attention_dim == self.latent_channels
                                   else nn.Linear(attention_dim, self.latent_channels))

    def empty_memory(self, short):
        return short.new_zeros(short.size(0), self.memory_channels,
                               self.memory_grid, self.memory_grid)

    def update_memory(self, short, memory):
        return self.memory(F.adaptive_avg_pool2d(short, self.memory_grid), memory)

    def fuse_memory(self, short, memory):
        query = self.query_projection(self.query_norm(short.flatten(2).transpose(1, 2)))
        tokens = self.memory_projection(memory.flatten(2).transpose(1, 2))
        tokens = self.memory_norm(tokens)
        attended, _ = self.memory_attention(query, tokens, tokens, need_weights=False)
        attended = self.attention_to_short(attended)
        return short + self.memory_fusion_scale * attended.transpose(1, 2).reshape_as(short)

    def initial_rollout_state(self, observed_frame):
        short = self.encode_z(observed_frame)
        return short, self.update_memory(short, self.empty_memory(short))

    def integrate_prior(self, short, memory=None):
        if memory is None:
            raise ValueError("v6.8 requires explicit long-term memory for prediction")
        fused = self.fuse_memory(short, memory)
        return super().integrate_prior(fused)

    def advance_rollout_state(self, short, memory):
        short_next, _ = self.integrate_prior(short, memory)
        return short_next, self.update_memory(short_next, memory)

    def init_state(self, batch_size, device, dtype):
        _, short = super().init_state(batch_size, device, dtype)
        return self.empty_memory(short), short

    def observe_step(self, x_t, h_prev, z_prev, condition_context=None, deterministic=True):
        short = self.encode_z(x_t)
        if h_prev is None:
            h_prev = self.empty_memory(short)
        if z_prev is None:
            z_prev = torch.zeros_like(short)
        prior, drift = self.integrate_prior(z_prev, h_prev)
        post_parts, prior_parts = self.decode_parts(short), self.decode_parts(prior)
        return dict(h=self.update_memory(short, h_prev), z=short, z_post=short,
                    z_prior=prior, g_prior=drift, **post_parts,
                    **{"prior_" + key: value for key, value in prior_parts.items()})

    def prior_step(self, h_prev, z_prev, condition_context=None, deterministic=True):
        prior, drift = self.integrate_prior(z_prev, h_prev)
        return dict(h=self.update_memory(prior, h_prev), z=prior, g_prior=drift,
                    **self.decode_parts(prior))

    def forward_reconstruction(self, frames, condition=None, deterministic_posterior=True):
        if frames.ndim != 5 or frames.size(1) < 1:
            raise ValueError("frames must have shape (B,T,C,H,W), T >= 1")
        memory, short = self.init_state(frames.size(0), frames.device, frames.dtype)
        outputs = []
        for frame in frames.unbind(1):
            obs = self.observe_step(frame, memory, short)
            short, memory = obs["z"], obs["h"]
            outputs.append(obs)
        names = {"recons": "recon", "prior_recons": "prior_recon",
                 "z_posts": "z_post", "z_priors": "z_prior", "g_priors": "g_prior"}
        for part in ("low", "detail", "gate"):
            names[part + "_recons"] = part
            names["prior_" + part + "_recons"] = "prior_" + part
        result = {key: torch.stack([out[value] for out in outputs], 1)
                  for key, value in names.items()}
        if frames.size(1) > 1:
            post, prior = result["z_posts"][:, 1:], result["z_priors"][:, 1:]
            dyn, rep = F.mse_loss(prior, post.detach()), F.mse_loss(post, prior.detach())
        else:
            dyn = rep = short.new_zeros(())
        result.update(dyn_align=dyn, rep_align=rep, latent_align=dyn + rep)
        return result
