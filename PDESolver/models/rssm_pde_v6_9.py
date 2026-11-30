"""Larger explicit memory with 64-dimensional attention and unit residual.

Default memory: 64 channels on an 8x8 grid. Short features project from 16
to 64 dimensions before four-head attention, then back to 16 dimensions.
Fusion is exactly u = s + a; the coefficient is fixed at one, not learned.
Update timing, short-only decoding and RK2 are inherited from v6.8.
Optional memory_output_init="zero" zeros the final memory projection after
construction, preserving all other initial weights and RNG state. Default
"random" preserves existing experiments; checkpoint loading restores saved weights.
"""
from torch import nn

from models.rssm_pde_v6_8 import RSSMPDEV68Model


class RSSMPDEV69Model(RSSMPDEV68Model):
    def __init__(self, *args, memory_channels=64, memory_grid=8,
                 memory_attention_dim=64, memory_attention_heads=4,
                 memory_fusion_scale=1.0, memory_output_init="random", **kwargs):
        if float(memory_fusion_scale) != 1.0:
            raise ValueError("v6.9 fixes memory_fusion_scale at 1.0")
        if memory_output_init not in {"random", "zero"}:
            raise ValueError("memory_output_init must be random or zero")
        super().__init__(
            *args, memory_channels=memory_channels, memory_grid=memory_grid,
            memory_attention_dim=memory_attention_dim,
            memory_attention_heads=memory_attention_heads,
            memory_fusion_scale=1.0, **kwargs)
        self.memory_output_init = memory_output_init
        if memory_output_init == "zero":
            # Initialize normally first to preserve all other weights and RNG state.
            # At equal widths the adapter is Identity; zero the final MHA projection.
            projection = (self.attention_to_short
                          if isinstance(self.attention_to_short, nn.Linear)
                          else self.memory_attention.out_proj)
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
