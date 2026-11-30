"""Feature-pyramid extraction and reconstruction for autonomous v6.5 rollout.

Encoder laterals fuse observed full/half/quarter-resolution features. Decoder
laterals are generated entirely from the current predicted latent: no cached
encoder skips or future ground truth are used during forecasting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rssm_pde_v6 import AttentiveFrameEncoder
from models.rssm_pde_v6_1 import LowFreqDetailGatedDecoder, lowpass_filter_2d
from models.rssm_pde_v6_5_comparison_base import RSSMPDEComparisonBase
from models.world import ConvBlock


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class PyramidFrameEncoder(AttentiveFrameEncoder):
    def __init__(self, *args, hidden_dim, **kwargs):
        super().__init__(*args, hidden_dim=hidden_dim, **kwargs)
        stem_dim = max(8, hidden_dim // 2)
        self.lateral_full = nn.Conv2d(stem_dim, hidden_dim, 1)
        self.lateral_half = nn.Conv2d(stem_dim, hidden_dim, 1)
        self.smooth_half = ConvBlock(hidden_dim, hidden_dim)
        self.smooth_full = ConvBlock(hidden_dim, hidden_dim)
        self.pyramid_fuse = ConvBlock(3 * hidden_dim, hidden_dim)

    def forward(self, x):
        grid = self._grid(x.size(0), *x.shape[-2:], x.device, x.dtype)
        full = self.stem1(torch.cat([x, grid], dim=1))
        half = self.stem2(full)
        local = self.local_pool(self.local_stem(half))
        global_features = self.patch_embed(half)
        tokens = global_features.flatten(2).transpose(1, 2)
        for block in self.attn_blocks:
            tokens = block(tokens)
        global_features = tokens.transpose(1, 2).reshape_as(global_features)
        coarse = self.refine(torch.cat([local, resize(global_features, self.latent_size)], dim=1))
        p_half = self.smooth_half(self.lateral_half(half) + resize(coarse, half.shape[-2:]))
        p_full = self.smooth_full(self.lateral_full(full) + resize(p_half, full.shape[-2:]))
        return self.pyramid_fuse(torch.cat([
            coarse, F.adaptive_avg_pool2d(p_half, self.latent_size),
            F.adaptive_avg_pool2d(p_full, self.latent_size),
        ], dim=1))


class PyramidGatedDecoder(LowFreqDetailGatedDecoder):
    def __init__(self, *args, latent_channels, decoder_dim, **kwargs):
        super().__init__(*args, latent_channels=latent_channels, decoder_dim=decoder_dim, **kwargs)
        final_dim = max(8, decoder_dim // 2)
        self.coarse_context = ConvBlock(decoder_dim, decoder_dim)
        self.coarse_fuse = ConvBlock(decoder_dim, decoder_dim)
        self.lateral_half = nn.Conv2d(latent_channels, decoder_dim, 1)
        self.lateral_full = nn.Conv2d(latent_channels, final_dim, 1)
        self.fuse_half = ConvBlock(decoder_dim, decoder_dim)
        self.fuse_full = ConvBlock(final_dim, final_dim)

    def forward(self, h, z, return_parts=False):
        coarse = self.pre(torch.cat([h, z], dim=1))
        context = self.coarse_context(F.adaptive_avg_pool2d(
            coarse, (max(1, coarse.size(-2) // 2), max(1, coarse.size(-1) // 2))))
        coarse = self.coarse_fuse(coarse + resize(context, coarse.shape[-2:]))
        half = self.up1(coarse)
        half = self.fuse_half(half + resize(self.lateral_half(z), half.shape[-2:]))
        full = resize(self.up2(half), self.spatial_size)
        full = self.fuse_full(full + resize(self.lateral_full(z), self.spatial_size))
        grid = self._grid(z.size(0), *self.spatial_size, z.device, z.dtype)
        features = self.shared_refine(torch.cat([full, grid], dim=1))
        low = lowpass_filter_2d(self.low_head(features), self.lowpass_modes1, self.lowpass_modes2)
        detail = self.detail_head(features)
        gate = torch.sigmoid(self.gate_head(torch.cat([features, low, detail, grid], dim=1)))
        recon = low + self.detail_alpha * gate * detail
        return {"recon": recon, "low": low, "detail": detail, "gate": gate} if return_parts else recon


class RSSMPDEV65FPNModel(RSSMPDEComparisonBase):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.decoder_variant != "decoupled":
            raise ValueError("The FPN comparison retains the decoupled output heads")
        self.encoder = PyramidFrameEncoder(
            in_channels=self.field_channels, hidden_dim=self.hidden_dim,
            spatial_size=self.spatial_size, latent_size=self.latent_size,
            attention_depth=kwargs.get("attention_depth", 1),
            attention_heads=kwargs.get("attention_heads", 4),
        )
        self.decoder = PyramidGatedDecoder(
            hidden_dim=0, latent_channels=self.latent_channels, decoder_dim=self.decoder_dim,
            out_channels=self.field_channels, spatial_size=self.spatial_size,
            lowpass_modes1=kwargs.get("lowpass_modes1", 8),
            lowpass_modes2=kwargs.get("lowpass_modes2", 8),
            detail_alpha=kwargs.get("detail_alpha", 1.0),
            gate_detail_init=kwargs.get("gate_detail_init", 0.2),
        )
