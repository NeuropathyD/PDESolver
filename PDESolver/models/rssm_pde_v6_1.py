import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rssm_pde_shared import kl_normal
from models.rssm_pde_v6 import RSSMPDEV6Model
from models.world import ConvBlock


def lowpass_filter_2d(x, modes1: int, modes2: int):
    """Keep a small centered band of height modes and low rFFT width modes."""
    if modes1 <= 0 and modes2 <= 0:
        return x
    height = x.size(-2)
    width_rfft = x.size(-1) // 2 + 1
    keep_h = min(max(1, int(modes1)), height // 2 + 1) if modes1 > 0 else height // 2 + 1
    keep_w = min(max(1, int(modes2)), width_rfft) if modes2 > 0 else width_rfft

    spectrum = torch.fft.rfft2(x.float(), dim=(-2, -1), norm="ortho")
    mask = torch.zeros_like(spectrum)
    mask[..., :keep_h, :keep_w] = 1
    if keep_h > 1:
        mask[..., -keep_h + 1 :, :keep_w] = 1
    filtered = torch.fft.irfft2(spectrum * mask, s=x.shape[-2:], dim=(-2, -1), norm="ortho")
    return filtered.to(dtype=x.dtype)


class LowFreqDetailGatedDecoder(nn.Module):
    """Decode a stable low-frequency field plus gated local residual detail."""

    def __init__(
        self,
        hidden_dim: int,
        latent_channels: int,
        decoder_dim: int,
        out_channels: int,
        spatial_size,
        lowpass_modes1: int,
        lowpass_modes2: int,
        detail_alpha: float = 1.0,
        gate_detail_init: float = 0.2,
    ):
        super().__init__()
        self.spatial_size = tuple(spatial_size)
        self.lowpass_modes1 = int(lowpass_modes1)
        self.lowpass_modes2 = int(lowpass_modes2)
        self.detail_alpha = float(detail_alpha)
        final_dim = max(8, decoder_dim // 2)
        self.pre = nn.Sequential(
            nn.Conv2d(hidden_dim + latent_channels, decoder_dim, kernel_size=1),
            nn.GELU(),
            ConvBlock(decoder_dim, decoder_dim),
            ConvBlock(decoder_dim, decoder_dim),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(decoder_dim, decoder_dim, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            ConvBlock(decoder_dim, decoder_dim),
            ConvBlock(decoder_dim, decoder_dim),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(decoder_dim, final_dim, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            ConvBlock(final_dim, final_dim),
        )
        self.shared_refine = nn.Sequential(
            ConvBlock(final_dim + 2, final_dim),
            ConvBlock(final_dim, final_dim),
        )
        self.low_head = nn.Sequential(
            ConvBlock(final_dim, final_dim),
            nn.Conv2d(final_dim, out_channels, kernel_size=3, padding=1),
        )
        self.detail_head = nn.Sequential(
            ConvBlock(final_dim, final_dim),
            nn.Conv2d(final_dim, out_channels, kernel_size=3, padding=1),
        )
        self.gate_head = nn.Sequential(
            ConvBlock(final_dim + 2 * out_channels + 2, final_dim),
            nn.Conv2d(final_dim, out_channels, kernel_size=3, padding=1),
        )
        init_prob = min(max(float(gate_detail_init), 1e-4), 1.0 - 1e-4)
        gate_bias = math.log(init_prob / (1.0 - init_prob))
        nn.init.constant_(self.gate_head[-1].bias, gate_bias)
        nn.init.zeros_(self.detail_head[-1].weight)
        nn.init.zeros_(self.detail_head[-1].bias)

    def _grid(self, batch_size: int, height: int, width: int, device, dtype):
        y = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype)
        x = torch.linspace(0.0, 1.0, steps=width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack([xx, yy], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, h_t, z_t, return_parts: bool = False):
        features = self.pre(torch.cat([h_t, z_t], dim=1))
        features = self.up2(self.up1(features))
        if features.shape[-2:] != self.spatial_size:
            features = F.interpolate(features, size=self.spatial_size, mode="bilinear", align_corners=False)
        grid = self._grid(features.size(0), features.size(2), features.size(3), features.device, features.dtype)
        features = self.shared_refine(torch.cat([features, grid], dim=1))

        low_raw = self.low_head(features)
        x_low = lowpass_filter_2d(low_raw, self.lowpass_modes1, self.lowpass_modes2)
        detail = self.detail_head(features)
        gate = torch.sigmoid(self.gate_head(torch.cat([features, x_low, detail, grid], dim=1)))
        recon = x_low + self.detail_alpha * gate * detail
        if not return_parts:
            return recon
        return {
            "recon": recon,
            "low": x_low,
            "detail": detail,
            "gate": gate,
        }


class RSSMPDEV61Model(RSSMPDEV6Model):
    """RSSM-PDE-v6.1: v6 latent dynamics with low-frequency/detail gated decoder."""

    def __init__(
        self,
        *args,
        lowpass_modes1: int = 12,
        lowpass_modes2: int = 12,
        detail_alpha: float = 1.0,
        gate_detail_init: float = 0.2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.lowpass_modes1 = int(lowpass_modes1)
        self.lowpass_modes2 = int(lowpass_modes2)
        self.detail_alpha = float(detail_alpha)
        self.gate_detail_init = float(gate_detail_init)
        self.decoder = LowFreqDetailGatedDecoder(
            hidden_dim=self.hidden_dim,
            latent_channels=self.latent_channels,
            decoder_dim=self.decoder_dim,
            out_channels=self.field_channels,
            spatial_size=self.spatial_size,
            lowpass_modes1=self.lowpass_modes1,
            lowpass_modes2=self.lowpass_modes2,
            detail_alpha=self.detail_alpha,
            gate_detail_init=self.gate_detail_init,
        )

    def decode_parts(self, h_t, z_t):
        return self.decoder(h_t, z_t, return_parts=True)

    def observe_step(self, x_t, h_prev, z_prev, condition_context=None, deterministic: bool = False):
        e_t = self.encoder(x_t)
        prior = self._integrate_drift(
            h_prev,
            z_prev,
            condition_context,
            lambda h_eval: self._prior_dist(h_eval, condition_context),
            deterministic=True,
        )
        post = self._integrate_drift(
            h_prev,
            z_prev,
            condition_context,
            lambda h_eval: self._posterior_dist(e_t, h_eval, condition_context),
            deterministic=deterministic,
        )
        h_t = post["h"]
        z_t = post["z"]
        z_prior = prior["z"]
        decoded = self.decode_parts(h_t, z_t)
        prior_decoded = self.decode_parts(h_t, z_prior)
        return {
            "h": h_t,
            "z": z_t,
            "g_prior": prior["mean"],
            "g_post": post["mean"],
            "recon": decoded["recon"],
            "low": decoded["low"],
            "detail": decoded["detail"],
            "gate": decoded["gate"],
            "prior_recon": prior_decoded["recon"],
            "prior_low": prior_decoded["low"],
            "prior_detail": prior_decoded["detail"],
            "prior_gate": prior_decoded["gate"],
            "kl": kl_normal(post["mean"], post["std"], prior["mean"], prior["std"]),
            "dyn_kl": kl_normal(
                post["mean"].detach(),
                post["std"].detach(),
                prior["mean"],
                prior["std"],
            ),
            "rep_kl": kl_normal(
                post["mean"],
                post["std"],
                prior["mean"].detach(),
                prior["std"].detach(),
            ),
            "g_align": (prior["mean"] - post["mean"].detach()).pow(2).mean(),
        }

    def prior_step(self, h_prev, z_prev, condition_context=None, deterministic: bool = True):
        prior = self._integrate_drift(
            h_prev,
            z_prev,
            condition_context,
            lambda h_eval: self._prior_dist(h_eval, condition_context),
            deterministic=deterministic,
        )
        h_t = prior["h"]
        z_t = prior["z"]
        decoded = self.decode_parts(h_t, z_t)
        return {
            "h": h_t,
            "z": z_t,
            "recon": decoded["recon"],
            "low": decoded["low"],
            "detail": decoded["detail"],
            "gate": decoded["gate"],
            "g_prior": prior["mean"],
        }

    def forward_reconstruction(self, frames, condition=None, deterministic_posterior: bool = False):
        if frames.dim() != 5:
            raise ValueError(f"Expected frames with shape (B,T,C,H,W), got {tuple(frames.shape)}")
        batch_size = frames.size(0)
        h, z = self.init_state(batch_size, frames.device, frames.dtype)
        c_map = self.condition_map(condition, batch_size, frames.device, frames.dtype)

        recons, prior_recons = [], []
        low_recons, detail_recons, gate_recons = [], [], []
        prior_low_recons, prior_detail_recons, prior_gate_recons = [], [], []
        kls, dyn_kls, rep_kls, g_aligns = [], [], [], []
        for step in range(frames.size(1)):
            obs = self.observe_step(
                frames[:, step],
                h,
                z,
                c_map,
                deterministic=deterministic_posterior,
            )
            h, z = obs["h"], obs["z"]
            recons.append(obs["recon"])
            prior_recons.append(obs["prior_recon"])
            low_recons.append(obs["low"])
            detail_recons.append(obs["detail"])
            gate_recons.append(obs["gate"])
            prior_low_recons.append(obs["prior_low"])
            prior_detail_recons.append(obs["prior_detail"])
            prior_gate_recons.append(obs["prior_gate"])
            kls.append(obs["kl"])
            dyn_kls.append(obs["dyn_kl"])
            rep_kls.append(obs["rep_kl"])
            g_aligns.append(obs["g_align"])

        return {
            "recons": torch.stack(recons, dim=1),
            "prior_recons": torch.stack(prior_recons, dim=1),
            "low_recons": torch.stack(low_recons, dim=1),
            "detail_recons": torch.stack(detail_recons, dim=1),
            "gate_recons": torch.stack(gate_recons, dim=1),
            "prior_low_recons": torch.stack(prior_low_recons, dim=1),
            "prior_detail_recons": torch.stack(prior_detail_recons, dim=1),
            "prior_gate_recons": torch.stack(prior_gate_recons, dim=1),
            "kl": torch.stack(kls).mean(),
            "dyn_kl": torch.stack(dyn_kls).mean(),
            "rep_kl": torch.stack(rep_kls).mean(),
            "g_align": torch.stack(g_aligns).mean(),
        }
