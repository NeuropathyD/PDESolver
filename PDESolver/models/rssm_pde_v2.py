import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rssm_pde import GaussianHead
from models.world import ConvBlock, ConvGRUCell2d


class CoordinateLift(nn.Module):
    """Lift physical fields to operator features with explicit grid coordinates."""

    def __init__(self, field_channels: int, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(field_channels + 2, width, kernel_size=1),
            nn.GELU(),
            ConvBlock(width, width),
        )

    @staticmethod
    def _grid(batch_size: int, height: int, width: int, device, dtype):
        y = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype)
        x = torch.linspace(0.0, 1.0, steps=width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack([xx, yy], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, fields):
        batch_size, _, height, width = fields.shape
        grid = self._grid(batch_size, height, width, fields.device, fields.dtype)
        return self.net(torch.cat([fields, grid], dim=1))


class TwoSidedModePacker:
    """Pack low positive/negative rFFT modes into real-valued feature maps."""

    def __init__(self, modes1: int, modes2: int):
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)

    def clamp_modes(self, height: int, width: int):
        modes1 = max(1, min(self.modes1, height // 2 if height > 1 else 1))
        modes2 = max(1, min(self.modes2, width // 2 + 1))
        return modes1, modes2

    def pack(self, x):
        batch_size, channels, height, width = x.shape
        modes1, modes2 = self.clamp_modes(height, width)
        x_ft = torch.fft.rfft2(x, norm="ortho")
        pos = x_ft[:, :, :modes1, :modes2]
        neg = x_ft[:, :, -modes1:, :modes2]
        return torch.cat([pos.real, pos.imag, neg.real, neg.imag], dim=1)

    def unpack(self, coeffs, channels: int, spatial_size):
        height, width = int(spatial_size[0]), int(spatial_size[1])
        modes1, modes2 = self.clamp_modes(height, width)
        expected_channels = channels * 4
        if coeffs.size(1) != expected_channels:
            raise ValueError(f"Expected {expected_channels} packed channels, got {coeffs.size(1)}.")
        pos_real, pos_imag, neg_real, neg_imag = torch.chunk(coeffs, 4, dim=1)
        out_ft = coeffs.new_zeros(
            coeffs.size(0),
            channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
        )
        out_ft[:, :, :modes1, :modes2] = torch.complex(pos_real, pos_imag)
        out_ft[:, :, -modes1:, :modes2] = torch.complex(neg_real, neg_imag)
        return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")


class FrequencyObservationEncoder(nn.Module):
    """Lift x, FFT it, and embed selected two-sided modes for the posterior."""

    def __init__(self, field_channels: int, width: int, hidden_dim: int, modes1: int, modes2: int):
        super().__init__()
        self.lift = CoordinateLift(field_channels, width)
        self.packer = TwoSidedModePacker(modes1, modes2)
        self.proj = nn.Sequential(
            nn.Conv2d(width * 4, hidden_dim, kernel_size=1),
            nn.GELU(),
            ConvBlock(hidden_dim, hidden_dim),
        )

    def forward(self, fields):
        lifted = self.lift(fields)
        coeffs = self.packer.pack(lifted)
        return self.proj(coeffs)


class FrequencyStateDecoder(nn.Module):
    """Decode frequency RSSM state through low modes and inverse FFT."""

    def __init__(
        self,
        state_channels: int,
        width: int,
        out_channels: int,
        spatial_size,
        modes1: int,
        modes2: int,
    ):
        super().__init__()
        self.width = width
        self.out_channels = out_channels
        self.spatial_size = tuple(spatial_size)
        self.packer = TwoSidedModePacker(modes1, modes2)
        self.coeff_head = nn.Sequential(
            ConvBlock(state_channels, state_channels),
            nn.Conv2d(state_channels, width * 4, kernel_size=1),
        )
        self.project = nn.Sequential(
            ConvBlock(width, width),
            nn.Conv2d(width, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, state):
        coeffs = self.coeff_head(state)
        features = self.packer.unpack(coeffs, self.width, self.spatial_size)
        return self.project(features)


class HaarWaveletResidualOperator(nn.Module):
    """Learn residual operators in Haar coefficient space and invert them."""

    def __init__(self, field_channels: int, width: int, out_channels: int, levels: int = 1):
        super().__init__()
        self.levels = max(1, int(levels))
        self.lift = CoordinateLift(field_channels, width)
        self.low_refine = ConvBlock(width, width)
        self.level_nets = nn.ModuleList(
            [
                nn.Sequential(
                    ConvBlock(width * 4, width * 2),
                    nn.Conv2d(width * 2, width * 4, kernel_size=3, padding=1),
                )
                for _ in range(self.levels)
            ]
        )
        self.project = nn.Sequential(
            ConvBlock(width, width),
            nn.Conv2d(width, out_channels, kernel_size=3, padding=1),
        )

    @staticmethod
    def _pad_even(x):
        height, width = x.shape[-2:]
        pad_h = height % 2
        pad_w = width % 2
        if pad_h == 0 and pad_w == 0:
            return x
        return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    @staticmethod
    def _haar_step(x):
        x = HaarWaveletResidualOperator._pad_even(x)
        even_even = x[:, :, 0::2, 0::2]
        even_odd = x[:, :, 0::2, 1::2]
        odd_even = x[:, :, 1::2, 0::2]
        odd_odd = x[:, :, 1::2, 1::2]
        ll = (even_even + even_odd + odd_even + odd_odd) * 0.5
        lh = (even_even - even_odd + odd_even - odd_odd) * 0.5
        hl = (even_even + even_odd - odd_even - odd_odd) * 0.5
        hh = (even_even - even_odd - odd_even + odd_odd) * 0.5
        return ll, lh, hl, hh

    @staticmethod
    def _inverse_haar(ll, lh, hl, hh, output_size):
        even_even = (ll + lh + hl + hh) * 0.5
        even_odd = (ll - lh + hl - hh) * 0.5
        odd_even = (ll + lh - hl - hh) * 0.5
        odd_odd = (ll - lh - hl + hh) * 0.5
        batch, channels, height, width = ll.shape
        x = ll.new_zeros(batch, channels, height * 2, width * 2)
        x[:, :, 0::2, 0::2] = even_even
        x[:, :, 0::2, 1::2] = even_odd
        x[:, :, 1::2, 0::2] = odd_even
        x[:, :, 1::2, 1::2] = odd_odd
        return x[:, :, : output_size[0], : output_size[1]]

    def forward(self, fields):
        target_size = fields.shape[-2:]
        current = self.lift(fields)
        details = []
        for level in range(self.levels):
            if min(current.shape[-2:]) < 2:
                break
            size = current.shape[-2:]
            ll, lh, hl, hh = self._haar_step(current)
            details.append((level, size, lh, hl, hh))
            current = ll

        current = self.low_refine(current)
        for level, size, lh, hl, hh in reversed(details):
            bands = self.level_nets[level](torch.cat([current, lh, hl, hh], dim=1))
            ll_new, lh_new, hl_new, hh_new = torch.chunk(bands, 4, dim=1)
            current = self._inverse_haar(ll_new, lh_new, hl_new, hh_new, size)

        if current.shape[-2:] != target_size:
            current = F.interpolate(current, size=target_size, mode="bilinear", align_corners=False)
        return self.project(current)


class SpectralWaveletFusion(nn.Module):
    """Gate Fourier-RSSM and wavelet residual operators into one field delta."""

    def __init__(self, field_channels: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(field_channels * 3, field_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            ConvBlock(field_channels * 4, max(16, field_channels * 4)),
            nn.Conv2d(max(16, field_channels * 4), field_channels, kernel_size=3, padding=1),
        )

    def forward(self, current, fourier_delta, wavelet_delta):
        gate = self.gate(torch.cat([current, fourier_delta, wavelet_delta], dim=1))
        fused = gate * fourier_delta + (1.0 - gate) * wavelet_delta
        correction = self.refine(torch.cat([current, fourier_delta, wavelet_delta, fused], dim=1))
        return fused + correction


class RSSMPDEV2Model(nn.Module):
    """RSSM-PDE-v2: Fourier-domain RSSM operator plus wavelet residual branch."""

    def __init__(
        self,
        field_channels: int = 1,
        hidden_dim: int = 96,
        latent_channels: int = 32,
        decoder_dim: int = 64,
        spatial_size=(128, 128),
        fno_modes: int = 12,
        fno_layers: int = 1,
        wavelet_levels: int = 1,
        condition_dim: int = 0,
        condition_channels: int = 0,
        min_std: float = 0.1,
    ):
        super().__init__()
        del fno_layers
        self.field_channels = field_channels
        self.hidden_dim = hidden_dim
        self.latent_channels = latent_channels
        self.decoder_dim = decoder_dim
        self.operator_width = decoder_dim
        self.spatial_size = tuple(spatial_size)
        self.modes1 = max(1, int(fno_modes))
        self.modes2 = max(1, int(fno_modes))
        self.freq_size = self._frequency_size()
        self.condition_dim = condition_dim
        self.condition_channels = condition_channels if condition_dim > 0 else 0

        self.freq_observer = FrequencyObservationEncoder(
            field_channels=field_channels,
            width=self.operator_width,
            hidden_dim=hidden_dim,
            modes1=self.modes1,
            modes2=self.modes2,
        )
        if self.condition_channels > 0:
            self.condition_encoder = nn.Sequential(
                nn.Linear(condition_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.condition_channels),
            )
        else:
            self.condition_encoder = None

        self.transition = ConvGRUCell2d(
            input_channels=latent_channels + self.condition_channels,
            hidden_channels=hidden_dim,
        )
        self.prior = GaussianHead(hidden_dim, latent_channels, min_std=min_std)
        self.posterior = GaussianHead(hidden_dim + hidden_dim, latent_channels, min_std=min_std)

        state_channels = hidden_dim + latent_channels
        self.recon_decoder = FrequencyStateDecoder(
            state_channels=state_channels,
            width=self.operator_width,
            out_channels=field_channels,
            spatial_size=self.spatial_size,
            modes1=self.modes1,
            modes2=self.modes2,
        )
        self.fourier_delta_decoder = FrequencyStateDecoder(
            state_channels=state_channels,
            width=self.operator_width,
            out_channels=field_channels,
            spatial_size=self.spatial_size,
            modes1=self.modes1,
            modes2=self.modes2,
        )
        self.wavelet_delta = HaarWaveletResidualOperator(
            field_channels=field_channels,
            width=self.operator_width,
            out_channels=field_channels,
            levels=wavelet_levels,
        )
        self.fusion = SpectralWaveletFusion(field_channels)

    def _frequency_size(self):
        height, width = self.spatial_size
        modes1 = max(1, min(self.modes1, height // 2 if height > 1 else 1))
        modes2 = max(1, min(self.modes2, width // 2 + 1))
        return modes1, modes2

    def init_state(self, batch_size: int, device, dtype):
        h = torch.zeros(batch_size, self.hidden_dim, *self.freq_size, device=device, dtype=dtype)
        z = torch.zeros(batch_size, self.latent_channels, *self.freq_size, device=device, dtype=dtype)
        return h, z

    def condition_map(self, condition, batch_size: int, device, dtype):
        if self.condition_channels == 0:
            return None
        if condition is None:
            encoded = torch.zeros(batch_size, self.condition_channels, device=device, dtype=dtype)
        else:
            encoded = self.condition_encoder(condition.to(device=device, dtype=dtype))
        return encoded[:, :, None, None].expand(batch_size, self.condition_channels, *self.freq_size)

    @staticmethod
    def sample(mean, std, deterministic: bool = False):
        if deterministic:
            return mean
        return mean + std * torch.randn_like(std)

    @staticmethod
    def kl_normal(mean_q, std_q, mean_p, std_p, reduce: bool = True):
        var_q = std_q.pow(2)
        var_p = std_p.pow(2)
        kl = torch.log(std_p / std_q) + (var_q + (mean_q - mean_p).pow(2)) / (2.0 * var_p) - 0.5
        return kl.mean() if reduce else kl

    def transition_step(self, h_prev, z_prev, c_map):
        if c_map is None:
            transition_input = z_prev
        else:
            transition_input = torch.cat([z_prev, c_map], dim=1)
        return self.transition(transition_input, h_prev)

    def _state(self, h, z):
        return torch.cat([h, z], dim=1)

    def _decode_reconstruction(self, h, z):
        return self.recon_decoder(self._state(h, z))

    def observe_step(self, x_t, h_prev, z_prev, c_map, deterministic: bool = False):
        h_t = self.transition_step(h_prev, z_prev, c_map)
        prior_mean, prior_std = self.prior(h_t)
        e_t = self.freq_observer(x_t)
        post_mean, post_std = self.posterior(torch.cat([h_t, e_t], dim=1))
        z_t = self.sample(post_mean, post_std, deterministic=deterministic)
        x_hat_t = self._decode_reconstruction(h_t, z_t)
        kl = self.kl_normal(post_mean, post_std, prior_mean, prior_std)
        dyn_kl = self.kl_normal(post_mean.detach(), post_std.detach(), prior_mean, prior_std)
        rep_kl = self.kl_normal(post_mean, post_std, prior_mean.detach(), prior_std.detach())
        return {
            "h": h_t,
            "z": z_t,
            "x_hat": x_hat_t,
            "kl": kl,
            "dyn_kl": dyn_kl,
            "rep_kl": rep_kl,
            "prior_mean": prior_mean,
            "prior_std": prior_std,
            "post_mean": post_mean,
            "post_std": post_std,
        }

    def prior_predict_next(self, x_t, h_t, z_t, c_map, deterministic: bool = True):
        h_next = self.transition_step(h_t, z_t, c_map)
        prior_mean, prior_std = self.prior(h_next)
        z_next = self.sample(prior_mean, prior_std, deterministic=deterministic)
        state = self._state(h_next, z_next)
        fourier_delta = self.fourier_delta_decoder(state)
        wavelet_delta = self.wavelet_delta(x_t)
        delta = self.fusion(x_t, fourier_delta, wavelet_delta)
        return {
            "h": h_next,
            "z": z_next,
            "delta": delta,
            "fourier_delta": fourier_delta,
            "wavelet_delta": wavelet_delta,
            "x_pred": x_t + delta,
            "prior_mean": prior_mean,
            "prior_std": prior_std,
        }

    def prior_reconstruct_next(self, h_t, z_t, c_map, deterministic: bool = True):
        h_next = self.transition_step(h_t, z_t, c_map)
        prior_mean, prior_std = self.prior(h_next)
        z_next = self.sample(prior_mean, prior_std, deterministic=deterministic)
        x_hat_next = self._decode_reconstruction(h_next, z_next)
        return {
            "h": h_next,
            "z": z_next,
            "x_pred": x_hat_next,
            "prior_mean": prior_mean,
            "prior_std": prior_std,
        }

    def forward_sequence(self, frames, condition=None, deterministic_posterior: bool = False):
        batch_size = frames.size(0)
        h, z = self.init_state(batch_size, frames.device, frames.dtype)
        c_map = self.condition_map(condition, batch_size, frames.device, frames.dtype)
        recons, kls, dyn_kls, rep_kls = [], [], [], []

        for step in range(frames.size(1)):
            obs = self.observe_step(frames[:, step], h, z, c_map, deterministic=deterministic_posterior)
            h, z = obs["h"], obs["z"]
            recons.append(obs["x_hat"])
            kls.append(obs["kl"])
            dyn_kls.append(obs["dyn_kl"])
            rep_kls.append(obs["rep_kl"])

        return {
            "recons": torch.stack(recons, dim=1),
            "kl": torch.stack(kls).mean(),
            "dyn_kl": torch.stack(dyn_kls).mean(),
            "rep_kl": torch.stack(rep_kls).mean(),
        }

    @torch.no_grad()
    def rollout(self, context_frames, pred_steps: int, condition=None):
        batch_size = context_frames.size(0)
        h, z = self.init_state(batch_size, context_frames.device, context_frames.dtype)
        c_map = self.condition_map(condition, batch_size, context_frames.device, context_frames.dtype)
        current = context_frames[:, 0]

        for step in range(context_frames.size(1)):
            obs = self.observe_step(context_frames[:, step], h, z, c_map, deterministic=True)
            h, z = obs["h"], obs["z"]
            current = context_frames[:, step]

        preds = []
        for _ in range(pred_steps):
            pred = self.prior_predict_next(current, h, z, c_map, deterministic=True)
            h, z = pred["h"], pred["z"]
            current = pred["x_pred"]
            preds.append(current)
        return torch.stack(preds, dim=1)
