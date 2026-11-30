"""Shared spatial RSSM building blocks used by the maintained model versions."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rssm_pde import GaussianHead
from models.rssm_pde_v2 import TwoSidedModePacker
from models.world import ConvBlock, ConvGRUCell2d


def sample_gaussian(mean, std, deterministic: bool = False):
    if deterministic:
        return mean
    return mean + std * torch.randn_like(std)


def kl_normal(mean_q, std_q, mean_p, std_p, reduce: bool = True):
    var_q = std_q.pow(2)
    var_p = std_p.pow(2)
    kl = torch.log(std_p / std_q) + (var_q + (mean_q - mean_p).pow(2)) / (2.0 * var_p) - 0.5
    return kl.mean() if reduce else kl


class HaarWaveletObserver(nn.Module):
    """Expose one-level Haar coefficients for a lifted spatial field."""

    @staticmethod
    def _pad_even(x):
        height, width = x.shape[-2:]
        pad_h = height % 2
        pad_w = width % 2
        if pad_h == 0 and pad_w == 0:
            return x
        return F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

    @staticmethod
    def haar_step(x):
        x = HaarWaveletObserver._pad_even(x)
        even_even = x[:, :, 0::2, 0::2]
        even_odd = x[:, :, 0::2, 1::2]
        odd_even = x[:, :, 1::2, 0::2]
        odd_odd = x[:, :, 1::2, 1::2]
        ll = (even_even + even_odd + odd_even + odd_odd) * 0.5
        lh = (even_even - even_odd + odd_even - odd_odd) * 0.5
        hl = (even_even + even_odd - odd_even - odd_odd) * 0.5
        hh = (even_even - even_odd - odd_even + odd_odd) * 0.5
        return ll, lh, hl, hh


class HaarWaveletDecoder(nn.Module):
    """Decode a spatial latent state through a one-level inverse Haar transform."""

    def __init__(self, hidden_dim, latent_channels, width, out_channels, spatial_size):
        super().__init__()
        self.width = width
        self.spatial_size = tuple(spatial_size)
        state_channels = hidden_dim + latent_channels
        self.coeff_decoder = nn.Sequential(
            ConvBlock(state_channels, hidden_dim),
            nn.Conv2d(hidden_dim, width * 4, kernel_size=1),
        )
        self.project = nn.Sequential(
            ConvBlock(width, width),
            nn.Conv2d(width, out_channels, kernel_size=3, padding=1),
        )

    @staticmethod
    def inverse_haar(ll, lh, hl, hh, output_size):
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

    def forward(self, h, z):
        coeffs = self.coeff_decoder(torch.cat([h, z], dim=1))
        ll, lh, hl, hh = torch.chunk(coeffs, 4, dim=1)
        features = self.inverse_haar(ll, lh, hl, hh, self.spatial_size)
        return self.project(features)


class ConditionalCoordinateLift(nn.Module):
    """Lift fields with coordinates and an optional spatial condition map."""

    def __init__(self, field_channels: int, condition_map_channels: int, width: int):
        super().__init__()
        self.condition_map_channels = int(condition_map_channels)
        self.net = nn.Sequential(
            nn.Conv2d(field_channels + 2 + self.condition_map_channels, width, kernel_size=1),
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

    def forward(self, fields, spatial_condition=None):
        batch_size, _, height, width = fields.shape
        grid = self._grid(batch_size, height, width, fields.device, fields.dtype)
        inputs = [fields, grid]
        if self.condition_map_channels > 0:
            if spatial_condition is None:
                spatial_condition = fields.new_zeros(batch_size, self.condition_map_channels, height, width)
            else:
                spatial_condition = spatial_condition.to(device=fields.device, dtype=fields.dtype)
                if spatial_condition.shape[-2:] != (height, width):
                    spatial_condition = F.interpolate(
                        spatial_condition,
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    )
                if spatial_condition.size(1) != self.condition_map_channels:
                    raise ValueError(
                        f"Expected {self.condition_map_channels} condition-map channels, "
                        f"got {spatial_condition.size(1)}."
                    )
            inputs.append(spatial_condition)
        return self.net(torch.cat(inputs, dim=1))


class ConditionalHaarWaveletObserver(nn.Module):
    def __init__(self, field_channels: int, condition_map_channels: int, width: int):
        super().__init__()
        self.lift = ConditionalCoordinateLift(field_channels, condition_map_channels, width)

    def forward(self, fields, spatial_condition=None):
        lifted = self.lift(fields, spatial_condition=spatial_condition)
        return torch.cat(HaarWaveletObserver.haar_step(lifted), dim=1)


class ConditionalBranchRSSM(nn.Module):
    """Spatial RSSM branch conditioned in its transition and Gaussian heads."""

    def __init__(self, obs_channels, hidden_dim, latent_channels, condition_channels=0, min_std=0.1):
        super().__init__()
        self.condition_channels = int(condition_channels)
        self.obs_encoder = nn.Sequential(
            nn.Conv2d(obs_channels, hidden_dim, kernel_size=1),
            nn.GELU(),
            ConvBlock(hidden_dim, hidden_dim),
        )
        self.transition = ConvGRUCell2d(
            input_channels=latent_channels + self.condition_channels,
            hidden_channels=hidden_dim,
        )
        self.prior = GaussianHead(hidden_dim + self.condition_channels, latent_channels, min_std=min_std)
        self.posterior = GaussianHead(hidden_dim * 2 + self.condition_channels, latent_channels, min_std=min_std)

    def _with_condition(self, x, c_map=None):
        if self.condition_channels == 0:
            return x
        if c_map is None:
            c_map = x.new_zeros(x.size(0), self.condition_channels, x.size(2), x.size(3))
        return torch.cat([x, c_map], dim=1)

    def transition_step(self, h_prev, z_prev, c_map=None):
        if self.condition_channels == 0:
            transition_input = z_prev
        else:
            if c_map is None:
                c_map = z_prev.new_zeros(
                    z_prev.size(0), self.condition_channels, z_prev.size(2), z_prev.size(3)
                )
            transition_input = torch.cat([z_prev, c_map], dim=1)
        return self.transition(transition_input, h_prev)

    def observe_step(self, obs, h_prev, z_prev, c_map=None, deterministic: bool = False):
        h_t = self.transition_step(h_prev, z_prev, c_map)
        prior_mean, prior_std = self.prior(self._with_condition(h_t, c_map))
        obs_embed = self.obs_encoder(obs)
        post_input = torch.cat([h_t, obs_embed], dim=1)
        post_mean, post_std = self.posterior(self._with_condition(post_input, c_map))
        z_t = sample_gaussian(post_mean, post_std, deterministic=deterministic)
        return {
            "h": h_t,
            "z": z_t,
            "z_prior": prior_mean,
            "z_post": post_mean,
            "z_align": (prior_mean - post_mean.detach()).pow(2).mean(),
            "kl": kl_normal(post_mean, post_std, prior_mean, prior_std),
            "dyn_kl": kl_normal(post_mean.detach(), post_std.detach(), prior_mean, prior_std),
            "rep_kl": kl_normal(post_mean, post_std, prior_mean.detach(), prior_std.detach()),
        }

    def prior_step(self, h_prev, z_prev, c_map=None, deterministic: bool = True):
        h_t = self.transition_step(h_prev, z_prev, c_map)
        prior_mean, prior_std = self.prior(self._with_condition(h_t, c_map))
        z_t = sample_gaussian(prior_mean, prior_std, deterministic=deterministic)
        return {"h": h_t, "z": z_t}


class ConditionalFourierJointObserver(nn.Module):
    def __init__(self, field_channels, condition_map_channels, width, modes1, modes2):
        super().__init__()
        self.lift = ConditionalCoordinateLift(field_channels, condition_map_channels, width)
        self.packer = TwoSidedModePacker(modes1, modes2)

    def forward(self, fields, spatial_condition=None):
        lifted = self.lift(fields, spatial_condition=spatial_condition)
        return self.packer.pack(lifted)


class FourierJointLowModeDecoder(nn.Module):
    def __init__(self, hidden_dim, latent_channels, width, out_channels, spatial_size, modes1, modes2):
        super().__init__()
        self.width = width
        self.spatial_size = tuple(spatial_size)
        self.packer = TwoSidedModePacker(modes1, modes2)
        state_channels = hidden_dim + latent_channels
        self.coeff_decoder = nn.Sequential(
            ConvBlock(state_channels, hidden_dim),
            nn.Conv2d(hidden_dim, width * 4, kernel_size=1),
        )
        self.project = nn.Sequential(
            ConvBlock(width, width),
            nn.Conv2d(width, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, h, z):
        coeffs = self.coeff_decoder(torch.cat([h, z], dim=1))
        features = self.packer.unpack(coeffs, self.width, self.spatial_size)
        return self.project(features)
