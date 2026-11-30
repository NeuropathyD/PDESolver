import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rssm_pde import GaussianHead
from models.world import ConvBlock, ConvGRUCell2d, SpatialDecoder


class RSSMPDEV0Encoder(nn.Module):
    """Plain convolutional observation encoder for RSSM-PDE-v0.

    This intentionally avoids the FNO and wavelet branches used by v1.
    """

    def __init__(self, field_channels: int, hidden_dim: int, spatial_size, latent_size):
        super().__init__()
        self.spatial_size = tuple(spatial_size)
        self.latent_size = tuple(latent_size)
        self.encoder = nn.Sequential(
            ConvBlock(field_channels, hidden_dim // 2),
            ConvBlock(hidden_dim // 2, hidden_dim // 2, stride=2),
            ConvBlock(hidden_dim // 2, hidden_dim, stride=2),
            ConvBlock(hidden_dim, hidden_dim),
        )
        self.pool = nn.AdaptiveAvgPool2d(self.latent_size)
        self.mixer = ConvBlock(hidden_dim, hidden_dim)

    def forward(self, x):
        return self.mixer(self.pool(self.encoder(x)))


class RSSMPDEV0Model(nn.Module):
    """RSSM-PDE-v0: posterior reconstruction + KL, prior rollout reconstruction.

    Training observes each frame with the posterior and optimizes only current
    reconstruction plus KL to the prior. Rollout uses the prior state only and
    decodes the prior latent directly to a field frame.
    """

    def __init__(
        self,
        field_channels: int = 1,
        hidden_dim: int = 96,
        latent_channels: int = 32,
        decoder_dim: int = 64,
        spatial_size=(128, 128),
        condition_dim: int = 0,
        condition_channels: int = 0,
        min_std: float = 0.1,
    ):
        super().__init__()
        self.field_channels = field_channels
        self.hidden_dim = hidden_dim
        self.latent_channels = latent_channels
        self.decoder_dim = decoder_dim
        self.spatial_size = tuple(spatial_size)
        self.latent_size = (max(1, self.spatial_size[0] // 4), max(1, self.spatial_size[1] // 4))
        self.condition_dim = condition_dim
        self.condition_channels = condition_channels if condition_dim > 0 else 0

        self.encoder = RSSMPDEV0Encoder(
            field_channels=field_channels,
            hidden_dim=hidden_dim,
            spatial_size=self.spatial_size,
            latent_size=self.latent_size,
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
        self.recon_decoder = SpatialDecoder(
            latent_channels=hidden_dim + latent_channels,
            base_channels=decoder_dim,
            out_channels=field_channels,
        )

    def init_state(self, batch_size: int, device, dtype):
        h = torch.zeros(batch_size, self.hidden_dim, *self.latent_size, device=device, dtype=dtype)
        z = torch.zeros(batch_size, self.latent_channels, *self.latent_size, device=device, dtype=dtype)
        return h, z

    def condition_map(self, condition, batch_size: int, device, dtype):
        if self.condition_channels == 0:
            return None
        if condition is None:
            encoded = torch.zeros(batch_size, self.condition_channels, device=device, dtype=dtype)
        else:
            encoded = self.condition_encoder(condition.to(device=device, dtype=dtype))
        return encoded[:, :, None, None].expand(batch_size, self.condition_channels, *self.latent_size)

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

    def _decode_state(self, h, z):
        x = self.recon_decoder(torch.cat([h, z], dim=1))
        if x.shape[-2:] != self.spatial_size:
            x = F.interpolate(x, size=self.spatial_size, mode="bilinear", align_corners=False)
        return x

    def transition_step(self, h_prev, z_prev, c_map):
        if c_map is None:
            transition_input = z_prev
        else:
            transition_input = torch.cat([z_prev, c_map], dim=1)
        return self.transition(transition_input, h_prev)

    def observe_step(self, x_t, h_prev, z_prev, c_map, deterministic: bool = False):
        h_t = self.transition_step(h_prev, z_prev, c_map)
        prior_mean, prior_std = self.prior(h_t)
        e_t = self.encoder(x_t)
        post_mean, post_std = self.posterior(torch.cat([h_t, e_t], dim=1))
        z_t = self.sample(post_mean, post_std, deterministic=deterministic)
        x_hat_t = self._decode_state(h_t, z_t)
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

    def prior_reconstruct_next(self, h_t, z_t, c_map, deterministic: bool = True):
        h_next = self.transition_step(h_t, z_t, c_map)
        prior_mean, prior_std = self.prior(h_next)
        z_next = self.sample(prior_mean, prior_std, deterministic=deterministic)
        x_hat_next = self._decode_state(h_next, z_next)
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

        for step in range(context_frames.size(1)):
            obs = self.observe_step(context_frames[:, step], h, z, c_map, deterministic=True)
            h, z = obs["h"], obs["z"]

        preds = []
        for _ in range(pred_steps):
            pred = self.prior_reconstruct_next(h, z, c_map, deterministic=True)
            h, z = pred["h"], pred["z"]
            preds.append(pred["x_pred"])
        return torch.stack(preds, dim=1)
