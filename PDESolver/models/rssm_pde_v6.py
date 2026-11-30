import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fno import FNOBlock
from models.rssm_pde import GaussianHead
from models.rssm_pde_shared import kl_normal, sample_gaussian
from models.world import ConvBlock, ConvGRUCell2d, TransformerLocalBlock


class AttentiveFrameEncoder(nn.Module):
    """Hybrid CNN/ViT frame encoder with a local skip path."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        spatial_size,
        latent_size,
        attention_depth: int = 1,
        attention_heads: int = 4,
    ):
        super().__init__()
        self.spatial_size = tuple(spatial_size)
        self.latent_size = tuple(latent_size)
        stem_dim = max(8, hidden_dim // 2)
        self.stem1 = ConvBlock(in_channels + 2, stem_dim)
        self.stem2 = ConvBlock(stem_dim, stem_dim, stride=2)
        self.local_stem = ConvBlock(stem_dim, hidden_dim, stride=2)
        self.local_pool = nn.AdaptiveAvgPool2d(self.latent_size)
        self.patch_embed = nn.Sequential(
            nn.Conv2d(stem_dim, hidden_dim, kernel_size=4, stride=4),
            nn.GELU(),
        )
        self.attn_blocks = nn.ModuleList(
            [TransformerLocalBlock(hidden_dim, num_heads=attention_heads) for _ in range(attention_depth)]
        )
        self.refine = ConvBlock(hidden_dim * 2, hidden_dim)

    def _grid(self, batch_size: int, height: int, width: int, device, dtype):
        y = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype)
        x = torch.linspace(0.0, 1.0, steps=width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack([xx, yy], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, x_t):
        batch_size, _, height, width = x_t.shape
        grid = self._grid(batch_size, height, width, x_t.device, x_t.dtype)
        x = self.stem1(torch.cat([x_t, grid], dim=1))
        x_half = self.stem2(x)

        local = self.local_pool(self.local_stem(x_half))
        global_features = self.patch_embed(x_half)
        tokens = global_features.flatten(2).transpose(1, 2)
        for block in self.attn_blocks:
            tokens = block(tokens)
        global_features = tokens.transpose(1, 2).reshape(batch_size, global_features.size(1), *global_features.shape[-2:])
        global_features = F.interpolate(global_features, size=self.latent_size, mode="bilinear", align_corners=False)
        return self.refine(torch.cat([local, global_features], dim=1))


class FNOChangeGaussian(nn.Module):
    """Four-layer FNO dynamics head producing a Gaussian over latent change g."""

    def __init__(
        self,
        in_channels: int,
        width: int,
        latent_channels: int,
        modes1: int,
        modes2: int,
        layers: int,
        min_std: float,
    ):
        super().__init__()
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        self.input = nn.Conv2d(in_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList([FNOBlock(width, self.modes1, self.modes2) for _ in range(layers)])
        self.head = GaussianHead(width, latent_channels, min_std=min_std)

    def forward(self, x):
        x = self.input(x)
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx != len(self.blocks) - 1:
                x = F.gelu(x)
        return self.head(x)


class LatentFrameDecoder(nn.Module):
    """Decode current-frame reconstruction from h_t and z_t with local refinement."""

    def __init__(self, hidden_dim: int, latent_channels: int, decoder_dim: int, out_channels: int, spatial_size):
        super().__init__()
        self.spatial_size = tuple(spatial_size)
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
        self.final_refine = nn.Sequential(
            ConvBlock(final_dim + 2, final_dim),
            ConvBlock(final_dim, final_dim),
        )
        self.out = nn.Conv2d(final_dim, out_channels, kernel_size=3, padding=1)

    def _grid(self, batch_size: int, height: int, width: int, device, dtype):
        y = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype)
        x = torch.linspace(0.0, 1.0, steps=width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack([xx, yy], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, h_t, z_t):
        x = self.pre(torch.cat([h_t, z_t], dim=1))
        x = self.up2(self.up1(x))
        if x.shape[-2:] != self.spatial_size:
            x = F.interpolate(x, size=self.spatial_size, mode="bilinear", align_corners=False)
        grid = self._grid(x.size(0), x.size(2), x.size(3), x.device, x.dtype)
        x = self.final_refine(torch.cat([x, grid], dim=1))
        return self.out(x)


class RSSMPDEV6Model(nn.Module):
    """RSSM-PDE-v6: FNO Gaussian dynamics over latent change g with current-frame recon."""

    def __init__(
        self,
        field_channels: int = 1,
        hidden_dim: int = 64,
        latent_channels: int = 24,
        decoder_dim: int = 48,
        spatial_size=(64, 64),
        fno_modes: int = 12,
        fno_modes1: int = None,
        fno_modes2: int = None,
        fno_layers: int = 4,
        condition_dim: int = 0,
        condition_channels: int = 0,
        min_std: float = 0.1,
        latent_integrator: str = "euler",
        latent_dt: float = 1.0,
        attention_depth: int = 1,
        attention_heads: int = 4,
    ):
        super().__init__()
        self.field_channels = int(field_channels)
        self.hidden_dim = int(hidden_dim)
        self.latent_channels = int(latent_channels)
        self.decoder_dim = int(decoder_dim)
        self.spatial_size = tuple(spatial_size)
        self.latent_size = (max(1, (self.spatial_size[0] + 3) // 4), max(1, (self.spatial_size[1] + 3) // 4))
        self.condition_dim = int(condition_dim)
        self.condition_channels = int(condition_channels) if self.condition_dim > 0 else 0
        self.latent_integrator = str(latent_integrator).lower()
        if self.latent_integrator == "midpoint":
            self.latent_integrator = "rk2"
        if self.latent_integrator not in {"euler", "rk2"}:
            raise ValueError("latent_integrator must be one of: euler, rk2, midpoint.")
        self.latent_dt = float(latent_dt)
        if self.latent_dt <= 0.0:
            raise ValueError("latent_dt must be positive.")

        self.encoder = AttentiveFrameEncoder(
            in_channels=self.field_channels,
            hidden_dim=self.hidden_dim,
            spatial_size=self.spatial_size,
            latent_size=self.latent_size,
            attention_depth=attention_depth,
            attention_heads=attention_heads,
        )
        self.transition = ConvGRUCell2d(self.latent_channels + self.condition_channels, self.hidden_dim)
        if self.condition_channels > 0:
            self.condition_encoder = nn.Sequential(
                nn.Linear(self.condition_dim, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, self.condition_channels),
            )
        else:
            self.condition_encoder = None

        raw_modes1 = int(fno_modes if fno_modes1 is None else fno_modes1)
        raw_modes2 = int(fno_modes if fno_modes2 is None else fno_modes2)
        modes1 = max(1, min(raw_modes1, self.latent_size[0]))
        modes2 = max(1, min(raw_modes2, self.latent_size[1] // 2 + 1))
        self.fno_modes1 = modes1
        self.fno_modes2 = modes2
        layers = max(1, int(fno_layers))
        self.posterior_dynamics = FNOChangeGaussian(
            in_channels=self.hidden_dim * 2 + self.condition_channels,
            width=self.hidden_dim,
            latent_channels=self.latent_channels,
            modes1=modes1,
            modes2=modes2,
            layers=layers,
            min_std=min_std,
        )
        self.prior_dynamics = FNOChangeGaussian(
            in_channels=self.hidden_dim + self.condition_channels,
            width=self.hidden_dim,
            latent_channels=self.latent_channels,
            modes1=modes1,
            modes2=modes2,
            layers=layers,
            min_std=min_std,
        )
        self.decoder = LatentFrameDecoder(
            hidden_dim=self.hidden_dim,
            latent_channels=self.latent_channels,
            decoder_dim=self.decoder_dim,
            out_channels=self.field_channels,
            spatial_size=self.spatial_size,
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

    def _transition(self, h_prev, z_prev, c_map=None):
        transition_input = z_prev if self.condition_channels == 0 else torch.cat([z_prev, c_map], dim=1)
        return self.transition(transition_input, h_prev)

    def _prior_dist(self, h_t, c_map=None):
        x = h_t if self.condition_channels == 0 else torch.cat([h_t, c_map], dim=1)
        return self.prior_dynamics(x)

    def _posterior_dist(self, e_t, h_t, c_map=None):
        x = torch.cat([e_t, h_t], dim=1)
        if self.condition_channels > 0:
            x = torch.cat([x, c_map], dim=1)
        return self.posterior_dynamics(x)

    def _sample_drift(self, dist_fn, deterministic: bool):
        mean, std = dist_fn()
        drift = sample_gaussian(mean, std, deterministic=deterministic)
        return drift, mean, std

    def _integrate_drift(self, h_prev, z_prev, c_map, dist_builder, deterministic: bool):
        h_start = self._transition(h_prev, z_prev, c_map)
        k1, mean1, std1 = self._sample_drift(lambda: dist_builder(h_start), deterministic)
        if self.latent_integrator == "euler":
            return {
                "h": h_start,
                "z": z_prev + self.latent_dt * k1,
                "drift": k1,
                "mean": mean1,
                "std": std1,
            }

        z_mid = z_prev + 0.5 * self.latent_dt * k1
        h_mid = self._transition(h_prev, z_mid, c_map)
        k2, mean2, std2 = self._sample_drift(lambda: dist_builder(h_mid), deterministic)
        return {
            "h": h_start,
            "z": z_prev + self.latent_dt * k2,
            "drift": k2,
            "mean": mean2,
            "std": std2,
        }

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
        recon = self.decoder(h_t, z_t)
        prior_recon = self.decoder(h_t, z_prior)
        return {
            "h": h_t,
            "z": z_t,
            "g_prior": prior["mean"],
            "g_post": post["mean"],
            "recon": recon,
            "prior_recon": prior_recon,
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
        recon = self.decoder(h_t, z_t)
        return {"h": h_t, "z": z_t, "recon": recon, "g_prior": prior["mean"]}

    def forward_reconstruction(self, frames, condition=None, deterministic_posterior: bool = False):
        if frames.dim() != 5:
            raise ValueError(f"Expected frames with shape (B,T,C,H,W), got {tuple(frames.shape)}")
        batch_size = frames.size(0)
        h, z = self.init_state(batch_size, frames.device, frames.dtype)
        c_map = self.condition_map(condition, batch_size, frames.device, frames.dtype)

        recons, prior_recons = [], []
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
            kls.append(obs["kl"])
            dyn_kls.append(obs["dyn_kl"])
            rep_kls.append(obs["rep_kl"])
            g_aligns.append(obs["g_align"])

        return {
            "recons": torch.stack(recons, dim=1),
            "prior_recons": torch.stack(prior_recons, dim=1),
            "kl": torch.stack(kls).mean(),
            "dyn_kl": torch.stack(dyn_kls).mean(),
            "rep_kl": torch.stack(rep_kls).mean(),
            "g_align": torch.stack(g_aligns).mean(),
        }
