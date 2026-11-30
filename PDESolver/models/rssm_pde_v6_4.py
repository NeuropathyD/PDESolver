import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fno import FNOBlock
from models.rssm_pde_v6 import AttentiveFrameEncoder, LatentFrameDecoder
from models.rssm_pde_v6_1 import LowFreqDetailGatedDecoder, lowpass_filter_2d
from models.world import ConvBlock


class FNOLatentDrift(nn.Module):
    """Deterministic FNO vector field g(z) used by the latent integrator."""

    def __init__(self, latent_channels: int, width: int, modes1: int, modes2: int, layers: int):
        super().__init__()
        self.input = nn.Conv2d(latent_channels, width, kernel_size=1)
        self.blocks = nn.ModuleList([FNOBlock(width, modes1, modes2) for _ in range(max(1, int(layers)))])
        self.output = nn.Sequential(
            ConvBlock(width, width),
            nn.Conv2d(width, latent_channels, kernel_size=3, padding=1),
        )

    def forward(self, z):
        x = self.input(z)
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx != len(self.blocks) - 1:
                x = F.gelu(x)
        return self.output(x)


class SingleBranchDecoder(nn.Module):
    """Plain decoder ablation with the same upsampling trunk and one output head."""

    def __init__(
        self,
        hidden_dim: int,
        latent_channels: int,
        decoder_dim: int,
        out_channels: int,
        spatial_size,
        lowpass_modes1: int,
        lowpass_modes2: int,
    ):
        super().__init__()
        self.decoder = LatentFrameDecoder(
            hidden_dim=hidden_dim,
            latent_channels=latent_channels,
            decoder_dim=decoder_dim,
            out_channels=out_channels,
            spatial_size=spatial_size,
        )
        self.lowpass_modes1 = int(lowpass_modes1)
        self.lowpass_modes2 = int(lowpass_modes2)

    def forward(self, h_t, z_t, return_parts: bool = False):
        recon = self.decoder(h_t, z_t)
        if not return_parts:
            return recon
        low = lowpass_filter_2d(recon, self.lowpass_modes1, self.lowpass_modes2)
        return {
            "recon": recon,
            "low": low,
            "detail": recon - low,
            "gate": torch.ones_like(recon),
        }


class RSSMPDEV64Model(nn.Module):
    """RSSM-PDE-v6.4: encoder latents for training, FNO/RK2 latents for rollout."""

    def __init__(
        self,
        field_channels: int = 1,
        hidden_dim: int = 32,
        latent_channels: int = 12,
        decoder_dim: int = 24,
        spatial_size=(128, 128),
        fno_modes: int = 8,
        fno_modes1: int = None,
        fno_modes2: int = None,
        fno_layers: int = 2,
        latent_integrator: str = "rk2",
        latent_dt: float = 1.0,
        latent_substeps: int = 1,
        attention_depth: int = 1,
        attention_heads: int = 4,
        lowpass_modes1: int = 8,
        lowpass_modes2: int = 8,
        detail_alpha: float = 1.0,
        gate_detail_init: float = 0.2,
        decoder_variant: str = "decoupled",
        **_ignored,
    ):
        super().__init__()
        self.field_channels = int(field_channels)
        self.hidden_dim = int(hidden_dim)
        self.latent_channels = int(latent_channels)
        self.decoder_dim = int(decoder_dim)
        self.spatial_size = tuple(spatial_size)
        self.latent_size = (
            max(1, (self.spatial_size[0] + 3) // 4),
            max(1, (self.spatial_size[1] + 3) // 4),
        )
        self.latent_integrator = str(latent_integrator).lower()
        if self.latent_integrator == "midpoint":
            self.latent_integrator = "rk2"
        if self.latent_integrator not in {"direct", "euler", "rk2", "rk4"}:
            raise ValueError("latent_integrator must be one of: direct, euler, rk2, midpoint, rk4.")
        self.latent_dt = float(latent_dt)
        if self.latent_dt <= 0.0:
            raise ValueError("latent_dt must be positive.")
        self.latent_substeps = int(latent_substeps)
        if self.latent_substeps < 1:
            raise ValueError("latent_substeps must be at least 1.")

        self.encoder = AttentiveFrameEncoder(
            in_channels=self.field_channels,
            hidden_dim=self.hidden_dim,
            spatial_size=self.spatial_size,
            latent_size=self.latent_size,
            attention_depth=attention_depth,
            attention_heads=attention_heads,
        )
        self.encoder_to_z = nn.Conv2d(self.hidden_dim, self.latent_channels, kernel_size=1)

        raw_modes1 = int(fno_modes if fno_modes1 is None else fno_modes1)
        raw_modes2 = int(fno_modes if fno_modes2 is None else fno_modes2)
        self.fno_modes1 = max(1, min(raw_modes1, self.latent_size[0]))
        self.fno_modes2 = max(1, min(raw_modes2, self.latent_size[1] // 2 + 1))
        self.prior_dynamics = FNOLatentDrift(
            latent_channels=self.latent_channels,
            width=self.hidden_dim,
            modes1=self.fno_modes1,
            modes2=self.fno_modes2,
            layers=fno_layers,
        )
        self.decoder_variant = str(decoder_variant).lower()
        if self.decoder_variant == "decoupled":
            self.decoder = LowFreqDetailGatedDecoder(
                hidden_dim=0,
                latent_channels=self.latent_channels,
                decoder_dim=self.decoder_dim,
                out_channels=self.field_channels,
                spatial_size=self.spatial_size,
                lowpass_modes1=lowpass_modes1,
                lowpass_modes2=lowpass_modes2,
                detail_alpha=detail_alpha,
                gate_detail_init=gate_detail_init,
            )
        elif self.decoder_variant == "single_branch":
            self.decoder = SingleBranchDecoder(
                hidden_dim=0,
                latent_channels=self.latent_channels,
                decoder_dim=self.decoder_dim,
                out_channels=self.field_channels,
                spatial_size=self.spatial_size,
                lowpass_modes1=lowpass_modes1,
                lowpass_modes2=lowpass_modes2,
            )
        else:
            raise ValueError("decoder_variant must be one of: decoupled, single_branch.")

    def init_state(self, batch_size: int, device, dtype):
        h = torch.zeros(batch_size, 0, *self.latent_size, device=device, dtype=dtype)
        z = torch.zeros(batch_size, self.latent_channels, *self.latent_size, device=device, dtype=dtype)
        return h, z

    def condition_map(self, condition, batch_size: int, device, dtype):
        del condition, batch_size, device, dtype
        return None

    @staticmethod
    def _empty_h_like(z):
        return z.new_zeros(z.size(0), 0, z.size(2), z.size(3))

    def encode_z(self, x_t):
        return self.encoder_to_z(self.encoder(x_t))

    def integrate_prior(self, z_prev):
        if self.latent_integrator == "direct":
            z = self.prior_dynamics(z_prev)
            return z, z
        z = z_prev
        sub_dt = self.latent_dt / float(self.latent_substeps)
        drift = None
        for _ in range(self.latent_substeps):
            k1 = self.prior_dynamics(z)
            if self.latent_integrator == "euler":
                drift = k1
                z = z + sub_dt * drift
            elif self.latent_integrator == "rk2":
                z_mid = z + 0.5 * sub_dt * k1
                drift = self.prior_dynamics(z_mid)
                z = z + sub_dt * drift
            else:
                k2 = self.prior_dynamics(z + 0.5 * sub_dt * k1)
                k3 = self.prior_dynamics(z + 0.5 * sub_dt * k2)
                k4 = self.prior_dynamics(z + sub_dt * k3)
                drift = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
                z = z + sub_dt * drift
        return z, drift

    def decode_parts(self, z):
        return self.decoder(self._empty_h_like(z), z, return_parts=True)

    def observe_step(self, x_t, h_prev, z_prev, condition_context=None, deterministic: bool = True):
        del h_prev, condition_context, deterministic
        z_prior, g_prior = self.integrate_prior(z_prev)
        z_post = self.encode_z(x_t)
        post_decoded = self.decode_parts(z_post)
        prior_decoded = self.decode_parts(z_prior)
        return {
            "h": self._empty_h_like(z_post),
            "z": z_post,
            "z_post": z_post,
            "z_prior": z_prior,
            "g_prior": g_prior,
            "recon": post_decoded["recon"],
            "low": post_decoded["low"],
            "detail": post_decoded["detail"],
            "gate": post_decoded["gate"],
            "prior_recon": prior_decoded["recon"],
            "prior_low": prior_decoded["low"],
            "prior_detail": prior_decoded["detail"],
            "prior_gate": prior_decoded["gate"],
        }

    def prior_step(self, h_prev, z_prev, condition_context=None, deterministic: bool = True):
        del h_prev, condition_context, deterministic
        z_t, g_prior = self.integrate_prior(z_prev)
        decoded = self.decode_parts(z_t)
        return {
            "h": self._empty_h_like(z_t),
            "z": z_t,
            "recon": decoded["recon"],
            "low": decoded["low"],
            "detail": decoded["detail"],
            "gate": decoded["gate"],
            "g_prior": g_prior,
        }

    def forward_reconstruction(self, frames, condition=None, deterministic_posterior: bool = True):
        del condition, deterministic_posterior
        if frames.dim() != 5:
            raise ValueError(f"Expected frames with shape (B,T,C,H,W), got {tuple(frames.shape)}")

        _, z_prev = self.init_state(frames.size(0), frames.device, frames.dtype)
        recons, prior_recons = [], []
        low_recons, detail_recons, gate_recons = [], [], []
        prior_low_recons, prior_detail_recons, prior_gate_recons = [], [], []
        z_posts, z_priors, g_priors = [], [], []

        for step in range(frames.size(1)):
            obs = self.observe_step(frames[:, step], None, z_prev)
            z_post = obs["z_post"]
            recons.append(obs["recon"])
            prior_recons.append(obs["prior_recon"])
            low_recons.append(obs["low"])
            detail_recons.append(obs["detail"])
            gate_recons.append(obs["gate"])
            prior_low_recons.append(obs["prior_low"])
            prior_detail_recons.append(obs["prior_detail"])
            prior_gate_recons.append(obs["prior_gate"])
            z_posts.append(z_post)
            z_priors.append(obs["z_prior"])
            g_priors.append(obs["g_prior"])
            z_prev = z_post

        # Step zero has no observed z_{t-1}; exclude its zero-state prediction
        # from latent alignment while retaining it for diagnostic prior decoding.
        if len(z_posts) > 1:
            post_targets = torch.stack(z_posts[1:], dim=1)
            prior_preds = torch.stack(z_priors[1:], dim=1)
            dyn_align = F.mse_loss(prior_preds, post_targets.detach())
            rep_align = F.mse_loss(post_targets, prior_preds.detach())
        else:
            zero = z_posts[0].new_zeros(())
            dyn_align = zero
            rep_align = zero

        return {
            "recons": torch.stack(recons, dim=1),
            "prior_recons": torch.stack(prior_recons, dim=1),
            "low_recons": torch.stack(low_recons, dim=1),
            "detail_recons": torch.stack(detail_recons, dim=1),
            "gate_recons": torch.stack(gate_recons, dim=1),
            "prior_low_recons": torch.stack(prior_low_recons, dim=1),
            "prior_detail_recons": torch.stack(prior_detail_recons, dim=1),
            "prior_gate_recons": torch.stack(prior_gate_recons, dim=1),
            "z_posts": torch.stack(z_posts, dim=1),
            "z_priors": torch.stack(z_priors, dim=1),
            "g_priors": torch.stack(g_priors, dim=1),
            "dyn_align": dyn_align,
            "rep_align": rep_align,
            "latent_align": dyn_align + rep_align,
        }
