import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fno import SpectralConv2d
from models.world import ConvBlock, ConvGRUCell2d, LocalTransolverBranch, SpatialDecoder
from physics_residuals import pde_residual_loss


class FNOFieldBranch(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        spatial_size=(64, 64),
        latent_size=(16, 16),
        modes: int = 6,
        n_layers: int = 2,
    ):
        super().__init__()
        self.spatial_size = spatial_size
        self.latent_size = latent_size
        layers = [SpectralConv2d(in_channels + 2, hidden_dim, modes, modes)]
        layers.extend([SpectralConv2d(hidden_dim, hidden_dim, modes, modes) for _ in range(max(0, n_layers - 1))])
        self.blocks = nn.ModuleList(layers)

    def _build_grid(self, batch_size: int, device, dtype):
        height, width = self.spatial_size
        grid_y = torch.linspace(0, 1, steps=height, device=device, dtype=dtype)
        grid_x = torch.linspace(0, 1, steps=width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, x_t):
        grid = self._build_grid(x_t.size(0), x_t.device, x_t.dtype)
        x = torch.cat([x_t, grid], dim=1)
        for block_idx, block in enumerate(self.blocks):
            x = F.gelu(block(x))
        return F.adaptive_avg_pool2d(x, self.latent_size)


class WorldV2StateEncoder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(hidden_dim * 3, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
        )

    def forward(self, local_features, fno_features, h_prev):
        return self.encoder(torch.cat([local_features, fno_features, h_prev], dim=1))


class ZeroLatentBranch(nn.Module):
    def __init__(self, hidden_dim: int, latent_size):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_size = latent_size

    def forward(self, x_t):
        return torch.zeros(
            x_t.size(0),
            self.hidden_dim,
            self.latent_size[0],
            self.latent_size[1],
            device=x_t.device,
            dtype=x_t.dtype,
        )


class HaarWaveletBranch(nn.Module):
    """Fixed Haar wavelet decomposition plus learnable convolutional fusion.

    The Haar transform itself has no learnable parameters and is fully
    differentiable because it is made of additions, subtractions, scaling, and
    strided slicing. The following conv blocks learn how to fuse the multi-scale
    LL/LH/HL/HH bands into the latent local feature map.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        spatial_size=(64, 64),
        latent_size=(16, 16),
        levels: int = 1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.spatial_size = spatial_size
        self.latent_size = latent_size
        self.levels = max(1, levels)
        wavelet_channels = in_channels * 4 * self.levels
        self.fusion = nn.Sequential(
            ConvBlock(wavelet_channels + 2, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
        )

    def _build_grid(self, batch_size: int, device, dtype):
        height, width = self.latent_size
        grid_y = torch.linspace(0, 1, steps=height, device=device, dtype=dtype)
        grid_x = torch.linspace(0, 1, steps=width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    @staticmethod
    def _haar_step(x):
        even_even = x[:, :, 0::2, 0::2]
        even_odd = x[:, :, 0::2, 1::2]
        odd_even = x[:, :, 1::2, 0::2]
        odd_odd = x[:, :, 1::2, 1::2]
        ll = (even_even + even_odd + odd_even + odd_odd) * 0.5
        lh = (even_even - even_odd + odd_even - odd_odd) * 0.5
        hl = (even_even + even_odd - odd_even - odd_odd) * 0.5
        hh = (even_even - even_odd - odd_even + odd_odd) * 0.5
        return ll, lh, hl, hh

    def forward(self, x_t):
        current = x_t
        features = []
        for _ in range(self.levels):
            height, width = current.shape[-2:]
            if height < 2 or width < 2:
                break
            if height % 2 != 0 or width % 2 != 0:
                current = current[:, :, : height - (height % 2), : width - (width % 2)]
            ll, lh, hl, hh = self._haar_step(current)
            bands = torch.cat([ll, lh, hl, hh], dim=1)
            features.append(F.interpolate(bands, size=self.latent_size, mode="bilinear", align_corners=False))
            current = ll

        if not features:
            features.append(F.adaptive_avg_pool2d(x_t, self.latent_size).repeat(1, 4, 1, 1))
        while len(features) < self.levels:
            features.append(torch.zeros_like(features[-1]))

        grid = self._build_grid(x_t.size(0), x_t.device, x_t.dtype)
        x = torch.cat(features + [grid], dim=1)
        return self.fusion(x)


def build_world_v2_local_branch(
    branch_type: str,
    field_channels: int,
    hidden_dim: int,
    spatial_size,
    latent_size,
    local_layers: int,
    local_heads: int,
):
    if branch_type == "transformer":
        return LocalTransolverBranch(
            in_channels=field_channels,
            hidden_dim=hidden_dim,
            spatial_size=spatial_size,
            latent_size=latent_size,
            depth=local_layers,
            num_heads=local_heads,
        )
    if branch_type == "wavelet":
        return HaarWaveletBranch(
            in_channels=field_channels,
            hidden_dim=hidden_dim,
            spatial_size=spatial_size,
            latent_size=latent_size,
            levels=local_layers,
        )
    raise ValueError(f"Unsupported WorldV2 local branch: {branch_type}")


class DeltaLatentEncoder(nn.Module):
    def __init__(self, field_channels: int, hidden_dim: int, spatial_size=(64, 64), latent_size=(16, 16)):
        super().__init__()
        self.spatial_size = spatial_size
        self.latent_size = latent_size
        self.encoder = nn.Sequential(
            ConvBlock(field_channels + 2, hidden_dim // 2),
            ConvBlock(hidden_dim // 2, hidden_dim // 2, stride=2),
            ConvBlock(hidden_dim // 2, hidden_dim, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(latent_size)
        self.mixer = nn.Sequential(
            ConvBlock(hidden_dim, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
        )

    def _build_grid(self, batch_size: int, device, dtype):
        height, width = self.spatial_size
        grid_y = torch.linspace(0, 1, steps=height, device=device, dtype=dtype)
        grid_x = torch.linspace(0, 1, steps=width, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, delta_x):
        grid = self._build_grid(delta_x.size(0), delta_x.device, delta_x.dtype)
        return self.mixer(self.pool(self.encoder(torch.cat([delta_x, grid], dim=1))))


class WorldV2Predictor(nn.Module):
    def __init__(self, hidden_dim: int, depth: int = 2):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers.append(ConvBlock(hidden_dim, hidden_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t):
        return self.net(z_t)


class WorldV2Model(nn.Module):
    """World v2 matching the sketched architecture.

    The predictor estimates the latent representation of Delta x_t. In the
    two-stage workflow, stage 1 trains latent alignment plus x_t
    reconstruction, then stage 2 freezes the latent encoders and trains a
    separate delta decoder.
    """

    def __init__(
        self,
        field_channels: int = 2,
        hidden_dim: int = 96,
        latent_dim: int = 64,
        spatial_size=(64, 64),
        fno_modes: int = 6,
        fno_layers: int = 2,
        local_layers: int = 1,
        local_heads: int = 2,
        predictor_depth: int = 2,
        share_decoder: bool = False,
        variant: str = "full",
        local_branch: str = "wavelet",
    ):
        super().__init__()
        if variant not in {"full", "no_fourier", "no_transformer", "no_recurrence"}:
            raise ValueError(f"Unsupported WorldV2 variant: {variant}")
        self.field_channels = field_channels
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.spatial_size = spatial_size
        self.latent_size = (spatial_size[0] // 4, spatial_size[1] // 4)
        self.share_decoder = share_decoder
        self.variant = variant
        self.local_branch_type = local_branch
        self.use_recurrence = variant != "no_recurrence"

        if variant == "no_transformer":
            self.transformer_branch = ZeroLatentBranch(hidden_dim=hidden_dim, latent_size=self.latent_size)
        else:
            self.transformer_branch = build_world_v2_local_branch(
                branch_type=local_branch,
                field_channels=field_channels,
                hidden_dim=hidden_dim,
                spatial_size=spatial_size,
                latent_size=self.latent_size,
                local_layers=local_layers,
                local_heads=local_heads,
            )
        if variant == "no_fourier":
            self.fno_branch = ZeroLatentBranch(hidden_dim=hidden_dim, latent_size=self.latent_size)
        else:
            self.fno_branch = FNOFieldBranch(
                in_channels=field_channels,
                hidden_dim=hidden_dim,
                spatial_size=spatial_size,
                latent_size=self.latent_size,
                modes=fno_modes,
                n_layers=fno_layers,
            )
        self.state_encoder = WorldV2StateEncoder(hidden_dim=hidden_dim)
        self.delta_encoder = DeltaLatentEncoder(
            field_channels=field_channels,
            hidden_dim=hidden_dim,
            spatial_size=spatial_size,
            latent_size=self.latent_size,
        )
        self.predictor = WorldV2Predictor(hidden_dim=hidden_dim, depth=predictor_depth)
        self.state_updater = ConvGRUCell2d(input_channels=hidden_dim, hidden_channels=hidden_dim)
        self.recon_decoder = SpatialDecoder(latent_channels=hidden_dim, base_channels=latent_dim, out_channels=field_channels)
        if share_decoder:
            self.delta_decoder = self.recon_decoder
        else:
            self.delta_decoder = SpatialDecoder(
                latent_channels=hidden_dim,
                base_channels=latent_dim,
                out_channels=field_channels,
            )

    def init_state(self, x_t):
        return torch.zeros(
            x_t.size(0),
            self.hidden_dim,
            self.latent_size[0],
            self.latent_size[1],
            device=x_t.device,
            dtype=x_t.dtype,
        )

    def forward(self, x_t, h_prev=None, target_x=None):
        if h_prev is None:
            h_prev = self.init_state(x_t)
        if not self.use_recurrence:
            h_prev = torch.zeros_like(h_prev)

        local_features = self.transformer_branch(x_t)
        fno_features = self.fno_branch(x_t)
        z_t = self.state_encoder(local_features, fno_features, h_prev)

        x_hat_t = self.recon_decoder(z_t)
        z_delta_pred = self.predictor(z_t)
        delta_pred_next = self.delta_decoder(z_delta_pred)
        x_pred_next = x_t + delta_pred_next
        h_next = self.state_updater(z_t, h_prev) if self.use_recurrence else torch.zeros_like(h_prev)

        payload = {
            "X_hat_t": x_hat_t,
            "X_pred_next": x_pred_next,
            "Delta_pred_next": delta_pred_next,
            "H_t": h_next,
            "Z_t": z_t,
            "Z_pred_next": z_delta_pred,
            "Z_next": h_next,
        }
        if target_x is not None:
            payload["Z_target_next"] = self.delta_encoder(target_x - x_t)
        return payload


class WorldV2DirectDeltaModel(nn.Module):
    """World v2 encoder with a direct Delta x prediction head.

    This ablation keeps the current-field transformer branch, pure Fourier
    branch, state encoder, recurrent state update, and reconstruction path. It
    removes the delta latent target and predicts the physical field increment
    directly from z_t.
    """

    def __init__(
        self,
        field_channels: int = 2,
        hidden_dim: int = 96,
        latent_dim: int = 64,
        spatial_size=(64, 64),
        fno_modes: int = 6,
        fno_layers: int = 2,
        local_layers: int = 1,
        local_heads: int = 2,
        predictor_depth: int = 2,
        variant: str = "full",
        local_branch: str = "wavelet",
        enable_hidden_delta_head: bool = False,
    ):
        super().__init__()
        if variant not in {"full", "no_fourier", "no_transformer", "no_recurrence"}:
            raise ValueError(f"Unsupported WorldV2DirectDelta variant: {variant}")
        self.field_channels = field_channels
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.spatial_size = spatial_size
        self.latent_size = (spatial_size[0] // 4, spatial_size[1] // 4)
        self.variant = variant
        self.local_branch_type = local_branch
        self.use_recurrence = variant != "no_recurrence"
        self.enable_hidden_delta_head = enable_hidden_delta_head

        if variant == "no_transformer":
            self.transformer_branch = ZeroLatentBranch(hidden_dim=hidden_dim, latent_size=self.latent_size)
        else:
            self.transformer_branch = build_world_v2_local_branch(
                branch_type=local_branch,
                field_channels=field_channels,
                hidden_dim=hidden_dim,
                spatial_size=spatial_size,
                latent_size=self.latent_size,
                local_layers=local_layers,
                local_heads=local_heads,
            )
        if variant == "no_fourier":
            self.fno_branch = ZeroLatentBranch(hidden_dim=hidden_dim, latent_size=self.latent_size)
        else:
            self.fno_branch = FNOFieldBranch(
                in_channels=field_channels,
                hidden_dim=hidden_dim,
                spatial_size=spatial_size,
                latent_size=self.latent_size,
                modes=fno_modes,
                n_layers=fno_layers,
            )
        self.state_encoder = WorldV2StateEncoder(hidden_dim=hidden_dim)
        self.predictor = WorldV2Predictor(hidden_dim=hidden_dim, depth=predictor_depth)
        self.state_updater = ConvGRUCell2d(input_channels=hidden_dim, hidden_channels=hidden_dim)
        self.recon_decoder = SpatialDecoder(latent_channels=hidden_dim, base_channels=latent_dim, out_channels=field_channels)
        self.delta_decoder = SpatialDecoder(latent_channels=hidden_dim, base_channels=latent_dim, out_channels=field_channels)
        if enable_hidden_delta_head:
            self.hidden_delta_decoder = SpatialDecoder(
                latent_channels=hidden_dim,
                base_channels=latent_dim,
                out_channels=field_channels,
            )
        else:
            self.hidden_delta_decoder = None

    def init_state(self, x_t):
        return torch.zeros(
            x_t.size(0),
            self.hidden_dim,
            self.latent_size[0],
            self.latent_size[1],
            device=x_t.device,
            dtype=x_t.dtype,
        )

    def forward(self, x_t, h_prev=None, target_x=None):
        if h_prev is None:
            h_prev = self.init_state(x_t)
        if not self.use_recurrence:
            h_prev = torch.zeros_like(h_prev)

        local_features = self.transformer_branch(x_t)
        fno_features = self.fno_branch(x_t)
        z_t = self.state_encoder(local_features, fno_features, h_prev)

        x_hat_t = self.recon_decoder(z_t)
        pred_features = self.predictor(z_t)
        delta_pred_next = self.delta_decoder(pred_features)
        x_pred_next = x_t + delta_pred_next
        h_next = self.state_updater(z_t, h_prev) if self.use_recurrence else torch.zeros_like(h_prev)
        h_delta_pred_next = (
            self.hidden_delta_decoder(h_next)
            if self.use_recurrence and self.hidden_delta_decoder is not None
            else None
        )

        payload = {
            "X_hat_t": x_hat_t,
            "X_pred_next": x_pred_next,
            "Delta_pred_next": delta_pred_next,
            "H_t": h_next,
            "Z_t": z_t,
            "Z_next": h_next,
        }
        if h_delta_pred_next is not None:
            payload["H_delta_pred_next"] = h_delta_pred_next
        return payload


class WorldV2RolloutLoss(nn.Module):
    def __init__(
        self,
        rollout_steps: int,
        decay: float = 0.7,
        recon_weight: float = 0.1,
        pred_weight: float = 1.0,
        latent_weight: float = 0.5,
        physics_config=None,
    ):
        super().__init__()
        if rollout_steps <= 0:
            raise ValueError("rollout_steps must be positive.")
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0, 1].")
        if recon_weight < 0.0 or pred_weight < 0.0 or latent_weight < 0.0:
            raise ValueError("WorldV2 loss weights must be non-negative.")
        weights = torch.tensor([decay ** step for step in range(rollout_steps)], dtype=torch.float32)
        self.register_buffer("step_weights", weights / weights.sum())
        self.recon_weight = recon_weight
        self.pred_weight = pred_weight
        self.latent_weight = latent_weight
        self.physics_config = dict(physics_config or {})
        self.latest_physics_loss = torch.zeros(())
        self.requires_target_frames = True
        self.loss_rollout_steps = rollout_steps

    def set_physics_config(self, config):
        self.physics_config = dict(config)

    def forward(self, preds, targets, recon_targets=None):
        steps = min(self.loss_rollout_steps, preds["preds"].size(1), targets.size(1))
        pred_fields = preds["preds"][:, :steps]
        targets = targets[:, :steps]
        weights = self.step_weights[:steps].to(device=pred_fields.device, dtype=pred_fields.dtype)
        weights = weights / weights.sum()

        pred_deltas = preds.get("delta_preds")
        if pred_deltas is not None:
            delta_targets = targets - preds["inputs"][:, :steps]
            pred_per_step = ((pred_deltas[:, :steps] - delta_targets) ** 2).mean(dim=(0, 2, 3, 4))
        else:
            pred_per_step = ((pred_fields - targets) ** 2).mean(dim=(0, 2, 3, 4))
        pred_loss = torch.sum(pred_per_step * weights)

        recon_loss = torch.zeros((), device=pred_fields.device)
        recons = preds.get("recons")
        if self.recon_weight > 0.0 and recons is not None:
            if recon_targets is None:
                raise ValueError("recon_targets is required when recon_weight > 0.")
            recon_per_step = ((recons[:, :steps] - recon_targets[:, :steps]) ** 2).mean(dim=(0, 2, 3, 4))
            recon_loss = torch.sum(recon_per_step * weights)

        latent_loss = torch.zeros((), device=pred_fields.device)
        pred_z = preds.get("z_pred_next")
        target_z = preds.get("z_target_next")
        if self.latent_weight > 0.0 and pred_z is not None and target_z is not None:
            latent_per_step = F.smooth_l1_loss(pred_z[:, :steps], target_z[:, :steps], reduction="none").mean(dim=(0, 2, 3, 4))
            latent_loss = torch.sum(latent_per_step * weights)

        physics_loss = torch.zeros((), device=pred_fields.device, dtype=pred_fields.dtype)
        if self.physics_config and self.physics_config.get("physics_loss", "none") != "none":
            physics_loss = pde_residual_loss(pred_fields, self.physics_config)
        self.latest_physics_loss = physics_loss.detach()

        loss = (
            self.pred_weight * pred_loss
            + self.recon_weight * recon_loss
            + self.latent_weight * latent_loss
            + self.physics_config.get("physics_weight", 0.0) * physics_loss
        )
        return loss, recon_loss, pred_loss, latent_loss
