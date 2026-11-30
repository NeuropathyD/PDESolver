import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fno import FNOBlock


def group_norm_for_channels(channels: int) -> nn.GroupNorm:
    target_groups = max(1, channels // 16)
    for groups in range(target_groups, 0, -1):
        if channels % groups == 0:
            return nn.GroupNorm(num_groups=groups, num_channels=channels)
    return nn.GroupNorm(num_groups=1, num_channels=channels)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            group_norm_for_channels(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            group_norm_for_channels(out_channels),
            nn.GELU(),
        )
        if in_channels != out_channels or stride != 1:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        return self.block(x) + self.skip(x)


class ConvGRUCell2d(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(input_channels + hidden_channels, 2 * hidden_channels, kernel_size=3, padding=1)
        self.candidate = nn.Conv2d(input_channels + hidden_channels, hidden_channels, kernel_size=3, padding=1)

    def forward(self, x, h_prev):
        combined = torch.cat([x, h_prev], dim=1)
        update_gate, reset_gate = torch.chunk(self.gates(combined), 2, dim=1)
        update_gate = torch.sigmoid(update_gate)
        reset_gate = torch.sigmoid(reset_gate)
        candidate = torch.tanh(self.candidate(torch.cat([x, reset_gate * h_prev], dim=1)))
        return (1.0 - update_gate) * h_prev + update_gate * candidate


class SpatialDecoder(nn.Module):
    def __init__(self, latent_channels: int, base_channels: int, out_channels: int):
        super().__init__()
        self.pre = nn.Sequential(
            ConvBlock(latent_channels, latent_channels),
            ConvBlock(latent_channels, latent_channels),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            ConvBlock(base_channels, base_channels),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(base_channels, base_channels // 2, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            ConvBlock(base_channels // 2, base_channels // 2),
        )
        self.out = nn.Conv2d(base_channels // 2, out_channels, kernel_size=3, padding=1)

    def forward(self, z):
        x = self.pre(z)
        x = self.up1(x)
        x = self.up2(x)
        return self.out(x)


class GlobalFNOBranch(nn.Module):
    def __init__(self, hidden_dim: int, modes1: int = 8, modes2: int = 8, n_layers: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList([FNOBlock(hidden_dim, modes1, modes2) for _ in range(n_layers)])

    def forward(self, h_prev):
        x = h_prev
        for block in self.blocks:
            x = block(x)
        return x


class TransformerLocalBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = residual + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class LocalTransolverBranch(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        spatial_size=(64, 64),
        latent_size=(16, 16),
        depth: int = 2,
        num_heads: int = 4,
    ):
        super().__init__()
        self.latent_size = latent_size
        self.spatial_size = spatial_size
        self.stem = nn.Sequential(
            ConvBlock(in_channels + 2, hidden_dim // 2),
            ConvBlock(hidden_dim // 2, hidden_dim // 2, stride=2),
            ConvBlock(hidden_dim // 2, hidden_dim, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(latent_size)
        self.blocks = nn.ModuleList([TransformerLocalBlock(hidden_dim, num_heads=num_heads) for _ in range(depth)])
        self.spatial_mixer = ConvBlock(hidden_dim, hidden_dim)

    def _build_grid(self, batch_size: int, device):
        height, width = self.spatial_size
        grid_y = torch.linspace(0, 1, steps=height, device=device)
        grid_x = torch.linspace(0, 1, steps=width, device=device)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, x_t):
        batch_size = x_t.size(0)
        grid = self._build_grid(batch_size, x_t.device)
        x = torch.cat([x_t, grid], dim=1)
        x = self.stem(x)
        x = self.pool(x)
        batch_size, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens)
        x = tokens.transpose(1, 2).reshape(batch_size, channels, height, width)
        return self.spatial_mixer(x)

#自己学习 h_global 和 x_local 怎么融合
class FusionEncoder(nn.Module):
    def __init__(self, hidden_dim: int, gate_bias: float = None):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.Sigmoid(),
        )
        if gate_bias is not None:
            nn.init.constant_(self.gate[2].bias, gate_bias)
        self.encoder = nn.Sequential(
            ConvBlock(hidden_dim * 3, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
        )

    def forward(self, h_global, x_local):
        gate = self.gate(torch.cat([h_global, x_local], dim=1))
        fused = gate * h_global + (1.0 - gate) * x_local
        return self.encoder(torch.cat([fused, h_global, x_local], dim=1))


class SingleBranchEncoder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(hidden_dim, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
        )

    def forward(self, features):
        return self.encoder(features)


class InputStateEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, spatial_size=(64, 64), latent_size=(16, 16)):
        super().__init__()
        self.spatial_size = spatial_size
        self.latent_size = latent_size
        self.encoder = nn.Sequential(
            ConvBlock(in_channels + 2, hidden_dim // 2),
            ConvBlock(hidden_dim // 2, hidden_dim // 2, stride=2),
            ConvBlock(hidden_dim // 2, hidden_dim, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(latent_size)
        self.mixer = ConvBlock(hidden_dim, hidden_dim)

    def _build_grid(self, batch_size: int, device):
        height, width = self.spatial_size
        grid_y = torch.linspace(0, 1, steps=height, device=device)
        grid_x = torch.linspace(0, 1, steps=width, device=device)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, x_t):
        batch_size = x_t.size(0)
        grid = self._build_grid(batch_size, x_t.device)
        x = torch.cat([x_t, grid], dim=1)
        return self.mixer(self.pool(self.encoder(x)))


class HybridWorldModel(nn.Module):
    def __init__(
        self,
        field_channels: int = 2,
        hidden_dim: int = 96,
        latent_dim: int = 64,
        spatial_size=(64, 64),
        global_modes: int = 6,
        global_layers: int = 2,
        local_layers: int = 1,
        local_heads: int = 2,
        share_decoder: bool = True,
        predictor: str = "zt_ht",
        variant: str = "full",
        fusion_gate_bias: float = None,
        input_correction_scale: float = 0.0,
    ):
        super().__init__()
        if predictor not in {"zt_ht", "zt_only"}:
            raise ValueError("predictor must be one of: zt_ht, zt_only.")
        if variant not in {"full", "local_only", "global_only"}:
            raise ValueError("variant must be one of: full, local_only, global_only.")
        if input_correction_scale < 0.0:
            raise ValueError("input_correction_scale must be non-negative.")

        self.field_channels = field_channels
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.spatial_size = spatial_size
        self.latent_size = (spatial_size[0] // 4, spatial_size[1] // 4)
        self.share_decoder = share_decoder
        self.predictor = predictor
        self.variant = variant
        self.fusion_gate_bias = fusion_gate_bias
        self.input_correction_scale = input_correction_scale

        self.global_branch = None
        if variant in {"full", "global_only"}:
            self.global_branch = GlobalFNOBranch(
                hidden_dim=hidden_dim,
                modes1=global_modes,
                modes2=global_modes,
                n_layers=global_layers,
            )

        self.local_branch = None
        if variant in {"full", "local_only"}:
            self.local_branch = LocalTransolverBranch(
                in_channels=field_channels,
                hidden_dim=hidden_dim,
                spatial_size=spatial_size,
                latent_size=self.latent_size,
                depth=local_layers,
                num_heads=local_heads,
            )

        self.fusion_encoder = FusionEncoder(hidden_dim=hidden_dim, gate_bias=fusion_gate_bias) if variant == "full" else None
        self.single_branch_encoder = SingleBranchEncoder(hidden_dim=hidden_dim) if variant != "full" else None
        self.input_state_encoder = None
        if variant == "global_only" or (variant == "full" and input_correction_scale > 0.0):
            self.input_state_encoder = InputStateEncoder(
                in_channels=field_channels,
                hidden_dim=hidden_dim,
                spatial_size=spatial_size,
                latent_size=self.latent_size,
            )
        self.state_updater = ConvGRUCell2d(input_channels=hidden_dim, hidden_channels=hidden_dim) if variant != "local_only" else None
        self.recon_decoder = SpatialDecoder(latent_channels=hidden_dim, base_channels=latent_dim, out_channels=field_channels)
        pred_input_channels = hidden_dim * 2 if predictor == "zt_ht" and variant == "full" else hidden_dim
        self.pred_fusion = nn.Sequential(
            ConvBlock(pred_input_channels, hidden_dim),
            ConvBlock(hidden_dim, hidden_dim),
        )
        if share_decoder:
            self.pred_decoder = self.recon_decoder
        else:
            self.pred_decoder = SpatialDecoder(
                latent_channels=hidden_dim,
                base_channels=latent_dim,
                out_channels=field_channels,
            )

    def forward(self, x_t, h_prev=None):
        batch_size = x_t.size(0)
        has_prev_state = h_prev is not None
        if h_prev is None:
            h_prev = torch.zeros(
                batch_size,
                self.hidden_dim,
                self.latent_size[0],
                self.latent_size[1],
                device=x_t.device,
            )

        if self.variant == "full":
            h_global = self.global_branch(h_prev)
            if self.input_correction_scale > 0.0:
                h_global = h_global + self.input_correction_scale * self.input_state_encoder(x_t)
            x_local = self.local_branch(x_t)
            z_t = self.fusion_encoder(h_global, x_local)
            h_t = self.state_updater(z_t, h_global)
        elif self.variant == "local_only":
            h_global = torch.zeros_like(h_prev)
            x_local = self.local_branch(x_t)
            z_t = self.single_branch_encoder(x_local)
            h_t = z_t
        else:
            h_seed = h_prev if has_prev_state else self.input_state_encoder(x_t)
            h_global = self.global_branch(h_seed)
            x_local = torch.zeros_like(h_global)
            z_t = self.single_branch_encoder(h_global)
            x_state = self.input_state_encoder(x_t)
            h_t = self.state_updater(x_state, h_global)

        x_hat_t = self.recon_decoder(z_t)
        if self.predictor == "zt_ht" and self.variant == "full":
            pred_input = torch.cat([z_t, h_t], dim=1)
        else:
            pred_input = z_t
        pred_features = self.pred_fusion(pred_input)
        delta_next = self.pred_decoder(pred_features)
        x_pred_next = x_t + delta_next

        return {
            "X_hat_t": x_hat_t,
            "X_pred_next": x_pred_next,
            "H_t": h_t,
            "Z_t": z_t,
            "Z_next": h_t,
        }
