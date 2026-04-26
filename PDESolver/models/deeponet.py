import torch
import torch.nn as nn


def resolve_group_count(num_channels: int, preferred_groups: int) -> int:
    groups = min(preferred_groups, num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return groups


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, depth: int):
        super().__init__()
        if depth < 1:
            raise ValueError("MLP depth must be >= 1.")

        layers = []
        if depth == 1:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.GELU())
            for _ in range(depth - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        num_groups = resolve_group_count(out_channels, max(1, out_channels // 16))
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(num_groups=num_groups, num_channels=out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=num_groups, num_channels=out_channels),
            nn.GELU(),
        )
        if in_channels != out_channels or stride != 1:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        return self.block(x) + self.skip(x)


class CNNBranchEncoder(nn.Module):
    """
    CNN branch encoder for an Auto-DeepONetCNN-style model.

    Instead of flattening the whole field directly, encode the input flow field
    with a small CNN and produce global operator coefficients.
    """

    def __init__(
        self,
        in_channels: int,
        basis_dim: int,
        out_channels: int,
        hidden_dim: int,
        branch_depth: int,
    ):
        super().__init__()
        widths = [hidden_dim // 2, hidden_dim, hidden_dim]
        layers = [ConvBlock(in_channels + 2, widths[0])]
        layers.append(ConvBlock(widths[0], widths[1], stride=2))
        for _ in range(max(0, branch_depth - 2)):
            layers.append(ConvBlock(widths[1], widths[1]))
        layers.append(ConvBlock(widths[1], widths[2], stride=2))
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(widths[2], hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_channels * basis_dim),
        )

    def _build_grid(self, batch_size: int, height: int, width: int, device):
        grid_y = torch.linspace(0.0, 1.0, steps=height, device=device)
        grid_x = torch.linspace(0.0, 1.0, steps=width, device=device)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, x_t):
        batch_size, _, height, width = x_t.shape
        grid = self._build_grid(batch_size, height, width, x_t.device)
        x = torch.cat([x_t, grid], dim=1)
        x = self.encoder(x)
        x = self.pool(x).flatten(1)
        return self.proj(x)


class DeepONetBaseline(nn.Module):
    """
    Auto-DeepONetCNN-style baseline for regular 2D grids.

    Design choice:
    - CNN branch: encodes the current flow field.
    - Trunk MLP: encodes regular-grid query coordinates.
    - Residual autoregressive update: predicts delta and adds it to x_t.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        spatial_size=(64, 64),
        basis_dim: int = 128,
        branch_hidden: int = 128,
        trunk_hidden: int = 128,
        branch_depth: int = 3,
        trunk_depth: int = 3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spatial_size = spatial_size
        self.basis_dim = basis_dim

        self.branch_net = CNNBranchEncoder(
            in_channels=in_channels,
            basis_dim=basis_dim,
            out_channels=out_channels,
            hidden_dim=branch_hidden,
            branch_depth=branch_depth,
        )
        self.trunk_net = MLP(
            in_dim=2,
            hidden_dim=trunk_hidden,
            out_dim=basis_dim,
            depth=trunk_depth,
        )
        self.output_bias = nn.Parameter(torch.zeros(out_channels))

        grid = self._build_grid(spatial_size)
        self.register_buffer("query_coords", grid, persistent=False)

    @staticmethod
    def _build_grid(spatial_size):
        height, width = spatial_size
        grid_y = torch.linspace(0.0, 1.0, steps=height)
        grid_x = torch.linspace(0.0, 1.0, steps=width)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        return torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2)

    def forward(self, x_t, h_prev=None):
        batch_size, _, height, width = x_t.shape
        if (height, width) != self.spatial_size:
            raise ValueError(
                f"DeepONetBaseline expects spatial_size={self.spatial_size}, got {(height, width)}."
            )

        branch_coeff = self.branch_net(x_t).view(batch_size, self.out_channels, self.basis_dim)
        trunk_basis = self.trunk_net(self.query_coords).view(height * width, self.basis_dim)

        delta = torch.einsum("bcp,np->bcn", branch_coeff, trunk_basis)
        delta = delta + self.output_bias.view(1, self.out_channels, 1)
        delta = delta.view(batch_size, self.out_channels, height, width)
        x_pred_next = x_t + delta

        return {
            "X_hat_t": x_t,
            "X_pred_next": x_pred_next,
            "H_t": None,
            "Z_t": branch_coeff,
            "Z_next": None,
        }


def choose_deeponet_config(
    target_params: int,
    in_channels: int,
    out_channels: int,
    spatial_size=(64, 64),
    width_min: int = 32,
    width_max: int = 256,
    branch_depth: int = 3,
    trunk_depth: int = 3,
):
    best = None
    for width in range(width_min, width_max + 1):
        model = DeepONetBaseline(
            in_channels=in_channels,
            out_channels=out_channels,
            spatial_size=spatial_size,
            basis_dim=width,
            branch_hidden=width,
            trunk_hidden=width,
            branch_depth=branch_depth,
            trunk_depth=trunk_depth,
        )
        params = sum(param.numel() for param in model.parameters() if param.requires_grad)
        diff = abs(params - target_params)
        item = {"width": width, "params": params, "diff": diff}
        if best is None or item["diff"] < best["diff"]:
            best = item
    return best
