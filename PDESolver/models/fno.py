import torch
import torch.nn as nn
import torch.nn.functional as F


class LegacySpectralConv2d(nn.Module):
    """Compatibility spectral conv for older checkpoints."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / max(1, in_channels * out_channels)
        self.weight_pos = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, 2)
        )
        self.weight_neg = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, 2)
        )

    @staticmethod
    def _to_complex(weight):
        return torch.view_as_complex(weight.contiguous())

    @staticmethod
    def compl_mul2d(inputs, weights):
        return torch.einsum("bixy,ioxy->boxy", inputs, weights)

    def forward(self, x):
        batch_size, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        weight_pos = self._to_complex(self.weight_pos)
        weight_neg = self._to_complex(self.weight_neg)
        out_ft[:, :, : self.modes1, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2], weight_pos
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2], weight_neg
        )
        return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")


class SpectralConv2d(nn.Module):
    """Standard 2D spectral convolution used in FNO."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / max(1, in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def compl_mul2d(inputs, weights):
        return torch.einsum("bixy,ioxy->boxy", inputs, weights)

    def forward(self, x):
        batch_size, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")

        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )

        out_ft[:, :, : self.modes1, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2],
            self.weights1,
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2],
            self.weights2,
        )

        return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")


class FourierLayer(nn.Module):
    """One Fourier layer: spectral operator + local linear transform."""

    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes1, modes2)
        self.local_linear = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x):
        return self.spectral(x) + self.local_linear(x)


class FNOBlock(FourierLayer):
    """Alias kept for compatibility with the rest of the codebase."""
    pass


class LegacyFNOBlock(nn.Module):
    def __init__(self, width: int, modes1: int, modes2: int):
        super().__init__()
        self.spectral = LegacySpectralConv2d(width, width, modes1, modes2)
        self.pointwise = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x):
        return self.spectral(x) + self.pointwise(x)


class FNOBaseline(nn.Module):
    """Closer-to-paper FNO implementation for regular 2D grids."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        width: int = 64,
        modes1: int = 16,
        modes2: int = 16,
        n_layers: int = 4,
        lifting_dim: int = 128,
        projection_dim: int = 128,
        padding: int = 0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.width = width
        self.modes1 = modes1
        self.modes2 = modes2
        self.n_layers = n_layers
        self.padding = padding

        self.p = nn.Sequential(
            nn.Linear(in_channels + 2, lifting_dim),
            nn.GELU(),
            nn.Linear(lifting_dim, width),
        )

        self.fourier_layers = nn.ModuleList(
            [FourierLayer(width, modes1, modes2) for _ in range(n_layers)]
        )

        self.q = nn.Sequential(
            nn.Linear(width, projection_dim),
            nn.GELU(),
            nn.Linear(projection_dim, out_channels),
        )

    def _build_grid(self, batch_size: int, height: int, width: int, device):
        grid_y = torch.linspace(0, 1, steps=height, device=device)
        grid_x = torch.linspace(0, 1, steps=width, device=device)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def _lift_input(self, x_t):
        batch_size, _, height, width = x_t.shape
        grid = self._build_grid(batch_size, height, width, x_t.device)
        x = x_t.permute(0, 2, 3, 1)
        x = torch.cat([x, grid], dim=-1)
        x = self.p(x)
        return x.permute(0, 3, 1, 2)

    def _project_output(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.q(x)
        return x.permute(0, 3, 1, 2)

    def forward(self, x_t, h_prev=None):
        x = self._lift_input(x_t)

        if self.padding > 0:
            x = F.pad(x, [0, self.padding, 0, self.padding])

        for layer_idx, layer in enumerate(self.fourier_layers):
            x = layer(x)
            if layer_idx != len(self.fourier_layers) - 1:
                x = F.gelu(x)

        if self.padding > 0:
            x = x[..., :-self.padding, :-self.padding]

        x_pred_next = self._project_output(x)
        return {
            "X_hat_t": x_t,
            "X_pred_next": x_pred_next,
            "H_t": None,
            "Z_t": torch.zeros(x_t.size(0), 1, device=x_t.device),
            "Z_next": None,
        }


class LegacyFNOBaseline(nn.Module):
    """Older engineering FNO kept for checkpoint-compatible evaluation."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        width: int = 64,
        modes1: int = 16,
        modes2: int = 16,
        n_layers: int = 4,
        projection_dim: int = 128,
    ):
        super().__init__()
        self.input_proj = nn.Conv2d(in_channels + 2, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [LegacyFNOBlock(width, modes1, modes2) for _ in range(n_layers)]
        )
        self.output_proj = nn.Sequential(
            nn.Conv2d(width, projection_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(projection_dim, out_channels, kernel_size=1),
        )

    def _build_grid(self, batch_size: int, height: int, width: int, device):
        grid_y = torch.linspace(0, 1, steps=height, device=device)
        grid_x = torch.linspace(0, 1, steps=width, device=device)
        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)
        return grid.expand(batch_size, -1, -1, -1)

    def forward(self, x_t, h_prev=None):
        batch_size, _, height, width = x_t.shape
        grid = self._build_grid(batch_size, height, width, x_t.device)
        x = torch.cat([x_t, grid], dim=1)
        x = self.input_proj(x)

        for layer_idx, block in enumerate(self.blocks):
            x = block(x)
            if layer_idx != len(self.blocks) - 1:
                x = F.gelu(x)

        x_pred_next = self.output_proj(x)
        return {
            "X_hat_t": x_t,
            "X_pred_next": x_pred_next,
            "H_t": None,
            "Z_t": torch.zeros(x_t.size(0), 1, device=x_t.device),
            "Z_next": None,
        }


def choose_fno_config(
    target_params: int,
    field_channels: int,
    modes: int,
    n_layers: int,
    width_min: int = 16,
    width_max: int = 256,
    lifting_dim: int = 128,
    projection_dim: int = 128,
):
    best = None
    for width in range(width_min, width_max + 1):
        model = FNOBaseline(
            in_channels=field_channels,
            out_channels=field_channels,
            width=width,
            modes1=modes,
            modes2=modes,
            n_layers=n_layers,
            lifting_dim=lifting_dim,
            projection_dim=projection_dim,
        )
        params = sum(param.numel() for param in model.parameters() if param.requires_grad)
        diff = abs(params - target_params)
        item = {"width": width, "params": params, "diff": diff}
        if best is None or item["diff"] < best["diff"]:
            best = item
    return best
