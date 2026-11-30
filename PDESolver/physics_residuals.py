import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import torch


def _stat_tensor(values, device, dtype, channels: int):
    tensor = torch.tensor(values, device=device, dtype=dtype).flatten()
    if tensor.numel() == 1:
        tensor = tensor.repeat(channels)
    elif tensor.numel() > channels:
        tensor = tensor[:channels]
    elif tensor.numel() != channels:
        raise ValueError(f"Normalization stats have {tensor.numel()} channels but fields have {channels} channels.")
    return tensor.view(1, 1, channels, 1, 1)


def denormalize_fields(fields: torch.Tensor, config: Dict) -> torch.Tensor:
    stats = config.get("metric_normalization") or {}
    if not config.get("physics_on_physical_scale", True):
        return fields
    if not stats.get("enabled", False):
        return fields
    mean = _stat_tensor(stats["mean"], fields.device, fields.dtype, fields.size(2))
    std = _stat_tensor(stats["std"], fields.device, fields.dtype, fields.size(2))
    return fields * std + mean


def _normalize_residual(residual: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return residual
    scale = residual.detach().square().mean().sqrt().clamp_min(1e-6)
    return residual / scale


def _laplace(field: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    center = field[..., 1:-1, 1:-1]
    d2x = (field[..., 1:-1, 2:] - 2.0 * center + field[..., 1:-1, :-2]) / (dx * dx)
    d2y = (field[..., 2:, 1:-1] - 2.0 * center + field[..., :-2, 1:-1]) / (dy * dy)
    return d2x + d2y


def _channel_names(config: Dict, channels: int) -> List[str]:
    names = config.get("pde_channel_names")
    if isinstance(names, str):
        names = [item.strip() for item in names.split(",") if item.strip()]
    if names:
        if len(names) != channels:
            raise ValueError(f"pde_channel_names has {len(names)} entries but fields has {channels} channels.")
        return list(names)
    return [f"c{idx}" for idx in range(channels)]


def _load_pde_spec(config: Dict) -> Mapping:
    spec = config.get("pde_spec")
    if isinstance(spec, Mapping):
        return spec
    if isinstance(spec, str) and spec.strip():
        return json.loads(spec)
    path = config.get("pde_spec_file")
    if path:
        with Path(path).expanduser().open("r", encoding="utf-8") as file_obj:
            return json.load(file_obj)
    return {}


def _equation_needs_time(equation: Mapping) -> bool:
    for term in equation.get("terms", []):
        for factor in _term_factors(term):
            if str(factor.get("derivative", factor.get("op", "value"))).lower() in {"t", "dt", "time"}:
                return True
    return False


def _term_factors(term: Mapping) -> Sequence[Mapping]:
    factors = term.get("factors", None)
    if factors is not None:
        return factors
    return [term]


def _generic_value(
    fields: torch.Tensor,
    channel_index: int,
    derivative: str,
    needs_time: bool,
    dx: float,
    dy: float,
    dt: float,
) -> torch.Tensor:
    derivative = derivative.lower()
    field = fields[:, :, channel_index]
    if needs_time:
        base = field[:, :-1]
        time_diff = (field[:, 1:] - field[:, :-1]) / dt
    else:
        base = field
        time_diff = None

    if derivative in {"value", "identity", "none", ""}:
        return base[..., 1:-1, 1:-1]
    if derivative in {"t", "dt", "time"}:
        if time_diff is None:
            raise ValueError("Temporal derivative requires an equation with at least one temporal derivative term.")
        return time_diff[..., 1:-1, 1:-1]
    if derivative in {"x", "dx"}:
        return (base[..., 1:-1, 2:] - base[..., 1:-1, :-2]) / (2.0 * dx)
    if derivative in {"y", "dy"}:
        return (base[..., 2:, 1:-1] - base[..., :-2, 1:-1]) / (2.0 * dy)
    if derivative in {"xx", "dxx"}:
        center = base[..., 1:-1, 1:-1]
        return (base[..., 1:-1, 2:] - 2.0 * center + base[..., 1:-1, :-2]) / (dx * dx)
    if derivative in {"yy", "dyy"}:
        center = base[..., 1:-1, 1:-1]
        return (base[..., 2:, 1:-1] - 2.0 * center + base[..., :-2, 1:-1]) / (dy * dy)
    if derivative in {"laplace", "laplacian", "lap"}:
        return _laplace(base, dx, dy)
    raise ValueError(f"Unsupported generic PDE derivative: {derivative}")


def _term_tensor(
    term: Mapping,
    fields: torch.Tensor,
    names_to_channels: Mapping[str, int],
    needs_time: bool,
    dx: float,
    dy: float,
    dt: float,
    reference: torch.Tensor,
) -> torch.Tensor:
    coef = float(term.get("coef", term.get("coefficient", 1.0)))
    if "constant" in term:
        return reference.new_full(reference.shape, coef * float(term["constant"]))
    if "var" not in term and "factors" not in term:
        return reference.new_full(reference.shape, coef)

    product = None
    for factor in _term_factors(term):
        if "constant" in factor:
            value = reference.new_full(reference.shape, float(factor["constant"]))
        else:
            var_name = str(factor["var"])
            if var_name not in names_to_channels:
                raise ValueError(f"Unknown PDE variable '{var_name}'. Available: {sorted(names_to_channels)}")
            derivative = str(factor.get("derivative", factor.get("op", "value")))
            value = _generic_value(fields, names_to_channels[var_name], derivative, needs_time, dx, dy, dt)
        power = float(factor.get("power", 1.0))
        if power != 1.0:
            value = value.pow(power)
        product = value if product is None else product * value
    return coef * product


def generic_pde_residual_loss(fields: torch.Tensor, config: Dict, spec: Mapping = None) -> torch.Tensor:
    spec = spec or _load_pde_spec(config)
    equations = spec.get("equations", [])
    if not equations:
        raise ValueError("generic physics loss requires pde_spec or pde_spec_file with non-empty equations.")
    if fields.size(-1) < 3 or fields.size(-2) < 3:
        raise ValueError("generic physics loss requires spatial dimensions of at least 3x3.")
    if any(_equation_needs_time(equation) for equation in equations) and fields.size(1) < 2:
        raise ValueError("generic physics loss with temporal derivatives needs at least two time steps.")

    dt = float(spec.get("dt", config.get("physics_dt", 1.0)))
    dx = float(spec.get("dx", config.get("physics_dx", 1.0)))
    dy = float(spec.get("dy", config.get("physics_dy", 1.0)))
    if dt <= 0.0 or dx <= 0.0 or dy <= 0.0:
        raise ValueError("generic PDE dt, dx, and dy must be positive.")

    names = spec.get("variables") or spec.get("channels") or _channel_names(config, fields.size(2))
    if isinstance(names, str):
        names = [item.strip() for item in names.split(",") if item.strip()]
    if len(names) > fields.size(2):
        raise ValueError(f"PDE spec names {names} exceed field channel count {fields.size(2)}.")
    names_to_channels = {str(name): idx for idx, name in enumerate(names)}

    normalize = bool(spec.get("normalize", config.get("physics_residual_normalize", False)))
    losses = []
    for equation in equations:
        terms = equation.get("terms", [])
        if not terms:
            continue
        needs_time = _equation_needs_time(equation)
        reference_name = str(equation.get("reference_var", names[0]))
        if reference_name not in names_to_channels:
            raise ValueError(f"Unknown PDE reference_var '{reference_name}'.")
        reference = _generic_value(fields, names_to_channels[reference_name], "value", needs_time, dx, dy, dt)
        residual = reference.new_zeros(reference.shape)
        for term in terms:
            residual = residual + _term_tensor(term, fields, names_to_channels, needs_time, dx, dy, dt, reference)
        residual = _normalize_residual(residual, normalize)
        weight = float(equation.get("weight", 1.0))
        losses.append(weight * residual.square().mean())
    if not losses:
        return torch.zeros((), device=fields.device, dtype=fields.dtype)
    return torch.stack(losses).sum()


def _incompressible_spec() -> Dict:
    return {
        "variables": ["u", "v"],
        "equations": [
            {
                "name": "divergence",
                "terms": [
                    {"var": "u", "derivative": "x"},
                    {"var": "v", "derivative": "y"},
                ],
            }
        ],
    }


def _gray_scott_spec(config: Dict) -> Dict:
    du = float(config.get("gray_scott_du", 2.0e-5))
    dv = float(config.get("gray_scott_dv", 1.0e-5))
    feed = float(config.get("gray_scott_f", 0.04))
    kill = float(config.get("gray_scott_k", 0.06))
    return {
        "variables": ["u", "v"],
        "equations": [
            {
                "name": "u",
                "terms": [
                    {"var": "u", "derivative": "t"},
                    {"coef": -du, "var": "u", "derivative": "laplace"},
                    {"factors": [{"var": "u"}, {"var": "v"}, {"var": "v"}]},
                    {"coef": feed, "var": "u"},
                    {"coef": -feed},
                ],
            },
            {
                "name": "v",
                "terms": [
                    {"var": "v", "derivative": "t"},
                    {"coef": -dv, "var": "v", "derivative": "laplace"},
                    {"coef": -1.0, "factors": [{"var": "u"}, {"var": "v"}, {"var": "v"}]},
                    {"coef": feed + kill, "var": "v"},
                ],
            },
        ],
    }


def _wave_first_order_spec(config: Dict) -> Dict:
    c2 = float(config.get("wave_c2", 1.0))
    return {
        "variables": ["u", "v"],
        "equations": [
            {
                "name": "u_t_minus_v",
                "terms": [
                    {"var": "u", "derivative": "t"},
                    {"coef": -1.0, "var": "v"},
                ],
            },
            {
                "name": "v_t_minus_c2_laplace_u",
                "terms": [
                    {"var": "v", "derivative": "t"},
                    {"coef": -c2, "var": "u", "derivative": "laplace"},
                ],
            },
        ],
    }


def _burgers2d_spec(config: Dict) -> Dict:
    nu = float(config.get("burgers_nu", 0.01))
    return {
        "variables": ["v1", "v2"],
        "equations": [
            {
                "name": "v1",
                "reference_var": "v1",
                "terms": [
                    {"var": "v1", "derivative": "t"},
                    {"factors": [{"var": "v1"}, {"var": "v1", "derivative": "x"}]},
                    {"factors": [{"var": "v2"}, {"var": "v1", "derivative": "y"}]},
                    {"coef": -nu, "var": "v1", "derivative": "laplace"},
                ],
            },
            {
                "name": "v2",
                "reference_var": "v2",
                "terms": [
                    {"var": "v2", "derivative": "t"},
                    {"factors": [{"var": "v1"}, {"var": "v2", "derivative": "x"}]},
                    {"factors": [{"var": "v2"}, {"var": "v2", "derivative": "y"}]},
                    {"coef": -nu, "var": "v2", "derivative": "laplace"},
                ],
            },
        ],
    }


def incompressible_residual_loss(fields: torch.Tensor, config: Dict) -> torch.Tensor:
    if fields.size(2) < 2:
        raise ValueError("incompressible physics loss expects at least two channels: [u, v].")
    return generic_pde_residual_loss(fields, config, _incompressible_spec())


def gray_scott_residual_loss(fields: torch.Tensor, config: Dict, pde_params=None) -> torch.Tensor:
    if fields.size(1) < 2:
        raise ValueError("gray_scott physics loss needs at least two time steps.")
    if fields.size(2) < 2:
        raise ValueError("gray_scott physics loss expects two channels: [u, v].")
    if fields.size(-1) < 3 or fields.size(-2) < 3:
        raise ValueError("gray_scott physics loss requires spatial dimensions of at least 3x3.")

    dt = float(config.get("physics_dt", 1.0))
    dx = float(config.get("physics_dx", 1.0))
    dy = float(config.get("physics_dy", dx))
    if dt <= 0.0 or dx <= 0.0 or dy <= 0.0:
        raise ValueError("gray_scott physics loss dt, dx, and dy must be positive.")

    du = float(config.get("gray_scott_du", 2.0e-5))
    dv = float(config.get("gray_scott_dv", 1.0e-5))
    u = fields[:, :, 0]
    v = fields[:, :, 1]
    u_base = u[:, :-1]
    v_base = v[:, :-1]
    u_t = (u[:, 1:] - u[:, :-1]) / dt
    v_t = (v[:, 1:] - v[:, :-1]) / dt
    lap_u = _laplace(u_base, dx, dy)
    lap_v = _laplace(v_base, dx, dy)
    u_int = u_base[..., 1:-1, 1:-1]
    v_int = v_base[..., 1:-1, 1:-1]
    uvv = u_int * v_int * v_int

    feed = _param_column(pde_params, 0, float(config.get("gray_scott_f", 0.04)), fields)
    kill = _param_column(pde_params, 1, float(config.get("gray_scott_k", 0.06)), fields)
    feed_term = feed * (1.0 - u_int)
    kill_term = (feed + kill) * v_int

    residual_u = u_t[..., 1:-1, 1:-1] - du * lap_u + uvv - feed_term
    residual_v = v_t[..., 1:-1, 1:-1] - dv * lap_v - uvv + kill_term

    normalize = bool(config.get("physics_residual_normalize", False))
    residual_u = _relative_residual(residual_u, [u_t[..., 1:-1, 1:-1], du * lap_u, uvv, feed_term], normalize)
    residual_v = _relative_residual(residual_v, [v_t[..., 1:-1, 1:-1], dv * lap_v, uvv, kill_term], normalize)
    return residual_u.square().mean() + residual_v.square().mean()


def wave_first_order_residual_loss(fields: torch.Tensor, config: Dict) -> torch.Tensor:
    if fields.size(1) < 2:
        raise ValueError("wave_first_order physics loss needs at least two time steps.")
    if fields.size(2) < 2:
        raise ValueError("wave_first_order physics loss expects two channels: [u, v].")
    return generic_pde_residual_loss(fields, config, _wave_first_order_spec(config))


def burgers2d_residual_loss(fields: torch.Tensor, config: Dict) -> torch.Tensor:
    if fields.size(1) < 2:
        raise ValueError("burgers2d physics loss needs at least two time steps.")
    if fields.size(2) < 2:
        raise ValueError("burgers2d physics loss expects two channels: [v1, v2].")
    return generic_pde_residual_loss(fields, config, _burgers2d_spec(config))


def ns_vorticity_residual_loss(fields: torch.Tensor, config: Dict) -> torch.Tensor:
    if fields.size(1) < 2:
        raise ValueError("ns_vorticity physics loss needs at least two time steps.")
    if fields.size(2) < 1:
        raise ValueError("ns_vorticity physics loss expects one vorticity channel.")
    if fields.size(-1) < 3 or fields.size(-2) < 3:
        raise ValueError("ns_vorticity physics loss requires spatial dimensions of at least 3x3.")

    dt = float(config.get("physics_dt", 1.0))
    nu = float(config.get("ns_nu", 1.0e-5))
    forcing_amp = float(config.get("ns_forcing_amplitude", 0.1))
    use_forcing = bool(config.get("ns_vorticity_forcing", True))
    if dt <= 0.0:
        raise ValueError("ns_vorticity dt must be positive.")

    w = fields[:, :, 0]
    batch, steps, height, width = w.shape
    device, dtype = w.device, w.dtype
    kx = torch.fft.fftfreq(width, d=1.0 / width, device=device, dtype=dtype) * (2.0 * torch.pi)
    ky = torch.fft.fftfreq(height, d=1.0 / height, device=device, dtype=dtype) * (2.0 * torch.pi)
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, height, device=device, dtype=dtype),
        torch.linspace(0.0, 1.0, width, device=device, dtype=dtype),
        indexing="ij",
    )
    kx_grid = kx.view(1, 1, 1, width)
    ky_grid = ky.view(1, 1, height, 1)
    k2 = kx_grid.square() + ky_grid.square()
    k2_safe = torch.where(k2 == 0.0, torch.ones_like(k2), k2)

    w_base = w[:, :-1]
    w_t = (w[:, 1:] - w[:, :-1]) / dt
    w_hat = torch.fft.fft2(w_base)
    psi_hat = w_hat / k2_safe
    psi_hat = torch.where(k2 == 0.0, torch.zeros_like(psi_hat), psi_hat)
    u = torch.fft.ifft2(1j * ky_grid * psi_hat).real
    v = torch.fft.ifft2(-1j * kx_grid * psi_hat).real
    w_x = torch.fft.ifft2(1j * kx_grid * w_hat).real
    w_y = torch.fft.ifft2(1j * ky_grid * w_hat).real
    lap_w = torch.fft.ifft2(-k2 * w_hat).real
    forcing = 0.0
    if use_forcing and forcing_amp != 0.0:
        forcing = forcing_amp * (torch.sin(2.0 * torch.pi * (xx + yy)) + torch.cos(2.0 * torch.pi * (xx + yy)))
    adv = u * w_x + v * w_y
    residual = w_t + adv - nu * lap_w - forcing
    normalize = bool(config.get("physics_residual_normalize", False))
    terms = [w_t, adv, nu * lap_w]
    if torch.is_tensor(forcing):
        terms.append(forcing)
    residual = _relative_residual(residual, terms, normalize)
    return residual.square().mean()


def pdebench_reacdiff_residual_loss(fields: torch.Tensor, config: Dict) -> torch.Tensor:
    if fields.size(1) < 2:
        raise ValueError("pdebench_reacdiff physics loss needs at least two time steps.")
    if fields.size(2) < 2:
        raise ValueError("pdebench_reacdiff physics loss expects two channels: [u, v].")
    if fields.size(-1) < 3 or fields.size(-2) < 3:
        raise ValueError("pdebench_reacdiff physics loss requires spatial dimensions of at least 3x3.")

    dt = float(config.get("physics_dt", 0.05))
    dx = float(config.get("physics_dx", 0.015625))
    dy = float(config.get("physics_dy", dx))
    du = float(config.get("pdebench_reacdiff_du", 0.001))
    dv = float(config.get("pdebench_reacdiff_dv", 0.005))
    k = float(config.get("pdebench_reacdiff_k", 0.005))
    if dt <= 0.0 or dx <= 0.0 or dy <= 0.0:
        raise ValueError("pdebench_reacdiff dt, dx, and dy must be positive.")

    u = fields[:, :, 0]
    v = fields[:, :, 1]
    u_base = u[:, :-1]
    v_base = v[:, :-1]
    u_t = (u[:, 1:] - u[:, :-1]) / dt
    v_t = (v[:, 1:] - v[:, :-1]) / dt
    lap_u = _laplace(u_base, dx, dy)
    lap_v = _laplace(v_base, dx, dy)
    u_int = u_base[..., 1:-1, 1:-1]
    v_int = v_base[..., 1:-1, 1:-1]
    reaction_clip = float(config.get("pdebench_reacdiff_reaction_clip", 20.0))
    if reaction_clip > 0.0:
        u_reaction = u_int.clamp(-reaction_clip, reaction_clip)
        v_reaction = v_int.clamp(-reaction_clip, reaction_clip)
    else:
        u_reaction = u_int
        v_reaction = v_int

    # PDEBench diffusion-reaction generator uses:
    #   u_t = Du * Lap(u) + u - u^3 - v + k
    #   v_t = Dv * Lap(v) + u - v
    reaction_u = u_reaction - u_reaction.pow(3) - v_reaction + k
    reaction_v = u_reaction - v_reaction
    residual_u = u_t[..., 1:-1, 1:-1] - du * lap_u - reaction_u
    residual_v = v_t[..., 1:-1, 1:-1] - dv * lap_v - reaction_v

    normalize = bool(config.get("physics_residual_normalize", False))
    residual_u = _relative_residual(residual_u, [u_t[..., 1:-1, 1:-1], du * lap_u, reaction_u], normalize)
    residual_v = _relative_residual(residual_v, [v_t[..., 1:-1, 1:-1], dv * lap_v, reaction_v], normalize)
    return residual_u.square().mean() + residual_v.square().mean()


def pdebench_swe_height_residual_loss(fields: torch.Tensor, config: Dict) -> torch.Tensor:
    if fields.size(1) < 3:
        raise ValueError("pdebench_swe_height physics loss needs at least three time steps.")
    if fields.size(2) < 1:
        raise ValueError("pdebench_swe_height physics loss expects one height channel.")
    if fields.size(-1) < 3 or fields.size(-2) < 3:
        raise ValueError("pdebench_swe_height physics loss requires spatial dimensions of at least 3x3.")

    dt = float(config.get("physics_dt", 0.01))
    dx = float(config.get("physics_dx", 0.0390625))
    dy = float(config.get("physics_dy", dx))
    gravity = float(config.get("pdebench_swe_gravity", 1.0))
    h0 = float(config.get("pdebench_swe_h0", 0.0))
    if dt <= 0.0 or dx <= 0.0 or dy <= 0.0:
        raise ValueError("pdebench_swe_height dt, dx, and dy must be positive.")

    h = fields[:, :, 0]
    h_tt = (h[:, 2:] - 2.0 * h[:, 1:-1] + h[:, :-2]) / (dt * dt)
    lap_h = _laplace(h, dx, dy)[:, 1:-1]
    h_mid = h[:, 1:-1, 1:-1, 1:-1]
    depth_scale = h0 if h0 > 0.0 else float(h.detach().mean().clamp_min(1.0e-6).item())

    # Height-only surrogate for shallow-water. The full PDE needs momentum
    # channels, which this PDEBench file does not provide.
    wave_speed_sq = gravity * depth_scale
    residual = h_tt[..., 1:-1, 1:-1] - wave_speed_sq * lap_h
    normalize = bool(config.get("physics_residual_normalize", False))
    residual = _relative_residual(residual, [h_tt[..., 1:-1, 1:-1], wave_speed_sq * lap_h, h_mid], normalize)
    return residual.square().mean()


def resolve_physics_loss_name(config: Dict) -> str:
    name = str(config.get("physics_loss", "none"))
    if name != "auto":
        return name
    dataset = str(config.get("dataset", ""))
    data_root = str(config.get("data_root", "")).lower()
    enma_name = str(config.get("enma_h5_dataset", ""))
    if dataset == "cfdbench":
        return "incompressible"
    if dataset == "pi_cvit_burgers":
        return "burgers2d"
    if dataset == "fno_ns_mat":
        return "ns_vorticity"
    if dataset == "pdebench_h5" and "ns_incom" in data_root:
        return "incompressible"
    if dataset in {"pdebench_h5", "pdebench_2d_reacdiff"} and ("diff" in data_root or "reac" in data_root):
        return "pdebench_reacdiff"
    if dataset == "pdebench_h5" and ("shallow" in data_root or "rdb" in data_root):
        return "pdebench_swe_height"
    if dataset == "enma_h5" and enma_name == "gray_scott":
        return "gray_scott"
    if dataset == "enma_h5" and enma_name == "wave":
        return "wave_damped"
    return "none"


def _param_column(pde_params, index: int, default: float, fields: torch.Tensor) -> torch.Tensor:
    if pde_params is None:
        return fields.new_full((fields.size(0), 1, 1, 1), float(default))
    params = pde_params.to(device=fields.device, dtype=fields.dtype)
    if params.dim() == 1:
        params = params.view(-1, 1)
    if params.size(1) <= index:
        return fields.new_full((fields.size(0), 1, 1, 1), float(default))
    return params[:, index].view(-1, 1, 1, 1)


def _relative_residual(residual: torch.Tensor, terms: Sequence[torch.Tensor], enabled: bool) -> torch.Tensor:
    if not enabled:
        return residual
    residual = torch.nan_to_num(residual, nan=0.0, posinf=1.0e6, neginf=-1.0e6)
    scale = residual.new_zeros(())
    for term in terms:
        finite_term = torch.nan_to_num(term.detach(), nan=0.0, posinf=1.0e6, neginf=-1.0e6)
        scale = scale + finite_term.square().mean().sqrt()
    return residual / scale.clamp_min(1e-6)


def wave_damped_residual_loss(fields: torch.Tensor, config: Dict, pde_params=None) -> torch.Tensor:
    if fields.size(1) < 2:
        raise ValueError("wave_damped physics loss needs at least two time steps.")
    if fields.size(2) < 2:
        raise ValueError("wave_damped physics loss expects two channels: [u, u_t].")
    if fields.size(-1) < 3 or fields.size(-2) < 3:
        raise ValueError("wave_damped physics loss requires spatial dimensions of at least 3x3.")

    dt = float(config.get("physics_dt", 1.0))
    dx = float(config.get("physics_dx", 1.0))
    dy = float(config.get("physics_dy", dx))
    if dt <= 0.0 or dx <= 0.0 or dy <= 0.0:
        raise ValueError("wave_damped physics loss dt, dx, and dy must be positive.")

    u = fields[:, :, 0]
    v = fields[:, :, 1]
    u_t = (u[:, 1:] - u[:, :-1]) / dt
    v_t = (v[:, 1:] - v[:, :-1]) / dt
    v_mid = 0.5 * (v[:, 1:] + v[:, :-1])
    lap_u = _laplace(u, dx, dy)
    lap_u_mid = 0.5 * (lap_u[:, 1:] + lap_u[:, :-1])

    c = _param_column(pde_params, 0, float(config.get("wave_c", config.get("wave_c2", 1.0) ** 0.5)), fields)
    k = _param_column(pde_params, 1, float(config.get("wave_k", 0.0)), fields)
    c2_lap = (c * c) * lap_u_mid
    damping = k * v_mid[..., 1:-1, 1:-1]

    residual_u = u_t[..., 1:-1, 1:-1] - v_mid[..., 1:-1, 1:-1]
    residual_v = v_t[..., 1:-1, 1:-1] - c2_lap + damping

    normalize = bool(config.get("physics_residual_normalize", False))
    residual_u = _relative_residual(residual_u, [u_t[..., 1:-1, 1:-1], v_mid[..., 1:-1, 1:-1]], normalize)
    residual_v = _relative_residual(residual_v, [v_t[..., 1:-1, 1:-1], c2_lap, damping], normalize)
    return residual_u.square().mean() + residual_v.square().mean()


def pde_residual_loss(fields: torch.Tensor, config: Dict, pde_params=None) -> torch.Tensor:
    name = resolve_physics_loss_name(config)
    zero = torch.zeros((), device=fields.device, dtype=fields.dtype)
    if name in {"none", ""}:
        return zero
    fields = denormalize_fields(fields, config)
    if name == "incompressible":
        return incompressible_residual_loss(fields, config)
    if name == "gray_scott":
        return gray_scott_residual_loss(fields, config, pde_params=pde_params)
    if name == "wave_first_order":
        return wave_first_order_residual_loss(fields, config)
    if name == "wave_damped":
        return wave_damped_residual_loss(fields, config, pde_params=pde_params)
    if name == "burgers2d":
        return burgers2d_residual_loss(fields, config)
    if name == "ns_vorticity":
        return ns_vorticity_residual_loss(fields, config)
    if name == "pdebench_reacdiff":
        return pdebench_reacdiff_residual_loss(fields, config)
    if name == "pdebench_swe_height":
        return pdebench_swe_height_residual_loss(fields, config)
    if name == "generic":
        return generic_pde_residual_loss(fields, config)
    raise ValueError(f"Unsupported physics_loss: {name}")
