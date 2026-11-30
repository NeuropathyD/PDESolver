from pathlib import Path
import os
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import argparse
import json
import math
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm

from models.rssm_pde_v0 import RSSMPDEV0Model
from physics_residuals import pde_residual_loss
from rssm_pde_data import create_rssm_pde_dataloaders
from temporal_state import pack_state_windows, state_window_size, unpack_state_last_frame


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available.")
    return torch.device(device_arg)


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_obj:
        json.dump(payload, file_obj, indent=2, ensure_ascii=False)


class AdaptiveLossWeights(nn.Module):
    """Uncertainty-style adaptive weights initialized with unit effective weights."""

    def __init__(self, names, init_weight: float = 1.0, eps: float = 1e-6):
        super().__init__()
        if not names:
            raise ValueError("AdaptiveLossWeights needs at least one loss name.")
        if init_weight <= 0.0:
            raise ValueError("--adaptive-loss-init must be positive.")
        self.names = list(names)
        self.eps = eps
        init_param = math.sqrt(1.0 / init_weight)
        self.params = nn.Parameter(torch.full((len(self.names),), init_param, dtype=torch.float32))

    def current_weights(self):
        return 1.0 / (self.params.detach().pow(2) + self.eps)

    def summary(self):
        weights = self.current_weights().cpu().tolist()
        params = self.params.detach().cpu().tolist()
        return {
            name: {"weight": float(weight), "param": float(param)}
            for name, weight, param in zip(self.names, weights, params)
        }

    def forward(self, loss_map):
        total = None
        weights = 1.0 / (self.params.pow(2) + self.eps)
        for idx, name in enumerate(self.names):
            if name not in loss_map:
                raise KeyError(f"Missing adaptive loss term: {name}")
            term = weights[idx] * loss_map[name] + torch.log1p(self.params[idx].pow(2))
            total = term if total is None else total + term
        return total


def adaptive_loss_names(config):
    if config.get("loss_weighting", "fixed") != "adaptive":
        return []
    names = ["recon", "kl"]
    if config.get("z_align_weight", 0.0) > 0.0:
        names.append("z_align")
    if config.get("physics_loss", "none") not in {"none", ""}:
        names.append("physics")
    if config.get("prior_rollout_weight", 0.0) > 0.0:
        names.append("prior_rollout")
    return names


def build_loss_weighter(config, device):
    names = adaptive_loss_names(config)
    if not names:
        return None
    return AdaptiveLossWeights(names, init_weight=config.get("adaptive_loss_init", 1.0)).to(device)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train RSSM-PDE-v0 on 2D ENMA H5 datasets: conv encoder, recon+KL only, prior reconstruction rollout"
    )
    parser.add_argument(
        "--dataset",
        default="enma_h5",
        choices=[
            "cfdbench",
            "pdebench_h5",
            "pdebench_cfd_h5",
            "piv_re3900",
            "viv_piv",
            "enma_h5",
            "pi_cvit_burgers",
            "burgers1d_mat",
            "fno_ns_mat",
        ],
    )
    parser.add_argument("--data-root", default="./data/enma")
    parser.add_argument(
        "--pdebench-cfd-field-keys",
        default="density,pressure,Vx,Vy",
        help="Comma-separated PDEBench CFD HDF5 fields stacked as model channels.",
    )
    parser.add_argument("--pi-cvit-burgers-path", default="./external_data/pi_cvit_burgers/test.h5")
    parser.add_argument("--pi-cvit-burgers-h5-key", default="solution")
    parser.add_argument("--pi-cvit-burgers-sequence-stride", type=int, default=0)
    parser.add_argument("--pi-cvit-burgers-train-sequence-stride", type=int, default=0)
    parser.add_argument("--pi-cvit-burgers-eval-sequence-stride", type=int, default=0)
    parser.add_argument(
        "--burgers1d-path",
        default="./data/burgers1d/burgers_v1000_t200_r1024_N2048.mat",
    )
    parser.add_argument("--burgers1d-input-key", default="input")
    parser.add_argument("--burgers1d-output-key", default="output")
    parser.add_argument("--burgers1d-time-stride", type=int, default=10)
    parser.add_argument("--burgers1d-spatial-stride", type=int, default=4)
    parser.add_argument("--burgers1d-sequence-start-stride", type=int, default=0)
    parser.add_argument("--fno-ns-field-key", default="u")
    parser.add_argument("--fno-ns-train-sequence-stride", type=int, default=0)
    parser.add_argument("--fno-ns-eval-sequence-stride", type=int, default=0)
    parser.add_argument("--enma-h5-dataset", default="wave", choices=["wave", "gray_scott"])
    parser.add_argument("--enma-sequence-stride", type=int, default=1)
    parser.add_argument("--enma-train-sequence-stride", type=int, default=0)
    parser.add_argument("--enma-eval-sequence-stride", type=int, default=0)
    parser.add_argument("--enma-time-points", type=int, default=0)
    parser.add_argument("--enma-space-points", type=int, default=0)
    parser.add_argument("--enma-condition-from-pde-params", action="store_true")
    parser.add_argument("--cfdbench-task", default="cylinder", choices=["cavity", "cylinder", "dam", "tube", "all"])
    parser.add_argument("--subset", default="bc", choices=["bc", "geo", "prop", "all"])
    parser.add_argument("--cfdbench-format", choices=["dirs", "h5"], default="dirs")
    parser.add_argument("--cfdbench-train-path", default=None)
    parser.add_argument("--cfdbench-test-path", default=None)
    parser.add_argument("--cfdbench-h5-key", default=None)
    parser.add_argument("--cfdbench-train-size", type=int, default=0)
    parser.add_argument("--cfdbench-test-size", type=int, default=0)
    parser.add_argument("--no-auto-extract", action="store_true")
    parser.add_argument("--piv-case-len", type=int, default=128)
    parser.add_argument("--piv-sequence-stride", type=int, default=1)
    parser.add_argument("--piv-spatial-size", nargs=2, type=int, default=[128, 176], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--piv-velocity-scale", type=float, default=20.0)
    parser.add_argument("--piv-cache-dir", default=None)
    parser.add_argument("--no-piv-cache", action="store_true")
    parser.add_argument("--viv-sequence-stride", type=int, default=1)
    parser.add_argument("--viv-spatial-size", nargs=2, type=int, default=[96, 200], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--viv-cache-dir", default=None)
    parser.add_argument("--viv-cache-chunk-size", type=int, default=64)
    parser.add_argument("--no-viv-cache", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seq-len", type=int, default=13)
    parser.add_argument("--field-channels", type=int, default=2)
    parser.add_argument("--spatial-size", nargs=2, type=int, default=[64, 64], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--latent-channels", type=int, default=32)
    parser.add_argument("--decoder-dim", type=int, default=64)
    parser.add_argument("--condition-dim", type=int, default=0)
    parser.add_argument("--condition-channels", type=int, default=0)
    parser.add_argument("--min-std", type=float, default=0.1)
    parser.add_argument("--recon-weight", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--z-align-weight", type=float, default=0.0)
    parser.add_argument("--kl-warmup-epochs", type=int, default=5)
    parser.add_argument("--free-nats", type=float, default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--dyn-kl-weight", type=float, default=1.0)
    parser.add_argument("--rep-kl-weight", type=float, default=0.1)
    parser.add_argument("--physics-loss", default="none", choices=["none", "auto", "incompressible", "gray_scott", "wave_first_order", "wave_damped", "burgers2d", "ns_vorticity", "pdebench_reacdiff", "pdebench_swe_height", "generic"])
    parser.add_argument("--physics-target", default="prior_rollout", choices=["prior_rollout", "reconstruction", "both"])
    parser.add_argument("--physics-context-frames", type=int, default=1, help="Number of final GT context frames kept when computing prior-rollout PDE loss.")
    parser.add_argument("--no-physics-detach-context", action="store_true")
    parser.add_argument("--prior-rollout-weight", type=float, default=0.0)
    parser.add_argument("--physics-weight", type=float, default=0.0)
    parser.add_argument("--loss-weighting", choices=["fixed", "adaptive"], default="fixed")
    parser.add_argument("--adaptive-loss-init", type=float, default=1.0)
    parser.add_argument("--physics-dt", type=float, default=1.0)
    parser.add_argument("--physics-dx", type=float, default=1.0)
    parser.add_argument("--physics-dy", type=float, default=1.0)
    parser.add_argument("--physics-residual-normalize", action="store_true")
    parser.add_argument("--physics-normalized-scale", action="store_true")
    parser.add_argument("--gray-scott-du", type=float, default=2.0e-5)
    parser.add_argument("--gray-scott-dv", type=float, default=1.0e-5)
    parser.add_argument("--gray-scott-f", type=float, default=0.04)
    parser.add_argument("--gray-scott-k", type=float, default=0.06)
    parser.add_argument("--burgers-nu", type=float, default=0.01)
    parser.add_argument("--wave-c2", type=float, default=1.0)
    parser.add_argument("--ns-nu", type=float, default=1.0e-5)
    parser.add_argument("--ns-forcing-amplitude", type=float, default=0.1)
    parser.add_argument("--no-ns-vorticity-forcing", action="store_true")
    parser.add_argument("--pdebench-reacdiff-du", type=float, default=0.001)
    parser.add_argument("--pdebench-reacdiff-dv", type=float, default=0.005)
    parser.add_argument("--pdebench-reacdiff-k", type=float, default=0.005)
    parser.add_argument("--pdebench-reacdiff-reaction-clip", type=float, default=20.0)
    parser.add_argument("--pdebench-swe-gravity", type=float, default=1.0)
    parser.add_argument("--pdebench-swe-h0", type=float, default=0.0)
    parser.add_argument("--pde-spec-json", default=None, help="JSON object describing equations for --physics-loss generic.")
    parser.add_argument("--pde-spec-file", default=None, help="Path to a JSON equation spec for --physics-loss generic.")
    parser.add_argument("--pde-channel-names", default=None, help="Comma-separated field channel names used by generic PDE specs.")
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--normalization-max-samples", type=int, default=0)
    parser.add_argument("--normalization-cache-path", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--state-window", type=int, default=1, help="Pack this many consecutive physical frames into one model state.")
    parser.add_argument("--train-rollout-context", type=int, default=10)
    parser.add_argument("--train-rollout-steps", type=int, default=1)
    parser.add_argument("--cfdbench-train-sequence-stride", type=int, default=0)
    parser.add_argument("--cfdbench-eval-sequence-stride", type=int, default=0)
    parser.add_argument("--pdebench-train-sequence-stride", type=int, default=0)
    parser.add_argument("--pdebench-eval-sequence-stride", type=int, default=0)
    parser.add_argument("--rollout-context", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=5)
    parser.add_argument("--output-root", default="./results/rssm_pde_v0")
    return parser.parse_args()


def build_config(args, device):
    pde_spec = None
    if getattr(args, "pde_spec_json", None):
        pde_spec = json.loads(args.pde_spec_json)
    return {
        "data_root": args.data_root,
        "dataset": args.dataset,
        "pdebench_cfd_field_keys": [
            key.strip() for key in args.pdebench_cfd_field_keys.split(",") if key.strip()
        ],
        "pi_cvit_burgers_path": args.pi_cvit_burgers_path,
        "pi_cvit_burgers_h5_key": args.pi_cvit_burgers_h5_key,
        "pi_cvit_burgers_sequence_stride": args.pi_cvit_burgers_sequence_stride or None,
        "pi_cvit_burgers_train_sequence_stride": args.pi_cvit_burgers_train_sequence_stride or None,
        "pi_cvit_burgers_eval_sequence_stride": args.pi_cvit_burgers_eval_sequence_stride or None,
        "burgers1d_path": args.burgers1d_path,
        "burgers1d_input_key": args.burgers1d_input_key,
        "burgers1d_output_key": args.burgers1d_output_key,
        "burgers1d_time_stride": args.burgers1d_time_stride,
        "burgers1d_spatial_stride": args.burgers1d_spatial_stride,
        "burgers1d_sequence_start_stride": args.burgers1d_sequence_start_stride or None,
        "fno_ns_field_key": args.fno_ns_field_key,
        "fno_ns_train_sequence_stride": args.fno_ns_train_sequence_stride or None,
        "fno_ns_eval_sequence_stride": args.fno_ns_eval_sequence_stride or None,
        "enma_h5_dataset": args.enma_h5_dataset,
        "enma_sequence_stride": args.enma_sequence_stride,
        "enma_train_sequence_stride": getattr(args, "enma_train_sequence_stride", 0) or None,
        "enma_eval_sequence_stride": getattr(args, "enma_eval_sequence_stride", 0) or None,
        "enma_time_points": args.enma_time_points if args.enma_time_points > 0 else None,
        "enma_space_points": args.enma_space_points if args.enma_space_points > 0 else None,
        "enma_condition_from_pde_params": getattr(args, "enma_condition_from_pde_params", False),
        "cfdbench_task": args.cfdbench_task,
        "subset": args.subset,
        "cfdbench_format": args.cfdbench_format,
        "cfdbench_train_path": args.cfdbench_train_path,
        "cfdbench_test_path": args.cfdbench_test_path,
        "cfdbench_h5_key": args.cfdbench_h5_key,
        "cfdbench_train_size": args.cfdbench_train_size if args.cfdbench_train_size > 0 else None,
        "cfdbench_test_size": args.cfdbench_test_size if args.cfdbench_test_size > 0 else None,
        "auto_extract": not args.no_auto_extract,
        "piv_case_len": args.piv_case_len,
        "piv_sequence_stride": args.piv_sequence_stride,
        "piv_spatial_size": list(args.piv_spatial_size) if args.piv_spatial_size else None,
        "piv_velocity_scale": args.piv_velocity_scale,
        "piv_cache_dir": args.piv_cache_dir,
        "piv_use_cache": not args.no_piv_cache,
        "viv_sequence_stride": args.viv_sequence_stride,
        "viv_spatial_size": list(args.viv_spatial_size) if args.viv_spatial_size else None,
        "viv_cache_dir": args.viv_cache_dir,
        "viv_cache_chunk_size": args.viv_cache_chunk_size,
        "viv_use_cache": not args.no_viv_cache,
        "device": str(device),
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "seq_len": args.seq_len,
        "field_channels": args.field_channels,
        "spatial_size": list(args.spatial_size),
        "hidden_dim": args.hidden_dim,
        "latent_channels": args.latent_channels,
        "decoder_dim": args.decoder_dim,
        "condition_dim": args.condition_dim,
        "condition_channels": args.condition_channels,
        "min_std": args.min_std,
        "recon_weight": args.recon_weight,
        "kl_weight": args.kl_weight,
        "z_align_weight": getattr(args, "z_align_weight", 0.0),
        "kl_warmup_epochs": args.kl_warmup_epochs,
        "dyn_kl_weight": args.dyn_kl_weight,
        "rep_kl_weight": args.rep_kl_weight,
        "physics_loss": args.physics_loss,
        "physics_target": args.physics_target,
        "physics_context_frames": args.physics_context_frames,
        "physics_detach_context": not args.no_physics_detach_context,
        "prior_rollout_weight": args.prior_rollout_weight,
        "physics_weight": args.physics_weight,
        "loss_weighting": args.loss_weighting,
        "adaptive_loss_init": args.adaptive_loss_init,
        "physics_dt": args.physics_dt,
        "physics_dx": args.physics_dx,
        "physics_dy": args.physics_dy,
        "physics_residual_normalize": args.physics_residual_normalize,
        "physics_on_physical_scale": not args.physics_normalized_scale,
        "gray_scott_du": args.gray_scott_du,
        "gray_scott_dv": args.gray_scott_dv,
        "gray_scott_f": args.gray_scott_f,
        "gray_scott_k": args.gray_scott_k,
        "burgers_nu": args.burgers_nu,
        "wave_c2": args.wave_c2,
        "ns_nu": args.ns_nu,
        "ns_forcing_amplitude": args.ns_forcing_amplitude,
        "ns_vorticity_forcing": not args.no_ns_vorticity_forcing,
        "pdebench_reacdiff_du": args.pdebench_reacdiff_du,
        "pdebench_reacdiff_dv": args.pdebench_reacdiff_dv,
        "pdebench_reacdiff_k": args.pdebench_reacdiff_k,
        "pdebench_reacdiff_reaction_clip": args.pdebench_reacdiff_reaction_clip,
        "pdebench_swe_gravity": args.pdebench_swe_gravity,
        "pdebench_swe_h0": args.pdebench_swe_h0,
        "pde_spec": pde_spec,
        "pde_spec_file": getattr(args, "pde_spec_file", None),
        "pde_channel_names": getattr(args, "pde_channel_names", None),
        "val_split": args.val_split,
        "test_split": args.test_split,
        "normalize": args.normalize,
        "normalization_max_samples": args.normalization_max_samples,
        "normalization_cache_path": args.normalization_cache_path,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "seed": args.seed,
        "patience": args.patience,
        "grad_accum_steps": max(1, args.grad_accum_steps),
        "max_train_batches": args.max_train_batches,
        "max_eval_batches": args.max_eval_batches,
        "state_window": getattr(args, "state_window", 1),
        "train_rollout_context": getattr(args, "train_rollout_context", 10),
        "train_rollout_steps": getattr(args, "train_rollout_steps", 1),
        "cfdbench_train_sequence_stride": getattr(args, "cfdbench_train_sequence_stride", 0) or None,
        "cfdbench_eval_sequence_stride": getattr(args, "cfdbench_eval_sequence_stride", 0) or None,
        "pdebench_train_sequence_stride": getattr(args, "pdebench_train_sequence_stride", 0) or None,
        "pdebench_eval_sequence_stride": getattr(args, "pdebench_eval_sequence_stride", 0) or None,
        "rollout_context": args.rollout_context,
        "rollout_steps": args.rollout_steps,
        "architecture": "rssm_pde_v0_conv_encoder_recon_kl_prior_reconstruction",
    }


def build_model(config):
    return RSSMPDEV0Model(
        field_channels=config["field_channels"],
        hidden_dim=config["hidden_dim"],
        latent_channels=config["latent_channels"],
        decoder_dim=config["decoder_dim"],
        spatial_size=tuple(config["spatial_size"]),
        condition_dim=config["condition_dim"],
        condition_channels=config["condition_channels"],
        min_std=config["min_std"],
    )


def maybe_limit(loader, max_batches):
    for idx, batch in enumerate(loader):
        if max_batches is not None and idx >= max_batches:
            break
        yield batch


def kl_scale_for_epoch(epoch: int, config: dict):
    warmup = config.get("kl_warmup_epochs", 0)
    if warmup <= 0:
        return config["kl_weight"]
    return config["kl_weight"] * min(1.0, max(0.0, epoch / float(warmup)))


def detach_state(state):
    if torch.is_tensor(state):
        return state.detach()
    if isinstance(state, tuple):
        return tuple(detach_state(item) for item in state)
    if isinstance(state, list):
        return [detach_state(item) for item in state]
    if isinstance(state, dict):
        return {key: detach_state(value) for key, value in state.items()}
    return state


def model_condition_context(model, condition, batch_size: int, device, dtype, condition_map=None):
    if condition_map is not None:
        try:
            return model.condition_map(
                condition,
                batch_size,
                device,
                dtype,
                spatial_condition=condition_map,
            )
        except TypeError:
            pass
    return model.condition_map(condition, batch_size, device, dtype)


def model_forward_sequence(model, frames, condition=None, condition_map=None):
    if condition_map is not None:
        try:
            return model.forward_sequence(frames, condition=condition, condition_map=condition_map)
        except TypeError:
            pass
    return model.forward_sequence(frames, condition=condition)


def preserve_condition_channels(x_pred, current, config):
    input_channels = int(config.get("input_field_channels") or x_pred.size(1))
    pred_channels = int(config.get("pred_channels") or input_channels)
    if pred_channels >= input_channels:
        return x_pred
    if x_pred.size(1) != input_channels or current.size(1) != input_channels:
        return x_pred
    x_next = x_pred.clone()
    x_next[:, pred_channels:input_channels] = current[:, pred_channels:input_channels]
    return x_next


def model_rollout(model, context_frames, pred_steps: int, condition=None, condition_map=None):
    config = getattr(model, "_rollout_config", None)
    if config is not None and int(config.get("pred_channels") or 0) < int(config.get("input_field_channels") or 0):
        return differentiable_prior_rollout(
            model,
            context_frames,
            pred_steps,
            condition=condition,
            condition_map=condition_map,
            detach_context=False,
        )
    if condition_map is not None:
        try:
            return model.rollout(context_frames, pred_steps, condition=condition, condition_map=condition_map)
        except TypeError:
            pass
    return model.rollout(context_frames, pred_steps, condition=condition)


def batch_condition_map(batch, device):
    condition_map = batch.get("condition_map") if isinstance(batch, dict) else None
    if condition_map is None:
        return None
    if condition_map.numel() == 0:
        return None
    return condition_map.to(device, non_blocking=(device.type == "cuda"))


def differentiable_prior_rollout(
    model,
    context_frames,
    pred_steps: int,
    condition=None,
    condition_map=None,
    detach_context: bool = True,
):
    config = getattr(model, "_rollout_config", {})
    batch_size = context_frames.size(0)
    h, z = model.init_state(batch_size, context_frames.device, context_frames.dtype)
    c_map = model_condition_context(
        model,
        condition,
        batch_size,
        context_frames.device,
        context_frames.dtype,
        condition_map=condition_map,
    )
    current = context_frames[:, 0]

    for step in range(context_frames.size(1)):
        obs = model.observe_step(context_frames[:, step], h, z, c_map, deterministic=True)
        h, z = obs["h"], obs["z"]
        current = context_frames[:, step]

    if detach_context:
        # Physics loss should regularize the inference-time prior rollout, not
        # teach the posterior encoder to hide residuals in the context state.
        h = detach_state(h)
        z = detach_state(z)
        current = current.detach()

    preds = []
    for _ in range(pred_steps):
        if hasattr(model, "prior_predict_next"):
            pred = model.prior_predict_next(current, h, z, c_map, deterministic=True)
            current = preserve_condition_channels(pred["x_pred"], current, config)
        else:
            pred = model.prior_reconstruct_next(h, z, c_map, deterministic=True)
            current = preserve_condition_channels(pred["x_pred"], current, config)
        h, z = pred["h"], pred["z"]
        preds.append(current)
    return torch.stack(preds, dim=1)


def compute_training_rollout_losses(model, frames, condition, outputs, config, condition_map=None, pde_params=None):
    zero = torch.zeros((), device=frames.device, dtype=frames.dtype)
    physics_loss = zero
    prior_rollout_loss = zero
    target = config.get("physics_target", "prior_rollout")
    physics_enabled = (
        config.get("physics_loss", "none") != "none"
        and (
            config.get("physics_weight", 0.0) > 0.0
            or ("physics" in adaptive_loss_names(config))
        )
    )
    needs_prior = (
        config.get("prior_rollout_weight", 0.0) > 0.0
        or (physics_enabled and target in {"prior_rollout", "both"})
    )

    if physics_enabled and target in {"reconstruction", "both"}:
        pde_fields = prediction_view(outputs["recons"], config, frames.size(2))
        physics_loss = pde_residual_loss(pde_fields, config, pde_params=pde_params)

    if needs_prior:
        context_steps = int(config.get("train_rollout_context") or config.get("rollout_context", 10))
        rollout_steps = int(config.get("train_rollout_steps", 1))
        needed = context_steps + rollout_steps
        if frames.size(1) < needed:
            raise ValueError(
                f"training rollout needs seq_len >= train_rollout_context + train_rollout_steps, "
                f"got seq_len={frames.size(1)}, train_rollout_context={context_steps}, "
                f"train_rollout_steps={rollout_steps}"
            )
        context = frames[:, :context_steps]
        pred_rollout = differentiable_prior_rollout(
            model,
            context,
            rollout_steps,
            condition=condition,
            condition_map=condition_map,
            detach_context=bool(config.get("physics_detach_context", True)),
        )
        targets = frames[:, context_steps:needed]
        if config.get("prior_rollout_weight", 0.0) > 0.0:
            prior_rollout_loss = F.mse_loss(
                prediction_view(pred_rollout, config, frames.size(2)),
                prediction_view(targets, config, frames.size(2)),
            )
        if physics_enabled and target in {"prior_rollout", "both"}:
            physics_context_frames = max(1, int(config.get("physics_context_frames", 1)))
            physics_context_frames = min(physics_context_frames, context.size(1))
            pde_context = context[:, -physics_context_frames:].detach()
            pde_sequence = torch.cat([pde_context, pred_rollout], dim=1)
            pde_rollout = prediction_view(pde_sequence, config, frames.size(2))
            prior_physics = pde_residual_loss(pde_rollout, config, pde_params=pde_params)
            if target == "both":
                physics_loss = 0.5 * (physics_loss + prior_physics)
            else:
                physics_loss = prior_physics

    return physics_loss, prior_rollout_loss


def denormalize_for_metrics(frames, config):
    stats = config.get("metric_normalization") or {}
    if not stats.get("enabled", False):
        return frames
    channels = frames.size(2)
    mean = torch.tensor(stats["mean"], device=frames.device, dtype=frames.dtype).flatten()
    std = torch.tensor(stats["std"], device=frames.device, dtype=frames.dtype).flatten()
    if mean.numel() == 1:
        mean = mean.repeat(channels)
    elif mean.numel() > channels:
        mean = mean[:channels]
    elif mean.numel() != channels:
        raise ValueError(f"Normalization mean has {mean.numel()} channels but frames have {channels} channels.")
    if std.numel() == 1:
        std = std.repeat(channels)
    elif std.numel() > channels:
        std = std[:channels]
    elif std.numel() != channels:
        raise ValueError(f"Normalization std has {std.numel()} channels but frames have {channels} channels.")
    mean = mean.view(1, 1, channels, 1, 1)
    std = std.view(1, 1, channels, 1, 1)
    return frames * std + mean


def relative_l2(pred, target):
    pred_flat = pred.flatten(1)
    target_flat = target.flatten(1)
    diff_norm = torch.linalg.norm(pred_flat - target_flat, ord=2, dim=1)
    target_norm = torch.linalg.norm(target_flat, ord=2, dim=1)
    return (diff_norm / target_norm.clamp_min(1e-6)).mean()


def prediction_view(states, config, fallback_channels: int):
    input_channels = int(config.get("input_field_channels") or fallback_channels)
    pred_channels = int(config.get("pred_channels") or config.get("physical_field_channels") or fallback_channels)
    pred_channels = min(pred_channels, input_channels)
    if states.size(2) == input_channels:
        return states[:, :, :pred_channels]
    if states.size(2) > input_channels and states.size(2) % input_channels == 0:
        return states[:, :, -input_channels:][:, :, :pred_channels]
    return unpack_state_last_frame(states, pred_channels)


def run_epoch(model, loader, optimizer, device, config, train: bool, label: str, epoch: int, loss_weighter=None):
    model.train(train)
    totals = {
        "loss": 0.0,
        "recon": 0.0,
        "kl": 0.0,
        "dyn_kl": 0.0,
        "rep_kl": 0.0,
        "z_align": 0.0,
        "physics": 0.0,
        "prior_rollout": 0.0,
    }
    if loss_weighter is not None:
        for name in loss_weighter.names:
            totals[f"weight_{name}"] = 0.0
    steps = 0
    max_batches = config["max_train_batches"] if train else config["max_eval_batches"]
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    iterator = tqdm(maybe_limit(loader, max_batches), total=total_batches, desc=label, leave=False, dynamic_ncols=True)
    context = torch.enable_grad() if train else torch.no_grad()
    grad_accum_steps = max(1, int(config.get("grad_accum_steps", 1))) if train else 1
    pending_optimizer_step = False
    if train:
        optimizer.zero_grad(set_to_none=True)
    with context:
        for batch in iterator:
            frames = batch["frames"].to(device, non_blocking=(device.type == "cuda"))
            model_frames = pack_state_windows(frames, state_window_size(config))
            condition = batch["condition"].to(device, non_blocking=(device.type == "cuda"))
            if condition.size(1) == 0:
                condition = None
            condition_map = batch_condition_map(batch, device)
            pde_params = batch.get("pde_params") if isinstance(batch, dict) else None
            if pde_params is not None:
                pde_params = pde_params.to(device, non_blocking=(device.type == "cuda"))
            outputs = model_forward_sequence(model, model_frames, condition=condition, condition_map=condition_map)
            recon_loss = F.mse_loss(
                prediction_view(outputs["recons"], config, frames.size(2)),
                prediction_view(model_frames, config, frames.size(2)),
            )
            raw_kl = outputs["kl"]
            dyn_kl = outputs["dyn_kl"]
            rep_kl = outputs["rep_kl"]
            z_align_loss = outputs.get("z_align")
            if z_align_loss is None:
                z_align_loss = torch.zeros((), device=frames.device, dtype=frames.dtype)
            kl_loss = config["dyn_kl_weight"] * dyn_kl + config["rep_kl_weight"] * rep_kl
            physics_loss, prior_rollout_loss = compute_training_rollout_losses(
                model,
                model_frames,
                condition,
                outputs,
                config,
                condition_map=condition_map,
                pde_params=pde_params,
            )
            loss_map = {
                "recon": recon_loss,
                "kl": kl_loss,
                "physics": physics_loss,
                "prior_rollout": prior_rollout_loss,
                "z_align": z_align_loss,
            }
            if loss_weighter is None:
                loss = (
                    config["recon_weight"] * recon_loss
                    + kl_scale_for_epoch(epoch, config) * kl_loss
                    + float(config.get("z_align_weight", 0.0)) * z_align_loss
                    + config.get("prior_rollout_weight", 0.0) * prior_rollout_loss
                    + config.get("physics_weight", 0.0) * physics_loss
                )
            else:
                loss = loss_weighter(loss_map)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{label} encountered non-finite loss: "
                    f"loss={float(loss.detach().cpu())} "
                    f"recon={float(recon_loss.detach().cpu())} "
                    f"kl={float(raw_kl.detach().cpu())} "
                    f"z_align={float(z_align_loss.detach().cpu())} "
                    f"prior={float(prior_rollout_loss.detach().cpu())} "
                    f"physics={float(physics_loss.detach().cpu())}"
                )
            if train:
                (loss / grad_accum_steps).backward()
                pending_optimizer_step = True
                if (steps + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if loss_weighter is not None:
                        torch.nn.utils.clip_grad_norm_(loss_weighter.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending_optimizer_step = False
            totals["loss"] += float(loss.item())
            totals["recon"] += float(recon_loss.item())
            totals["kl"] += float(raw_kl.item())
            totals["dyn_kl"] += float(outputs["dyn_kl"].item())
            totals["rep_kl"] += float(outputs["rep_kl"].item())
            totals["z_align"] += float(z_align_loss.item())
            totals["physics"] += float(physics_loss.item())
            totals["prior_rollout"] += float(prior_rollout_loss.item())
            if loss_weighter is not None:
                weights = loss_weighter.current_weights()
                for idx, name in enumerate(loss_weighter.names):
                    totals[f"weight_{name}"] += float(weights[idx].item())
            steps += 1
            iterator.set_postfix(loss=f"{totals['loss'] / steps:.4e}")
    if train and pending_optimizer_step:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if loss_weighter is not None:
            torch.nn.utils.clip_grad_norm_(loss_weighter.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    if steps == 0:
        raise RuntimeError(f"{label} did not run any batches.")
    return {key: value / steps for key, value in totals.items()}


@torch.no_grad()
def evaluate_rollout(model, loader, device, config):
    model.eval()
    mse_by_step = [[] for _ in range(config["rollout_steps"])]
    sse_by_step = [0.0 for _ in range(config["rollout_steps"])]
    target_sq_by_step = [0.0 for _ in range(config["rollout_steps"])]
    rel_l2_by_step = [0.0 for _ in range(config["rollout_steps"])]
    rel_l2_1st = 0.0
    rel_l2_half = 0.0
    rel_l2_full = 0.0
    sample_count = 0
    for batch_idx, batch in enumerate(loader):
        if config["max_eval_batches"] is not None and batch_idx >= config["max_eval_batches"]:
            break
        frames = batch["frames"].to(device, non_blocking=(device.type == "cuda"))
        model_frames = pack_state_windows(frames, state_window_size(config))
        condition = batch["condition"].to(device, non_blocking=(device.type == "cuda"))
        if condition.size(1) == 0:
            condition = None
        condition_map = batch_condition_map(batch, device)
        needed = config["rollout_context"] + config["rollout_steps"]
        if model_frames.size(1) < needed:
            continue
        context = model_frames[:, : config["rollout_context"]]
        targets = model_frames[:, config["rollout_context"] : needed]
        preds = model_rollout(model, context, config["rollout_steps"], condition=condition, condition_map=condition_map)
        preds = prediction_view(preds, config, frames.size(2))
        targets = prediction_view(targets, config, frames.size(2))
        metric_preds = denormalize_for_metrics(preds, config)
        metric_targets = denormalize_for_metrics(targets, config)
        batch_size = metric_targets.size(0)
        for step in range(config["rollout_steps"]):
            err = metric_preds[:, step] - metric_targets[:, step]
            mse_by_step[step].append(float((err ** 2).mean().item()))
            sse_by_step[step] += float((err ** 2).sum().item())
            target_sq_by_step[step] += float((metric_targets[:, step] ** 2).sum().item())
            rel_l2_by_step[step] += float(relative_l2(metric_preds[:, step], metric_targets[:, step]).item()) * batch_size
        half_steps = max(1, config["rollout_steps"] // 2)
        rel_l2_1st += float(relative_l2(metric_preds[:, :1], metric_targets[:, :1]).item()) * batch_size
        rel_l2_half += float(relative_l2(metric_preds[:, :half_steps], metric_targets[:, :half_steps]).item()) * batch_size
        rel_l2_full += float(relative_l2(metric_preds, metric_targets).item()) * batch_size
        sample_count += batch_size
    step_metrics = []
    for step, values in enumerate(mse_by_step):
        relative_mse = sse_by_step[step] / max(target_sq_by_step[step], 1e-12)
        step_metrics.append(
            {
                "step": step + 1,
                "mse": float(np.mean(values)) if values else math.nan,
                "relative_mse": float(relative_mse) if values else math.nan,
                "relative_l2": float(rel_l2_by_step[step] / max(sample_count, 1)) if values else math.nan,
            }
        )
    valid = [item["mse"] for item in step_metrics if not math.isnan(item["mse"])]
    valid_rel = [item["relative_mse"] for item in step_metrics if not math.isnan(item["relative_mse"])]
    valid_l2 = [item["relative_l2"] for item in step_metrics if not math.isnan(item["relative_l2"])]
    pita_l2_step = float(np.mean(valid_l2)) if valid_l2 else math.nan
    pita_l2_full = float(rel_l2_full / max(sample_count, 1)) if valid else math.nan
    return {
        "step_metrics": step_metrics,
        "avg_mse": float(np.mean(valid)) if valid else math.nan,
        "final_mse": float(valid[-1]) if valid else math.nan,
        "avg_relative_mse": float(np.mean(valid_rel)) if valid_rel else math.nan,
        "final_relative_mse": float(valid_rel[-1]) if valid_rel else math.nan,
        "relative_l2_1st": float(rel_l2_1st / max(sample_count, 1)) if valid else math.nan,
        "relative_l2_half": float(rel_l2_half / max(sample_count, 1)) if valid else math.nan,
        "relative_l2": pita_l2_full,
        "final_relative_l2": step_metrics[-1]["relative_l2"] if valid else math.nan,
        "pita_l2_step": pita_l2_step,
        "pita_l2_full": pita_l2_full,
        "pita_l2_step_by_step": valid_l2,
        "num_samples": sample_count,
    }


def main():
    args = parse_args()
    needed_seq_len = max(1, args.state_window) + args.rollout_context + args.rollout_steps - 1
    if args.seq_len < needed_seq_len:
        raise ValueError("--seq-len must be >= --state-window + --rollout-context + --rollout-steps - 1.")
    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    config = build_config(args, device)
    (train_loader, val_loader, test_loader), dataset_summary = create_rssm_pde_dataloaders(config)
    config["pred_channels"] = dataset_summary.get("pred_channels", dataset_summary["channels"])
    config["physical_field_channels"] = config["pred_channels"]
    config["input_field_channels"] = dataset_summary["channels"]
    config["field_channels"] = dataset_summary["channels"] * state_window_size(config)
    config["spatial_size"] = dataset_summary["spatial_size"]
    config["metric_normalization"] = dataset_summary.get("normalization", {"enabled": False})

    model = build_model(config).to(device)
    model._rollout_config = config
    loss_weighter = build_loss_weighter(config, device)
    optimizer_params = list(model.parameters())
    if loss_weighter is not None:
        optimizer_params += list(loss_weighter.parameters())
        config["adaptive_loss_names"] = list(loss_weighter.names)
        config["adaptive_loss_weights_initial"] = loss_weighter.summary()
    optimizer = AdamW(optimizer_params, lr=config["learning_rate"],
                      weight_decay=config.get("weight_decay", 0.0))
    scheduler = CosineAnnealingLR(optimizer, T_max=config["num_epochs"])

    run_dir = Path(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_model.pt"
    summary_path = run_dir / "summary.json"
    history = {"train": [], "val": [], "lr": []}
    best_val = math.inf
    best_epoch = 0
    patience = 0
    start = time.time()

    for epoch in range(1, config["num_epochs"] + 1):
        epoch_start = time.time()
        train_parts = run_epoch(model, train_loader, optimizer, device, config, True, f"rssm v0 train {epoch}/{config['num_epochs']}", epoch, loss_weighter=loss_weighter)
        val_parts = run_epoch(model, val_loader, optimizer, device, config, False, f"rssm v0 val {epoch}/{config['num_epochs']}", epoch, loss_weighter=loss_weighter)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history["train"].append(train_parts)
        history["val"].append(val_parts)
        history["lr"].append(lr)
        print(
            f"[rssm_pde_v0] Epoch {epoch}/{config['num_epochs']} ({time.time() - epoch_start:.1f}s) "
            f"train={train_parts['loss']:.6e} val={val_parts['loss']:.6e} "
            f"recon={val_parts['recon']:.6e} kl={val_parts['kl']:.6e} "
            f"dyn={val_parts['dyn_kl']:.6e} rep={val_parts['rep_kl']:.6e} "
            f"prior={val_parts['prior_rollout']:.6e} physics={val_parts['physics']:.6e}"
        )
        if val_parts["loss"] < best_val:
            best_val = val_parts["loss"]
            best_epoch = epoch
            patience = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "loss_weighter_state_dict": loss_weighter.state_dict() if loss_weighter is not None else None,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val,
                    "config": config,
                    "dataset_summary": dataset_summary,
                },
                checkpoint_path,
            )
        else:
            patience += 1
            if patience >= config["patience"]:
                print(f"[rssm_pde_v0] Early stopping at epoch {epoch}")
                break
        write_json(
            summary_path,
            {
                "status": "running",
                "run_dir": str(run_dir),
                "config": config,
                "dataset_summary": dataset_summary,
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "history": history,
                "adaptive_loss_weights": loss_weighter.summary() if loss_weighter is not None else None,
            },
        )

    best = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(best["model_state_dict"])
    if loss_weighter is not None and best.get("loss_weighter_state_dict") is not None:
        loss_weighter.load_state_dict(best["loss_weighter_state_dict"])
    rollout_val = evaluate_rollout(model, val_loader, device, config)
    rollout_test = evaluate_rollout(model, test_loader, device, config)
    summary = {
        "status": "completed",
        "run_dir": str(run_dir),
        "config": config,
        "dataset_summary": dataset_summary,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "rollout_val": rollout_val,
        "rollout_test": rollout_test,
        "runtime_minutes": (time.time() - start) / 60.0,
        "history": history,
        "adaptive_loss_weights": loss_weighter.summary() if loss_weighter is not None else None,
        "checkpoint_path": str(checkpoint_path),
    }
    write_json(summary_path, summary)
    print(f"\nRSSM-PDE-v0 complete: {run_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(
        f"test avg_relative_mse={rollout_test['avg_relative_mse']:.6e} "
        f"final_relative_mse={rollout_test['final_relative_mse']:.6e}"
    )
    print(
        f"test pita_l2_step={rollout_test['pita_l2_step']:.6e} "
        f"pita_l2_full={rollout_test['pita_l2_full']:.6e}"
    )


if __name__ == "__main__":
    main()
