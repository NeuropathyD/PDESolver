from pathlib import Path
import os
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import math
import time
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm

import scripts.train_rssm_pde_v0 as base
import scripts.train_rssm_pde_v6 as v6_train
from models.rssm_pde_v6_1 import RSSMPDEV61Model, lowpass_filter_2d
from rssm_pde_data import create_rssm_pde_dataloaders
from temporal_state import pack_state_windows, state_window_size


def _extract_v6_1_extra_args(argv):
    cleaned = [argv[0]]
    extras = {
        "lowpass_modes1": 0,
        "lowpass_modes2": 0,
        "detail_alpha": 1.0,
        "gate_detail_init": 0.2,
        "lowpass_loss_weight": 0.1,
        "detail_mag_weight": 1.0e-4,
        "gate_sparsity_weight": 0.0,
    }
    idx = 1
    while idx < len(argv):
        item = argv[idx]
        matched = False
        for name in tuple(extras):
            flag = "--" + name.replace("_", "-")
            if item == flag:
                if idx + 1 >= len(argv):
                    raise ValueError(f"{flag} requires a value.")
                value = argv[idx + 1]
                extras[name] = int(value) if name in {"lowpass_modes1", "lowpass_modes2"} else float(value)
                idx += 2
                matched = True
                break
            if item.startswith(flag + "="):
                value = item.split("=", 1)[1]
                extras[name] = int(value) if name in {"lowpass_modes1", "lowpass_modes2"} else float(value)
                idx += 1
                matched = True
                break
        if not matched:
            cleaned.append(item)
            idx += 1
    return cleaned, extras


def parse_args():
    original_argv = sys.argv
    cleaned_argv, extras = _extract_v6_1_extra_args(sys.argv)
    sys.argv = cleaned_argv
    try:
        try:
            args = v6_train.parse_args()
        except SystemExit as exc:
            if exc.code == 0 and any(item in {"-h", "--help"} for item in original_argv[1:]):
                print("\nRSSM-PDE-v6.1 options:")
                print("  --lowpass-modes1 INT        Low branch Fourier modes on height. 0 follows --fno-modes1.")
                print("  --lowpass-modes2 INT        Low branch Fourier modes on rFFT width. 0 follows --fno-modes2.")
                print("  --detail-alpha FLOAT        Scale applied to gated detail residual.")
                print("  --gate-detail-init FLOAT    Initial sigmoid gate probability for detail branch.")
                print("  --lowpass-loss-weight FLOAT Auxiliary low-pass branch target weight.")
                print("  --detail-mag-weight FLOAT   Detail residual magnitude penalty.")
                print("  --gate-sparsity-weight FLOAT Optional gate mean penalty.")
            raise
    finally:
        sys.argv = original_argv
    args.lowpass_modes1 = extras["lowpass_modes1"]
    args.lowpass_modes2 = extras["lowpass_modes2"]
    args.detail_alpha = extras["detail_alpha"]
    args.gate_detail_init = extras["gate_detail_init"]
    args.lowpass_loss_weight = extras["lowpass_loss_weight"]
    args.detail_mag_weight = extras["detail_mag_weight"]
    args.gate_sparsity_weight = extras["gate_sparsity_weight"]
    if args.output_root == "./results/rssm_pde_v6":
        args.output_root = "./results/rssm_pde_v6_1"
    return args


def build_config(args, device):
    requested_state_window = max(1, int(getattr(args, "state_window", 1)))
    needed_seq_len = requested_state_window + int(args.rollout_context) + int(args.rollout_steps) - 1
    if int(args.seq_len) < needed_seq_len:
        raise ValueError("--seq-len must be >= --state-window + --rollout-context + --rollout-steps - 1.")

    original_state_window = getattr(args, "state_window", 1)
    args.state_window = 1
    try:
        config = v6_train.build_config(args, device)
    finally:
        args.state_window = original_state_window
    lowpass_modes1 = int(args.lowpass_modes1) if int(args.lowpass_modes1) > 0 else int(config.get("fno_modes1", config["fno_modes"]))
    lowpass_modes2 = int(args.lowpass_modes2) if int(args.lowpass_modes2) > 0 else int(config.get("fno_modes2", config["fno_modes"]))
    config.update(
        {
            "architecture": "rssm_pde_v6_1_lowfreq_detail_gated_decoder",
            "state_window": requested_state_window,
            "lowpass_modes1": lowpass_modes1,
            "lowpass_modes2": lowpass_modes2,
            "detail_alpha": float(args.detail_alpha),
            "gate_detail_init": float(args.gate_detail_init),
            "lowpass_loss_weight": float(args.lowpass_loss_weight),
            "detail_mag_weight": float(args.detail_mag_weight),
            "gate_sparsity_weight": float(args.gate_sparsity_weight),
        }
    )
    return config


def build_model(config):
    return RSSMPDEV61Model(
        field_channels=config["field_channels"],
        hidden_dim=config["hidden_dim"],
        latent_channels=config["latent_channels"],
        decoder_dim=config["decoder_dim"],
        spatial_size=tuple(config["spatial_size"]),
        fno_modes=config["fno_modes"],
        fno_modes1=config.get("fno_modes1"),
        fno_modes2=config.get("fno_modes2"),
        fno_layers=config["fno_layers"],
        condition_dim=config["condition_dim"],
        condition_channels=config["condition_channels"],
        min_std=config["min_std"],
        latent_integrator=config.get("latent_integrator", "euler"),
        latent_dt=config["latent_dt"],
        attention_depth=config["attention_depth"],
        attention_heads=config["attention_heads"],
        lowpass_modes1=config.get("lowpass_modes1", config.get("fno_modes1", config["fno_modes"])),
        lowpass_modes2=config.get("lowpass_modes2", config.get("fno_modes2", config["fno_modes"])),
        detail_alpha=config.get("detail_alpha", 1.0),
        gate_detail_init=config.get("gate_detail_init", 0.2),
    )


def lowpass_target(target, config):
    return lowpass_filter_2d(target, int(config.get("lowpass_modes1", 0)), int(config.get("lowpass_modes2", 0)))


def run_epoch_v6_1(model, loader, optimizer, device, config, train: bool, label: str, epoch: int):
    model.train(train)
    totals = {
        "loss": 0.0,
        "post_recon": 0.0,
        "prior_recon": 0.0,
        "prior_rollout": 0.0,
        "lowpass": 0.0,
        "detail_mag": 0.0,
        "gate_sparsity": 0.0,
        "gate_mean": 0.0,
        "kl": 0.0,
        "dyn_kl": 0.0,
        "rep_kl": 0.0,
        "g_align": 0.0,
    }
    steps = 0
    max_batches = config["max_train_batches"] if train else config["max_eval_batches"]
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    iterator = tqdm(base.maybe_limit(loader, max_batches), total=total_batches, desc=label, leave=False, dynamic_ncols=True)
    context = torch.enable_grad() if train else torch.no_grad()
    grad_accum_steps = max(1, int(config.get("grad_accum_steps", 1))) if train else 1
    pending_optimizer_step = False

    if train:
        optimizer.zero_grad(set_to_none=True)

    with context:
        for batch in iterator:
            frames = batch["frames"].to(device, non_blocking=(device.type == "cuda"))
            model_frames = pack_state_windows(frames, state_window_size(config))
            condition = v6_train._batch_condition(batch, device)

            outputs = model.forward_reconstruction(
                model_frames,
                condition=condition,
                deterministic_posterior=not train,
            )
            target = v6_train._metric_view(model_frames, config, frames.size(2))
            post = v6_train._metric_view(outputs["recons"], config, frames.size(2))
            prior = v6_train._metric_view(outputs["prior_recons"], config, frames.size(2))
            low = v6_train._metric_view(outputs["low_recons"], config, frames.size(2))
            detail = v6_train._metric_view(outputs["detail_recons"], config, frames.size(2))

            post_recon_loss = F.mse_loss(post, target)
            prior_recon_loss = F.mse_loss(prior, target)
            lowpass_loss = F.mse_loss(low, lowpass_target(target, config))
            detail_mag_loss = detail.pow(2).mean()
            gate_sparsity_loss = outputs["gate_recons"].mean()
            if float(config.get("prior_rollout_weight", 0.0)) > 0.0:
                prior_rollout_loss = v6_train._prior_rollout_loss(model, model_frames, condition, config, frames.size(2))
            else:
                prior_rollout_loss = torch.zeros((), device=frames.device, dtype=frames.dtype)

            raw_kl = outputs["kl"]
            dyn_kl = outputs["dyn_kl"]
            rep_kl = outputs["rep_kl"]
            g_align_loss = outputs["g_align"]
            kl_loss = config["dyn_kl_weight"] * dyn_kl + config["rep_kl_weight"] * rep_kl
            loss = (
                float(config.get("recon_weight", 1.0)) * post_recon_loss
                + float(config.get("prior_recon_weight", 0.0)) * prior_recon_loss
                + float(config.get("prior_rollout_weight", 0.0)) * prior_rollout_loss
                + float(config.get("lowpass_loss_weight", 0.0)) * lowpass_loss
                + float(config.get("detail_mag_weight", 0.0)) * detail_mag_loss
                + float(config.get("gate_sparsity_weight", 0.0)) * gate_sparsity_loss
                + base.kl_scale_for_epoch(epoch, config) * kl_loss
                + float(config.get("z_align_weight", 0.0)) * g_align_loss
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{label} encountered non-finite loss: "
                    f"loss={float(loss.detach().cpu())} "
                    f"post_recon={float(post_recon_loss.detach().cpu())} "
                    f"prior_rollout={float(prior_rollout_loss.detach().cpu())} "
                    f"lowpass={float(lowpass_loss.detach().cpu())} "
                    f"detail_mag={float(detail_mag_loss.detach().cpu())} "
                    f"kl={float(raw_kl.detach().cpu())}"
                )

            if train:
                (loss / grad_accum_steps).backward()
                pending_optimizer_step = True
                if (steps + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending_optimizer_step = False

            totals["loss"] += float(loss.item())
            totals["post_recon"] += float(post_recon_loss.item())
            totals["prior_recon"] += float(prior_recon_loss.item())
            totals["prior_rollout"] += float(prior_rollout_loss.item())
            totals["lowpass"] += float(lowpass_loss.item())
            totals["detail_mag"] += float(detail_mag_loss.item())
            totals["gate_sparsity"] += float(gate_sparsity_loss.item())
            totals["gate_mean"] += float(outputs["gate_recons"].mean().item())
            totals["kl"] += float(raw_kl.item())
            totals["dyn_kl"] += float(dyn_kl.item())
            totals["rep_kl"] += float(rep_kl.item())
            totals["g_align"] += float(g_align_loss.item())
            steps += 1
            iterator.set_postfix(loss=f"{totals['loss'] / steps:.4e}", low=f"{totals['lowpass'] / steps:.4e}")

    if train and pending_optimizer_step:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    if steps == 0:
        raise RuntimeError(f"{label} did not run any batches.")
    return {key: value / steps for key, value in totals.items()}


def main():
    args = parse_args()
    base.set_seed(args.seed)
    device = base.resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    config = build_config(args, device)
    (train_loader, val_loader, test_loader), dataset_summary = create_rssm_pde_dataloaders(config)
    train_loader, limited_train_samples = v6_train.limit_loader_samples(train_loader, getattr(args, "max_train_samples", None))
    val_loader, limited_val_samples = v6_train.limit_loader_samples(val_loader, getattr(args, "max_val_samples", None))
    test_loader, limited_test_samples = v6_train.limit_loader_samples(test_loader, getattr(args, "max_test_samples", None))
    for key, value in (("train", limited_train_samples), ("val", limited_val_samples), ("test", limited_test_samples)):
        if value is not None:
            dataset_summary[f"{key}_size_original"] = dataset_summary.get(f"{key}_size")
            dataset_summary[f"{key}_size"] = value
            dataset_summary[f"{key}_size_limited_by"] = f"max_{key}_samples"

    config["pred_channels"] = dataset_summary.get("pred_channels", dataset_summary["channels"])
    config["physical_field_channels"] = config["pred_channels"]
    config["input_field_channels"] = dataset_summary["channels"]
    config["field_channels"] = dataset_summary["channels"] * state_window_size(config)
    config["spatial_size"] = dataset_summary["spatial_size"]
    config["metric_normalization"] = dataset_summary.get("normalization", {"enabled": False})

    model = build_model(config).to(device)
    optimizer = AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = CosineAnnealingLR(optimizer, T_max=config["num_epochs"])

    run_dir = Path(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_model.pt"
    weights_path = run_dir / "best_model_weights.pt"
    summary_path = run_dir / "summary.json"
    history = {"train": [], "val": [], "lr": []}
    best_val = math.inf
    best_epoch = 0
    patience = 0
    start = time.time()

    for epoch in range(1, config["num_epochs"] + 1):
        epoch_start = time.time()
        train_parts = run_epoch_v6_1(model, train_loader, optimizer, device, config, True, f"rssm v6.1 train {epoch}/{config['num_epochs']}", epoch)
        val_parts = run_epoch_v6_1(model, val_loader, optimizer, device, config, False, f"rssm v6.1 val {epoch}/{config['num_epochs']}", epoch)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history["train"].append(train_parts)
        history["val"].append(val_parts)
        history["lr"].append(lr)
        print(
            f"[rssm_pde_v6_1] Epoch {epoch}/{config['num_epochs']} ({time.time() - epoch_start:.1f}s) "
            f"train={train_parts['loss']:.6e} val={val_parts['loss']:.6e} "
            f"post={val_parts['post_recon']:.6e} rollout={val_parts['prior_rollout']:.6e} "
            f"low={val_parts['lowpass']:.6e} detail={val_parts['detail_mag']:.6e} "
            f"gate={val_parts['gate_mean']:.4f} kl={val_parts['kl']:.6e}"
        )

        if val_parts["loss"] < best_val:
            best_val = val_parts["loss"]
            best_epoch = epoch
            patience = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val,
                    "config": config,
                    "dataset_summary": dataset_summary,
                },
                checkpoint_path,
            )
            torch.save(model.state_dict(), weights_path)
        else:
            patience += 1
            if patience >= config["patience"]:
                print(f"[rssm_pde_v6_1] Early stopping at epoch {epoch}")
                break

        base.write_json(
            summary_path,
            {
                "status": "running",
                "run_dir": str(run_dir),
                "config": config,
                "dataset_summary": dataset_summary,
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "history": history,
                "checkpoint_path": str(checkpoint_path),
                "weights_path": str(weights_path),
            },
        )

    best = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(best["model_state_dict"])
    recon_val = v6_train.evaluate_reconstruction(model, val_loader, device, config)
    recon_test = v6_train.evaluate_reconstruction(model, test_loader, device, config)
    summary = {
        "status": "completed",
        "run_dir": str(run_dir),
        "config": config,
        "dataset_summary": dataset_summary,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "recon_val": recon_val,
        "recon_test": recon_test,
        "runtime_minutes": (time.time() - start) / 60.0,
        "history": history,
        "checkpoint_path": str(checkpoint_path),
        "weights_path": str(weights_path),
    }
    base.write_json(summary_path, summary)
    print(f"\nRSSM-PDE-v6.1 complete: {run_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"weights: {weights_path}")
    print(
        f"test post_mse={recon_test['post_mse']:.6e} post_relative_l2={recon_test['post_relative_l2']:.6e} "
        f"prior_mse={recon_test['prior_mse']:.6e} prior_relative_l2={recon_test['prior_relative_l2']:.6e}"
    )


if __name__ == "__main__":
    main()
