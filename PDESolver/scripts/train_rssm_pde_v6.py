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
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

import scripts.train_rssm_pde_v0 as base
import scripts.train_rssm_pde_v2 as v2_train
from models.rssm_pde_v6 import RSSMPDEV6Model
from rssm_pde_data import CFDBENCH_CONDITION_KEYS, CFDBENCH_SUBSETS, CFDBENCH_TASKS, create_rssm_pde_dataloaders
from temporal_state import pack_state_windows, state_window_size


def _extract_v6_extra_args(argv):
    cleaned = [argv[0]]
    extras = {
        "latent_integrator": "euler",
        "latent_dt": 1.0,
        "latent_substeps": 1,
        "attention_depth": 1,
        "attention_heads": 4,
        "prior_recon_weight": 0.0,
        "fno_modes1": 0,
        "fno_modes2": 0,
        "max_train_samples": None,
        "max_val_samples": None,
        "max_test_samples": None,
    }
    ignored_compat_flags = {"--trend-loss-weight", "--prior-loss-weight"}
    idx = 1
    while idx < len(argv):
        item = argv[idx]
        matched = False
        if item in ignored_compat_flags:
            if idx + 1 >= len(argv):
                raise ValueError(f"{item} requires a value.")
            idx += 2
            continue
        if any(item.startswith(flag + "=") for flag in ignored_compat_flags):
            idx += 1
            continue
        for name in tuple(extras):
            flag = "--" + name.replace("_", "-")
            if item == flag:
                if idx + 1 >= len(argv):
                    raise ValueError(f"{flag} requires a value.")
                value = argv[idx + 1]
                if name == "latent_integrator":
                    extras[name] = value
                else:
                    extras[name] = (
                        int(value)
                        if name
                        in {
                            "attention_depth",
                            "attention_heads",
                            "latent_substeps",
                            "fno_modes1",
                            "fno_modes2",
                            "max_train_samples",
                            "max_val_samples",
                            "max_test_samples",
                        }
                        else float(value)
                    )
                idx += 2
                matched = True
                break
            if item.startswith(flag + "="):
                value = item.split("=", 1)[1]
                if name == "latent_integrator":
                    extras[name] = value
                else:
                    extras[name] = (
                        int(value)
                        if name
                        in {
                            "attention_depth",
                            "attention_heads",
                            "latent_substeps",
                            "fno_modes1",
                            "fno_modes2",
                            "max_train_samples",
                            "max_val_samples",
                            "max_test_samples",
                        }
                        else float(value)
                    )
                idx += 1
                matched = True
                break
        if not matched:
            cleaned.append(item)
            idx += 1
    return cleaned, extras


def parse_args():
    original_argv = sys.argv
    cleaned_argv, extras = _extract_v6_extra_args(sys.argv)
    sys.argv = cleaned_argv
    try:
        try:
            args = v2_train.parse_args()
        except SystemExit as exc:
            if exc.code == 0 and any(item in {"-h", "--help"} for item in original_argv[1:]):
                print("\nRSSM-PDE-v6 options:")
                print("  --latent-integrator {direct,euler,rk2,midpoint,rk4}  Latent transition/integrator choice.")
                print("  --latent-dt FLOAT          Latent change integration time step.")
                print("  --latent-substeps INT      Shared-weight numerical substeps within one latent transition.")
                print("  --attention-depth INT      Number of self-attention blocks after frame encoding.")
                print("  --attention-heads INT      Number of attention heads.")
                print("  --fno-modes1 INT           Fourier modes on latent height dimension. 0 follows --fno-modes.")
                print("  --fno-modes2 INT           Fourier modes on latent width/rFFT dimension. 0 follows --fno-modes.")
                print("  --prior-recon-weight FLOAT Current-frame reconstruction weight from prior g.")
                print("  --max-train-samples INT    Limit train samples after the case-level split.")
                print("  --max-val-samples INT      Limit validation samples after the case-level split.")
                print("  --max-test-samples INT     Limit test samples after the case-level split.")
                print("  --trend-loss-weight FLOAT  Ignored compatibility option from v4/v5 runners.")
                print("  --prior-loss-weight FLOAT  Ignored compatibility option from v4/v5 runners.")
            raise
    finally:
        sys.argv = original_argv
    args.latent_integrator = extras["latent_integrator"]
    args.latent_dt = extras["latent_dt"]
    args.latent_substeps = extras["latent_substeps"]
    args.attention_depth = extras["attention_depth"]
    args.attention_heads = extras["attention_heads"]
    args.prior_recon_weight = extras["prior_recon_weight"]
    args.fno_modes1 = extras["fno_modes1"]
    args.fno_modes2 = extras["fno_modes2"]
    args.max_train_samples = extras["max_train_samples"]
    args.max_val_samples = extras["max_val_samples"]
    args.max_test_samples = extras["max_test_samples"]
    if args.output_root == "./results/rssm_pde_v2":
        args.output_root = "./results/rssm_pde_v6"
    return args


def build_config(args, device):
    config = v2_train.build_config(args, device)
    condition_map_channels = 0
    if config["dataset"] == "cfdbench" and int(config.get("condition_dim", 0)) == 0:
        config["condition_dim"] = len(CFDBENCH_TASKS) + len(CFDBENCH_SUBSETS) + len(CFDBENCH_CONDITION_KEYS)
    if config["dataset"] == "cfdbench" and int(config.get("condition_channels", 0)) == 0:
        config["condition_channels"] = 8
    if int(config.get("state_window", 1)) != 1:
        raise ValueError("RSSM-PDE-v6 current-frame reconstruction currently requires --state-window 1.")
    latent_integrator = str(args.latent_integrator).lower()
    if latent_integrator == "midpoint":
        latent_integrator = "rk2"
    if latent_integrator not in {"direct", "euler", "rk2", "rk4"}:
        raise ValueError("--latent-integrator must be one of: direct, euler, rk2, midpoint, rk4.")
    if float(args.latent_dt) <= 0.0:
        raise ValueError("--latent-dt must be positive.")
    if int(args.latent_substeps) < 1:
        raise ValueError("--latent-substeps must be at least 1.")
    fno_modes = int(config["fno_modes"])
    fno_modes1 = int(args.fno_modes1) if int(args.fno_modes1) > 0 else fno_modes
    fno_modes2 = int(args.fno_modes2) if int(args.fno_modes2) > 0 else fno_modes
    config.update(
        {
            "architecture": "rssm_pde_v6_fno_g_dynamics_current_recon",
            "condition_map_channels": condition_map_channels,
            "fno_modes1": fno_modes1,
            "fno_modes2": fno_modes2,
            "latent_integrator": latent_integrator,
            "latent_dt": float(args.latent_dt),
            "latent_substeps": int(args.latent_substeps),
            "attention_depth": int(args.attention_depth),
            "attention_heads": int(args.attention_heads),
            "prior_recon_weight": float(args.prior_recon_weight),
            "max_train_samples": args.max_train_samples,
            "max_val_samples": args.max_val_samples,
            "max_test_samples": args.max_test_samples,
            "physics_loss": "none",
            "physics_weight": 0.0,
        }
    )
    return config


def build_model(config):
    return RSSMPDEV6Model(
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
    )


def limit_loader_samples(loader, max_samples):
    if max_samples is None or int(max_samples) <= 0:
        return loader, None
    count = min(int(max_samples), len(loader.dataset))
    limited_dataset = Subset(loader.dataset, list(range(count)))
    limited_loader = DataLoader(
        limited_dataset,
        batch_size=loader.batch_size,
        shuffle=isinstance(loader.sampler, torch.utils.data.RandomSampler),
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
        drop_last=loader.drop_last,
        collate_fn=loader.collate_fn,
    )
    return limited_loader, count


def _batch_condition(batch, device):
    condition = batch["condition"].to(device, non_blocking=(device.type == "cuda"))
    if condition.size(1) == 0:
        return None
    return condition


def _metric_view(states, config, fallback_channels: int):
    return base.prediction_view(states, config, fallback_channels)


def _prior_rollout_loss(model, model_frames, condition, config, fallback_channels: int):
    context_steps = int(config.get("train_rollout_context") or 10)
    rollout_steps = int(config.get("train_rollout_steps") or 1)
    needed = context_steps + rollout_steps
    if model_frames.size(1) < needed:
        raise ValueError(
            f"v6 prior rollout needs seq_len >= train_rollout_context + train_rollout_steps, "
            f"got seq_len={model_frames.size(1)}, context={context_steps}, steps={rollout_steps}"
        )

    batch_size = model_frames.size(0)
    h, z = model.init_state(batch_size, model_frames.device, model_frames.dtype)
    c_map = model.condition_map(condition, batch_size, model_frames.device, model_frames.dtype)
    for step in range(context_steps):
        obs = model.observe_step(model_frames[:, step], h, z, c_map, deterministic=True)
        h, z = obs["h"], obs["z"]

    preds = []
    for _ in range(rollout_steps):
        out = model.prior_step(h, z, c_map, deterministic=True)
        h, z = out["h"], out["z"]
        preds.append(out["recon"])

    pred_rollout = torch.stack(preds, dim=1)
    target_rollout = model_frames[:, context_steps:needed]
    return F.mse_loss(
        _metric_view(pred_rollout, config, fallback_channels),
        _metric_view(target_rollout, config, fallback_channels),
    )


def run_epoch_v6(model, loader, optimizer, device, config, train: bool, label: str, epoch: int):
    model.train(train)
    totals = {
        "loss": 0.0,
        "post_recon": 0.0,
        "prior_recon": 0.0,
        "prior_rollout": 0.0,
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
            condition = _batch_condition(batch, device)

            outputs = model.forward_reconstruction(
                model_frames,
                condition=condition,
                deterministic_posterior=not train,
            )
            target = _metric_view(model_frames, config, frames.size(2))
            post_recon_loss = F.mse_loss(_metric_view(outputs["recons"], config, frames.size(2)), target)
            prior_recon_loss = F.mse_loss(_metric_view(outputs["prior_recons"], config, frames.size(2)), target)
            if float(config.get("prior_rollout_weight", 0.0)) > 0.0:
                prior_rollout_loss = _prior_rollout_loss(model, model_frames, condition, config, frames.size(2))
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
                + base.kl_scale_for_epoch(epoch, config) * kl_loss
                + float(config.get("z_align_weight", 0.0)) * g_align_loss
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{label} encountered non-finite loss: "
                    f"loss={float(loss.detach().cpu())} "
                    f"post_recon={float(post_recon_loss.detach().cpu())} "
                    f"prior_recon={float(prior_recon_loss.detach().cpu())} "
                    f"prior_rollout={float(prior_rollout_loss.detach().cpu())} "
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
            totals["kl"] += float(raw_kl.item())
            totals["dyn_kl"] += float(dyn_kl.item())
            totals["rep_kl"] += float(rep_kl.item())
            totals["g_align"] += float(g_align_loss.item())
            steps += 1
            iterator.set_postfix(loss=f"{totals['loss'] / steps:.4e}", recon=f"{totals['post_recon'] / steps:.4e}")

    if train and pending_optimizer_step:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    if steps == 0:
        raise RuntimeError(f"{label} did not run any batches.")
    return {key: value / steps for key, value in totals.items()}


@torch.no_grad()
def evaluate_reconstruction(model, loader, device, config):
    model.eval()
    totals = {"post_mse": 0.0, "prior_mse": 0.0, "post_relative_l2": 0.0, "prior_relative_l2": 0.0}
    sample_count = 0
    for batch_idx, batch in enumerate(loader):
        if config["max_eval_batches"] is not None and batch_idx >= config["max_eval_batches"]:
            break
        frames = batch["frames"].to(device, non_blocking=(device.type == "cuda"))
        model_frames = pack_state_windows(frames, state_window_size(config))
        condition = _batch_condition(batch, device)
        outputs = model.forward_reconstruction(model_frames, condition=condition, deterministic_posterior=True)
        target = _metric_view(model_frames, config, frames.size(2))
        post = _metric_view(outputs["recons"], config, frames.size(2))
        prior = _metric_view(outputs["prior_recons"], config, frames.size(2))
        metric_target = base.denormalize_for_metrics(target, config)
        metric_post = base.denormalize_for_metrics(post, config)
        metric_prior = base.denormalize_for_metrics(prior, config)
        batch_size = frames.size(0)
        totals["post_mse"] += float(F.mse_loss(metric_post, metric_target).item()) * batch_size
        totals["prior_mse"] += float(F.mse_loss(metric_prior, metric_target).item()) * batch_size
        totals["post_relative_l2"] += float(base.relative_l2(metric_post, metric_target).item()) * batch_size
        totals["prior_relative_l2"] += float(base.relative_l2(metric_prior, metric_target).item()) * batch_size
        sample_count += batch_size

    if sample_count == 0:
        return {**{key: math.nan for key in totals}, "num_samples": 0}
    return {**{key: value / sample_count for key, value in totals.items()}, "num_samples": sample_count}


def main():
    args = parse_args()
    base.set_seed(args.seed)
    device = base.resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    config = build_config(args, device)
    (train_loader, val_loader, test_loader), dataset_summary = create_rssm_pde_dataloaders(config)
    train_loader, limited_train_samples = limit_loader_samples(train_loader, getattr(args, "max_train_samples", None))
    val_loader, limited_val_samples = limit_loader_samples(val_loader, getattr(args, "max_val_samples", None))
    test_loader, limited_test_samples = limit_loader_samples(test_loader, getattr(args, "max_test_samples", None))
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
        train_parts = run_epoch_v6(model, train_loader, optimizer, device, config, True, f"rssm v6 train {epoch}/{config['num_epochs']}", epoch)
        val_parts = run_epoch_v6(model, val_loader, optimizer, device, config, False, f"rssm v6 val {epoch}/{config['num_epochs']}", epoch)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history["train"].append(train_parts)
        history["val"].append(val_parts)
        history["lr"].append(lr)
        print(
            f"[rssm_pde_v6] Epoch {epoch}/{config['num_epochs']} ({time.time() - epoch_start:.1f}s) "
            f"train={train_parts['loss']:.6e} val={val_parts['loss']:.6e} "
            f"post={val_parts['post_recon']:.6e} prior={val_parts['prior_recon']:.6e} "
            f"rollout={val_parts['prior_rollout']:.6e} kl={val_parts['kl']:.6e} "
            f"g_align={val_parts['g_align']:.6e}"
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
                print(f"[rssm_pde_v6] Early stopping at epoch {epoch}")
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
    recon_val = evaluate_reconstruction(model, val_loader, device, config)
    recon_test = evaluate_reconstruction(model, test_loader, device, config)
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
    print(f"\nRSSM-PDE-v6 complete: {run_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"weights: {weights_path}")
    print(
        f"test post_mse={recon_test['post_mse']:.6e} post_relative_l2={recon_test['post_relative_l2']:.6e} "
        f"prior_mse={recon_test['prior_mse']:.6e} prior_relative_l2={recon_test['prior_relative_l2']:.6e}"
    )


if __name__ == "__main__":
    main()
