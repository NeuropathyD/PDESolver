from pathlib import Path
import os
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import math
import json
import shutil
import time
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm

import scripts.train_rssm_pde_v0 as base
import scripts.train_rssm_pde_v6 as v6_train
import scripts.train_rssm_pde_v6_1 as v6_1
from models.rssm_pde_v6_1 import lowpass_filter_2d
from models.rssm_pde_v6_4 import RSSMPDEV64Model
from rssm_pde_data import create_rssm_pde_dataloaders
from temporal_state import pack_state_windows, state_window_size


_parse_args_v6_1 = v6_1.parse_args
_build_config_v6_1 = v6_1.build_config


def _extract_v6_4_extra_args(argv):
    cleaned = [argv[0]]
    extras = {
        "latent_align_weight": 0.01,
        "dyn_align_weight": 1.0,
        "rep_align_weight": 0.1,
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
                extras[name] = float(argv[idx + 1])
                idx += 2
                matched = True
                break
            if item.startswith(flag + "="):
                extras[name] = float(item.split("=", 1)[1])
                idx += 1
                matched = True
                break
        if not matched:
            cleaned.append(item)
            idx += 1
    return cleaned, extras


def parse_args():
    original_argv = sys.argv
    cleaned_argv, extras = _extract_v6_4_extra_args(sys.argv)
    sys.argv = cleaned_argv
    try:
        try:
            args = _parse_args_v6_1()
        except SystemExit as exc:
            if exc.code == 0 and any(item in {"-h", "--help"} for item in original_argv[1:]):
                print("\nRSSM-PDE-v6.4 options:")
                print("  --latent-align-weight FLOAT  Total weight for matching integrated and encoded z_t.")
                print("  --dyn-align-weight FLOAT     Prior/FNO-side latent matching coefficient.")
                print("  --rep-align-weight FLOAT     Encoder-side latent matching coefficient.")
            raise
    finally:
        sys.argv = original_argv
    args.latent_align_weight = extras["latent_align_weight"]
    args.dyn_align_weight = extras["dyn_align_weight"]
    args.rep_align_weight = extras["rep_align_weight"]
    if args.output_root == "./results/rssm_pde_v6_1":
        args.output_root = "./results/rssm_pde_v6_4"
    return args


def build_config(args, device):
    config = _build_config_v6_1(args, device)
    config.update(
        {
            "architecture": "rssm_pde_v6_4_encoder_z_fno_rk2_prior",
            "use_ht": False,
            "stochastic_latent": False,
            "training_path": "posterior_teacher_forcing",
            "inference_path": "context_encoder_then_latent_integrator",
            "kl_weight": 0.0,
            "dyn_kl_weight": 0.0,
            "rep_kl_weight": 0.0,
            "latent_align_weight": float(args.latent_align_weight),
            "dyn_align_weight": float(args.dyn_align_weight),
            "rep_align_weight": float(args.rep_align_weight),
        }
    )
    return config


def build_model(config):
    return RSSMPDEV64Model(
        field_channels=config["field_channels"],
        hidden_dim=config["hidden_dim"],
        latent_channels=config["latent_channels"],
        decoder_dim=config["decoder_dim"],
        spatial_size=tuple(config["spatial_size"]),
        fno_modes=config["fno_modes"],
        fno_modes1=config.get("fno_modes1"),
        fno_modes2=config.get("fno_modes2"),
        fno_layers=config["fno_layers"],
        latent_integrator=config.get("latent_integrator", "rk2"),
        latent_dt=config["latent_dt"],
        latent_substeps=config.get("latent_substeps", 1),
        attention_depth=config["attention_depth"],
        attention_heads=config["attention_heads"],
        lowpass_modes1=config.get("lowpass_modes1", config.get("fno_modes1", config["fno_modes"])),
        lowpass_modes2=config.get("lowpass_modes2", config.get("fno_modes2", config["fno_modes"])),
        detail_alpha=config.get("detail_alpha", 1.0),
        gate_detail_init=config.get("gate_detail_init", 0.2),
        decoder_variant=config.get("decoder_variant", "decoupled"),
    )


def _lowpass_target(target, config):
    return lowpass_filter_2d(target, int(config.get("lowpass_modes1", 0)), int(config.get("lowpass_modes2", 0)))


def run_epoch_v6_4(model, loader, optimizer, device, config, train: bool, label: str, epoch: int):
    del epoch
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
        "latent_align": 0.0,
        "dyn_align": 0.0,
        "rep_align": 0.0,
    }
    steps = 0
    max_batches = config["max_train_batches"] if train else config["max_eval_batches"]
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    iterator = tqdm(
        base.maybe_limit(loader, max_batches),
        total=total_batches,
        desc=label,
        leave=False,
        dynamic_ncols=True,
    )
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
            outputs = model.forward_reconstruction(model_frames, condition=condition)

            target = v6_train._metric_view(model_frames, config, frames.size(2))
            post = v6_train._metric_view(outputs["recons"], config, frames.size(2))
            prior = v6_train._metric_view(outputs["prior_recons"], config, frames.size(2))
            low = v6_train._metric_view(outputs["low_recons"], config, frames.size(2))
            detail = v6_train._metric_view(outputs["detail_recons"], config, frames.size(2))

            post_recon_loss = F.mse_loss(post, target)
            prior_recon_loss = F.mse_loss(prior, target)
            lowpass_loss = F.mse_loss(low, _lowpass_target(target, config))
            detail_mag_loss = detail.pow(2).mean()
            gate_sparsity_loss = outputs["gate_recons"].mean()
            if float(config.get("prior_rollout_weight", 0.0)) > 0.0:
                prior_rollout_loss = v6_train._prior_rollout_loss(
                    model, model_frames, condition, config, frames.size(2)
                )
            else:
                prior_rollout_loss = frames.new_zeros(())

            dyn_align = outputs["dyn_align"]
            rep_align = outputs["rep_align"]
            latent_align = (
                float(config.get("dyn_align_weight", 1.0)) * dyn_align
                + float(config.get("rep_align_weight", 0.1)) * rep_align
            )
            loss = (
                float(config.get("recon_weight", 1.0)) * post_recon_loss
                + float(config.get("prior_recon_weight", 0.0)) * prior_recon_loss
                + float(config.get("prior_rollout_weight", 0.0)) * prior_rollout_loss
                + float(config.get("lowpass_loss_weight", 0.0)) * lowpass_loss
                + float(config.get("detail_mag_weight", 0.0)) * detail_mag_loss
                + float(config.get("gate_sparsity_weight", 0.0)) * gate_sparsity_loss
                + float(config.get("latent_align_weight", 0.0)) * latent_align
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{label} encountered non-finite loss: loss={float(loss.detach().cpu())} "
                    f"post_recon={float(post_recon_loss.detach().cpu())} "
                    f"prior_rollout={float(prior_rollout_loss.detach().cpu())} "
                    f"latent_align={float(latent_align.detach().cpu())}"
                )

            if train:
                (loss / grad_accum_steps).backward()
                pending_optimizer_step = True
                if (steps + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending_optimizer_step = False

            values = {
                "loss": loss,
                "post_recon": post_recon_loss,
                "prior_recon": prior_recon_loss,
                "prior_rollout": prior_rollout_loss,
                "lowpass": lowpass_loss,
                "detail_mag": detail_mag_loss,
                "gate_sparsity": gate_sparsity_loss,
                "gate_mean": outputs["gate_recons"].mean(),
                "latent_align": latent_align,
                "dyn_align": dyn_align,
                "rep_align": rep_align,
            }
            for key, value in values.items():
                totals[key] += float(value.detach().item())
            steps += 1
            iterator.set_postfix(
                loss=f"{totals['loss'] / steps:.4e}",
                post=f"{totals['post_recon'] / steps:.4e}",
                align=f"{totals['latent_align'] / steps:.4e}",
            )

    if train and pending_optimizer_step:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    if steps == 0:
        raise RuntimeError(f"{label} did not run any batches.")
    return {key: value / steps for key, value in totals.items()}


@torch.no_grad()
def evaluate_latent_rollout(model, loader, device, config):
    """Evaluate using context encoding followed only by recursive FNO/RK2 steps."""
    model.eval()
    totals = {"mse": 0.0, "relative_l2": 0.0}
    sample_count = 0
    context_steps = int(config["rollout_context"])
    rollout_steps = int(config["rollout_steps"])
    needed = context_steps + rollout_steps

    for batch_idx, batch in enumerate(loader):
        if config["max_eval_batches"] is not None and batch_idx >= config["max_eval_batches"]:
            break
        frames = batch["frames"].to(device, non_blocking=(device.type == "cuda"))
        model_frames = pack_state_windows(frames, state_window_size(config))
        if model_frames.size(1) < needed:
            continue
        condition = v6_train._batch_condition(batch, device)
        h, z = model.init_state(model_frames.size(0), model_frames.device, model_frames.dtype)
        condition_context = model.condition_map(
            condition, model_frames.size(0), model_frames.device, model_frames.dtype
        )
        for step in range(context_steps):
            observed = model.observe_step(
                model_frames[:, step], h, z, condition_context, deterministic=True
            )
            h, z = observed["h"], observed["z"]

        predictions = []
        for _ in range(rollout_steps):
            prior = model.prior_step(h, z, condition_context, deterministic=True)
            h, z = prior["h"], prior["z"]
            predictions.append(prior["recon"])

        predictions = torch.stack(predictions, dim=1)
        targets = model_frames[:, context_steps:needed]
        pred_view = v6_train._metric_view(predictions, config, frames.size(2))
        target_view = v6_train._metric_view(targets, config, frames.size(2))
        metric_pred = base.denormalize_for_metrics(pred_view, config)
        metric_target = base.denormalize_for_metrics(target_view, config)
        batch_size = frames.size(0)
        totals["mse"] += float(F.mse_loss(metric_pred, metric_target).item()) * batch_size
        totals["relative_l2"] += float(base.relative_l2(metric_pred, metric_target).item()) * batch_size
        sample_count += batch_size

    if sample_count == 0:
        return {"mse": math.nan, "relative_l2": math.nan, "num_samples": 0}
    return {
        "mse": totals["mse"] / sample_count,
        "relative_l2": totals["relative_l2"] / sample_count,
        "num_samples": sample_count,
        "rollout_context": context_steps,
        "rollout_steps": rollout_steps,
        "path": "context_encoder_then_fno_rk2_latent_rollout",
    }


def evaluate_teacher_forced(model, loader, device, config):
    return v6_train.evaluate_reconstruction(model, loader, device, config)


def main():
    args = parse_args()
    base.set_seed(args.seed)
    device = base.resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    config = build_config(args, device)
    version_label = str(config.get("version_label", "v6.4"))
    version_slug = version_label.replace(".", "_")
    (train_loader, val_loader, test_loader), dataset_summary = create_rssm_pde_dataloaders(config)
    train_loader, limited_train_samples = v6_train.limit_loader_samples(
        train_loader, getattr(args, "max_train_samples", None)
    )
    val_loader, limited_val_samples = v6_train.limit_loader_samples(
        val_loader, getattr(args, "max_val_samples", None)
    )
    test_loader, limited_test_samples = v6_train.limit_loader_samples(
        test_loader, getattr(args, "max_test_samples", None)
    )
    for key, value in (
        ("train", limited_train_samples),
        ("val", limited_val_samples),
        ("test", limited_test_samples),
    ):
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
    resume_epoch = 0
    resume_checkpoint = getattr(args, "resume_checkpoint", None)
    resume_optimizer = bool(getattr(args, "resume_optimizer", False))
    if resume_checkpoint:
        resume_path = Path(resume_checkpoint)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resumed = torch.load(resume_path, map_location=device)
        model.load_state_dict(resumed["model_state_dict"])
        resume_epoch = int(resumed.get("epoch", 0))
        if resume_optimizer:
            if "optimizer_state_dict" not in resumed:
                raise KeyError(f"Resume checkpoint has no optimizer state: {resume_path}")
            optimizer.load_state_dict(resumed["optimizer_state_dict"])
            # A completed cosine cycle stores lr=0. Preserve AdamW moments,
            # but explicitly restart the requested continuation learning rate.
            if not config.get("resume_interrupted", False):
                for group in optimizer.param_groups:
                    group["lr"] = float(config["learning_rate"])
                    group["initial_lr"] = float(config["learning_rate"])
        config["resume_checkpoint"] = str(resume_path)
        config["resume_epoch"] = resume_epoch
        config["resume_optimizer"] = resume_optimizer
        print(
            f"[rssm_pde_{version_slug}] Resumed epoch {resume_epoch} from {resume_path}; "
            f"optimizer={resume_optimizer} continuation_lr={config['learning_rate']:.6e}"
        )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=int(config.get("lr_schedule_epochs", config["num_epochs"]))
    )
    if config.get("resume_interrupted", False):
        if not 0 < resume_epoch < config["num_epochs"]:
            raise ValueError("Resume epoch must precede the original final epoch")
        if "scheduler_state_dict" in resumed:
            scheduler.load_state_dict(resumed["scheduler_state_dict"])
        else:
            # Legacy checkpoints were saved after scheduler.step().
            scheduler.last_epoch = resume_epoch
            scheduler._step_count = resume_epoch + 1
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
        for group, initial in zip(optimizer.param_groups, scheduler.base_lrs):
            expected = initial * (1 + math.cos(math.pi * resume_epoch / scheduler.T_max)) / 2
            if not math.isclose(group["lr"], expected, rel_tol=1e-8, abs_tol=1e-12):
                raise ValueError("Saved learning rate does not match original cosine schedule")

    run_dir = Path(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_model.pt"
    weights_path = run_dir / "best_model_weights.pt"
    summary_path = run_dir / "summary.json"
    history = {"train": [], "val": [], "lr": []}
    best_val = math.inf
    selection_metric = config.get("checkpoint_selection_metric", "loss")
    best_selection_score = math.inf
    best_epoch = 0
    patience = 0
    start = time.time()
    if config.get("resume_interrupted", False):
        source = json.loads((resume_path.parent / "summary.json").read_text())
        history = {key: values[:resume_epoch] for key, values in source["history"].items()}
        if any(len(history[key]) != resume_epoch for key in ("train", "val", "lr")):
            raise ValueError("Source history does not cover resume epoch")
        best = torch.load(resume_path.parent / "best_model.pt", map_location="cpu")
        if best["epoch"] > resume_epoch:
            raise ValueError("Source best checkpoint is newer than resume point")
        best_epoch = best["epoch"]
        best_val = best["val_loss"]
        best_selection_score = best["selection_score"]
        patience = resume_epoch - best_epoch
        shutil.copy2(resume_path.parent / "best_model.pt", checkpoint_path)
        torch.save(best["model_state_dict"], weights_path)
        print(f"Resuming interrupted run: epoch {resume_epoch + 1}/{config['num_epochs']}, "
              f"lr={optimizer.param_groups[0]['lr']:.12g}; legacy RNG state unavailable")

    final_epoch = (int(config["num_epochs"]) if config.get("resume_interrupted", False)
                   else resume_epoch + int(config["num_epochs"]))
    for local_epoch in range(1, final_epoch - resume_epoch + 1):
        epoch = resume_epoch + local_epoch
        epoch_start = time.time()
        train_parts = run_epoch_v6_4(
            model,
            train_loader,
            optimizer,
            device,
            config,
            True,
            f"rssm {version_label} train {epoch}/{final_epoch}",
            epoch,
        )
        val_parts = run_epoch_v6_4(
            model,
            val_loader,
            optimizer,
            device,
            config,
            False,
            f"rssm {version_label} val {epoch}/{final_epoch}",
            epoch,
        )
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history["train"].append(train_parts)
        history["val"].append(val_parts)
        history["lr"].append(lr)
        print(
            f"[rssm_pde_{version_slug}] Epoch {epoch}/{final_epoch} ({time.time() - epoch_start:.1f}s) "
            f"train={train_parts['loss']:.6e} val={val_parts['loss']:.6e} "
            f"post={val_parts['post_recon']:.6e} rollout={val_parts['prior_rollout']:.6e} "
            f"align={val_parts['latent_align']:.6e} low={val_parts['lowpass']:.6e} "
            f"detail={val_parts['detail_mag']:.6e} gate={val_parts['gate_mean']:.4f}"
        )

        selection_score = float(val_parts[selection_metric])
        if not math.isfinite(selection_score):
            raise FloatingPointError(f"Non-finite checkpoint metric: {selection_metric}={selection_score}")
        if selection_score < best_selection_score:
            best_selection_score = selection_score
            best_val = val_parts["loss"]
            best_epoch = epoch
            patience = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": best_val,
                    "selection_metric": selection_metric,
                    "selection_score": best_selection_score,
                    "config": config,
                    "dataset_summary": dataset_summary,
                },
                checkpoint_path,
            )
            torch.save(model.state_dict(), weights_path)
        else:
            patience += 1
            if patience >= config["patience"]:
                print(f"[rssm_pde_{version_slug}] Early stopping at epoch {epoch}")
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
                "checkpoint_selection_metric": selection_metric,
                "best_selection_score": best_selection_score,
                "history": history,
                "checkpoint_path": str(checkpoint_path),
                "weights_path": str(weights_path),
            },
        )
        if config.get("checkpoint_every_epoch", False):
            temporary = run_dir / "last_model.pt.tmp"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "val_loss": val_parts["loss"], "config": config,
                        "dataset_summary": dataset_summary}, temporary)
            os.replace(temporary, run_dir / "last_model.pt")

    if config.get("save_last_checkpoint", False):
        # Keep the actual final optimizer/model state for schedule-matched continuation,
        # even when the validation-best checkpoint belongs to an earlier epoch.
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_loss": val_parts["loss"],
                "config": config,
                "dataset_summary": dataset_summary,
            },
            run_dir / "last_model.pt",
        )

    best = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(best["model_state_dict"])
    teacher_forced_val = evaluate_teacher_forced(model, val_loader, device, config)
    rollout_val = evaluate_latent_rollout(model, val_loader, device, config)
    rollout_test = evaluate_latent_rollout(model, test_loader, device, config)
    summary = {
        "status": "completed",
        "run_dir": str(run_dir),
        "config": config,
        "dataset_summary": dataset_summary,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "checkpoint_selection_metric": selection_metric,
        "best_selection_score": best_selection_score,
        "teacher_forced_val": teacher_forced_val,
        "rollout_val": rollout_val,
        "rollout_test": rollout_test,
        "runtime_minutes": (time.time() - start) / 60.0,
        "history": history,
        "checkpoint_path": str(checkpoint_path),
        "weights_path": str(weights_path),
    }
    base.write_json(summary_path, summary)
    print(f"\nRSSM-PDE-{version_label} complete: {run_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"weights: {weights_path}")
    print(
        f"test rollout_mse={rollout_test['mse']:.6e} "
        f"rollout_relative_l2={rollout_test['relative_l2']:.6e} "
        f"path={rollout_test['path']}"
    )


if __name__ == "__main__":
    main()
