"""Shared, pure-prior chunk-3 trainer for three independent v6.5 ablations."""

from pathlib import Path
import argparse
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import torch
import torch.nn.functional as F

from models.rssm_pde_v6_5_comparison_base import RSSMPDEComparisonBase
from models.rssm_pde_v6_5_memory import RSSMPDEV65MemoryModel
from models.rssm_pde_v6_5_local_weight import RSSMPDEV65LocalWeightModel, local_activity_weights
from models.rssm_pde_v6_5_fpn import RSSMPDEV65FPNModel
from temporal_state import pack_nonoverlapping_chunks, unpack_nonoverlapping_chunks, chunk_channel_mask
from scripts import train_rssm_pde_v6_5 as anchor
from scripts import train_rssm_pde_v6_4 as runner

MODEL_CLASSES = {
    "baseline": RSSMPDEComparisonBase,
    "memory": RSSMPDEV65MemoryModel,
    "local_weight": RSSMPDEV65LocalWeightModel,
    "fpn": RSSMPDEV65FPNModel,
}


def parse_args(default_variant=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", choices=tuple(MODEL_CLASSES), default=default_variant or "baseline")
    parser.add_argument("--memory-channels", type=int, default=16)
    parser.add_argument("--local-temporal-weight", type=float, default=1.0)
    parser.add_argument("--local-spatial-weight", type=float, default=1.0)
    parser.add_argument("--local-activity-cap", type=float, default=4.0)
    parser.add_argument("--save-last-checkpoint", action="store_true",
                        help="Save the final training state before restoring the validation-best model")
    extras, remaining = parser.parse_known_args()
    if default_variant and extras.variant != default_variant:
        parser.error(f"This entry point is for --variant {default_variant}")
    original_argv = sys.argv
    sys.argv = [sys.argv[0], *remaining]
    try:
        try:
            args = anchor.parse_args()
        except SystemExit as exc:
            if exc.code == 0:
                print("\nComparison-specific options:")
                print(parser.format_help())
            raise
    finally:
        sys.argv = original_argv
    vars(args).update(vars(extras))
    if args.output_root == "./results/rssm_pde_v6_5":
        args.output_root = f"./results/rssm_pde_v6_5_comparison/{args.variant}"
    return args


def build_config(args, device):
    config = anchor.build_config(args, device)
    config["save_last_checkpoint"] = args.save_last_checkpoint
    if int(config.get("condition_dim", 0)) != 0:
        raise ValueError("This comparison uses the unconditioned v6.5 anchor")
    for key in ("variant", "memory_channels", "local_temporal_weight", "local_spatial_weight", "local_activity_cap"):
        config[key] = getattr(args, key)
    if config["latent_integrator"] != "rk2":
        raise ValueError("All variants use the same RK2 integrator")
    if config["memory_channels"] < 1:
        raise ValueError("memory_channels must be positive")
    # Validate weight arguments before loading data or starting a run.
    local_activity_weights(torch.zeros(1, 2, 1, 2, 2), config["local_temporal_weight"],
                           config["local_spatial_weight"], config["local_activity_cap"])
    config.update({
        "version_label": f"v6.5-comparison-{args.variant}",
        "architecture": f"rssm_pde_v6_5_comparison_{args.variant}",
        "use_ht": args.variant == "memory",
        "checkpoint_selection": "unweighted_validation_total_loss_same_for_all_variants",
        "local_weight_scope": "training_prior_rollout_only" if args.variant == "local_weight" else "disabled",
        "training_state_input": "pure_prior_after_initial_observed_chunk",
        "evaluation_metric": "energy_aggregated_relative_l2_in_physical_units",
    })
    return config


def build_model(config):
    kwargs = {key: config[key] for key in (
        "field_channels", "hidden_dim", "latent_channels", "decoder_dim", "spatial_size",
        "fno_modes", "fno_layers", "latent_integrator", "latent_dt", "latent_substeps",
        "attention_depth", "attention_heads", "lowpass_modes1", "lowpass_modes2",
        "detail_alpha", "gate_detail_init",
    ) if key in config}
    for key in ("fno_modes1", "fno_modes2"):
        if config.get(key) is not None:
            kwargs[key] = config[key]
    if config["variant"] == "memory":
        kwargs["memory_channels"] = config.get("memory_channels", 16)
    model = MODEL_CLASSES[config["variant"]](**kwargs)
    config["parameter_count"] = sum(p.numel() for p in model.parameters())
    return model


def weighted_chunk_mse(prediction, target, weights, valid, channels):
    mask = chunk_channel_mask(valid, channels, prediction.dtype)
    weights = weights * mask
    return ((prediction - target).square() * weights).sum() / weights.sum().clamp_min(1e-12)


def advance_parts(model, state, use_checkpoint):
    def forward(z, h):
        z, h = model.advance_rollout_state(z, h)
        parts = model.decode_rollout_state(z, h)
        return z, h, parts["recon"]
    return anchor._maybe_checkpoint(forward, *state, enabled=use_checkpoint)


def trajectory_losses(model, frames, config, train):
    chunks, valid = pack_nonoverlapping_chunks(frames, int(config["chunk_size"]))
    if chunks.size(1) != int(config["packed_trajectory_steps"]):
        raise ValueError("Trajectory length differs from configured chunk protocol")
    channels = frames.size(2)
    use_checkpoint = train and bool(config.get("gradient_checkpointing", True))
    local_weights = None
    if train and config["variant"] == "local_weight":
        local_weights, _ = pack_nonoverlapping_chunks(model.training_weights(frames, config), config["chunk_size"])
    state = anchor._maybe_checkpoint(model.initial_rollout_state, chunks[:, 0], enabled=use_checkpoint)
    sums = {key: frames.new_zeros(()) for key in (
        "post_recon", "prior_rollout", "weighted_rollout", "lowpass", "detail_mag",
        "gate_mean", "dyn_align", "rep_align",
    )}
    for step in range(chunks.size(1)):
        z_target, recon, low, detail, gate = anchor._posterior_parts(model, chunks[:, step], use_checkpoint)
        target = chunks[:, step]
        sums["post_recon"] += anchor._masked_mse(recon, target, valid[step], channels)
        sums["lowpass"] += anchor._masked_mse(low, runner._lowpass_target(target, config), valid[step], channels)
        sums["detail_mag"] += anchor._masked_square_mean(detail, valid[step], channels)
        sums["gate_mean"] += anchor._masked_mean(gate, valid[step], channels)
        if step == 0:
            continue
        z, h, prediction = advance_parts(model, state, use_checkpoint)
        state = z, h
        mse = anchor._masked_mse(prediction, target, valid[step], channels)
        sums["prior_rollout"] += mse
        sums["weighted_rollout"] += mse if local_weights is None else weighted_chunk_mse(
            prediction, target, local_weights[:, step], valid[step], channels)
        sums["dyn_align"] += F.mse_loss(z, z_target.detach())
        sums["rep_align"] += F.mse_loss(z_target, z.detach())
    for key in sums:
        sums[key] = sums[key] / (chunks.size(1) - 1 if key in {
            "prior_rollout", "weighted_rollout", "dyn_align", "rep_align"} else chunks.size(1))
    sums["latent_align"] = config.get("dyn_align_weight", 1.0) * sums["dyn_align"] + config.get("rep_align_weight", 0.1) * sums["rep_align"]
    sums["loss"] = (
        config.get("recon_weight", 0.2) * sums["post_recon"]
        + config.get("prior_rollout_weight", 1.0) * sums["weighted_rollout"]
        + config.get("lowpass_loss_weight", 0.01) * sums["lowpass"]
        + config.get("detail_mag_weight", 1e-4) * sums["detail_mag"]
        + config.get("gate_sparsity_weight", 0.0) * sums["gate_mean"]
        + config.get("latent_align_weight", 0.01) * sums["latent_align"]
    )
    return sums


def run_epoch(model, loader, optimizer, device, config, train, label, epoch):
    model.train(train)
    if train and hasattr(loader.sampler, "generator"):
        # Keep sample order independent of architecture initialization RNG.
        loader.sampler.generator = torch.Generator().manual_seed(int(config.get("seed", 42)) + epoch)
    max_batches = config["max_train_batches"] if train else config["max_eval_batches"]
    batch_count = len(loader) if max_batches is None else min(len(loader), max_batches)
    accumulation = max(1, int(config.get("grad_accum_steps", 1)))
    totals, samples = {}, 0
    if train:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(train):
        for idx, batch in enumerate(anchor.base.maybe_limit(loader, max_batches)):
            frames = batch["frames"].to(device)
            parts = trajectory_losses(model, frames, config, train)
            if not all(torch.isfinite(value).all() for value in parts.values()):
                raise FloatingPointError(f"Non-finite losses in {label}")
            if train:
                # Correct scale even when the final accumulation group is short.
                group_size = min(accumulation, batch_count - (idx // accumulation) * accumulation)
                (parts["loss"] / group_size).backward()
                if (idx + 1) % accumulation == 0 or idx + 1 == batch_count:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    if config.get("record_grad_norm", False):
                        parts["grad_norm_before_clip"] = grad_norm.detach()
                    optimizer.step()
                    if hasattr(model, "post_optimizer_step"):
                        model.post_optimizer_step()
                    optimizer.zero_grad(set_to_none=True)
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value.detach().item() * frames.size(0)
            samples += frames.size(0)
    if samples == 0:
        raise RuntimeError(f"No samples for {label}")
    return {key: value / samples for key, value in totals.items()}


def predict_frames(model, initial_chunk, physical_channels, rollout_steps, valid):
    state = model.initial_rollout_state(initial_chunk)
    predictions = []
    for _ in range(rollout_steps):
        state = model.advance_rollout_state(*state)
        predictions.append(model.decode_rollout_state(*state)["recon"])
    return unpack_nonoverlapping_chunks(torch.stack(predictions, dim=1), physical_channels, valid)


@torch.no_grad()
def evaluate_rollout(model, loader, device, config):
    model.eval()
    squared_error = target_energy = per_channel_error = per_channel_energy = None
    sample_count = pixel_count = active_count = quiet_count = 0
    active_error = quiet_error = 0.0
    for batch in anchor.base.maybe_limit(loader, config["max_eval_batches"]):
        frames = batch["frames"].to(device)
        chunks, valid = pack_nonoverlapping_chunks(frames, config["chunk_size"])
        prediction = predict_frames(model, chunks[:, 0], frames.size(2), chunks.size(1) - 1, valid[1:])
        prediction = anchor.base.denormalize_for_metrics(prediction, config)
        target = anchor.base.denormalize_for_metrics(frames[:, config["chunk_size"]:], config)
        error = (prediction.double() - target.double()).square()
        energy = target.double().square()
        step_error, step_energy = error.sum(dim=(0, 2, 3, 4)).cpu(), energy.sum(dim=(0, 2, 3, 4)).cpu()
        ch_error, ch_energy = error.sum(dim=(0, 1, 3, 4)).cpu(), energy.sum(dim=(0, 1, 3, 4)).cpu()
        squared_error = step_error if squared_error is None else squared_error + step_error
        target_energy = step_energy if target_energy is None else target_energy + step_energy
        per_channel_error = ch_error if per_channel_error is None else per_channel_error + ch_error
        per_channel_energy = ch_energy if per_channel_energy is None else per_channel_energy + ch_energy
        # Common diagnostic mask for every variant, derived from normalized GT.
        activity = local_activity_weights(frames)[:, config["chunk_size"]:]
        threshold = torch.quantile(activity.flatten(-2), 0.8, dim=-1, keepdim=True).unsqueeze(-1)
        active = activity > threshold
        active_error += error[active].sum().item()
        quiet_error += error[~active].sum().item()
        active_count += active.sum().item()
        quiet_count += (~active).sum().item()
        sample_count += frames.size(0)
        pixel_count += error.numel()
    if not sample_count:
        raise RuntimeError("Rollout evaluation has no samples")
    step_l2 = (squared_error / target_energy.clamp_min(1e-30)).sqrt()
    full_l2 = (squared_error.sum() / target_energy.sum().clamp_min(1e-30)).sqrt().item()
    return {
        "mse": squared_error.sum().item() / pixel_count,
        "relative_l2": full_l2, "full_relative_l2": full_l2,
        "avg_step_relative_l2": step_l2.mean().item(), "final_relative_l2": step_l2[-1].item(),
        "step_relative_l2": step_l2.tolist(),
        "per_channel_full_relative_l2": (per_channel_error / per_channel_energy.clamp_min(1e-30)).sqrt().tolist(),
        "active_region_mse": active_error / active_count if active_count else None,
        "quiet_region_mse": quiet_error / quiet_count if quiet_count else None,
        "active_pixel_count": active_count, "quiet_pixel_count": quiet_count,
        "activity_mask": "GT normalized temporal+spatial activity > per-frame/channel spatial 80th percentile; ties excluded",
        "num_samples": sample_count, "rollout_physical_frames": len(step_l2),
        "path": "initial_chunk_only_then_pure_prior_with_explicit_state",
    }


@torch.no_grad()
def evaluate_reconstruction(model, loader, device, config):
    model.eval()
    error, count = 0.0, 0
    for batch in anchor.base.maybe_limit(loader, config["max_eval_batches"]):
        frames = batch["frames"].to(device)
        chunks, valid = pack_nonoverlapping_chunks(frames, config["chunk_size"])
        recons = torch.stack([model.decode_parts(model.encode_z(chunks[:, i]))["recon"]
                              for i in range(chunks.size(1))], dim=1)
        pred = unpack_nonoverlapping_chunks(recons, frames.size(2), valid)
        pred = anchor.base.denormalize_for_metrics(pred, config)
        target = anchor.base.denormalize_for_metrics(frames, config)
        error += (pred.double() - target.double()).square().sum().item()
        count += target.numel()
    if not count:
        raise RuntimeError("Reconstruction evaluation has no samples")
    return {"post_mse": error / count, "path": "posterior_reconstruction_diagnostic_only"}


def main(default_variant=None):
    runner.parse_args = lambda: parse_args(default_variant)
    runner.build_config = build_config
    runner.build_model = build_model
    runner.run_epoch_v6_4 = run_epoch
    runner.evaluate_latent_rollout = evaluate_rollout
    runner.evaluate_teacher_forced = evaluate_reconstruction
    runner.main()


if __name__ == "__main__":
    main()
