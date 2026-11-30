"""Posterior-driven main path plus short autonomous branches; unchanged inference."""

import argparse
import math
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import torch
import torch.nn.functional as F
from scripts import train_rssm_pde_v6_11 as base
from temporal_state import pack_nonoverlapping_chunks

anchor, shared, runner = base.anchor, base.shared, base.runner
build_model = base.build_model


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--short-rollout-blocks", type=int, default=3)
    parser.add_argument("--short-rollout-stride", type=int, default=3)
    parser.add_argument("--short-rollout-weight", type=float, default=.5)
    extra, remaining = parser.parse_known_args()
    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        args = base.parse_args()
    finally:
        sys.argv = original
    vars(args).update(vars(extra))
    if args.output_root == "./results/rssm_pde_v6_11":
        args.output_root = "./results/rssm_pde_v6_12_short_rollout"
    return args


def build_config(args, device):
    config = base.build_config(args, device)
    if not 2 <= args.short_rollout_blocks < config["packed_trajectory_steps"]:
        raise ValueError("short-rollout-blocks must be >= 2 and shorter than the trajectory")
    if args.short_rollout_stride < 1:
        raise ValueError("short-rollout-stride must be positive")
    if not math.isfinite(args.short_rollout_weight) or args.short_rollout_weight < 0:
        raise ValueError("short-rollout-weight must be finite and nonnegative")
    config.update(
        version_label="v6.12-posterior-short-rollout",
        architecture="rssm_pde_v6_12_posterior_short_rollout",
        training_path="posterior_main_with_independent_autonomous_short_branches",
        memory_update="main_true_posterior_branch_predicted_prior_no_branch_writeback",
        short_rollout_blocks=args.short_rollout_blocks,
        short_rollout_stride=args.short_rollout_stride,
        short_rollout_weight=args.short_rollout_weight,
        short_rollout_supervision="mean_masked_field_mse_horizons_2_through_K",
        short_rollout_detach=False,
        diagnostic_scope="posterior_main_plus_separate_short_rollout_losses",
        active_latent_align_weight=config.get("latent_align_weight", 0.01),
    )
    if args.checkpoint_selection == "loss":
        config["checkpoint_selection"] = "full_validation_mixed_objective"
    return config


def short_branch(model, first_prior, memory, targets, valid, channels, checkpointed):
    """First prediction is already supervised by the main path.

    Only prior states enter this branch's recurrent memory. Targets are used
    exclusively after prediction. Functional updates leave main memory intact.
    """
    z, h = first_prior, memory
    losses = []
    for target, mask in zip(targets, valid):
        h = anchor._maybe_checkpoint(model.update_memory, z, h, enabled=checkpointed)
        z, prediction, _ = base.predict_from_posterior(model, z, h, checkpointed)
        losses.append(anchor._masked_mse(prediction, target, mask, channels))
    return losses


def trajectory_losses(model, frames, config, train):
    chunks, valid = pack_nonoverlapping_chunks(frames, config["chunk_size"])
    steps = chunks.size(1)
    if steps != config["packed_trajectory_steps"]:
        raise ValueError("Unexpected packed trajectory length")
    channels = frames.size(2)
    checkpointed = train and config.get("gradient_checkpointing", True)
    sums = {key: frames.new_zeros(()) for key in (
        "post_recon", "prior_rollout", "lowpass", "detail_mag", "gate_mean", "dyn_align", "rep_align")}
    diagnostics = frames.new_zeros(5)
    memory = prior = prediction = None
    horizon = config["short_rollout_blocks"]
    extra = [[] for _ in range(horizon - 1)]
    for step in range(steps):
        posterior, recon, low, detail, gate = anchor._posterior_parts(model, chunks[:, step], checkpointed)
        target = chunks[:, step]
        sums["post_recon"] += anchor._masked_mse(recon, target, valid[step], channels)
        sums["lowpass"] += anchor._masked_mse(low, runner._lowpass_target(target, config), valid[step], channels)
        sums["detail_mag"] += anchor._masked_square_mean(detail, valid[step], channels)
        sums["gate_mean"] += anchor._masked_mean(gate, valid[step], channels)
        if prior is not None:
            sums["prior_rollout"] += anchor._masked_mse(prediction, target, valid[step], channels)
            sums["dyn_align"] += F.mse_loss(prior, posterior.detach())
            sums["rep_align"] += F.mse_loss(posterior, prior.detach())
        if memory is None:
            memory = model.empty_memory(posterior)
        memory = anchor._maybe_checkpoint(model.update_memory, posterior, memory, enabled=checkpointed)
        if step + 1 < steps:
            prior, prediction, diag = base.predict_from_posterior(model, posterior, memory, checkpointed)
            diagnostics += diag
            if config["short_rollout_weight"] > 0 and step % config["short_rollout_stride"] == 0:
                end = min(steps, step + horizon + 1)
                branch_losses = short_branch(
                    model, prior, memory,
                    [chunks[:, j] for j in range(step + 2, end)],
                    valid[step + 2:end], channels, checkpointed)
                for bucket, value in zip(extra, branch_losses):
                    bucket.append(value)
    for key in sums:
        denominator = steps - 1 if key in ("prior_rollout", "dyn_align", "rep_align") else steps
        sums[key] /= denominator
    sums["weighted_rollout"] = sums["prior_rollout"]
    sums["latent_align"] = config.get("dyn_align_weight", 1.) * sums["dyn_align"] + config.get("rep_align_weight", .1) * sums["rep_align"]
    sums["posterior_objective"] = (
        config.get("recon_weight", .2) * sums["post_recon"]
        + config.get("prior_rollout_weight", 1.) * sums["prior_rollout"]
        + config.get("lowpass_loss_weight", .01) * sums["lowpass"]
        + config.get("detail_mag_weight", 1e-4) * sums["detail_mag"]
        + config.get("gate_sparsity_weight", 0.) * sums["gate_mean"]
        + config.get("active_latent_align_weight", config.get("latent_align_weight", .01)) * sums["latent_align"])
    all_losses = [value for bucket in extra for value in bucket]
    sums["short_rollout"] = torch.stack(all_losses).mean() if all_losses else frames.new_zeros(())
    for k, bucket in enumerate(extra, start=2):
        sums[f"short_rollout_k{k}"] = torch.stack(bucket).mean() if bucket else frames.new_zeros(())
    sums["loss"] = sums["posterior_objective"] + config["short_rollout_weight"] * sums["short_rollout"]
    for key, value in zip(("posterior_rms", "prior_rms", "memory_rms", "memory_residual_ratio", "prior_increment_rms"),
                          diagnostics / (steps - 1)):
        sums[key] = value
    return sums


def run_epoch(model, loader, optimizer, device, config, train, label, epoch):
    parts = shared.run_epoch(model, loader, optimizer, device, config, train, label, epoch)
    if not train:
        if config["validation_rollout_samples"] > 0:
            subset, _ = anchor.v6_train.limit_loader_samples(loader, config["validation_rollout_samples"])
            with torch.random.fork_rng(devices=[]):
                metrics = shared.evaluate_rollout(model, subset, device, config)
            for key in ("full_relative_l2", "final_relative_l2", "num_samples"):
                parts[f"open_loop_{key}"] = metrics[key]
        print(f"[v6.12] epoch={epoch} mixed={parts['loss']:.6g} "
              f"posterior={parts['posterior_objective']:.6g} short={parts['short_rollout']:.6g} "
              f"open-loop L2={parts.get('open_loop_full_relative_l2', float('nan')):.6g}")
    return parts


def main():
    args = parse_args()
    if args.check_config:
        import json
        config = build_config(args, torch.device(args.device))
        for path in (config["data_root"], config["normalization_cache_path"]):
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        print(json.dumps(config, indent=2))
        return
    runner.parse_args = lambda: args
    runner.build_config = build_config
    runner.build_model = build_model
    shared.trajectory_losses = trajectory_losses
    runner.run_epoch_v6_4 = run_epoch
    runner.evaluate_latent_rollout = shared.evaluate_rollout
    runner.evaluate_teacher_forced = shared.evaluate_reconstruction
    runner.main()


if __name__ == "__main__":
    main()
