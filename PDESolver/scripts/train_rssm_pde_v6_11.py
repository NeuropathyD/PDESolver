"""Posterior-driven training; unchanged v6.9 attention/RK2 prior-only inference."""

import argparse
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import torch
import torch.nn.functional as F
from models.rssm_pde_v6_4 import RSSMPDEV64Model
from scripts import train_rssm_pde_v6_9 as previous
from scripts import train_rssm_pde_v6_5_comparison as shared
from temporal_state import pack_nonoverlapping_chunks

anchor = shared.anchor
runner = shared.runner
build_model = previous.build_model


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--lr-schedule-epochs", type=int, default=200)
    parser.add_argument("--validation-rollout-samples", type=int, default=16)
    parser.add_argument("--checkpoint-selection", choices=("open_loop_full_relative_l2", "loss"),
                        default="open_loop_full_relative_l2",
                        help="loss selects the full validation posterior-driven objective")
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--resume-interrupted", action="store_true",
                        help="Resume to the original total epoch count and cosine schedule")
    extra, remaining = parser.parse_known_args()
    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        args = previous.parse_args()
    finally:
        sys.argv = original
    vars(args).update(vars(extra))
    if args.output_root == "./results/rssm_pde_v6_9/short_long":
        args.output_root = "./results/rssm_pde_v6_11"
    return args


def build_config(args, device):
    config = previous.build_config(args, device)
    if args.variant != "short_long" or args.memory_output_init != "zero" or args.state_window != 3:
        raise ValueError("v6.11 requires short_long, zero output initialization and state-window 3")
    if args.lr_schedule_epochs < args.num_epochs or args.validation_rollout_samples < 0:
        raise ValueError("Schedule length must cover training; rollout sample count cannot be negative")
    if args.checkpoint_selection == "open_loop_full_relative_l2" and args.validation_rollout_samples == 0:
        raise ValueError("Open-loop checkpoint selection requires rollout validation samples")
    if getattr(args, "resume_checkpoint", None) and not args.resume_interrupted:
        raise ValueError("This experiment starts from scratch")
    if args.resume_interrupted and not (args.resume_checkpoint and args.resume_optimizer):
        raise ValueError("Interrupted resume requires checkpoint and optimizer state")
    if args.grad_accum_steps != 1:
        raise ValueError("This diagnostic experiment uses grad_accum_steps=1")
    config.update(
        version_label="v6.11-posterior-memory", architecture="rssm_pde_v6_11_posterior_memory",
        training_path="encode_each_true_chunk_update_memory_once_then_attention_rk2_predict_next",
        training_state_input="current_observation_posterior",
        memory_update="training_posterior_once_per_chunk_inference_prior_after_initial_observation",
        checkpoint_selection=("full_validation_posterior_driven_total_loss" if args.checkpoint_selection == "loss"
                              else "fixed_validation_subset_pure_prior_full_relative_l2"),
        checkpoint_selection_metric=args.checkpoint_selection,
        lr_schedule_epochs=args.lr_schedule_epochs,
        validation_rollout_samples=args.validation_rollout_samples,
        alignment_type="continuous_latent_mse_with_split_stop_gradient",
        diagnostic_scope="posterior_driven_sequence",
        record_grad_norm=True,
        resume_interrupted=args.resume_interrupted,
        checkpoint_every_epoch=True,
    )
    return config


def predict_from_posterior(model, posterior, memory, use_checkpoint):
    def forward(z, h):
        fused = model.fuse_memory(z, h)
        # Same v6.9 prediction path; no second memory update from this prior.
        prior, _ = RSSMPDEV64Model.integrate_prior(model, fused)
        prediction = model.decode_parts(prior)["recon"]
        rms = lambda x: x.detach().float().square().mean().sqrt()
        diagnostics = torch.stack((rms(z), rms(prior), rms(h),
                                   rms(fused - z) / rms(z).clamp_min(1e-8), rms(prior - z)))
        return prior, prediction, diagnostics
    return anchor._maybe_checkpoint(forward, posterior, memory, enabled=use_checkpoint)


def trajectory_losses(model, frames, config, train):
    chunks, valid = pack_nonoverlapping_chunks(frames, config["chunk_size"])
    if chunks.size(1) != config["packed_trajectory_steps"]:
        raise ValueError("Unexpected packed trajectory length")
    channels = frames.size(2)
    checkpointed = train and config.get("gradient_checkpointing", True)
    sums = {key: frames.new_zeros(()) for key in (
        "post_recon", "prior_rollout", "lowpass", "detail_mag", "gate_mean", "dyn_align", "rep_align")}
    diagnostics = frames.new_zeros(5)
    memory = prior = prediction = None
    for step in range(chunks.size(1)):
        posterior, recon, low, detail, gate = anchor._posterior_parts(model, chunks[:, step], checkpointed)
        target = chunks[:, step]
        sums["post_recon"] += anchor._masked_mse(recon, target, valid[step], channels)
        sums["lowpass"] += anchor._masked_mse(
            low, runner._lowpass_target(target, config), valid[step], channels)
        sums["detail_mag"] += anchor._masked_square_mean(detail, valid[step], channels)
        sums["gate_mean"] += anchor._masked_mean(gate, valid[step], channels)
        if prior is not None:
            sums["prior_rollout"] += anchor._masked_mse(prediction, target, valid[step], channels)
            sums["dyn_align"] += F.mse_loss(prior, posterior.detach())
            sums["rep_align"] += F.mse_loss(posterior, prior.detach())
        if memory is None:
            memory = model.empty_memory(posterior)
        # Teacher forcing applies to both the short state and the memory write.
        # Do not detach: history retains temporal gradients through true posteriors.
        memory = anchor._maybe_checkpoint(model.update_memory, posterior, memory, enabled=checkpointed)
        if step + 1 < chunks.size(1):
            prior, prediction, diag = predict_from_posterior(model, posterior, memory, checkpointed)
            diagnostics += diag
    for key in sums:
        denominator = chunks.size(1) - 1 if key in ("prior_rollout", "dyn_align", "rep_align") else chunks.size(1)
        sums[key] /= denominator
    sums["weighted_rollout"] = sums["prior_rollout"]
    sums["latent_align"] = config.get("dyn_align_weight", 1.) * sums["dyn_align"] + config.get("rep_align_weight", .1) * sums["rep_align"]
    sums["loss"] = (
        config.get("recon_weight", .2) * sums["post_recon"]
        + config.get("prior_rollout_weight", 1.) * sums["prior_rollout"]
        + config.get("lowpass_loss_weight", .01) * sums["lowpass"]
        + config.get("detail_mag_weight", 1e-4) * sums["detail_mag"]
        + config.get("gate_sparsity_weight", 0.) * sums["gate_mean"]
        + config.get("latent_align_weight", .01) * sums["latent_align"])
    for key, value in zip(("posterior_rms", "prior_rms", "memory_rms", "memory_residual_ratio", "prior_increment_rms"),
                          diagnostics / (chunks.size(1) - 1)):
        sums[key] = value
    return sums


def run_epoch(model, loader, optimizer, device, config, train, label, epoch):
    parts = shared.run_epoch(model, loader, optimizer, device, config, train, label, epoch)
    if not train and config["validation_rollout_samples"] > 0:
        subset, _ = anchor.v6_train.limit_loader_samples(loader, config["validation_rollout_samples"])
        # Loader iteration consumes RNG even without shuffling. Isolate the extra diagnostic.
        with torch.random.fork_rng(devices=[]):
            metrics = shared.evaluate_rollout(model, subset, device, config)
        for key in ("full_relative_l2", "final_relative_l2", "num_samples"):
            parts[f"open_loop_{key}"] = metrics[key]
        print(f"[v6.11] epoch={epoch} posterior-step loss={parts['loss']:.6g} "
              f"open-loop full L2={metrics['full_relative_l2']:.6g} "
              f"memory/short={parts['memory_residual_ratio']:.6g}")
    elif not train:
        print(f"[v6.11] epoch={epoch} validation objective={parts['loss']:.6g} "
              f"alignment={parts['latent_align']:.6g} "
              f"memory/short={parts['memory_residual_ratio']:.6g}")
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
