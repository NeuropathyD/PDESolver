from pathlib import Path
import os
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm

import scripts.train_rssm_pde_v0 as base
import scripts.train_rssm_pde_v6 as v6_train
import scripts.train_rssm_pde_v6_4 as v6_4
from temporal_state import (
    chunk_channel_mask,
    pack_nonoverlapping_chunks,
    state_window_size,
    unpack_nonoverlapping_chunks,
)


_parse_args_v6_4 = v6_4.parse_args
_build_config_v6_4 = v6_4.build_config
build_model = v6_4.build_model


def parse_args():
    args = _parse_args_v6_4()
    if args.output_root == "./results/rssm_pde_v6_4":
        args.output_root = "./results/rssm_pde_v6_5"
    return args


def build_config(args, device):
    config = _build_config_v6_4(args, device)
    trajectory_length = int(args.seq_len)
    chunk_size = state_window_size(config)
    if chunk_size != 3:
        raise ValueError("RSSM-PDE-v6.5 requires --state-window 3 for non-overlapping 3-to-3 chunks.")
    packed_steps = (trajectory_length + chunk_size - 1) // chunk_size
    if packed_steps < 2:
        raise ValueError("Whole-trajectory autoregression needs at least two packed states.")
    if int(args.rollout_context) != 1:
        raise ValueError("RSSM-PDE-v6.5 requires --rollout-context 1.")
    if int(args.rollout_steps) != packed_steps - 1:
        raise ValueError(
            f"RSSM-PDE-v6.5 requires --rollout-steps {packed_steps - 1} "
            f"for trajectory length {trajectory_length} and chunk size {chunk_size}."
        )

    config.update(
        {
            "version_label": "v6.5",
            "architecture": "rssm_pde_v6_5_whole_trajectory_nonoverlap_chunk3_autoregressive",
            "training_path": "encode_initial_3_frames_then_autoregressive_3_frame_chunks",
            "inference_path": "encode_initial_3_frames_then_autoregressive_3_frame_chunks",
            "state_packing": "nonoverlapping_chunks",
            "chunk_size": chunk_size,
            "chunk_stride": chunk_size,
            "tail_padding": "repeat_last_frame_masked_loss",
            "trajectory_length": trajectory_length,
            "train_seq_len": trajectory_length,
            "seq_len": trajectory_length,
            "packed_trajectory_steps": packed_steps,
            "rollout_context": 1,
            "rollout_steps": packed_steps - 1,
            "train_rollout_context": 1,
            "train_rollout_steps": packed_steps - 1,
            "pdebench_train_sequence_stride": trajectory_length,
            "pdebench_eval_sequence_stride": trajectory_length,
            "full_trajectory_bptt": True,
            "gradient_checkpointing": True,
        }
    )
    return config


def _maybe_checkpoint(function, *inputs, enabled):
    if enabled and torch.is_grad_enabled():
        return checkpoint(function, *inputs, use_reentrant=False)
    return function(*inputs)


def _posterior_parts(model, state, use_checkpoint):
    def forward(x):
        z = model.encode_z(x)
        decoded = model.decode_parts(z)
        return z, decoded["recon"], decoded["low"], decoded["detail"], decoded["gate"]

    return _maybe_checkpoint(forward, state, enabled=use_checkpoint)


def _prior_parts(model, z_prev, use_checkpoint):
    def forward(z):
        z_next, _ = model.integrate_prior(z)
        decoded = model.decode_parts(z_next)
        return z_next, decoded["recon"], decoded["low"], decoded["detail"], decoded["gate"]

    return _maybe_checkpoint(forward, z_prev, enabled=use_checkpoint)


def _masked_mse(prediction, target, valid_frames, physical_channels):
    mask = chunk_channel_mask(valid_frames, physical_channels, prediction.dtype)
    denominator = mask.sum() * prediction.size(0) * prediction.size(-2) * prediction.size(-1)
    return ((prediction - target).pow(2) * mask).sum() / denominator.clamp_min(1.0)


def _masked_square_mean(value, valid_frames, physical_channels):
    mask = chunk_channel_mask(valid_frames, physical_channels, value.dtype)
    denominator = mask.sum() * value.size(0) * value.size(-2) * value.size(-1)
    return (value.pow(2) * mask).sum() / denominator.clamp_min(1.0)


def _masked_mean(value, valid_frames, physical_channels):
    mask = chunk_channel_mask(valid_frames, physical_channels, value.dtype)
    denominator = mask.sum() * value.size(0) * value.size(-2) * value.size(-1)
    return (value * mask).sum() / denominator.clamp_min(1.0)


def run_epoch_v6_5(model, loader, optimizer, device, config, train: bool, label: str, epoch: int):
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
    batches = 0
    max_batches = config["max_train_batches"] if train else config["max_eval_batches"]
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    iterator = tqdm(
        base.maybe_limit(loader, max_batches),
        total=total_batches,
        desc=label,
        leave=False,
        dynamic_ncols=True,
    )
    grad_context = torch.enable_grad() if train else torch.no_grad()
    grad_accum_steps = max(1, int(config.get("grad_accum_steps", 1))) if train else 1
    use_checkpoint = bool(config.get("gradient_checkpointing", True)) and train
    pending_optimizer_step = False

    if train:
        optimizer.zero_grad(set_to_none=True)

    with grad_context:
        for batch in iterator:
            frames = batch["frames"].to(device, non_blocking=(device.type == "cuda"))
            states, valid_chunks = pack_nonoverlapping_chunks(frames, int(config["chunk_size"]))
            expected_steps = int(config["packed_trajectory_steps"])
            if states.size(1) != expected_steps:
                raise ValueError(
                    f"Expected {expected_steps} packed states from a full trajectory, got {states.size(1)}."
                )
            physical_channels = frames.size(2)

            post_recon_sum = frames.new_zeros(())
            rollout_sum = frames.new_zeros(())
            lowpass_sum = frames.new_zeros(())
            detail_sum = frames.new_zeros(())
            gate_sum = frames.new_zeros(())
            dyn_align_sum = frames.new_zeros(())
            rep_align_sum = frames.new_zeros(())

            z_pred, post_recon, post_low, post_detail, post_gate = _posterior_parts(
                model, states[:, 0], use_checkpoint
            )
            initial_target = states[:, 0]
            post_recon_sum = post_recon_sum + _masked_mse(
                post_recon, initial_target, valid_chunks[0], physical_channels
            )
            lowpass_sum = lowpass_sum + _masked_mse(
                post_low,
                v6_4._lowpass_target(initial_target, config),
                valid_chunks[0],
                physical_channels,
            )
            detail_sum = detail_sum + _masked_square_mean(
                post_detail, valid_chunks[0], physical_channels
            )
            gate_sum = gate_sum + _masked_mean(post_gate, valid_chunks[0], physical_channels)

            for step in range(1, expected_steps):
                z_pred, prior_recon, _, _, _ = _prior_parts(model, z_pred, use_checkpoint)
                z_target, post_recon, post_low, post_detail, post_gate = _posterior_parts(
                    model, states[:, step], use_checkpoint
                )
                target = states[:, step]
                rollout_sum = rollout_sum + _masked_mse(
                    prior_recon, target, valid_chunks[step], physical_channels
                )
                post_recon_sum = post_recon_sum + _masked_mse(
                    post_recon, target, valid_chunks[step], physical_channels
                )
                lowpass_sum = lowpass_sum + _masked_mse(
                    post_low,
                    v6_4._lowpass_target(target, config),
                    valid_chunks[step],
                    physical_channels,
                )
                detail_sum = detail_sum + _masked_square_mean(
                    post_detail, valid_chunks[step], physical_channels
                )
                gate_sum = gate_sum + _masked_mean(
                    post_gate, valid_chunks[step], physical_channels
                )
                dyn_align_sum = dyn_align_sum + F.mse_loss(z_pred, z_target.detach())
                rep_align_sum = rep_align_sum + F.mse_loss(z_target, z_pred.detach())

            posterior_steps = float(expected_steps)
            rollout_steps = float(expected_steps - 1)
            post_recon_loss = post_recon_sum / posterior_steps
            prior_rollout_loss = rollout_sum / rollout_steps
            lowpass_loss = lowpass_sum / posterior_steps
            detail_mag_loss = detail_sum / posterior_steps
            gate_sparsity_loss = gate_sum / posterior_steps
            dyn_align = dyn_align_sum / rollout_steps
            rep_align = rep_align_sum / rollout_steps
            latent_align = (
                float(config.get("dyn_align_weight", 1.0)) * dyn_align
                + float(config.get("rep_align_weight", 0.1)) * rep_align
            )
            loss = (
                float(config.get("recon_weight", 0.1)) * post_recon_loss
                + float(config.get("prior_rollout_weight", 1.0)) * prior_rollout_loss
                + float(config.get("lowpass_loss_weight", 0.0)) * lowpass_loss
                + float(config.get("detail_mag_weight", 0.0)) * detail_mag_loss
                + float(config.get("gate_sparsity_weight", 0.0)) * gate_sparsity_loss
                + float(config.get("latent_align_weight", 0.0)) * latent_align
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{label} encountered non-finite loss: loss={float(loss.detach().cpu())} "
                    f"post={float(post_recon_loss.detach().cpu())} "
                    f"rollout={float(prior_rollout_loss.detach().cpu())} "
                    f"align={float(latent_align.detach().cpu())}"
                )

            if train:
                (loss / grad_accum_steps).backward()
                pending_optimizer_step = True
                if (batches + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending_optimizer_step = False

            values = {
                "loss": loss,
                "post_recon": post_recon_loss,
                "prior_recon": prior_rollout_loss,
                "prior_rollout": prior_rollout_loss,
                "lowpass": lowpass_loss,
                "detail_mag": detail_mag_loss,
                "gate_sparsity": gate_sparsity_loss,
                "gate_mean": gate_sparsity_loss,
                "latent_align": latent_align,
                "dyn_align": dyn_align,
                "rep_align": rep_align,
            }
            for key, value in values.items():
                totals[key] += float(value.detach().item())
            batches += 1
            iterator.set_postfix(
                loss=f"{totals['loss'] / batches:.4e}",
                ar=f"{totals['prior_rollout'] / batches:.4e}",
                post=f"{totals['post_recon'] / batches:.4e}",
            )

    if train and pending_optimizer_step:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    if batches == 0:
        raise RuntimeError(f"{label} did not run any batches.")
    return {key: value / batches for key, value in totals.items()}


@torch.no_grad()
def evaluate_chunk_rollout(model, loader, device, config):
    model.eval()
    totals = {"mse": 0.0, "relative_l2": 0.0}
    sample_count = 0
    chunk_size = int(config["chunk_size"])
    rollout_steps = int(config["rollout_steps"])
    for batch_idx, batch in enumerate(loader):
        if config["max_eval_batches"] is not None and batch_idx >= config["max_eval_batches"]:
            break
        frames = batch["frames"].to(device, non_blocking=(device.type == "cuda"))
        chunks, valid_chunks = pack_nonoverlapping_chunks(frames, chunk_size)
        if chunks.size(1) != rollout_steps + 1:
            raise ValueError(f"Expected {rollout_steps + 1} chunks, got {chunks.size(1)}.")
        z = model.encode_z(chunks[:, 0])
        predictions = []
        for _ in range(rollout_steps):
            prior = model.prior_step(None, z, None, deterministic=True)
            z = prior["z"]
            predictions.append(prior["recon"])
        pred_chunks = torch.stack(predictions, dim=1)
        target_chunks = chunks[:, 1:]
        rollout_valid = valid_chunks[1:]
        pred_frames = unpack_nonoverlapping_chunks(
            pred_chunks, frames.size(2), rollout_valid
        )
        target_frames = unpack_nonoverlapping_chunks(
            target_chunks, frames.size(2), rollout_valid
        )
        metric_pred = base.denormalize_for_metrics(pred_frames, config)
        metric_target = base.denormalize_for_metrics(target_frames, config)
        batch_size = frames.size(0)
        totals["mse"] += float(F.mse_loss(metric_pred, metric_target).item()) * batch_size
        totals["relative_l2"] += float(base.relative_l2(metric_pred, metric_target).item()) * batch_size
        sample_count += batch_size
    if sample_count == 0:
        return {"mse": float("nan"), "relative_l2": float("nan"), "num_samples": 0}
    return {
        "mse": totals["mse"] / sample_count,
        "relative_l2": totals["relative_l2"] / sample_count,
        "num_samples": sample_count,
        "rollout_context_chunks": 1,
        "rollout_steps_chunks": rollout_steps,
        "rollout_physical_frames": int(config["trajectory_length"]) - chunk_size,
        "path": "initial_chunk_encoder_then_nonoverlap_chunk_autoregression",
    }


@torch.no_grad()
def evaluate_chunk_reconstruction(model, loader, device, config):
    model.eval()
    totals = {"post_mse": 0.0, "prior_mse": 0.0, "post_relative_l2": 0.0, "prior_relative_l2": 0.0}
    sample_count = 0
    for batch_idx, batch in enumerate(loader):
        if config["max_eval_batches"] is not None and batch_idx >= config["max_eval_batches"]:
            break
        frames = batch["frames"].to(device, non_blocking=(device.type == "cuda"))
        chunks, valid_chunks = pack_nonoverlapping_chunks(frames, int(config["chunk_size"]))
        outputs = model.forward_reconstruction(chunks, deterministic_posterior=True)
        target = unpack_nonoverlapping_chunks(chunks, frames.size(2), valid_chunks)
        post = unpack_nonoverlapping_chunks(outputs["recons"], frames.size(2), valid_chunks)
        prior = unpack_nonoverlapping_chunks(outputs["prior_recons"], frames.size(2), valid_chunks)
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
        return {**{key: float("nan") for key in totals}, "num_samples": 0}
    return {**{key: value / sample_count for key, value in totals.items()}, "num_samples": sample_count}


def main():
    # Reuse v6.4's stable data/checkpoint loop while replacing the protocol-
    # specific hooks.  The v6.4 model itself remains unchanged and loadable.
    v6_4.parse_args = parse_args
    v6_4.build_config = build_config
    v6_4.run_epoch_v6_4 = run_epoch_v6_5
    v6_4.evaluate_latent_rollout = evaluate_chunk_rollout
    v6_4.evaluate_teacher_forced = evaluate_chunk_reconstruction
    v6_4.main()


if __name__ == "__main__":
    main()
