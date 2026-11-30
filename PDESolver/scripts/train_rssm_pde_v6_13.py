"""Posterior/short supervision plus a differentiable first-chunk-only rollout."""

import argparse
import math
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import torch
from scripts import train_rssm_pde_v6_12 as previous
from temporal_state import pack_nonoverlapping_chunks, unpack_nonoverlapping_chunks

anchor, shared, runner = previous.anchor, previous.shared, previous.runner
build_model = previous.build_model


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--long-rollout-mode', choices=('fixed', 'curriculum'), default='fixed')
    parser.add_argument('--long-rollout-weight', type=float, default=0.05)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--latent-align-warmup-epochs', type=int, default=0)
    parser.add_argument('--latent-align-start-weight', type=float, default=0.0)
    extra, remaining = parser.parse_known_args()
    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        args = previous.parse_args()
    finally:
        sys.argv = original
    vars(args).update(vars(extra))
    return args


def build_config(args, device):
    config = previous.build_config(args, device)
    if not math.isfinite(args.long_rollout_weight) or args.long_rollout_weight <= 0:
        raise ValueError('long-rollout-weight must be finite and positive')
    if args.num_epochs < 1:
        raise ValueError('num-epochs must be positive')
    horizon = config['packed_trajectory_steps'] - 1
    # Preserve the original SWE curriculum exactly; scale its fractions for
    # shorter trajectories while always ending at the full available horizon.
    schedule = [[start, max(1, round(blocks * horizon / 33))]
                for start, blocks in ((1, 6), (11, 12), (21, 24), (31, 33))]
    config.update(
        version_label='v6.13-first-chunk-long-rollout',
        architecture='rssm_pde_v6_13_first_chunk_long_rollout',
        training_path='posterior_main_short_branches_plus_first_chunk_autonomous_branch',
        long_rollout_mode=args.long_rollout_mode,
        long_rollout_weight=args.long_rollout_weight,
        long_rollout_schedule=schedule,
        long_rollout_loss='physical_space_minibatch_global_relative_l2',
        long_rollout_detach=False,
        long_rollout_frequency='every_training_batch',
        latent_align_warmup_epochs=getattr(args, 'latent_align_warmup_epochs', 0),
        latent_align_start_weight=getattr(args, 'latent_align_start_weight', 0.0),
        weight_decay=getattr(args, 'weight_decay', 0.0),
        long_validation_blocks=horizon,
    )
    return config


def rollout_blocks(config, epoch, train):
    if not train or config['long_rollout_mode'] == 'fixed':
        return config['packed_trajectory_steps'] - 1
    return next(blocks for start, blocks in reversed(config['long_rollout_schedule']) if epoch >= start)


def long_predictions(model, frames, config, blocks, train):
    chunks, valid = pack_nonoverlapping_chunks(frames, config['chunk_size'])
    if not 1 <= blocks < chunks.size(1):
        raise ValueError('Long rollout must fit within the available trajectory')
    checkpointed = train and config.get('gradient_checkpointing', True)
    z = anchor._posterior_parts(model, chunks[:, 0], checkpointed)[0]
    h = anchor._maybe_checkpoint(model.update_memory, z, model.empty_memory(z), enabled=checkpointed)
    predictions = []
    for step in range(blocks):
        z, pred, _ = previous.base.predict_from_posterior(model, z, h, checkpointed)
        predictions.append(pred)
        if step + 1 < blocks:
            h = anchor._maybe_checkpoint(model.update_memory, z, h, enabled=checkpointed)
    return unpack_nonoverlapping_chunks(torch.stack(predictions, dim=1), frames.size(2), valid[1:blocks + 1])


def physical_relative_l2(prediction, target, config):
    prediction = anchor.base.denormalize_for_metrics(prediction, config).double()
    target = anchor.base.denormalize_for_metrics(target, config).double()
    # Global norm over batch/time/channel/space, matching evaluation aggregation
    # within this minibatch. vector_norm also has finite gradients at zero error.
    return (torch.linalg.vector_norm(prediction - target)
            / torch.linalg.vector_norm(target).clamp_min(1e-15)).float()


def trajectory_losses(model, frames, config, train):
    parts = previous.trajectory_losses(model, frames, config, train)
    blocks = config.get('active_long_rollout_blocks', config['packed_trajectory_steps'] - 1)
    prediction = long_predictions(model, frames, config, blocks, train)
    target = frames[:, config['chunk_size']:config['chunk_size'] + prediction.size(1)]
    parts['long_rollout'] = physical_relative_l2(prediction, target, config)
    parts['long_rollout_blocks'] = frames.new_tensor(float(blocks))
    parts['loss'] = parts['loss'] + config['long_rollout_weight'] * parts['long_rollout']
    return parts


def run_epoch(model, loader, optimizer, device, config, train, label, epoch):
    active_align = config.get('latent_align_weight', 0.01)
    warmup = config.get('latent_align_warmup_epochs', 0)
    if train and warmup > 0 and epoch <= warmup:
        start = config.get('latent_align_start_weight', 0.0)
        active_align = start + (active_align - start) * epoch / float(warmup)
    epoch_config = dict(config, active_long_rollout_blocks=rollout_blocks(config, epoch, train),
                        active_latent_align_weight=active_align)
    parts = previous.run_epoch(model, loader, optimizer, device, epoch_config, train, label, epoch)
    print(f"[v6.13] epoch={epoch} train={train} blocks={epoch_config['active_long_rollout_blocks']} "
          f"long_L2_batch_average={parts['long_rollout']:.6g}")
    return parts


def main():
    args = parse_args()
    if args.check_config:
        import json
        config = build_config(args, torch.device(args.device))
        for key in ('data_root', 'normalization_cache_path'):
            if not Path(config[key]).exists():
                raise FileNotFoundError(config[key])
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


if __name__ == '__main__':
    main()
