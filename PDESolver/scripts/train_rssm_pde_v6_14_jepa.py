"""v6.14: v6.13 curriculum with EMA-target embedding prediction.

The physical-field decoder remains as a low-weight anchor, while the main
future target is an EMA encoder embedding. Target embeddings are detached and
normalized before SmoothL1, following the JEPA principle.
"""

import argparse
import copy
import math
from pathlib import Path
import types
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import torch
import torch.nn.functional as F
from scripts import train_rssm_pde_v6_13 as previous
from temporal_state import pack_nonoverlapping_chunks

anchor, shared, runner = previous.anchor, previous.shared, previous.runner


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--embedding-weight', type=float, default=1.0)
    parser.add_argument('--embedding-ema', type=float, default=0.996)
    parser.add_argument('--embedding-recon-weight', type=float, default=0.05)
    extra, remaining = parser.parse_known_args()
    original = sys.argv
    try:
        sys.argv = [original[0], *remaining]
        args = previous.parse_args()
    finally:
        sys.argv = original
    vars(args).update(vars(extra))
    return args


def _normalize_embedding(z):
    return F.normalize(z.flatten(1), dim=1).reshape_as(z)


def _attach_target_encoder(model, momentum):
    target = torch.nn.Module()
    target.encoder = copy.deepcopy(model.encoder)
    target.encoder_to_z = copy.deepcopy(model.encoder_to_z)
    target.requires_grad_(False)
    target.eval()
    model.jepa_target = target
    model.jepa_ema = float(momentum)

    @torch.no_grad()
    def target_encode(self, x):
        return self.jepa_target.encoder_to_z(self.jepa_target.encoder(x))

    @torch.no_grad()
    def post_optimizer_step(self):
        m = self.jepa_ema
        for online, target_param in zip(
                list(self.encoder.parameters()) + list(self.encoder_to_z.parameters()),
                list(self.jepa_target.encoder.parameters()) + list(self.jepa_target.encoder_to_z.parameters())):
            target_param.mul_(m).add_(online, alpha=1.0 - m)

    model.target_encode = types.MethodType(target_encode, model)
    model.post_optimizer_step = types.MethodType(post_optimizer_step, model)
    return model


def build_model(config):
    model = previous.build_model(config)
    return _attach_target_encoder(model, config.get('embedding_ema', 0.996))


def build_config(args, device):
    config = previous.build_config(args, device)
    if not (0.0 < args.embedding_ema <= 1.0):
        raise ValueError('embedding-ema must be in (0, 1]')
    if args.embedding_weight < 0 or args.embedding_recon_weight < 0:
        raise ValueError('embedding weights must be nonnegative')
    config.update(
        version_label='v6.14-jepa-embedding-rollout',
        architecture='rssm_pde_v6_14_ema_target_embedding_predictor',
        training_path='v6.13_curriculum_plus_ema_target_embedding_rollout',
        target_encoder='ema_copy_of_online_encoder_detached',
        embedding_loss='normalized_smooth_l1_prior_to_ema_target',
        embedding_weight=args.embedding_weight,
        embedding_ema=args.embedding_ema,
        embedding_recon_weight=args.embedding_recon_weight,
        # Disable the unstable simultaneous posterior/prior raw alignment;
        # the EMA-target embedding loss replaces it.
        latent_align_weight=0.0,
        recon_weight=args.embedding_recon_weight,
    )
    return config


def embedding_rollout_loss(model, frames, config, train):
    chunks, _ = pack_nonoverlapping_chunks(frames, config['chunk_size'])
    checkpointed = train and config.get('gradient_checkpointing', True)
    z, _, _, _, _ = anchor._posterior_parts(model, chunks[:, 0], checkpointed)
    h = anchor._maybe_checkpoint(model.update_memory, z, model.empty_memory(z), enabled=checkpointed)
    losses = []
    for step in range(1, chunks.size(1)):
        z, _, _ = previous.previous.base.predict_from_posterior(model, z, h, checkpointed)
        with torch.no_grad():
            target = model.target_encode(chunks[:, step])
        losses.append(F.smooth_l1_loss(_normalize_embedding(z), _normalize_embedding(target)))
        h = anchor._maybe_checkpoint(model.update_memory, z, h, enabled=checkpointed)
    return torch.stack(losses).mean() if losses else frames.new_zeros(())


def trajectory_losses(model, frames, config, train):
    parts = previous.trajectory_losses(model, frames, config, train)
    embedding_loss = embedding_rollout_loss(model, frames, config, train)
    parts['embedding_loss'] = embedding_loss
    parts['loss'] = parts['loss'] + config['embedding_weight'] * embedding_loss
    return parts


def run_epoch(model, loader, optimizer, device, config, train, label, epoch):
    parts = previous.run_epoch(model, loader, optimizer, device, config, train, label, epoch)
    print(f"[v6.14] epoch={epoch} train={train} embedding={parts.get('embedding_loss', float('nan')):.6g}")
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
