"""v6.9 attention-memory experiment; shared losses/evaluation with v6.5.

--variant baseline provides a matched no-memory control. State window may be
one physical frame (default experiment) or the existing three-frame protocol.
"""
from pathlib import Path
import argparse
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from models.rssm_pde_v6_9 import RSSMPDEV69Model
from scripts import train_rssm_pde_v6_5_comparison as shared
from scripts import train_rssm_pde_v6_5_chunk1_whole_trajectory as single


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", choices=("short_long", "baseline"), default="short_long")
    parser.add_argument("--memory-grid", type=int, default=8)
    parser.add_argument("--memory-attention-dim", type=int, default=64)
    parser.add_argument("--memory-attention-heads", type=int, default=4)
    parser.add_argument("--memory-fusion-scale", type=float, choices=(1.0,), default=1.0)
    parser.add_argument("--memory-output-init", choices=("random", "zero"), default="random",
                        help="Zero only the final memory output projection; residual scale stays 1.")
    extras, remaining = parser.parse_known_args()
    original = sys.argv
    sys.argv = [original[0], "--memory-channels", "64", *remaining]
    try:
        args = shared.parse_args("baseline")
    finally:
        sys.argv = original
    vars(args).update(vars(extras))
    if args.output_root == "./results/rssm_pde_v6_5_comparison/baseline":
        args.output_root = f"./results/rssm_pde_v6_9/{args.variant}"
    return args


def build_config(args, device):
    builder = single.build_config if args.state_window == 1 else shared.anchor.build_config
    config = builder(args, device)
    if int(config.get("condition_dim", 0)) != 0:
        raise ValueError("This experiment uses unconditioned fields")
    for key in ("variant", "memory_channels", "memory_grid", "memory_attention_heads", "memory_attention_dim",
                "memory_fusion_scale", "memory_output_init", "save_last_checkpoint"):
        config[key] = getattr(args, key)
    config.update(
        version_label=f"v6.9-{args.variant}",
        architecture=f"rssm_pde_v6_9_{args.variant}", use_ht=args.variant == "short_long",
        training_state_input="pure_prior_after_initial_observation",
        memory_update="after_each_completed_state_including_initial_observation",
        memory_update_physical_frames=config["chunk_size"],
        memory_fusion="short_query_long_key_value_residual_before_rk2",
        checkpoint_selection="unweighted_validation_total_loss",
    )
    return config


def build_model(config):
    if config["variant"] == "baseline":
        return shared.build_model(config)
    kwargs = {key: config[key] for key in (
        "field_channels", "hidden_dim", "latent_channels", "decoder_dim", "spatial_size",
        "fno_modes", "fno_layers", "latent_integrator", "latent_dt", "latent_substeps",
        "attention_depth", "attention_heads", "lowpass_modes1", "lowpass_modes2",
        "detail_alpha", "gate_detail_init", "memory_channels", "memory_grid",
        "memory_attention_heads", "memory_attention_dim", "memory_fusion_scale",
        "memory_output_init") if key in config}
    for key in ("fno_modes1", "fno_modes2"):
        if config.get(key) is not None:
            kwargs[key] = config[key]
    model = RSSMPDEV69Model(**kwargs)
    config["parameter_count"] = sum(p.numel() for p in model.parameters())
    return model


def main():
    runner = shared.runner
    runner.parse_args = parse_args
    runner.build_config = build_config
    runner.build_model = build_model
    runner.run_epoch_v6_4 = shared.run_epoch
    runner.evaluate_latent_rollout = shared.evaluate_rollout
    runner.evaluate_teacher_forced = shared.evaluate_reconstruction
    runner.main()


if __name__ == "__main__":
    main()
