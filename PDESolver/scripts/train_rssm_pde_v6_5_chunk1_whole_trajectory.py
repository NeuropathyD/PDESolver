"""RSSM-PDE v6.5 single-frame, full-trajectory autoregressive training.

This keeps the v6.5 whole-trajectory loss and optimization path unchanged,
while packing every physical frame as one model state.  The first frame is
encoded once to initialize the free-running prior; all remaining 100 frames
are predicted autoregressively under one full-trajectory BPTT graph.
"""

from pathlib import Path
import os
import sys


PROJECT_DIR = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import scripts.train_rssm_pde_v6_4 as v6_4
import scripts.train_rssm_pde_v6_5 as v6_5
from temporal_state import state_window_size


parse_args = v6_5.parse_args
build_model = v6_5.build_model


def build_config(args, device):
    # Bypass v6.5's chunk=3 protocol check, then install the corresponding
    # single-frame full-trajectory protocol.  Model and loss definitions are
    # shared with v6.5.
    config = v6_5._build_config_v6_4(args, device)
    trajectory_length = int(args.seq_len)
    chunk_size = state_window_size(config)
    if chunk_size != 1:
        raise ValueError(
            "RSSM-PDE-v6.5 chunk1 whole-trajectory training requires --state-window 1."
        )
    packed_steps = trajectory_length
    if packed_steps < 2:
        raise ValueError("Whole-trajectory autoregression needs at least two frames.")
    if int(args.rollout_context) != 1:
        raise ValueError("Chunk1 whole-trajectory training requires --rollout-context 1.")
    if int(args.rollout_steps) != packed_steps - 1:
        raise ValueError(
            f"Chunk1 whole-trajectory training requires --rollout-steps {packed_steps - 1} "
            f"for trajectory length {trajectory_length}."
        )

    config.update(
        {
            "version_label": "v6.5-chunk1-wholetraj",
            "architecture": "rssm_pde_v6_5_whole_trajectory_nonoverlap_chunk1_autoregressive",
            "training_path": "encode_initial_frame_then_full_autoregressive_single_frames",
            "inference_path": "encode_initial_frame_then_full_autoregressive_single_frames",
            "state_packing": "nonoverlapping_chunks",
            "chunk_size": 1,
            "chunk_stride": 1,
            "tail_padding": "none",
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


def main():
    # Reuse the exact v6.5 epoch/evaluation implementation.  Only the config
    # hook differs, changing the non-overlapping state size from three to one.
    v6_4.parse_args = parse_args
    v6_4.build_config = build_config
    v6_4.run_epoch_v6_4 = v6_5.run_epoch_v6_5
    v6_4.evaluate_latent_rollout = v6_5.evaluate_chunk_rollout
    v6_4.evaluate_teacher_forced = v6_5.evaluate_chunk_reconstruction
    v6_4.main()


if __name__ == "__main__":
    main()
