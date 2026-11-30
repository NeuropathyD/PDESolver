from pathlib import Path
import os
import sys

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_DIR)
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import argparse
import math
import time
from datetime import datetime

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import scripts.train_rssm_pde_v0 as base
from models.rssm_pde_v2 import RSSMPDEV2Model
from rssm_pde_data import create_rssm_pde_dataloaders
from temporal_state import state_window_size


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train RSSM-PDE-v2: Fourier-domain RSSM operator plus Haar-wavelet "
            "residual branch with gated field-space fusion."
        )
    )
    parser.add_argument(
        "--dataset",
        default="enma_h5",
        choices=[
            "cfdbench",
            "pdebench_h5",
            "pdebench_cfd_h5",
            "piv_re3900",
            "viv_piv",
            "enma_h5",
            "pi_cvit_burgers",
            "burgers1d_mat",
            "fno_ns_mat",
        ],
    )
    parser.add_argument("--data-root", default="./data/enma")
    parser.add_argument(
        "--pdebench-cfd-field-keys",
        default="density,pressure,Vx,Vy",
        help="Comma-separated PDEBench CFD HDF5 fields stacked as model channels.",
    )
    parser.add_argument("--pi-cvit-burgers-path", default="./external_data/pi_cvit_burgers/test.h5")
    parser.add_argument("--pi-cvit-burgers-h5-key", default="solution")
    parser.add_argument("--pi-cvit-burgers-sequence-stride", type=int, default=0)
    parser.add_argument("--pi-cvit-burgers-train-sequence-stride", type=int, default=0)
    parser.add_argument("--pi-cvit-burgers-eval-sequence-stride", type=int, default=0)
    parser.add_argument(
        "--burgers1d-path",
        default="./data/burgers1d/burgers_v1000_t200_r1024_N2048.mat",
    )
    parser.add_argument("--burgers1d-input-key", default="input")
    parser.add_argument("--burgers1d-output-key", default="output")
    parser.add_argument("--burgers1d-time-stride", type=int, default=10)
    parser.add_argument("--burgers1d-spatial-stride", type=int, default=4)
    parser.add_argument("--burgers1d-sequence-start-stride", type=int, default=0)
    parser.add_argument("--fno-ns-field-key", default="u")
    parser.add_argument("--fno-ns-train-sequence-stride", type=int, default=0)
    parser.add_argument("--fno-ns-eval-sequence-stride", type=int, default=0)
    parser.add_argument("--enma-h5-dataset", default="wave", choices=["wave", "gray_scott"])
    parser.add_argument("--enma-sequence-stride", type=int, default=1)
    parser.add_argument("--enma-train-sequence-stride", type=int, default=0)
    parser.add_argument("--enma-eval-sequence-stride", type=int, default=0)
    parser.add_argument("--enma-time-points", type=int, default=0)
    parser.add_argument("--enma-space-points", type=int, default=0)
    parser.add_argument("--enma-condition-from-pde-params", action="store_true")
    parser.add_argument("--cfdbench-task", default="cylinder", choices=["cavity", "cylinder", "dam", "tube", "all"])
    parser.add_argument("--subset", default="bc", choices=["bc", "geo", "prop", "all"])
    parser.add_argument("--cfdbench-format", choices=["dirs", "h5"], default="dirs")
    parser.add_argument("--cfdbench-train-path", default=None)
    parser.add_argument("--cfdbench-test-path", default=None)
    parser.add_argument("--cfdbench-h5-key", default=None)
    parser.add_argument("--cfdbench-train-size", type=int, default=0)
    parser.add_argument("--cfdbench-test-size", type=int, default=0)
    parser.add_argument("--no-auto-extract", action="store_true")
    parser.add_argument("--piv-case-len", type=int, default=128)
    parser.add_argument("--piv-sequence-stride", type=int, default=1)
    parser.add_argument("--piv-spatial-size", nargs=2, type=int, default=[128, 176], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--piv-velocity-scale", type=float, default=20.0)
    parser.add_argument("--piv-cache-dir", default=None)
    parser.add_argument("--no-piv-cache", action="store_true")
    parser.add_argument("--viv-sequence-stride", type=int, default=1)
    parser.add_argument("--viv-spatial-size", nargs=2, type=int, default=[96, 200], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--viv-cache-dir", default=None)
    parser.add_argument("--viv-cache-chunk-size", type=int, default=64)
    parser.add_argument("--no-viv-cache", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seq-len", type=int, default=13)
    parser.add_argument("--field-channels", type=int, default=2)
    parser.add_argument("--spatial-size", nargs=2, type=int, default=[64, 64], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--latent-channels", type=int, default=32)
    parser.add_argument("--decoder-dim", type=int, default=64, help="Also used as the Fourier/wavelet operator width.")
    parser.add_argument("--fno-modes", type=int, default=12)
    parser.add_argument("--fno-layers", type=int, default=1, help="Reserved for compatibility; v2 keeps one recurrent spectral operator.")
    parser.add_argument("--wavelet-levels", type=int, default=1)
    parser.add_argument("--condition-dim", type=int, default=0)
    parser.add_argument("--condition-channels", type=int, default=0)
    parser.add_argument("--min-std", type=float, default=0.1)
    parser.add_argument("--recon-weight", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=1e-4)
    parser.add_argument("--z-align-weight", type=float, default=0.0)
    parser.add_argument("--kl-warmup-epochs", type=int, default=5)
    parser.add_argument("--free-nats", type=float, default=1.0, help=argparse.SUPPRESS)
    parser.add_argument("--dyn-kl-weight", type=float, default=1.0)
    parser.add_argument("--rep-kl-weight", type=float, default=0.1)
    parser.add_argument("--physics-loss", default="none", choices=["none", "auto", "incompressible", "gray_scott", "wave_first_order", "wave_damped", "burgers2d", "ns_vorticity", "pdebench_reacdiff", "pdebench_swe_height", "generic"])
    parser.add_argument("--physics-target", default="prior_rollout", choices=["prior_rollout", "reconstruction", "both"])
    parser.add_argument("--physics-context-frames", type=int, default=1, help="Number of final GT context frames kept when computing prior-rollout PDE loss.")
    parser.add_argument("--no-physics-detach-context", action="store_true")
    parser.add_argument("--prior-rollout-weight", type=float, default=1.0)
    parser.add_argument("--physics-weight", type=float, default=0.0)
    parser.add_argument("--loss-weighting", choices=["fixed", "adaptive"], default="fixed")
    parser.add_argument("--adaptive-loss-init", type=float, default=1.0)
    parser.add_argument("--physics-dt", type=float, default=1.0)
    parser.add_argument("--physics-dx", type=float, default=1.0)
    parser.add_argument("--physics-dy", type=float, default=1.0)
    parser.add_argument("--physics-residual-normalize", action="store_true")
    parser.add_argument("--physics-normalized-scale", action="store_true")
    parser.add_argument("--gray-scott-du", type=float, default=2.0e-5)
    parser.add_argument("--gray-scott-dv", type=float, default=1.0e-5)
    parser.add_argument("--gray-scott-f", type=float, default=0.04)
    parser.add_argument("--gray-scott-k", type=float, default=0.06)
    parser.add_argument("--burgers-nu", type=float, default=0.01)
    parser.add_argument("--wave-c2", type=float, default=1.0)
    parser.add_argument("--ns-nu", type=float, default=1.0e-5)
    parser.add_argument("--ns-forcing-amplitude", type=float, default=0.1)
    parser.add_argument("--no-ns-vorticity-forcing", action="store_true")
    parser.add_argument("--pdebench-reacdiff-du", type=float, default=0.001)
    parser.add_argument("--pdebench-reacdiff-dv", type=float, default=0.005)
    parser.add_argument("--pdebench-reacdiff-k", type=float, default=0.005)
    parser.add_argument("--pdebench-reacdiff-reaction-clip", type=float, default=20.0)
    parser.add_argument("--pdebench-swe-gravity", type=float, default=1.0)
    parser.add_argument("--pdebench-swe-h0", type=float, default=0.0)
    parser.add_argument("--pde-spec-json", default=None)
    parser.add_argument("--pde-spec-file", default=None)
    parser.add_argument("--pde-channel-names", default=None)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--normalization-max-samples", type=int, default=0)
    parser.add_argument("--normalization-cache-path", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--state-window", type=int, default=1, help="Pack this many consecutive physical frames into one model state.")
    parser.add_argument("--train-rollout-context", type=int, default=10)
    parser.add_argument("--train-rollout-steps", type=int, default=1)
    parser.add_argument("--cfdbench-train-sequence-stride", type=int, default=0)
    parser.add_argument("--cfdbench-eval-sequence-stride", type=int, default=0)
    parser.add_argument("--pdebench-train-sequence-stride", type=int, default=0)
    parser.add_argument("--pdebench-eval-sequence-stride", type=int, default=0)
    parser.add_argument("--rollout-context", type=int, default=3)
    parser.add_argument("--rollout-steps", type=int, default=10)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--resume-optimizer", action="store_true")
    parser.add_argument("--output-root", default="./results/rssm_pde_v2")
    return parser.parse_args()


def build_config(args, device):
    config = base.build_config(args, device)
    config.update(
        {
            "fno_modes": args.fno_modes,
            "fno_layers": args.fno_layers,
            "wavelet_levels": args.wavelet_levels,
            "architecture": "rssm_pde_v2_frequency_rssm_operator_plus_wavelet_residual_fusion",
        }
    )
    return config


def build_model(config):
    return RSSMPDEV2Model(
        field_channels=config["field_channels"],
        hidden_dim=config["hidden_dim"],
        latent_channels=config["latent_channels"],
        decoder_dim=config["decoder_dim"],
        spatial_size=tuple(config["spatial_size"]),
        fno_modes=config["fno_modes"],
        fno_layers=config["fno_layers"],
        wavelet_levels=config["wavelet_levels"],
        condition_dim=config["condition_dim"],
        condition_channels=config["condition_channels"],
        min_std=config["min_std"],
    )


def main():
    args = parse_args()
    needed_seq_len = max(1, args.state_window) + args.rollout_context + args.rollout_steps - 1
    if args.seq_len < needed_seq_len:
        raise ValueError("--seq-len must be >= --state-window + --rollout-context + --rollout-steps - 1.")
    base.set_seed(args.seed)
    device = base.resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    config = build_config(args, device)
    (train_loader, val_loader, test_loader), dataset_summary = create_rssm_pde_dataloaders(config)
    config["pred_channels"] = dataset_summary.get("pred_channels", dataset_summary["channels"])
    config["physical_field_channels"] = config["pred_channels"]
    config["input_field_channels"] = dataset_summary["channels"]
    config["field_channels"] = dataset_summary["channels"] * state_window_size(config)
    config["spatial_size"] = dataset_summary["spatial_size"]
    config["metric_normalization"] = dataset_summary.get("normalization", {"enabled": False})

    model = build_model(config).to(device)
    model._rollout_config = config
    optimizer = AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = CosineAnnealingLR(optimizer, T_max=config["num_epochs"])
    resume_info = None
    if args.resume_checkpoint:
        resume_path = Path(args.resume_checkpoint)
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume-checkpoint not found: {resume_path}")
        resume = torch.load(resume_path, map_location=device)
        model.load_state_dict(resume["model_state_dict"])
        if args.resume_optimizer and "optimizer_state_dict" in resume:
            optimizer.load_state_dict(resume["optimizer_state_dict"])
        resume_info = {
            "checkpoint_path": str(resume_path),
            "source_epoch": resume.get("epoch"),
            "source_val_loss": resume.get("val_loss"),
            "optimizer_loaded": bool(args.resume_optimizer and "optimizer_state_dict" in resume),
        }

    run_dir = Path(args.output_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_model.pt"
    summary_path = run_dir / "summary.json"
    history = {"train": [], "val": [], "lr": []}
    best_val = math.inf
    best_epoch = 0
    patience = 0
    start = time.time()

    for epoch in range(1, config["num_epochs"] + 1):
        epoch_start = time.time()
        train_parts = base.run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            config,
            True,
            f"rssm v2 train {epoch}/{config['num_epochs']}",
            epoch,
        )
        val_parts = base.run_epoch(
            model,
            val_loader,
            optimizer,
            device,
            config,
            False,
            f"rssm v2 val {epoch}/{config['num_epochs']}",
            epoch,
        )
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history["train"].append(train_parts)
        history["val"].append(val_parts)
        history["lr"].append(lr)
        print(
            f"[rssm_pde_v2] Epoch {epoch}/{config['num_epochs']} ({time.time() - epoch_start:.1f}s) "
            f"train={train_parts['loss']:.6e} val={val_parts['loss']:.6e} "
            f"recon={val_parts['recon']:.6e} kl={val_parts['kl']:.6e} "
            f"dyn={val_parts['dyn_kl']:.6e} rep={val_parts['rep_kl']:.6e} "
            f"z_align={val_parts['z_align']:.6e} "
            f"prior={val_parts['prior_rollout']:.6e} physics={val_parts['physics']:.6e}"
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
        else:
            patience += 1
            if patience >= config["patience"]:
                print(f"[rssm_pde_v2] Early stopping at epoch {epoch}")
                break
        base.write_json(
            summary_path,
            {
                "status": "running",
                "run_dir": str(run_dir),
                "config": config,
                "dataset_summary": dataset_summary,
                "resume": resume_info,
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "history": history,
            },
        )

    best = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(best["model_state_dict"])
    rollout_val = base.evaluate_rollout(model, val_loader, device, config)
    rollout_test = base.evaluate_rollout(model, test_loader, device, config)
    summary = {
        "status": "completed",
        "run_dir": str(run_dir),
        "config": config,
        "dataset_summary": dataset_summary,
        "resume": resume_info,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "rollout_val": rollout_val,
        "rollout_test": rollout_test,
        "runtime_minutes": (time.time() - start) / 60.0,
        "history": history,
        "checkpoint_path": str(checkpoint_path),
    }
    base.write_json(summary_path, summary)
    print(f"\nRSSM-PDE-v2 complete: {run_dir}")
    print(f"checkpoint: {checkpoint_path}")
    print(
        f"test avg_relative_mse={rollout_test['avg_relative_mse']:.6e} "
        f"final_relative_mse={rollout_test['final_relative_mse']:.6e}"
    )


if __name__ == "__main__":
    main()
