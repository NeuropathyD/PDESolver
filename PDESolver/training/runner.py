import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.deeponet import DeepONetBaseline, choose_deeponet_config
from models.fno import FNOBaseline, choose_fno_config
from models.world import HybridWorldModel
from reporting.report import write_experiment_report
from training.utils import (
    WeightedRolloutLoss,
    append_experiment_log,
    append_text_line,
    configure_runtime,
    count_parameters,
    create_case_split_dataloaders,
    create_rollout_dataloader,
    evaluate_losses,
    evaluate_prediction_metrics,
    evaluate_rollout_metrics,
    resolve_device,
    save_prediction_figure,
    save_rollout_figure,
    save_training_curve,
    set_seed,
    train_epoch,
    write_json,
)


def build_model(model_name: str, config):
    if model_name == "world":
        model = HybridWorldModel(
            field_channels=config["field_channels"],
            hidden_dim=config["hidden_dim"],
            latent_dim=config["latent_dim"],
            spatial_size=(64, 64),
            global_modes=config["world_global_modes"],
            global_layers=config["world_global_layers"],
            local_layers=config["world_local_layers"],
            local_heads=config["world_local_heads"],
        )
        loss_fn = WeightedRolloutLoss(
            rollout_steps=config["rollout_steps"],
            decay=config["rollout_loss_decay"],
        )
        extra = {
            "architecture": "hybrid_world_model",
            "global_branch": "FNO",
            "local_branch": "lightweight_transolver",
            "predictor": "fuse(z_t, h_t)",
        }
    elif model_name == "fno":
        target_model = HybridWorldModel(
            field_channels=config["field_channels"],
            hidden_dim=config["hidden_dim"],
            latent_dim=config["latent_dim"],
            spatial_size=(64, 64),
            global_modes=config["world_global_modes"],
            global_layers=config["world_global_layers"],
            local_layers=config["world_local_layers"],
            local_heads=config["world_local_heads"],
        )
        target_params = count_parameters(target_model)
        matched = choose_fno_config(
            target_params=target_params,
            field_channels=config["field_channels"],
            modes=config["fno_modes"],
            n_layers=config["fno_layers"],
            width_min=config["fno_width_min"],
            width_max=config["fno_width_max"],
        )
        model = FNOBaseline(
            in_channels=config["field_channels"],
            out_channels=config["field_channels"],
            width=matched["width"],
            modes1=config["fno_modes"],
            modes2=config["fno_modes"],
            n_layers=config["fno_layers"],
        )
        loss_fn = WeightedRolloutLoss(
            rollout_steps=config["rollout_steps"],
            decay=config["rollout_loss_decay"],
        )
        extra = {
            "target_param_count": target_params,
            "matched_width": matched["width"],
            "matched_param_count": matched["params"],
            "param_gap": matched["params"] - target_params,
            "param_gap_ratio": matched["diff"] / target_params,
            "architecture": "fno_baseline",
        }
    elif model_name == "deeponet":
        target_model = HybridWorldModel(
            field_channels=config["field_channels"],
            hidden_dim=config["hidden_dim"],
            latent_dim=config["latent_dim"],
            spatial_size=(64, 64),
            global_modes=config["world_global_modes"],
            global_layers=config["world_global_layers"],
            local_layers=config["world_local_layers"],
            local_heads=config["world_local_heads"],
        )
        target_params = count_parameters(target_model)
        matched = choose_deeponet_config(
            target_params=target_params,
            in_channels=config["field_channels"],
            out_channels=config["field_channels"],
            spatial_size=(64, 64),
            width_min=config["deeponet_width_min"],
            width_max=config["deeponet_width_max"],
            branch_depth=config["deeponet_branch_depth"],
            trunk_depth=config["deeponet_trunk_depth"],
        )
        model = DeepONetBaseline(
            in_channels=config["field_channels"],
            out_channels=config["field_channels"],
            spatial_size=(64, 64),
            basis_dim=matched["width"],
            branch_hidden=matched["width"],
            trunk_hidden=matched["width"],
            branch_depth=config["deeponet_branch_depth"],
            trunk_depth=config["deeponet_trunk_depth"],
        )
        loss_fn = WeightedRolloutLoss(
            rollout_steps=config["rollout_steps"],
            decay=config["rollout_loss_decay"],
        )
        extra = {
            "target_param_count": target_params,
            "matched_width": matched["width"],
            "matched_param_count": matched["params"],
            "param_gap": matched["params"] - target_params,
            "param_gap_ratio": matched["diff"] / target_params,
            "architecture": "auto_deeponet_cnn_style",
            "branch_type": "cnn_branch",
            "trunk_type": "coordinate_mlp",
            "predictor": "residual_autoregressive",
            "branch_depth": config["deeponet_branch_depth"],
            "trunk_depth": config["deeponet_trunk_depth"],
        }
    else:
        raise ValueError(f"不支持的模型类型: {model_name}")
    return model, loss_fn, extra


def run_single_experiment(model_name: str, config: dict, device: torch.device, loaders, dataset_summary, run_dir: Path):
    train_loader, val_loader, test_loader, rollout_loader = loaders
    model, loss_fn, extra = build_model(model_name, config)
    model = model.to(device)
    loss_fn = loss_fn.to(device)
    optimizer = Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = CosineAnnealingLR(optimizer, T_max=config["num_epochs"])
    param_count = count_parameters(model)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_recon": [],
        "train_pred": [],
        "val_recon": [],
        "val_pred": [],
        "lr": [],
    }
    best_val_loss = math.inf
    best_epoch = 0
    patience_counter = 0
    model_dir = run_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "best_model.pt"
    latest_summary_path = model_dir / "latest_summary.json"
    train_log_path = model_dir / "train.log"
    start_time = time.time()

    append_text_line(
        train_log_path,
        f"[START] model={model_name} time={datetime.now().isoformat()} config={json.dumps(config, ensure_ascii=False)}",
    )

    try:
        for epoch in range(config["num_epochs"]):
            epoch_start = time.time()
            train_loss, train_losses = train_epoch(
                model,
                train_loader,
                optimizer,
                loss_fn,
                device,
                rollout_steps=config["rollout_steps"],
                max_batches=config["max_train_batches"],
                progress_label=f"{model_name} train {epoch + 1}/{config['num_epochs']}",
            )
            val_loss, val_losses = evaluate_losses(
                model,
                val_loader,
                loss_fn,
                device,
                rollout_steps=config["rollout_steps"],
                max_batches=config["max_eval_batches"],
                progress_label=f"{model_name} val {epoch + 1}/{config['num_epochs']}",
            )
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_recon"].append(train_losses["recon"])
            history["train_pred"].append(train_losses["pred"])
            history["val_recon"].append(val_losses["recon"])
            history["val_pred"].append(val_losses["pred"])
            history["lr"].append(current_lr)

            elapsed = time.time() - epoch_start
            epoch_message = (
                f"[{model_name}] Epoch [{epoch + 1}/{config['num_epochs']}] ({elapsed:.1f}s) "
                f"| Train {train_loss:.6f} | Val {val_loss:.6f} | LR {current_lr:.6e}"
            )
            print(epoch_message)
            append_text_line(train_log_path, epoch_message)

            latest_payload = {
                "model_name": model_name,
                "epoch": epoch + 1,
                "best_epoch": best_epoch,
                "best_val_loss": float(best_val_loss if best_val_loss < math.inf else val_loss),
                "last_train_loss": train_loss,
                "last_val_loss": val_loss,
                "param_count": param_count,
                "history_length": len(history["train_loss"]),
            }

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                patience_counter = 0
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": val_loss,
                        "config": config,
                        "extra": extra,
                        "param_count": param_count,
                    },
                    checkpoint_path,
                )
                latest_payload["best_epoch"] = best_epoch
                latest_payload["best_val_loss"] = float(best_val_loss)
            else:
                patience_counter += 1
                if patience_counter >= config["patience"]:
                    stop_msg = f"[{model_name}] Early stopping at epoch {epoch + 1}"
                    print(stop_msg)
                    append_text_line(train_log_path, stop_msg)
                    write_json(latest_summary_path, latest_payload)
                    break

            write_json(latest_summary_path, latest_payload)
    except Exception as exc:
        append_text_line(train_log_path, f"[ERROR] {type(exc).__name__}: {exc}")
        write_json(
            latest_summary_path,
            {
                "model_name": model_name,
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "best_epoch": best_epoch,
                "best_val_loss": None if best_val_loss == math.inf else float(best_val_loss),
                "history_length": len(history["train_loss"]),
            },
        )
        raise

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_metrics, _ = evaluate_prediction_metrics(
        model,
        val_loader,
        device,
        max_batches=config["max_eval_batches"],
        collect_visuals=False,
    )
    test_metrics, vis_payload = evaluate_prediction_metrics(
        model,
        test_loader,
        device,
        max_batches=config["max_eval_batches"],
        collect_visuals=True,
    )
    rollout_metrics, rollout_vis_payload = evaluate_rollout_metrics(
        model,
        rollout_loader,
        device,
        rollout_steps=config["rollout_steps"],
        max_batches=config["max_eval_batches"],
        collect_visuals=True,
    )

    curve_path = model_dir / "training_curve.png"
    prediction_path = model_dir / "prediction.png"
    rollout_prediction_path = model_dir / "rollout_prediction.png"
    save_training_curve(history, curve_path, title=f"{model_name} learning rate")
    save_prediction_figure(vis_payload, prediction_path, title_prefix=model_name.upper())
    save_rollout_figure(rollout_vis_payload, rollout_prediction_path, title_prefix=model_name.upper())

    runtime_minutes = (time.time() - start_time) / 60.0
    summary = {
        "model_name": model_name,
        "param_count": param_count,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "runtime_minutes": runtime_minutes,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "rollout_metrics": rollout_metrics,
        "curve_path": str(curve_path),
        "prediction_path": str(prediction_path),
        "rollout_prediction_path": str(rollout_prediction_path),
        "checkpoint_path": str(checkpoint_path),
        "history": history,
        "extra": extra,
    }
    summary_path = model_dir / "summary.json"
    write_json(summary_path, summary)
    summary["summary_json_path"] = str(summary_path)
    write_json(latest_summary_path, {"status": "completed", **summary})
    append_text_line(
        train_log_path,
        f"[DONE] model={model_name} best_epoch={best_epoch} best_val_loss={best_val_loss:.6f} runtime_minutes={runtime_minutes:.2f}",
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="运行 world / fno / deeponet 的对比实验")
    parser.add_argument("--data-root", default="./data/cfdbench/cylinder")
    parser.add_argument("--subset", default="bc", choices=["bc", "geo", "prop", "all"])
    parser.add_argument("--models", nargs="+", default=["world", "fno"], choices=["world", "fno", "deeponet"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--fno-modes", type=int, default=16)
    parser.add_argument("--fno-layers", type=int, default=4)
    parser.add_argument("--fno-width-min", type=int, default=16)
    parser.add_argument("--fno-width-max", type=int, default=256)
    parser.add_argument("--deeponet-width-min", type=int, default=32)
    parser.add_argument("--deeponet-width-max", type=int, default=256)
    parser.add_argument("--deeponet-branch-depth", type=int, default=3)
    parser.add_argument("--deeponet-trunk-depth", type=int, default=3)
    parser.add_argument("--world-global-modes", type=int, default=6)
    parser.add_argument("--world-global-layers", type=int, default=2)
    parser.add_argument("--world-local-layers", type=int, default=1)
    parser.add_argument("--world-local-heads", type=int, default=2)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--output-root", default="./results/comparison_runs")
    parser.add_argument("--log-md", default="./EXPERIMENT_HISTORY.md")
    parser.add_argument("--report-path", default="./results/experiment_report.md")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-eval-batches", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=5)
    parser.add_argument("--rollout-loss-decay", type=float, default=0.7)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    configure_runtime(device)
    config = {
        "data_root": args.data_root,
        "subset": args.subset,
        "device": str(device),
        "batch_size": args.batch_size,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "field_channels": 2,
        "hidden_dim": args.hidden_dim,
        "latent_dim": args.latent_dim,
        "fno_modes": args.fno_modes,
        "fno_layers": args.fno_layers,
        "fno_width_min": args.fno_width_min,
        "fno_width_max": args.fno_width_max,
        "deeponet_width_min": args.deeponet_width_min,
        "deeponet_width_max": args.deeponet_width_max,
        "deeponet_branch_depth": args.deeponet_branch_depth,
        "deeponet_trunk_depth": args.deeponet_trunk_depth,
        "world_global_modes": args.world_global_modes,
        "world_global_layers": args.world_global_layers,
        "world_local_layers": args.world_local_layers,
        "world_local_heads": args.world_local_heads,
        "val_split": args.val_split,
        "test_split": args.test_split,
        "normalize": args.normalize,
        "use_cache": not args.no_cache,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "seed": args.seed,
        "patience": args.patience,
        "max_train_batches": args.max_train_batches,
        "max_eval_batches": args.max_eval_batches,
        "rollout_steps": args.rollout_steps,
        "rollout_loss_decay": args.rollout_loss_decay,
    }

    print("实验配置：")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print(f"  device: {device}")

    train_seq_len = args.rollout_steps + 1
    train_loader, val_loader, test_loader, dataset_summary = create_case_split_dataloaders(config, seq_len=train_seq_len)
    rollout_loader, rollout_summary = create_rollout_dataloader(config)
    dataset_summary["rollout"] = rollout_summary
    run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model_summaries = []
    for model_name in args.models:
        print(f"\n{'=' * 60}\n开始模型实验: {model_name}\n{'=' * 60}")
        result = run_single_experiment(
            model_name=model_name,
            config=config,
            device=device,
            loaders=(train_loader, val_loader, test_loader, rollout_loader),
            dataset_summary=dataset_summary,
            run_dir=run_dir,
        )
        model_summaries.append(result)

    run_summary = {
        "run_timestamp": run_timestamp,
        "run_dir": str(run_dir),
        "device": str(device),
        "config": config,
        "dataset_summary": dataset_summary,
        "models": [],
    }

    for item in model_summaries:
        run_summary["models"].append(
            {
                "model_name": item["model_name"],
                "param_count": item["param_count"],
                "best_epoch": item["best_epoch"],
                "best_val_loss": item["best_val_loss"],
                "runtime_minutes": item["runtime_minutes"],
                "val_metrics": item["val_metrics"],
                "test_metrics": item["test_metrics"],
                "rollout_metrics": item["rollout_metrics"],
                "extra": item["extra"],
                "summary_json_rel": str(Path(item["summary_json_path"]).relative_to(Path("."))),
                "curve_rel": str(Path(item["curve_path"]).relative_to(Path("."))),
                "prediction_rel": str(Path(item["prediction_path"]).relative_to(Path("."))),
                "rollout_prediction_rel": str(Path(item["rollout_prediction_path"]).relative_to(Path("."))),
            }
        )

    summary_path = run_dir / "run_summary.json"
    summary_path.write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    append_experiment_log(Path(args.log_md), run_summary)
    write_experiment_report(summary_path, Path(args.report_path))

    print(f"\n所有实验完成，结果目录：{run_dir}")
    print(f"总览 JSON：{summary_path}")
    print(f"实验日志：{args.log_md}")
    print(f"实验报告：{args.report_path}")


if __name__ == "__main__":
    main()
