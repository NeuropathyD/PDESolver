import argparse
from pathlib import Path

import torch

from models.fno import LegacyFNOBaseline
from training.runner import build_model
from training.utils import (
    configure_runtime,
    create_rollout_dataloader,
    evaluate_rollout_metrics,
    resolve_device,
    set_seed,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="评估模型在多步 rollout 下的 MSE/MAE 指标")
    parser.add_argument("--checkpoint", required=True, help="训练保存的 best_model.pt 路径")
    parser.add_argument("--model", required=True, choices=["world", "fno", "deeponet"], help="模型类型")
    parser.add_argument("--rollout-steps", type=int, default=10, help="连续预测步数，默认 10")
    parser.add_argument("--split", default="test", choices=["test"], help="当前脚本默认评估 test 划分")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--data-root", default=None, help="可选，覆盖 checkpoint 中的 data_root")
    parser.add_argument("--subset", default=None, choices=["bc", "geo", "prop", "all"], help="可选，覆盖 checkpoint 中的 subset")
    parser.add_argument("--batch-size", type=int, default=None, help="可选，覆盖 checkpoint 中的 batch_size")
    parser.add_argument("--max-eval-batches", type=int, default=None, help="仅调试时限制评估 batch 数")
    parser.add_argument("--output-json", default=None, help="可选，保存评估结果到 json")
    return parser.parse_args()


def load_checkpoint_config(checkpoint_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "config" not in checkpoint:
        raise KeyError("checkpoint 中没有保存 config，无法自动恢复评估配置。")
    return checkpoint, checkpoint["config"]


def merge_config(saved_config: dict, args) -> dict:
    config = dict(saved_config)
    config["rollout_steps"] = args.rollout_steps
    config["data_root"] = args.data_root or config.get("data_root", "./data/cfdbench/cylinder")
    config["subset"] = args.subset or config.get("subset", "bc")
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    config["max_eval_batches"] = args.max_eval_batches
    config.setdefault("num_workers", 0)
    config.setdefault("pin_memory", False)
    config.setdefault("normalize", False)
    config.setdefault("use_cache", True)
    config.setdefault("seed", 42)
    config.setdefault("field_channels", 2)
    config.setdefault("hidden_dim", 96)
    config.setdefault("latent_dim", 64)
    config.setdefault("fno_modes", 16)
    config.setdefault("fno_layers", 4)
    config.setdefault("fno_width_min", 16)
    config.setdefault("fno_width_max", 256)
    config.setdefault("deeponet_width_min", 32)
    config.setdefault("deeponet_width_max", 256)
    config.setdefault("deeponet_branch_depth", 3)
    config.setdefault("deeponet_trunk_depth", 3)
    config.setdefault("world_global_modes", 6)
    config.setdefault("world_global_layers", 2)
    config.setdefault("world_local_layers", 1)
    config.setdefault("world_local_heads", 2)
    config.setdefault("rollout_loss_decay", 0.7)
    config.setdefault("learning_rate", 1e-3)
    config.setdefault("num_epochs", 10)
    config.setdefault("val_split", 0.1)
    config.setdefault("test_split", 0.1)
    config.setdefault("patience", 10)
    return config


def evaluate_checkpoint(
    checkpoint_path: Path,
    model_name: str,
    rollout_steps: int = 10,
    device_arg: str = "auto",
    data_root: str = None,
    subset: str = None,
    batch_size: int = None,
    max_eval_batches: int = None,
):
    checkpoint, saved_config = load_checkpoint_config(checkpoint_path)
    args_like = type(
        "ArgsLike",
        (),
        {
            "rollout_steps": rollout_steps,
            "data_root": data_root,
            "subset": subset,
            "batch_size": batch_size,
            "max_eval_batches": max_eval_batches,
        },
    )()
    config = merge_config(saved_config, args_like)

    device = resolve_device(device_arg)
    set_seed(config["seed"])
    configure_runtime(device)

    state_dict = checkpoint["model_state_dict"]
    if model_name == "fno" and "input_proj.weight" in state_dict:
        model = LegacyFNOBaseline(
            in_channels=config["field_channels"],
            out_channels=config["field_channels"],
            width=state_dict["input_proj.weight"].shape[0],
            modes1=config["fno_modes"],
            modes2=config["fno_modes"],
            n_layers=len([key for key in state_dict.keys() if key.startswith("blocks.") and key.endswith(".pointwise.weight")]),
            projection_dim=state_dict["output_proj.0.weight"].shape[0],
        )
        model.load_state_dict(state_dict)
        extra = {
            "architecture": "legacy_fno_baseline",
            "checkpoint_compat": "legacy_input_proj_blocks_output_proj",
        }
    else:
        model, _, extra = build_model(model_name, config)
        model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    rollout_loader, rollout_summary = create_rollout_dataloader(config)
    metrics, _ = evaluate_rollout_metrics(
        model,
        rollout_loader,
        device,
        rollout_steps=config["rollout_steps"],
        max_batches=config["max_eval_batches"],
        collect_visuals=False,
    )

    payload = {
        "model": model_name,
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "config": config,
        "rollout_dataset": rollout_summary,
        "metrics": metrics,
        "checkpoint_extra": extra,
    }
    return payload


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    payload = evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        model_name=args.model,
        rollout_steps=args.rollout_steps,
        device_arg=args.device,
        data_root=args.data_root,
        subset=args.subset,
        batch_size=args.batch_size,
        max_eval_batches=args.max_eval_batches,
    )
    config = payload["config"]
    metrics = payload["metrics"]

    print("=" * 60)
    print(f"模型: {args.model}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"device: {payload['device']}")
    print(f"rollout_steps: {config['rollout_steps']}")
    print(f"avg_mse: {metrics['avg_mse']:.8e}")
    print(f"final_step_mse: {metrics['final_step_mse']:.8e}")
    print("-" * 60)
    for item in metrics["per_step"]:
        print(f"step {item['step']:>2d}: mse={item['mse']:.8e}, mae={item['mae']:.8e}")
    print("=" * 60)

    if args.output_json:
        output_path = Path(args.output_json)
    else:
        output_path = checkpoint_path.parent / f"rollout_{config['rollout_steps']}step_metrics.json"
    write_json(output_path, payload)
    print(f"结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
