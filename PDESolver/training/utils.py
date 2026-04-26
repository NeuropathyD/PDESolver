import json
import math
import os
import random
from pathlib import Path
from typing import Optional

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from cfdbench_loader import CFDBenchCylinderDataset, extract_zips_if_needed


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("你指定了 --device cuda，但当前 PyTorch 没有检测到可用 GPU。")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    raise ValueError(f"不支持的 device 选项: {device_arg}")


def configure_runtime(device: torch.device) -> None:
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def move_tensor(batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    return batch.to(device, non_blocking=(device.type == "cuda"))


class WeightedRolloutLoss(nn.Module):
    def __init__(self, rollout_steps: int, decay: float = 0.7):
        super().__init__()
        if rollout_steps <= 0:
            raise ValueError("rollout_steps 必须大于 0。")
        if not (0.0 < decay <= 1.0):
            raise ValueError("rollout_loss_decay 必须在 (0, 1] 范围内。")

        weights = torch.tensor([decay ** step for step in range(rollout_steps)], dtype=torch.float32)
        weights = weights / weights.sum()
        self.register_buffer("step_weights", weights)

    def forward(self, preds, targets):
        if preds.shape != targets.shape:
            raise ValueError(
                f"preds 与 targets 形状不一致: preds={tuple(preds.shape)}, targets={tuple(targets.shape)}"
            )

        per_step_mse = ((preds - targets) ** 2).mean(dim=(0, 2, 3, 4))
        weights = self.step_weights.to(device=preds.device, dtype=preds.dtype)
        loss = torch.sum(per_step_mse * weights)
        zero = torch.zeros((), device=preds.device)
        return loss, zero, loss, zero


def split_case_ids(num_cases: int, val_split: float, test_split: float, seed: int):
    all_case_ids = list(range(num_cases))
    rng = random.Random(seed)
    rng.shuffle(all_case_ids)

    val_count = max(1, int(num_cases * val_split))
    test_count = max(1, int(num_cases * test_split))
    train_count = num_cases - val_count - test_count
    if train_count <= 0:
        raise ValueError("按 case 划分后训练 case 数量不够，请调整 val/test 比例。")

    train_case_ids = all_case_ids[:train_count]
    val_case_ids = all_case_ids[train_count:train_count + val_count]
    test_case_ids = all_case_ids[train_count + val_count:]
    return train_case_ids, val_case_ids, test_case_ids


def subset_indices_for_cases(dataset, case_ids):
    case_set = set(case_ids)
    return [sample_idx for sample_idx, (case_idx, _) in enumerate(dataset.index_map) if case_idx in case_set]


def create_case_split_dataloaders(config, seq_len: int):
    extract_zips_if_needed(config["data_root"])
    dataset = CFDBenchCylinderDataset(
        data_root=config["data_root"],
        subset=config["subset"],
        seq_len=seq_len,
        normalize=config["normalize"],
        use_cache=config["use_cache"],
    )

    train_case_ids, val_case_ids, test_case_ids = split_case_ids(
        num_cases=len(dataset.cases),
        val_split=config["val_split"],
        test_split=config["test_split"],
        seed=config["seed"],
    )
    train_indices = subset_indices_for_cases(dataset, train_case_ids)
    val_indices = subset_indices_for_cases(dataset, val_case_ids)
    test_indices = subset_indices_for_cases(dataset, test_case_ids)

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    loader_kwargs = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": config["pin_memory"],
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    dataset_summary = {
        "subset": config["subset"],
        "num_cases": len(dataset.cases),
        "num_samples": len(dataset),
        "seq_len": seq_len,
        "channels": 2,
        "spatial_size": [64, 64],
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "train_case_count": len(train_case_ids),
        "val_case_count": len(val_case_ids),
        "test_case_count": len(test_case_ids),
        "split_strategy": "case_level",
    }
    return train_loader, val_loader, test_loader, dataset_summary


def create_rollout_dataloader(config):
    rollout_seq_len = config["rollout_steps"] + 1
    _, _, rollout_loader, rollout_summary = create_case_split_dataloaders(config, seq_len=rollout_seq_len)
    rollout_summary = {
        "seq_len": rollout_seq_len,
        "rollout_steps": config["rollout_steps"],
        "test_size": rollout_summary["test_size"],
        "test_case_count": rollout_summary["test_case_count"],
        "split_strategy": "case_level",
    }
    return rollout_loader, rollout_summary


def maybe_limit_batches(loader, max_batches: Optional[int]):
    if max_batches is None or max_batches <= 0:
        for batch in loader:
            yield batch
    else:
        for idx, batch in enumerate(loader):
            if idx >= max_batches:
                break
            yield batch


def resolve_total_batches(loader, max_batches: Optional[int]):
    if max_batches is None or max_batches <= 0:
        return len(loader)
    return min(len(loader), max_batches)


def unpack_sequence_batch(batch):
    if isinstance(batch, (tuple, list)):
        if len(batch) != 2:
            raise ValueError("单步 batch 应为 (x_t, x_t+1) 二元组。")
        return torch.stack([batch[0], batch[1]], dim=1)
    return batch


def train_epoch(
    model,
    train_loader,
    optimizer,
    loss_fn,
    device,
    rollout_steps: int,
    max_batches: Optional[int] = None,
    progress_label: Optional[str] = None,
):
    model.train()
    total_loss = 0.0
    losses = {"recon": 0.0, "pred": 0.0, "latent": 0.0}
    steps = 0

    batch_iter = maybe_limit_batches(train_loader, max_batches)
    if progress_label is not None:
        batch_iter = tqdm(
            batch_iter,
            total=resolve_total_batches(train_loader, max_batches),
            desc=progress_label,
            leave=False,
            dynamic_ncols=True,
        )

    for batch in batch_iter:
        frames = move_tensor(unpack_sequence_batch(batch), device)
        initial = frames[:, 0]
        targets = frames[:, 1:]

        optimizer.zero_grad()
        preds = rollout_predict(model, initial, rollout_steps)
        loss, loss_recon, loss_pred, loss_latent = loss_fn(preds, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        losses["recon"] += float(loss_recon.item())
        losses["pred"] += float(loss_pred.item())
        losses["latent"] += float(loss_latent.item())
        steps += 1

        if progress_label is not None:
            batch_iter.set_postfix(loss=f"{total_loss / steps:.4e}")

    if steps == 0:
        raise RuntimeError("训练没有执行任何 batch，请检查 DataLoader 或 batch 限制参数。")

    return total_loss / steps, {key: value / steps for key, value in losses.items()}


def evaluate_losses(
    model,
    data_loader,
    loss_fn,
    device,
    rollout_steps: int,
    max_batches: Optional[int] = None,
    progress_label: Optional[str] = None,
):
    model.eval()
    total_loss = 0.0
    losses = {"recon": 0.0, "pred": 0.0, "latent": 0.0}
    steps = 0

    with torch.no_grad():
        batch_iter = maybe_limit_batches(data_loader, max_batches)
        if progress_label is not None:
            batch_iter = tqdm(
                batch_iter,
                total=resolve_total_batches(data_loader, max_batches),
                desc=progress_label,
                leave=False,
                dynamic_ncols=True,
            )

        for batch in batch_iter:
            frames = move_tensor(unpack_sequence_batch(batch), device)
            initial = frames[:, 0]
            targets = frames[:, 1:]
            preds = rollout_predict(model, initial, rollout_steps)
            loss, loss_recon, loss_pred, loss_latent = loss_fn(preds, targets)
            total_loss += loss.item()
            losses["recon"] += float(loss_recon.item())
            losses["pred"] += float(loss_pred.item())
            losses["latent"] += float(loss_latent.item())
            steps += 1

            if progress_label is not None:
                batch_iter.set_postfix(loss=f"{total_loss / steps:.4e}")

    if steps == 0:
        raise RuntimeError("评估没有执行任何 batch，请检查 DataLoader 或 batch 限制参数。")

    return total_loss / steps, {key: value / steps for key, value in losses.items()}


def rollout_predict(model, initial_frame, rollout_steps: int):
    preds = []
    current = initial_frame
    h_prev = None

    for _ in range(rollout_steps):
        outputs = model(current, h_prev)
        current = outputs["X_pred_next"]
        h_prev = outputs.get("H_t", None)
        preds.append(current)

    return torch.stack(preds, dim=1)


def evaluate_prediction_metrics(model, data_loader, device, max_batches=None, collect_visuals=False):
    model.eval()
    mse_list = []
    mae_list = []
    vis_payload = None

    with torch.no_grad():
        for batch in maybe_limit_batches(data_loader, max_batches):
            frames = move_tensor(unpack_sequence_batch(batch), device)
            x_current = frames[:, 0]
            x_next = frames[:, 1]
            x_pred = rollout_predict(model, x_current, rollout_steps=1)[:, 0]
            mse_list.append(float(F.mse_loss(x_pred, x_next).item()))
            mae_list.append(float(F.l1_loss(x_pred, x_next).item()))

            if collect_visuals and vis_payload is None:
                vis_payload = {
                    "x_current": x_current.detach().cpu().numpy(),
                    "x_next": x_next.detach().cpu().numpy(),
                    "x_pred": x_pred.detach().cpu().numpy(),
                }

    return {
        "mse": float(np.mean(mse_list)),
        "mae": float(np.mean(mae_list)),
        "num_batches": len(mse_list),
        "num_samples": len(data_loader.dataset),
    }, vis_payload


def evaluate_rollout_metrics(model, data_loader, device, rollout_steps: int, max_batches=None, collect_visuals=False):
    model.eval()
    mse_by_step = [[] for _ in range(rollout_steps)]
    mae_by_step = [[] for _ in range(rollout_steps)]
    vis_payload = None

    with torch.no_grad():
        for batch in maybe_limit_batches(data_loader, max_batches):
            frames = move_tensor(unpack_sequence_batch(batch), device)
            initial = frames[:, 0]
            target = frames[:, 1:]
            preds = rollout_predict(model, initial, rollout_steps)

            for step_idx in range(rollout_steps):
                mse_by_step[step_idx].append(float(F.mse_loss(preds[:, step_idx], target[:, step_idx]).item()))
                mae_by_step[step_idx].append(float(F.l1_loss(preds[:, step_idx], target[:, step_idx]).item()))

            if collect_visuals and vis_payload is None:
                vis_payload = {
                    "x_initial": initial.detach().cpu().numpy(),
                    "x_target": target.detach().cpu().numpy(),
                    "x_pred": preds.detach().cpu().numpy(),
                }

    step_metrics = []
    for step_idx in range(rollout_steps):
        step_metrics.append(
            {
                "step": step_idx + 1,
                "mse": float(np.mean(mse_by_step[step_idx])),
                "mae": float(np.mean(mae_by_step[step_idx])),
            }
        )

    metrics = {
        "rollout_steps": rollout_steps,
        "avg_mse": float(np.mean([item["mse"] for item in step_metrics])),
        "avg_mae": float(np.mean([item["mae"] for item in step_metrics])),
        "final_step_mse": step_metrics[-1]["mse"],
        "final_step_mae": step_metrics[-1]["mae"],
        "per_step": step_metrics,
        "num_batches": len(mse_by_step[0]) if rollout_steps > 0 else 0,
        "num_samples": len(data_loader.dataset),
    }
    return metrics, vis_payload


def save_training_curve(history, output_path: Path, title: str):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(history["train_loss"], label="Train Loss", linewidth=2)
    axes[0, 0].plot(history["val_loss"], label="Val Loss", linewidth=2)
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(history["train_recon"], label="Train Recon", linewidth=2)
    axes[0, 1].plot(history["val_recon"], label="Val Recon", linewidth=2)
    axes[0, 1].set_title("Reconstruction Loss")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    axes[1, 0].plot(history["train_pred"], label="Train Pred", linewidth=2)
    axes[1, 0].plot(history["val_pred"], label="Val Pred", linewidth=2)
    axes[1, 0].set_title("Prediction Loss")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(history["lr"], label="Learning Rate", linewidth=2)
    axes[1, 1].set_title(title)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_prediction_figure(vis_payload, output_path: Path, title_prefix: str):
    n_samples = min(4, vis_payload["x_current"].shape[0])
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    if n_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n_samples):
        axes[i, 0].imshow(vis_payload["x_current"][i, 0], cmap="viridis")
        axes[i, 0].set_title(f"{title_prefix} Input")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(vis_payload["x_next"][i, 0], cmap="viridis")
        axes[i, 1].set_title(f"{title_prefix} Ground Truth")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(vis_payload["x_pred"][i, 0], cmap="viridis")
        axes[i, 2].set_title(f"{title_prefix} Prediction")
        axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_rollout_figure(vis_payload, output_path: Path, title_prefix: str):
    n_samples = min(4, vis_payload["x_initial"].shape[0])
    rollout_steps = vis_payload["x_pred"].shape[1]
    final_idx = rollout_steps - 1
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    if n_samples == 1:
        axes = np.expand_dims(axes, axis=0)

    for i in range(n_samples):
        axes[i, 0].imshow(vis_payload["x_initial"][i, 0], cmap="viridis")
        axes[i, 0].set_title(f"{title_prefix} Input t")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(vis_payload["x_target"][i, final_idx, 0], cmap="viridis")
        axes[i, 1].set_title(f"{title_prefix} GT t+{rollout_steps}")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(vis_payload["x_pred"][i, final_idx, 0], cmap="viridis")
        axes[i, 2].set_title(f"{title_prefix} Pred t+{rollout_steps}")
        axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def append_text_line(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file_obj:
        file_obj.write(text + "\n")


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_experiment_log(log_path: Path, run_summary: dict):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        header = [
            "# PDESolver 实验记录\n",
            "\n",
            "这个文件用于按时间顺序记录对比实验，方便后续复现实验配置、查看指标和追踪图像输出。\n",
            "\n",
        ]
        log_path.write_text("".join(header), encoding="utf-8")

    lines = []
    lines.append(f"## 运行时间：{run_summary['run_timestamp']}\n\n")
    lines.append(f"- 运行目录：`{run_summary['run_dir']}`\n")
    lines.append(f"- 数据子集：`{run_summary['dataset_summary']['subset']}`\n")
    lines.append(
        f"- 数据划分：train `{run_summary['dataset_summary']['train_size']}` / "
        f"val `{run_summary['dataset_summary']['val_size']}` / "
        f"test `{run_summary['dataset_summary']['test_size']}`\n"
    )
    lines.append(
        f"- case 划分：train `{run_summary['dataset_summary']['train_case_count']}` / "
        f"val `{run_summary['dataset_summary']['val_case_count']}` / "
        f"test `{run_summary['dataset_summary']['test_case_count']}`\n"
    )
    lines.append(f"- 划分策略：`{run_summary['dataset_summary']['split_strategy']}`\n")
    lines.append(f"- 设备：`{run_summary['device']}`\n\n")
    lines.append(
        "| 模型 | 参数量 | 最优 Epoch | 最优 Val Loss | 单步 Test MSE | 单步 Test MAE | "
        f"{run_summary['config']['rollout_steps']}步 Avg MSE | {run_summary['config']['rollout_steps']}步 Final MSE | 耗时(分钟) |\n"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for item in run_summary["models"]:
        lines.append(
            f"| {item['model_name']} | {item['param_count']:,} | {item['best_epoch']} | "
            f"{item['best_val_loss']:.6f} | {item['test_metrics']['mse']:.6f} | "
            f"{item['test_metrics']['mae']:.6f} | {item['rollout_metrics']['avg_mse']:.6f} | "
            f"{item['rollout_metrics']['final_step_mse']:.6f} | {item['runtime_minutes']:.2f} |\n"
        )
    lines.append("\n### 主要参数\n\n")
    lines.append(
        f"- batch_size=`{run_summary['config']['batch_size']}`, "
        f"num_epochs=`{run_summary['config']['num_epochs']}`, "
        f"learning_rate=`{run_summary['config']['learning_rate']}`\n"
    )
    lines.append(
        f"- world model: hidden_dim=`{run_summary['config']['hidden_dim']}`, "
        f"latent_dim=`{run_summary['config']['latent_dim']}`\n"
    )
    lines.append(
        f"- fno baseline: modes=`{run_summary['config']['fno_modes']}`, "
        f"layers=`{run_summary['config']['fno_layers']}`\n"
    )
    lines.append(
        f"- deeponet: width range=`[{run_summary['config']['deeponet_width_min']}, {run_summary['config']['deeponet_width_max']}]`, "
        f"branch depth=`{run_summary['config']['deeponet_branch_depth']}`, "
        f"trunk depth=`{run_summary['config']['deeponet_trunk_depth']}`\n"
    )
    lines.append(f"- rollout steps=`{run_summary['config']['rollout_steps']}`\n")
    lines.append(f"- rollout loss decay=`{run_summary['config']['rollout_loss_decay']}`\n")
    lines.append(f"- seed=`{run_summary['config']['seed']}`\n\n")
    lines.append("### 多步 Rollout 结果\n\n")
    for item in run_summary["models"]:
        per_step_str = ", ".join([f"step{step['step']}: {step['mse']:.6f}" for step in item["rollout_metrics"]["per_step"]])
        lines.append(f"- `{item['model_name']}` MSE: {per_step_str}\n")
    lines.append("\n### 结果文件\n\n")
    for item in run_summary["models"]:
        lines.append(
            f"- `{item['model_name']}`: "
            f"[summary.json]({item['summary_json_rel']}), "
            f"[training_curve.png]({item['curve_rel']}), "
            f"[prediction.png]({item['prediction_rel']}), "
            f"[rollout_prediction.png]({item['rollout_prediction_rel']})\n"
        )
    lines.append("\n")

    with log_path.open("a", encoding="utf-8") as file_obj:
        file_obj.write("".join(lines))
