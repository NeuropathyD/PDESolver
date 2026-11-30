import json
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm


def _extract_frames(sample):
    if isinstance(sample, dict):
        return sample["frames"]
    if isinstance(sample, (tuple, list)):
        if len(sample) != 2:
            raise ValueError("Expected a two-item frame tuple/list for normalization.")
        return torch.stack([sample[0], sample[1]], dim=0)
    return sample


def _normalize_frames(frames: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    mean = mean.to(dtype=frames.dtype)
    std = std.to(dtype=frames.dtype)
    if frames.dim() == 3:
        return (frames - mean.squeeze(0)) / std.squeeze(0)
    return (frames - mean) / std


def compute_sequence_normalization_stats(
    dataset: Dataset,
    max_samples: Optional[int] = None,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Compute per-channel normalization stats from sequence-like samples."""
    sum_x = None
    sum_x2 = None
    count = 0

    limit = len(dataset) if max_samples is None or max_samples <= 0 else min(len(dataset), max_samples)
    for idx in tqdm(range(limit), desc="normalization stats", leave=False):
        frames = _extract_frames(dataset[idx]).detach().to(dtype=torch.float64)
        if frames.dim() == 3:
            reduce_dims = (1, 2)
            sample_count = frames.shape[1] * frames.shape[2]
        elif frames.dim() == 4:
            reduce_dims = (0, 2, 3)
            sample_count = frames.shape[0] * frames.shape[2] * frames.shape[3]
        else:
            raise ValueError(f"Expected frames with shape (C,H,W) or (T,C,H,W), got {tuple(frames.shape)}")

        channel_sum = frames.sum(dim=reduce_dims)
        channel_sum2 = (frames * frames).sum(dim=reduce_dims)
        if sum_x is None:
            sum_x = torch.zeros_like(channel_sum)
            sum_x2 = torch.zeros_like(channel_sum2)
        sum_x += channel_sum
        sum_x2 += channel_sum2
        count += int(sample_count)

    if count == 0 or sum_x is None or sum_x2 is None:
        raise ValueError("Cannot compute normalization stats from an empty dataset.")

    mean = (sum_x / count).to(dtype=torch.float32).view(1, -1, 1, 1)
    var = (sum_x2 / count - (sum_x / count) ** 2).clamp_min(eps * eps)
    std = var.sqrt().to(dtype=torch.float32).view(1, -1, 1, 1)
    return {"mean": mean, "std": std, "count": torch.tensor(count, dtype=torch.long)}


def load_normalization_stats(path: str) -> Dict[str, torch.Tensor]:
    with Path(path).open("r", encoding="utf-8") as file_obj:
        payload = json.load(file_obj)
    return {
        "mean": torch.tensor(payload["mean"], dtype=torch.float32).view(1, -1, 1, 1),
        "std": torch.tensor(payload["std"], dtype=torch.float32).view(1, -1, 1, 1),
        "count": torch.tensor(int(payload["count"]), dtype=torch.long),
    }


def save_normalization_stats(path: str, stats: Dict[str, torch.Tensor]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mean": [float(value) for value in stats["mean"].flatten()],
        "std": [float(value) for value in stats["std"].flatten()],
        "count": int(stats["count"].item()),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def normalization_summary(stats: Optional[Dict[str, torch.Tensor]]) -> Dict:
    if stats is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "mean": [float(value) for value in stats["mean"].flatten()],
        "std": [float(value) for value in stats["std"].flatten()],
        "count": int(stats["count"].item()),
    }


class NormalizedSequenceDataset(Dataset):
    """Dataset wrapper that applies fixed per-channel field normalization."""

    def __init__(self, dataset: Dataset, stats: Dict[str, torch.Tensor]):
        self.dataset = dataset
        self.mean = stats["mean"]
        self.std = stats["std"].clamp_min(1e-6)
        for name in ("seq_len", "channels", "spatial_size", "condition_dim"):
            if hasattr(dataset, name):
                setattr(self, name, getattr(dataset, name))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if isinstance(sample, dict):
            sample = dict(sample)
            sample["frames"] = _normalize_frames(sample["frames"], self.mean, self.std)
            return sample
        if isinstance(sample, tuple):
            return tuple(_normalize_frames(frame, self.mean, self.std) for frame in sample)
        if isinstance(sample, list):
            return [_normalize_frames(frame, self.mean, self.std) for frame in sample]
        return _normalize_frames(sample, self.mean, self.std)
