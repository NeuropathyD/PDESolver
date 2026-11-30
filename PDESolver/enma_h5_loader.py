from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from data_normalization import (
    NormalizedSequenceDataset,
    compute_sequence_normalization_stats,
    load_normalization_stats,
    normalization_summary,
    save_normalization_stats,
)


_DATASET_SPECS = {
    "combined": {
        "subdir": "combined_equation_2",
        "state_key": "pde_140-256",
        "layout": "ntx",
        "splits": {
            "train": ("CE_train_3000.h5", "train"),
            "val": ("CE_valid.h5", "valid"),
            "test": ("CE_test.h5", "test"),
        },
        "variants": ("v1", "v2", "v3", "v4"),
        "channels": 1,
        "spatial_size": [1, 128],
        "time_points": 20,
        "space_points": 128,
    },
    "advection": {
        "subdir": "advection/for_training",
        "state_key": "pde_140-256",
        "layout": "ntx",
        "splits": {
            "train": ("Advection_train_12000.h5", "train"),
            "val": ("Advection_valid.h5", "valid"),
            "test": ("Advection_test.h5", "test"),
        },
        "variants": (),
        "channels": 1,
        "spatial_size": [1, 128],
        "time_points": 20,
        "space_points": 128,
    },
    "wave": {
        "subdir": "wave",
        "state_key": "states",
        "layout": "nchwt",
        "splits": {
            "train": ("train.h5", "train"),
            "val": ("val.h5", "val"),
            "test": ("test.h5", "test"),
        },
        "variants": (),
        "channels": 2,
        "spatial_size": [64, 64],
        "time_points": None,
        "space_points": None,
    },
    "gray_scott": {
        "subdir": "gray_scott",
        "state_key": "states",
        "layout": "nchwt",
        "splits": {
            "train": ("train.h5", "train"),
            "val": ("val.h5", "val"),
            "test": ("test.h5", "test"),
        },
        "variants": (),
        "channels": 2,
        "spatial_size": [32, 32],
        "time_points": None,
        "space_points": None,
    },
}


def available_enma_h5_datasets() -> Tuple[str, ...]:
    return tuple(_DATASET_SPECS.keys())


def _linspace_indices(size: int, target_size: Optional[int]) -> np.ndarray:
    if target_size is None or target_size <= 0 or target_size == size:
        return np.arange(size, dtype=np.int64)
    if target_size > size:
        raise ValueError(f"target_size={target_size} exceeds source size={size}.")
    return np.rint(np.linspace(0, size - 1, target_size)).astype(np.int64)


class ENMAH5SequenceDataset(Dataset):
    """Lazy HDF5 sequence dataset for ENMA/Zebra benchmark files.

    Returned samples are shaped as [T, C, H, W], matching the project training code.
    The 1D datasets are represented as H=1 fields.
    """

    def __init__(
        self,
        file_path: Path,
        group_name: str,
        state_key: str,
        layout: str,
        seq_len: int,
        sequence_stride: int = 1,
        time_points: Optional[int] = None,
        space_points: Optional[int] = None,
    ):
        self.file_path = Path(file_path)
        self.group_name = group_name
        self.state_key = state_key
        self.layout = layout
        self.seq_len = int(seq_len)
        self.sequence_stride = max(1, int(sequence_stride))
        self.time_points = time_points
        self.space_points = space_points
        self._file = None

        with h5py.File(self.file_path, "r") as file_obj:
            group = file_obj[self.group_name]
            dataset = group[self.state_key]
            self.raw_shape = tuple(dataset.shape)
            self.param_keys = [key for key in ("c", "f", "k") if key in group]
            if self.layout == "ntx":
                self.num_cases, raw_t, raw_x = self.raw_shape
                self.time_indices = _linspace_indices(raw_t, self.time_points)
                self.x_indices = _linspace_indices(raw_x, self.space_points)
                self.channels = 1
                self.spatial_size = [1, int(self.x_indices.size)]
            elif self.layout == "nchwt":
                self.num_cases, self.channels, raw_h, raw_w, raw_t = self.raw_shape
                self.time_indices = _linspace_indices(raw_t, self.time_points)
                self.x_indices = _linspace_indices(raw_w, self.space_points)
                self.y_indices = _linspace_indices(raw_h, self.space_points)
                self.spatial_size = [int(self.y_indices.size), int(self.x_indices.size)]
            else:
                raise ValueError(f"Unsupported ENMA H5 layout: {self.layout}")

        if self.seq_len > self.time_indices.size:
            raise ValueError(
                f"seq_len={self.seq_len} exceeds available time points={self.time_indices.size} in {self.file_path}."
            )
        self.index_map = [
            (case_idx, start)
            for case_idx in range(self.num_cases)
            for start in range(0, self.time_indices.size - self.seq_len + 1, self.sequence_stride)
        ]

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_file"] = None
        return state

    @property
    def h5(self):
        if self._file is None:
            self._file = h5py.File(self.file_path, "r")
        return self._file

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        case_idx, start = self.index_map[idx]
        time_idx = self.time_indices[start : start + self.seq_len]
        dataset = self.h5[self.group_name][self.state_key]
        if self.layout == "ntx":
            frames = dataset[case_idx, time_idx, :][:, self.x_indices]
            frames = frames[:, None, None, :]
        else:
            frames = dataset[case_idx, :, :, :, time_idx]
            frames = np.transpose(frames, (3, 0, 1, 2))
            if self.space_points is not None and self.space_points > 0:
                frames = frames[:, :, self.y_indices, :][:, :, :, self.x_indices]
        sample = {"frames": torch.from_numpy(np.asarray(frames, dtype=np.float32))}
        if self.param_keys:
            params = [float(self.h5[self.group_name][key][case_idx]) for key in self.param_keys]
            sample["pde_params"] = torch.tensor(params, dtype=torch.float32)
            sample["pde_param_names"] = list(self.param_keys)
        return sample


def _collect_pde_param_stats(parts: Sequence[ENMAH5SequenceDataset], param_names: Sequence[str]):
    if not param_names:
        return None
    values = []
    for part in parts:
        with h5py.File(part.file_path, "r") as file_obj:
            group = file_obj[part.group_name]
            if any(name not in group for name in param_names):
                return None
            stacked = np.stack([np.asarray(group[name], dtype=np.float32) for name in param_names], axis=1)
            values.append(stacked)
    if not values:
        return None
    params = np.concatenate(values, axis=0)
    mean = params.mean(axis=0).astype(np.float32)
    std = params.std(axis=0).astype(np.float32)
    std = np.maximum(std, np.float32(1e-6))
    return {
        "names": list(param_names),
        "mean": mean,
        "std": std,
    }


def _pde_param_stats_summary(stats):
    if stats is None:
        return None
    return {
        "names": list(stats["names"]),
        "mean": [float(value) for value in np.asarray(stats["mean"]).reshape(-1)],
        "std": [float(value) for value in np.asarray(stats["std"]).reshape(-1)],
    }


class RSSMWrapperDataset(Dataset):
    def __init__(self, dataset: Dataset, condition_dim: int = 0, pde_param_condition_stats=None):
        self.dataset = dataset
        self.condition_dim = int(condition_dim)
        self.pde_param_condition_stats = pde_param_condition_stats
        self.condition_names = []
        if self.pde_param_condition_stats is not None:
            self.condition_names = list(self.pde_param_condition_stats["names"])[: self.condition_dim]
        self.seq_len = getattr(dataset, "seq_len", None)
        self.channels = getattr(dataset, "channels", None)
        self.spatial_size = getattr(dataset, "spatial_size", None)

    def __len__(self):
        return len(self.dataset)

    def _condition_from_pde_params(self, sample):
        condition = torch.zeros(self.condition_dim, dtype=torch.float32)
        if self.condition_dim <= 0 or self.pde_param_condition_stats is None or "pde_params" not in sample:
            return condition
        params = sample["pde_params"].to(dtype=torch.float32)
        mean = torch.as_tensor(self.pde_param_condition_stats["mean"], dtype=torch.float32)
        std = torch.as_tensor(self.pde_param_condition_stats["std"], dtype=torch.float32).clamp_min(1e-6)
        normalized = (params[: mean.numel()] - mean) / std
        count = min(self.condition_dim, normalized.numel())
        condition[:count] = normalized[:count]
        return condition

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if isinstance(sample, dict):
            output = {
                "frames": sample["frames"],
                "condition": self._condition_from_pde_params(sample),
                "case_id": torch.tensor(idx, dtype=torch.long),
                "t_start": torch.tensor(0, dtype=torch.long),
            }
            if "pde_params" in sample:
                output["pde_params"] = sample["pde_params"]
            if "pde_param_names" in sample:
                output["pde_param_names"] = sample["pde_param_names"]
            return output
        return {
            "frames": sample,
            "condition": torch.zeros(self.condition_dim, dtype=torch.float32),
            "case_id": torch.tensor(idx, dtype=torch.long),
            "t_start": torch.tensor(0, dtype=torch.long),
        }


def _split_files(data_root: Path, dataset_name: str, split: str) -> List[Tuple[Path, str]]:
    spec = _DATASET_SPECS[dataset_name]
    filename, group_name = spec["splits"][split]
    base_dir = data_root / spec["subdir"]
    variants: Sequence[str] = spec["variants"]
    if variants:
        return [(base_dir / variant / filename, group_name) for variant in variants]
    return [(base_dir / filename, group_name)]


def _make_concat(parts: Iterable[Dataset]):
    parts = list(parts)
    if len(parts) == 1:
        return parts[0]
    return ConcatDataset(parts)


def create_enma_h5_dataloaders(config: Dict, seq_len: int):
    dataset_name = config["enma_h5_dataset"]
    if dataset_name not in _DATASET_SPECS:
        raise ValueError(f"Unsupported ENMA H5 dataset: {dataset_name}")
    spec = _DATASET_SPECS[dataset_name]
    data_root = Path(config["data_root"])
    sequence_stride = config.get("enma_sequence_stride", 1)
    train_context = int(config.get("train_rollout_context", 10))
    train_steps = int(config.get("train_rollout_steps", 1))
    state_window = max(1, int(config.get("state_window", 1)))
    train_seq_len = int(
        config.get("enma_train_seq_len")
        or config.get("train_seq_len")
        or (state_window + train_context + train_steps - 1)
    )
    eval_seq_len = int(seq_len)
    train_sequence_stride = int(config.get("enma_train_sequence_stride") or sequence_stride)
    eval_sequence_stride = int(config.get("enma_eval_sequence_stride") or sequence_stride)
    time_points = config.get("enma_time_points", spec["time_points"])
    space_points = config.get("enma_space_points", spec["space_points"])
    if time_points is None:
        time_points = spec["time_points"]
    if space_points is None:
        space_points = spec["space_points"]

    def build(split, split_seq_len, split_sequence_stride):
        datasets = []
        for file_path, group_name in _split_files(data_root, dataset_name, split):
            datasets.append(
                ENMAH5SequenceDataset(
                    file_path=file_path,
                    group_name=group_name,
                    state_key=spec["state_key"],
                    layout=spec["layout"],
                    seq_len=split_seq_len,
                    sequence_stride=split_sequence_stride,
                    time_points=time_points,
                    space_points=space_points,
                )
            )
        return _make_concat(datasets), datasets

    train_dataset, train_parts = build("train", train_seq_len, train_sequence_stride)
    val_dataset, val_parts = build("val", eval_seq_len, eval_sequence_stride)
    test_dataset, test_parts = build("test", eval_seq_len, eval_sequence_stride)

    normalization_stats = None
    if config.get("normalize", False):
        cache_path = config.get("normalization_cache_path")
        if cache_path:
            cache_file = Path(cache_path)
            if cache_file.exists():
                normalization_stats = load_normalization_stats(str(cache_file))
                print(f"[normalization] loaded cached stats: {cache_file}")
            else:
                normalization_stats = compute_sequence_normalization_stats(
                    train_dataset,
                    max_samples=config.get("normalization_max_samples"),
                )
                save_normalization_stats(str(cache_file), normalization_stats)
                print(f"[normalization] saved stats cache: {cache_file}")
        else:
            normalization_stats = compute_sequence_normalization_stats(
                train_dataset,
                max_samples=config.get("normalization_max_samples"),
            )
        train_dataset = NormalizedSequenceDataset(train_dataset, normalization_stats)
        val_dataset = NormalizedSequenceDataset(val_dataset, normalization_stats)
        test_dataset = NormalizedSequenceDataset(test_dataset, normalization_stats)

    channels = train_parts[0].channels
    spatial_size = list(train_parts[0].spatial_size)
    loader_kwargs = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": config["pin_memory"],
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    summary = {
        "dataset": "enma_h5",
        "enma_h5_dataset": dataset_name,
        "num_cases": int(sum(part.num_cases for part in train_parts)),
        "seq_len": int(eval_seq_len),
        "train_seq_len": int(train_seq_len),
        "eval_seq_len": int(eval_seq_len),
        "channels": int(channels),
        "spatial_size": spatial_size,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "split_strategy": "official_h5_train_val_test",
        "train_files": [str(path) for path, _ in _split_files(data_root, dataset_name, "train")],
        "val_files": [str(path) for path, _ in _split_files(data_root, dataset_name, "val")],
        "test_files": [str(path) for path, _ in _split_files(data_root, dataset_name, "test")],
        "time_points": int(train_parts[0].time_indices.size),
        "sequence_stride": int(sequence_stride),
        "train_sequence_stride": int(train_sequence_stride),
        "eval_sequence_stride": int(eval_sequence_stride),
        "normalization": normalization_summary(normalization_stats),
        "pde_param_names": list(getattr(train_parts[0], "param_keys", [])),
    }
    return train_loader, val_loader, test_loader, summary


def create_enma_h5_rssm_dataloaders(config: Dict):
    train_loader, val_loader, test_loader, summary = create_enma_h5_dataloaders(config, seq_len=config["seq_len"])
    condition_dim = int(config.get("condition_dim", 0))
    pde_param_condition_stats = None
    if bool(config.get("enma_condition_from_pde_params", False)):
        param_names = summary.get("pde_param_names") or []
        if not param_names:
            raise ValueError("--enma-condition-from-pde-params requested but this ENMA dataset has no PDE parameter fields.")
        pde_param_condition_stats = _collect_pde_param_stats(
            getattr(train_loader.dataset, "dataset", train_loader.dataset).datasets
            if isinstance(getattr(train_loader.dataset, "dataset", train_loader.dataset), ConcatDataset)
            else [getattr(train_loader.dataset, "dataset", train_loader.dataset)],
            param_names,
        )
        if pde_param_condition_stats is None:
            raise ValueError("Failed to compute ENMA PDE parameter condition statistics from train split.")
    loader_kwargs = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": config["pin_memory"],
    }
    train_dataset = RSSMWrapperDataset(train_loader.dataset, condition_dim=condition_dim, pde_param_condition_stats=pde_param_condition_stats)
    val_dataset = RSSMWrapperDataset(val_loader.dataset, condition_dim=condition_dim, pde_param_condition_stats=pde_param_condition_stats)
    test_dataset = RSSMWrapperDataset(test_loader.dataset, condition_dim=condition_dim, pde_param_condition_stats=pde_param_condition_stats)
    loaders = (
        DataLoader(train_dataset, shuffle=True, **loader_kwargs),
        DataLoader(val_dataset, shuffle=False, **loader_kwargs),
        DataLoader(test_dataset, shuffle=False, **loader_kwargs),
    )
    summary.update(
        {
            "condition_dim": condition_dim,
            "condition_names": getattr(train_dataset, "condition_names", []),
            "pde_param_condition_stats": _pde_param_stats_summary(pde_param_condition_stats),
            "num_samples": summary["train_size"] + summary["val_size"] + summary["test_size"],
            "native_spatial_size": summary["spatial_size"],
            "train_case_count": None,
            "val_case_count": None,
            "test_case_count": None,
        }
    )
    return loaders, summary
