import json
import os
import random
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from data_normalization import (
    NormalizedSequenceDataset,
    compute_sequence_normalization_stats,
    load_normalization_stats,
    normalization_summary,
    save_normalization_stats,
)


CFDBENCH_TASKS = ("cavity", "cylinder", "dam", "tube")
CFDBENCH_SUBSETS = ("bc", "geo", "prop")
CFDBENCH_CONDITION_KEYS = (
    "vel_in",
    "vel_top",
    "velocity",
    "density",
    "viscosity",
    "radius",
    "x_min",
    "x_max",
    "y_min",
    "y_max",
    "height",
    "width",
    "barrier_height",
    "barrier_width",
    "dx",
    "dy",
    "rotated",
    "case_no",
)


class RSSMPDEH5Dataset(Dataset):
    """Dedicated RSSM-PDE grouped HDF5 sequence dataset.

    Expected HDF5 layout:

    ```text
    case_key/data: (T, H, W, C)
    ```

    Returned sample:

    ```text
    {
        "frames": (seq_len, C, H, W),
        "condition": (condition_dim,),
        "case_id": int,
        "t_start": int,
    }
    ```

    v1 uses zero conditions for PDEBench datasets. Condition fields are kept in
    the interface so CFDBench bc/geo/prop encoders can be added without changing
    the training loop.
    """

    def __init__(
        self,
        data_path: str,
        seq_len: int,
        condition_dim: int = 0,
        sequence_stride: Optional[int] = None,
    ):
        super().__init__()
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for prediction training.")
        if condition_dim < 0:
            raise ValueError("condition_dim must be non-negative.")
        self.data_path = Path(data_path)
        self.seq_len = seq_len
        self.condition_dim = condition_dim
        self.sequence_stride = int(sequence_stride) if sequence_stride is not None else self.seq_len
        if self.sequence_stride < 1:
            raise ValueError("sequence_stride must be positive.")
        self._file = None

        if not self.data_path.exists():
            raise FileNotFoundError(f"RSSM-PDE dataset not found: {self.data_path}")

        with h5py.File(self.data_path, "r") as file_obj:
            self.cases = sorted([key for key in file_obj.keys() if "data" in file_obj[key]])
            if not self.cases:
                raise ValueError(f"No case groups with data dataset found in {self.data_path}")
            first = file_obj[self.cases[0]]["data"]
            if len(first.shape) != 4:
                raise ValueError(f"Expected data shape (T,H,W,C), got {first.shape}")
            self.time_steps, self.height, self.width, self.channels = first.shape
        self.index_map = self._build_index_map()

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self.height, self.width

    def _build_index_map(self) -> List[Tuple[int, int]]:
        max_start = self.time_steps - self.seq_len
        if max_start < 0:
            return []
        return [
            (case_idx, t_start)
            for case_idx in range(len(self.cases))
            for t_start in range(0, max_start + 1, self.sequence_stride)
        ]

    def _h5(self):
        if self._file is None:
            self._file = h5py.File(self.data_path, "r")
        return self._file

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx, t_start = self.index_map[idx]
        case_key = self.cases[case_idx]
        array = self._h5()[case_key]["data"][t_start : t_start + self.seq_len]
        array = np.asarray(array, dtype=np.float32)
        array = np.transpose(array, (0, 3, 1, 2))
        return {
            "frames": torch.from_numpy(array).float(),
            "condition": torch.zeros(self.condition_dim, dtype=torch.float32),
            "case_id": torch.tensor(case_idx, dtype=torch.long),
            "t_start": torch.tensor(t_start, dtype=torch.long),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __del__(self):
        file_obj = getattr(self, "_file", None)
        if file_obj is not None:
            file_obj.close()


class RSSMPDEPDEBenchCFDH5Dataset(Dataset):
    """PDEBench compressible 2D CFD trajectories stored as field datasets.

    Expected HDF5 layout:

    ```text
    density: (B, T, H, W)
    pressure: (B, T, H, W)
    Vx: (B, T, H, W)
    Vy: (B, T, H, W)
    ```

    The selected fields are stacked in ``field_keys`` order and returned as
    ``(T, C, H, W)``. Reads stay lazy because each official 128x128 training
    file is roughly 55 GB.
    """

    DEFAULT_FIELD_KEYS = ("density", "pressure", "Vx", "Vy")

    def __init__(
        self,
        data_path: str,
        seq_len: int,
        condition_dim: int = 0,
        sequence_stride: Optional[int] = None,
        field_keys: Optional[Tuple[str, ...]] = None,
    ):
        super().__init__()
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for prediction training.")
        if condition_dim < 0:
            raise ValueError("condition_dim must be non-negative.")
        self.data_path = Path(data_path)
        self.seq_len = int(seq_len)
        self.condition_dim = int(condition_dim)
        self.sequence_stride = int(sequence_stride) if sequence_stride is not None else self.seq_len
        if self.sequence_stride < 1:
            raise ValueError("sequence_stride must be positive.")
        self.field_keys = tuple(field_keys or self.DEFAULT_FIELD_KEYS)
        if not self.field_keys:
            raise ValueError("At least one PDEBench CFD field key is required.")
        if len(set(self.field_keys)) != len(self.field_keys):
            raise ValueError(f"PDEBench CFD field keys must be unique, got {self.field_keys}.")
        self._file = None

        if not self.data_path.exists():
            raise FileNotFoundError(f"PDEBench CFD HDF5 file not found: {self.data_path}")

        with h5py.File(self.data_path, "r") as file_obj:
            missing = [key for key in self.field_keys if key not in file_obj]
            if missing:
                raise ValueError(f"Missing PDEBench CFD fields {missing} in {self.data_path}")
            reference_shape = tuple(file_obj[self.field_keys[0]].shape)
            if len(reference_shape) != 4:
                raise ValueError(
                    f"Expected PDEBench CFD field shape (B,T,H,W), got {reference_shape}"
                )
            for key in self.field_keys[1:]:
                shape = tuple(file_obj[key].shape)
                if shape != reference_shape:
                    raise ValueError(
                        f"PDEBench CFD field {key!r} has shape {shape}, expected {reference_shape}"
                    )
            self.num_cases, self.time_steps, self.height, self.width = map(int, reference_shape)

        self.channels = len(self.field_keys)
        self.pred_channels = self.channels
        self.layout = "field_datasets:BTHW"
        self.cases = list(range(self.num_cases))
        self.index_map = self._build_index_map()
        if not self.index_map:
            raise ValueError(
                f"No valid PDEBench CFD sequences with seq_len={self.seq_len} in {self.data_path}"
            )

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self.height, self.width

    def _build_index_map(self) -> List[Tuple[int, int]]:
        max_start = self.time_steps - self.seq_len
        if max_start < 0:
            return []
        return [
            (case_idx, t_start)
            for case_idx in range(self.num_cases)
            for t_start in range(0, max_start + 1, self.sequence_stride)
        ]

    def _h5(self):
        if self._file is None:
            self._file = h5py.File(self.data_path, "r")
        return self._file

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx, t_start = self.index_map[idx]
        stop = t_start + self.seq_len
        file_obj = self._h5()
        fields = [
            np.asarray(file_obj[key][case_idx, t_start:stop, :, :], dtype=np.float32)
            for key in self.field_keys
        ]
        array = np.stack(fields, axis=1)
        return {
            "frames": torch.from_numpy(array).float(),
            "condition": torch.zeros(self.condition_dim, dtype=torch.float32),
            "case_id": torch.tensor(case_idx, dtype=torch.long),
            "t_start": torch.tensor(t_start, dtype=torch.long),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __del__(self):
        file_obj = getattr(self, "_file", None)
        if file_obj is not None:
            file_obj.close()


class RSSMPDEFNONSMatDataset(Dataset):
    """FNO Navier-Stokes vorticity `.mat` dataset.

    Supports both MATLAB v5 files loaded through scipy (`u: N,H,W,T`) and
    MATLAB v7.3/HDF5 files (`u: T,H,W,N`). Returned frames have shape
    `(seq_len, 1, H, W)`.
    """

    def __init__(
        self,
        data_path: str,
        seq_len: int,
        condition_dim: int = 0,
        sequence_stride: Optional[int] = None,
        field_key: str = "u",
    ):
        super().__init__()
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for prediction training.")
        if condition_dim < 0:
            raise ValueError("condition_dim must be non-negative.")
        self.data_path = Path(data_path)
        self.seq_len = int(seq_len)
        self.condition_dim = int(condition_dim)
        self.sequence_stride = int(sequence_stride) if sequence_stride is not None else self.seq_len
        if self.sequence_stride < 1:
            raise ValueError("sequence_stride must be positive.")
        self.field_key = field_key
        self.channels = 1
        self.pred_channels = 1
        self._file = None
        self._array = None
        self._layout = None

        if not self.data_path.exists():
            raise FileNotFoundError(f"FNO NS .mat dataset not found: {self.data_path}")

        if h5py.is_hdf5(self.data_path):
            with h5py.File(self.data_path, "r") as file_obj:
                if self.field_key not in file_obj:
                    raise KeyError(f"{self.field_key!r} not found in {self.data_path}; keys={list(file_obj.keys())}")
                shape = tuple(file_obj[self.field_key].shape)
            if len(shape) != 4:
                raise ValueError(f"Expected {self.field_key} shape with 4 dims, got {shape}")
            if shape[0] <= 256 and shape[-1] > shape[0]:
                self._layout = "THWN"
                self.time_steps, self.height, self.width, self.num_cases = shape
            else:
                self._layout = "NHWT"
                self.num_cases, self.height, self.width, self.time_steps = shape
        else:
            import scipy.io as sio

            data = sio.loadmat(self.data_path, variable_names=[self.field_key])
            if self.field_key not in data:
                raise KeyError(f"{self.field_key!r} not found in {self.data_path}")
            array = np.asarray(data[self.field_key], dtype=np.float32)
            if array.ndim != 4:
                raise ValueError(f"Expected {self.field_key} shape (N,H,W,T), got {array.shape}")
            self._array = array
            self._layout = "NHWT"
            self.num_cases, self.height, self.width, self.time_steps = array.shape

        self.cases = list(range(self.num_cases))
        self.index_map = self._build_index_map()

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self.height, self.width

    @property
    def native_spatial_size(self) -> Tuple[int, int]:
        return self.spatial_size

    def _build_index_map(self) -> List[Tuple[int, int]]:
        max_start = self.time_steps - self.seq_len
        if max_start < 0:
            return []
        return [
            (case_idx, t_start)
            for case_idx in range(self.num_cases)
            for t_start in range(0, max_start + 1, self.sequence_stride)
        ]

    def _h5(self):
        if self._file is None:
            self._file = h5py.File(self.data_path, "r")
        return self._file

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx, t_start = self.index_map[idx]
        if self._layout == "THWN":
            array = self._h5()[self.field_key][t_start : t_start + self.seq_len, :, :, case_idx]
            array = np.asarray(array, dtype=np.float32)
        elif self._array is not None:
            array = self._array[case_idx, :, :, t_start : t_start + self.seq_len]
            array = np.transpose(array, (2, 0, 1))
        else:
            array = self._h5()[self.field_key][case_idx, :, :, t_start : t_start + self.seq_len]
            array = np.asarray(array, dtype=np.float32)
            array = np.transpose(array, (2, 0, 1))
        frames = array[:, None, :, :]
        return {
            "frames": torch.from_numpy(frames).float(),
            "condition": torch.zeros(self.condition_dim, dtype=torch.float32),
            "case_id": torch.tensor(case_idx, dtype=torch.long),
            "t_start": torch.tensor(t_start, dtype=torch.long),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __del__(self):
        file_obj = getattr(self, "_file", None)
        if file_obj is not None:
            file_obj.close()


class RSSMPDECFDBenchH5Dataset(Dataset):
    """DPOT/PITA-style CFDBench HDF5 dataset.

    Accepts tensors in `(B,H,W,T,C)`, `(B,T,H,W,C)`, or `(B,T,C,H,W)` layout
    and returns frames as `(T,C,H,W)`. CFDBench uses `C=3` for `[u, v, mask]`
    and evaluates only the first two physical channels.
    """

    def __init__(
        self,
        data_path: str,
        seq_len: int,
        condition_dim: int = 0,
        sequence_stride: Optional[int] = None,
        h5_key: Optional[str] = None,
        max_samples: Optional[int] = None,
    ):
        super().__init__()
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for prediction training.")
        self.data_path = Path(data_path)
        self.seq_len = int(seq_len)
        self.condition_dim = int(condition_dim)
        self.sequence_stride = int(sequence_stride) if sequence_stride is not None else self.seq_len
        if self.sequence_stride < 1:
            raise ValueError("sequence_stride must be positive.")
        self.h5_key = h5_key
        self.max_samples = int(max_samples) if max_samples and int(max_samples) > 0 else None
        self._file = None

        if not self.data_path.exists():
            raise FileNotFoundError(f"CFDBench HDF5 file not found: {self.data_path}")

        with h5py.File(self.data_path, "r") as file_obj:
            self.h5_key = self.h5_key or self._find_data_key(file_obj)
            dataset = file_obj[self.h5_key]
            if len(dataset.shape) != 5:
                raise ValueError(f"Expected CFDBench HDF5 tensor with rank 5, got {dataset.shape}")
            self.layout = self._infer_layout(dataset.shape)
            self.num_cases = int(dataset.shape[0])
            if self.max_samples is not None:
                self.num_cases = min(self.num_cases, self.max_samples)
            self.time_steps = self._time_steps(dataset.shape, self.layout)
            self.height, self.width = self._spatial_size(dataset.shape, self.layout)
            self.channels = self._channels(dataset.shape, self.layout)
            if self.channels < 2:
                raise ValueError(f"Expected at least two physical channels in {self.data_path}, got {self.channels}")
        self.pred_channels = 2
        self.cases = list(range(self.num_cases))
        self.index_map = self._build_index_map()
        if not self.index_map:
            raise ValueError(f"No valid HDF5 sequences with seq_len={self.seq_len} in {self.data_path}")

    @staticmethod
    def _find_data_key(file_obj):
        candidates = []

        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset) and len(obj.shape) == 5:
                candidates.append(name)

        file_obj.visititems(visitor)
        if not candidates:
            raise ValueError("No rank-5 dataset found in CFDBench HDF5 file.")
        for preferred in ("data", "tensor", "fields", "u"):
            if preferred in candidates:
                return preferred
        return candidates[0]

    @staticmethod
    def _infer_layout(shape):
        if shape[-1] <= 8:
            if shape[1] == shape[2] and shape[3] != shape[2]:
                return "BHWTC"
            if shape[2] == shape[3] and shape[1] != shape[2]:
                return "BTHWC"
            if shape[1] >= 16 and shape[2] >= 16:
                return "BHWTC"
            return "BTHWC"
        if shape[2] <= 8:
            return "BTCHW"
        raise ValueError(f"Cannot infer CFDBench HDF5 layout from shape {shape}")

    @staticmethod
    def _time_steps(shape, layout):
        return {"BHWTC": shape[3], "BTHWC": shape[1], "BTCHW": shape[1]}[layout]

    @staticmethod
    def _spatial_size(shape, layout):
        if layout == "BHWTC":
            return int(shape[1]), int(shape[2])
        if layout == "BTHWC":
            return int(shape[2]), int(shape[3])
        return int(shape[3]), int(shape[4])

    @staticmethod
    def _channels(shape, layout):
        return int(shape[-1] if layout in {"BHWTC", "BTHWC"} else shape[2])

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self.height, self.width

    def _build_index_map(self):
        max_start = self.time_steps - self.seq_len
        if max_start < 0:
            return []
        return [
            (case_idx, t_start)
            for case_idx in range(self.num_cases)
            for t_start in range(0, max_start + 1, self.sequence_stride)
        ]

    def _h5(self):
        if self._file is None:
            self._file = h5py.File(self.data_path, "r")
        return self._file

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx, t_start = self.index_map[idx]
        dataset = self._h5()[self.h5_key]
        if self.layout == "BHWTC":
            array = dataset[case_idx, :, :, t_start : t_start + self.seq_len, :]
            array = np.transpose(np.asarray(array, dtype=np.float32), (2, 3, 0, 1))
        elif self.layout == "BTHWC":
            array = dataset[case_idx, t_start : t_start + self.seq_len, :, :, :]
            array = np.transpose(np.asarray(array, dtype=np.float32), (0, 3, 1, 2))
        else:
            array = np.asarray(dataset[case_idx, t_start : t_start + self.seq_len, :, :, :], dtype=np.float32)
        return {
            "frames": torch.from_numpy(array).float(),
            "condition": torch.zeros(self.condition_dim, dtype=torch.float32),
            "case_id": torch.tensor(case_idx, dtype=torch.long),
            "t_start": torch.tensor(t_start, dtype=torch.long),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __del__(self):
        file_obj = getattr(self, "_file", None)
        if file_obj is not None:
            file_obj.close()


class RSSMPDEPIBurgersH5Dataset(Dataset):
    """PI-CViT-style 2D vector Burgers HDF5 trajectories.

    Expected dataset layout:

    ```text
    solution: (B, T, H, W, C)
    ```

    where `C=2` stores `[v1, v2]`.
    """

    def __init__(
        self,
        data_path: str,
        seq_len: int,
        condition_dim: int = 0,
        sequence_stride: Optional[int] = None,
        h5_key: str = "solution",
    ):
        super().__init__()
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for prediction training.")
        self.data_path = Path(data_path)
        self.seq_len = int(seq_len)
        self.condition_dim = int(condition_dim)
        self.sequence_stride = int(sequence_stride) if sequence_stride is not None else self.seq_len
        if self.sequence_stride < 1:
            raise ValueError("sequence_stride must be positive.")
        self.h5_key = h5_key
        self.layout = "BTHWC"
        self._file = None

        if not self.data_path.exists():
            raise FileNotFoundError(f"PI-CViT Burgers HDF5 file not found: {self.data_path}")

        with h5py.File(self.data_path, "r") as file_obj:
            if self.h5_key not in file_obj:
                raise ValueError(f"HDF5 key {self.h5_key!r} not found in {self.data_path}")
            dataset = file_obj[self.h5_key]
            if len(dataset.shape) != 5:
                raise ValueError(f"Expected PI-CViT Burgers tensor with rank 5, got {dataset.shape}")
            self.num_cases = int(dataset.shape[0])
            self.time_steps = int(dataset.shape[1])
            self.height = int(dataset.shape[2])
            self.width = int(dataset.shape[3])
            self.channels = int(dataset.shape[4])
            if self.channels != 2:
                raise ValueError(f"Expected two Burgers velocity channels [v1, v2], got {self.channels}")
        self.pred_channels = 2
        self.cases = list(range(self.num_cases))
        self.index_map = self._build_index_map()
        if not self.index_map:
            raise ValueError(f"No valid Burgers sequences with seq_len={self.seq_len} in {self.data_path}")

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self.height, self.width

    def _build_index_map(self):
        max_start = self.time_steps - self.seq_len
        if max_start < 0:
            return []
        return [
            (case_idx, t_start)
            for case_idx in range(self.num_cases)
            for t_start in range(0, max_start + 1, self.sequence_stride)
        ]

    def _h5(self):
        if self._file is None:
            self._file = h5py.File(self.data_path, "r")
        return self._file

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx, t_start = self.index_map[idx]
        dataset = self._h5()[self.h5_key]
        array = dataset[case_idx, t_start : t_start + self.seq_len, :, :, :]
        array = np.transpose(np.asarray(array, dtype=np.float32), (0, 3, 1, 2))
        return {
            "frames": torch.from_numpy(array).float(),
            "condition": torch.zeros(self.condition_dim, dtype=torch.float32),
            "case_id": torch.tensor(case_idx, dtype=torch.long),
            "t_start": torch.tensor(t_start, dtype=torch.long),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __del__(self):
        file_obj = getattr(self, "_file", None)
        if file_obj is not None:
            file_obj.close()


class RSSMPDEBurgers1DMatDataset(Dataset):
    """Lazy loader for the MATLAB-v7.3 viscous Burgers trajectory dataset.

    The source stores ``input`` as ``(X,N)`` and ``output`` as ``(X,T,N)``.
    ``output[:,0]`` is an all-zero placeholder, so logical time zero is read
    from ``input`` and positive logical time indices are read from ``output``.
    Frames are returned as ``(T,1,1,L)`` for compatibility with the shared
    temporal packing code; v6.5.1 squeezes the singleton height immediately.
    """

    def __init__(
        self,
        data_path: str,
        seq_len: int,
        condition_dim: int = 0,
        time_stride: int = 10,
        spatial_stride: int = 4,
        sequence_start_stride: Optional[int] = None,
        input_key: str = "input",
        output_key: str = "output",
    ):
        super().__init__()
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for prediction training.")
        if time_stride < 1 or spatial_stride < 1:
            raise ValueError("Burgers time_stride and spatial_stride must be positive.")
        self.data_path = Path(data_path)
        self.seq_len = int(seq_len)
        self.condition_dim = int(condition_dim)
        self.time_stride = int(time_stride)
        self.spatial_stride = int(spatial_stride)
        self.sequence_stride = (
            int(sequence_start_stride)
            if sequence_start_stride is not None
            else (self.seq_len - 1) * self.time_stride + 1
        )
        if self.sequence_stride < 1:
            raise ValueError("sequence_start_stride must be positive.")
        self.input_key = str(input_key)
        self.output_key = str(output_key)
        self.layout = "XT_N_matlab_v7_3"
        self.channels = 1
        self.pred_channels = 1
        self._file = None

        if not self.data_path.exists():
            raise FileNotFoundError(f"Burgers-1D MATLAB file not found: {self.data_path}")
        if not h5py.is_hdf5(self.data_path):
            raise ValueError(f"Burgers-1D loader requires MATLAB v7.3/HDF5: {self.data_path}")
        with h5py.File(self.data_path, "r") as file_obj:
            missing = [key for key in (self.input_key, self.output_key) if key not in file_obj]
            if missing:
                raise KeyError(f"Missing Burgers-1D datasets {missing} in {self.data_path}")
            input_shape = tuple(file_obj[self.input_key].shape)
            output_shape = tuple(file_obj[self.output_key].shape)
            if len(input_shape) != 2 or len(output_shape) != 3:
                raise ValueError(
                    f"Expected input (X,N) and output (X,T,N), got {input_shape} and {output_shape}."
                )
            if output_shape[0] != input_shape[0] or output_shape[2] != input_shape[1]:
                raise ValueError(
                    f"Incompatible Burgers input/output shapes: {input_shape} and {output_shape}."
                )
            self.native_width = int(output_shape[0])
            self.time_steps = int(output_shape[1])
            self.num_cases = int(output_shape[2])
            self.viscosity = (
                float(np.asarray(file_obj["visc"]).reshape(-1)[0])
                if "visc" in file_obj
                else None
            )
            self.native_dt = (
                float(np.median(np.diff(np.asarray(file_obj["tspan"]).reshape(-1))))
                if "tspan" in file_obj
                else None
            )
        self.width = len(range(0, self.native_width, self.spatial_stride))
        self.height = 1
        self.cases = list(range(self.num_cases))
        self.index_map = self._build_index_map()
        if not self.index_map:
            required = (self.seq_len - 1) * self.time_stride + 1
            raise ValueError(
                f"Burgers sequence needs {required} native times, dataset has {self.time_steps}."
            )

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self.height, self.width

    @property
    def native_spatial_size(self) -> Tuple[int, int]:
        return 1, self.native_width

    def _build_index_map(self) -> List[Tuple[int, int]]:
        span = (self.seq_len - 1) * self.time_stride
        max_start = self.time_steps - 1 - span
        if max_start < 0:
            return []
        return [
            (case_idx, start)
            for case_idx in range(self.num_cases)
            for start in range(0, max_start + 1, self.sequence_stride)
        ]

    def _h5(self):
        if self._file is None:
            self._file = h5py.File(self.data_path, "r")
        return self._file

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx, start = self.index_map[idx]
        time_indices = start + np.arange(self.seq_len, dtype=np.int64) * self.time_stride
        file_obj = self._h5()
        spatial_slice = slice(0, self.native_width, self.spatial_stride)
        array = np.asarray(
            file_obj[self.output_key][spatial_slice, time_indices.tolist(), case_idx],
            dtype=np.float32,
        ).T
        if int(time_indices[0]) == 0:
            array[0] = np.asarray(
                file_obj[self.input_key][spatial_slice, case_idx], dtype=np.float32
            )
        frames = np.ascontiguousarray(array[:, None, None, :])
        if "tspan" in file_obj:
            time_values = np.asarray(file_obj["tspan"]).reshape(-1)[time_indices]
        else:
            time_values = time_indices.astype(np.float64)
        return {
            "frames": torch.from_numpy(frames).float(),
            "condition": torch.zeros(self.condition_dim, dtype=torch.float32),
            "case_id": torch.tensor(case_idx, dtype=torch.long),
            "t_start": torch.tensor(start, dtype=torch.long),
            "time": torch.from_numpy(np.asarray(time_values, dtype=np.float64)).double(),
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def __del__(self):
        file_obj = getattr(self, "_file", None)
        if file_obj is not None:
            file_obj.close()


def extract_zip_if_needed(zip_path: Path, output_dir: Path):
    if output_dir.exists():
        return
    if not zip_path.exists():
        return
    print(f"Extracting {zip_path} -> {output_dir}")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(output_dir)


class RSSMPDECFDBenchDataset(Dataset):
    """Dedicated RSSM-PDE CFDBench sequence dataset.

    Expected layout:

    ```text
    data_root/task/subset/caseXXXX/u.npy
    data_root/task/subset/caseXXXX/v.npy
    data_root/task/subset/caseXXXX/case.json
    ```

    v1 returns zero condition vectors. `case.json` parsing and bc/geo/prop
    condition encoders are intentionally left for the next step.
    """

    def __init__(
        self,
        data_root: str,
        task: str,
        subset: str,
        seq_len: int,
        condition_dim: int = 0,
        auto_extract: bool = True,
        sequence_stride: Optional[int] = None,
    ):
        super().__init__()
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for prediction training.")
        if subset not in {"bc", "geo", "prop", "all"}:
            raise ValueError(f"Unsupported CFDBench subset: {subset}")
        self.data_root = Path(data_root)
        self.task = task
        self.subset = subset
        self.seq_len = seq_len
        self.sequence_stride = int(sequence_stride) if sequence_stride is not None else seq_len
        if self.sequence_stride < 1:
            raise ValueError("sequence_stride must be positive.")
        self.condition_dim = condition_dim
        self.condition_names = (
            [f"task_{name}" for name in CFDBENCH_TASKS]
            + [f"subset_{name}" for name in CFDBENCH_SUBSETS]
            + list(CFDBENCH_CONDITION_KEYS)
        )

        if auto_extract:
            tasks = CFDBENCH_TASKS if task == "all" else (task,)
            for task_name in tasks:
                extract_zip_if_needed(self.data_root / f"{task_name}.zip", self.data_root / task_name)
                task_dir = self.data_root / task_name
                for name in ("bc", "geo", "prop"):
                    extract_zip_if_needed(task_dir / f"{name}.zip", task_dir / name)

        self.cases = self._scan_cases()
        if not self.cases:
            raise FileNotFoundError(f"No CFDBench cases found for task={task!r}, subset={subset!r} under {self.data_root}")
        first_u = np.load(self.cases[0] / "u.npy", mmap_mode="r")
        if len(first_u.shape) != 3:
            raise ValueError(f"Expected u.npy shape (T,H,W), got {first_u.shape}")
        self.height, self.width = int(first_u.shape[1]), int(first_u.shape[2])
        self.channels = 3
        self.pred_channels = 2
        self.index_map = self._build_index_map()
        if not self.index_map:
            raise ValueError(f"No valid sequences with seq_len={seq_len} for task={task}, subset={subset}")
        self.case_metadata = [self._load_case_metadata(case_dir) for case_dir in self.cases]
        self.case_tasks = [case_dir.parent.parent.name for case_dir in self.cases]
        self.case_subsets = [case_dir.parent.name for case_dir in self.cases]
        self.case_conditions = self._build_case_conditions()
        self.case_condition_maps = [self._build_condition_map(case_idx) for case_idx in range(len(self.cases))]

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self.height, self.width

    def _scan_cases(self):
        tasks = list(CFDBENCH_TASKS) if self.task == "all" else [self.task]
        subsets = ["bc", "geo", "prop"] if self.subset == "all" else [self.subset]
        cases = []
        for task in tasks:
            for subset in subsets:
                cases.extend(sorted((self.data_root / task / subset).glob("case*")))
        return [case for case in cases if (case / "u.npy").exists() and (case / "v.npy").exists()]

    def _build_index_map(self):
        index_map = []
        for case_idx, case_dir in enumerate(self.cases):
            time_steps = int(np.load(case_dir / "u.npy", mmap_mode="r").shape[0])
            max_start = time_steps - self.seq_len
            if max_start < 0:
                continue
            for t_start in range(0, max_start + 1, self.sequence_stride):
                index_map.append((case_idx, t_start))
        return index_map

    @staticmethod
    def _load_case_metadata(case_dir: Path) -> Dict:
        json_path = case_dir / "case.json"
        if not json_path.exists():
            return {}
        with json_path.open("r", encoding="utf-8") as file_obj:
            return json.load(file_obj)

    @staticmethod
    def _float_metadata(metadata: Dict, key: str) -> float:
        value = metadata.get(key, 0.0)
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _raw_condition(self, case_idx: int) -> np.ndarray:
        values = np.zeros(len(self.condition_names), dtype=np.float32)
        task = self.case_tasks[case_idx]
        if task in CFDBENCH_TASKS:
            values[CFDBENCH_TASKS.index(task)] = 1.0
        subset = self.case_subsets[case_idx]
        if subset in CFDBENCH_SUBSETS:
            values[len(CFDBENCH_TASKS) + CFDBENCH_SUBSETS.index(subset)] = 1.0
        offset = len(CFDBENCH_TASKS) + len(CFDBENCH_SUBSETS)
        metadata = self.case_metadata[case_idx]
        for key_idx, key in enumerate(CFDBENCH_CONDITION_KEYS):
            values[offset + key_idx] = self._float_metadata(metadata, key)
        return values

    def _build_case_conditions(self) -> np.ndarray:
        raw = np.stack([self._raw_condition(case_idx) for case_idx in range(len(self.cases))], axis=0)
        if raw.shape[0] > 1:
            numeric = raw[:, len(CFDBENCH_TASKS) + len(CFDBENCH_SUBSETS) :]
            mean = numeric.mean(axis=0, keepdims=True)
            std = numeric.std(axis=0, keepdims=True)
            raw[:, len(CFDBENCH_TASKS) + len(CFDBENCH_SUBSETS) :] = (numeric - mean) / np.maximum(std, 1e-6)
        return raw.astype(np.float32, copy=False)

    def _condition(self, case_idx: int) -> torch.Tensor:
        if self.condition_dim == 0:
            return torch.zeros(0, dtype=torch.float32)
        values = self.case_conditions[case_idx]
        if self.condition_dim <= values.shape[0]:
            return torch.from_numpy(values[: self.condition_dim]).float()
        padded = torch.zeros(self.condition_dim, dtype=torch.float32)
        padded[: values.shape[0]] = torch.from_numpy(values).float()
        return padded

    def _build_grid(self, metadata: Dict):
        x_min = self._float_metadata(metadata, "x_min")
        x_max = self._float_metadata(metadata, "x_max")
        y_min = self._float_metadata(metadata, "y_min")
        y_max = self._float_metadata(metadata, "y_max")
        if x_max <= x_min:
            x_min, x_max = 0.0, 1.0
        if y_max <= y_min:
            y_min, y_max = 0.0, 1.0
        x = np.linspace(x_min, x_max, self.width, dtype=np.float32)
        y = np.linspace(y_min, y_max, self.height, dtype=np.float32)
        return np.meshgrid(x, y)

    def _build_condition_map(self, case_idx: int) -> torch.Tensor:
        metadata = self.case_metadata[case_idx]
        task = self.case_tasks[case_idx]
        if task == "cylinder":
            xx, yy = self._build_grid(metadata)
            radius = max(self._float_metadata(metadata, "radius"), 1e-6)
            sdf = (np.sqrt(xx * xx + yy * yy) - radius) / radius
            condition_map = np.tanh(sdf).astype(np.float32)
        elif task == "dam":
            height = max(self._float_metadata(metadata, "height"), 1e-6)
            width = max(self._float_metadata(metadata, "width"), 1e-6)
            barrier_height = self._float_metadata(metadata, "barrier_height")
            barrier_width = self._float_metadata(metadata, "barrier_width")
            x = np.linspace(0.0, width, self.width, dtype=np.float32)
            y = np.linspace(0.0, height, self.height, dtype=np.float32)
            yy, xx = np.meshgrid(y, x, indexing="ij")
            barrier = (xx <= barrier_width) & (yy <= barrier_height)
            condition_map = barrier.astype(np.float32) * 2.0 - 1.0
        elif task == "cavity":
            condition_map = np.ones((self.height, self.width), dtype=np.float32)
            if bool(metadata.get("rotated", False)):
                condition_map = -condition_map
        elif task == "tube":
            x = np.linspace(-1.0, 1.0, self.width, dtype=np.float32)
            condition_map = np.broadcast_to(x[None, :], (self.height, self.width)).astype(np.float32)
        else:
            condition_map = np.zeros((self.height, self.width), dtype=np.float32)
        return torch.from_numpy(condition_map[None]).float()

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx, t_start = self.index_map[idx]
        case_dir = self.cases[case_idx]
        u = np.load(case_dir / "u.npy", mmap_mode="r")[t_start : t_start + self.seq_len]
        v = np.load(case_dir / "v.npy", mmap_mode="r")[t_start : t_start + self.seq_len]
        mask = self.case_condition_maps[case_idx].numpy()
        mask = np.broadcast_to(mask, (self.seq_len, *mask.shape)).squeeze(1)
        frames = np.stack([u, v, mask], axis=1).astype(np.float32)
        return {
            "frames": torch.from_numpy(frames).float(),
            "condition": self._condition(case_idx),
            "condition_map": self.case_condition_maps[case_idx],
            "case_id": torch.tensor(case_idx, dtype=torch.long),
            "t_start": torch.tensor(t_start, dtype=torch.long),
        }


class RSSMPDEPIVCylinderDataset(Dataset):
    """RSSM-PDE dataset for the Re=3900 non-time-resolved PIV cylinder snapshots.

    The source files are independent DaVis 2C vector-field text files:

    ```text
    #DaVis ... 545 740 "x [mm]";"y [mm]";"Vx [m/s]";"Vy [m/s]"
    x;y;Vx;Vy
    ```

    Because the dataset is explicitly non-time-resolved, consecutive
    `Serie_*.txt` files are exposed as pseudo-sequences only to reuse the
    RSSM-PDE sequence interface. These samples should not be interpreted as
    physical temporal rollouts unless a separate ordering assumption is added.
    """

    def __init__(
        self,
        data_root: str,
        seq_len: int,
        condition_dim: int = 0,
        case_len: int = 128,
        sequence_stride: int = 1,
        spatial_size: Optional[Tuple[int, int]] = (128, 176),
        velocity_scale: float = 20.0,
        cache_dir: Optional[str] = None,
        use_cache: bool = True,
    ):
        super().__init__()
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for prediction training.")
        if condition_dim < 0:
            raise ValueError("condition_dim must be non-negative.")
        if case_len < seq_len:
            raise ValueError("case_len must be >= seq_len.")
        if sequence_stride < 1:
            raise ValueError("sequence_stride must be positive.")
        if velocity_scale <= 0:
            raise ValueError("velocity_scale must be positive.")

        self.data_root = Path(data_root)
        self.files_dir = self.data_root / "files" if (self.data_root / "files").exists() else self.data_root
        self.seq_len = seq_len
        self.condition_dim = condition_dim
        self.case_len = case_len
        self.sequence_stride = sequence_stride
        self.target_spatial_size = tuple(spatial_size) if spatial_size is not None else None
        self.velocity_scale = float(velocity_scale)
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else self.data_root / ".cache_rssm_pde_piv"

        self.files = self._scan_files()
        if len(self.files) < self.seq_len:
            raise FileNotFoundError(f"Need at least {self.seq_len} PIV files under {self.files_dir}, found {len(self.files)}")

        native_height, native_width = self._read_native_shape(self.files[0])
        self.native_spatial_size = (native_height, native_width)
        self.height, self.width = self.target_spatial_size or self.native_spatial_size
        self.channels = 2
        self.cases = self._build_cases()
        self.index_map = self._build_index_map()
        if not self.index_map:
            raise ValueError(f"No valid PIV pseudo-sequences with seq_len={seq_len}, case_len={case_len}")

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self.height, self.width

    def _scan_files(self) -> List[Path]:
        def key(path: Path):
            match = re.search(r"Serie_(\d+)\.txt$", path.name)
            return int(match.group(1)) if match else path.name

        return sorted(self.files_dir.glob("Serie_*.txt"), key=key)

    @staticmethod
    def _read_native_shape(path: Path) -> Tuple[int, int]:
        header = path.open("r", encoding="utf-8", errors="ignore").readline()
        match = re.search(r"2C vector field\s+\d+\s+(\d+)\s+(\d+)", header)
        if not match:
            raise ValueError(f"Could not parse DaVis PIV grid shape from {path}: {header[:120]}")
        return int(match.group(1)), int(match.group(2))

    def _build_cases(self) -> List[List[Path]]:
        cases = []
        for start in range(0, len(self.files), self.case_len):
            case_files = self.files[start : start + self.case_len]
            if len(case_files) >= self.seq_len:
                cases.append(case_files)
        return cases

    def _build_index_map(self) -> List[Tuple[int, int]]:
        index_map = []
        for case_idx, case_files in enumerate(self.cases):
            max_start = len(case_files) - self.seq_len
            for t_start in range(0, max_start + 1, self.sequence_stride):
                index_map.append((case_idx, t_start))
        return index_map

    def _cache_path(self, path: Path) -> Path:
        height, width = self.spatial_size
        scale_tag = f"scale{self.velocity_scale:g}".replace(".", "p")
        return self.cache_dir / f"h{height}_w{width}_{scale_tag}" / f"{path.stem}.npy"

    def _load_raw_frame(self, path: Path) -> np.ndarray:
        height, width = self._read_native_shape(path)
        data = np.loadtxt(path, delimiter=";", skiprows=1, usecols=(2, 3), dtype=np.float32)
        expected = height * width
        if data.shape != (expected, 2):
            raise ValueError(f"Expected {expected} velocity rows in {path}, got {data.shape}")
        frame = data.reshape(height, width, 2).transpose(2, 0, 1)
        return frame / self.velocity_scale

    def _load_frame(self, path: Path) -> np.ndarray:
        cache_path = self._cache_path(path)
        if self.use_cache and cache_path.exists():
            return np.load(cache_path, mmap_mode="r")

        frame = self._load_raw_frame(path)
        if self.target_spatial_size is not None and tuple(frame.shape[-2:]) != self.target_spatial_size:
            tensor = torch.from_numpy(frame).unsqueeze(0)
            tensor = F.interpolate(tensor, size=self.target_spatial_size, mode="bilinear", align_corners=False)
            frame = tensor.squeeze(0).numpy().astype(np.float32, copy=False)

        if self.use_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(tmp_path, frame.astype(np.float32, copy=False))
            os.replace(tmp_path, cache_path)
        return frame

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx, t_start = self.index_map[idx]
        case_files = self.cases[case_idx]
        frames = [self._load_frame(path) for path in case_files[t_start : t_start + self.seq_len]]
        array = np.stack(frames, axis=0).astype(np.float32, copy=False)
        return {
            "frames": torch.from_numpy(array).float(),
            "condition": torch.zeros(self.condition_dim, dtype=torch.float32),
            "case_id": torch.tensor(case_idx, dtype=torch.long),
            "t_start": torch.tensor(t_start, dtype=torch.long),
        }


class RSSMPDEVIVPIVDataset(Dataset):
    """RSSM-PDE dataset for time-resolved VIV PIV `.npz` case files.

    Expected file layout:

    ```text
    data_root/files/reduced_velocity_0432.npz
    ```

    Each `.npz` contains `velocities` with shape `(T, Y, X, 2)`, plus `time`,
    `cyl_displ`, `mask`, and metadata. The returned `frames` are velocity-only
    tensors with shape `(seq_len, 2, H, W)`. The cylinder displacement remains
    available as `cyl_displ`, but the current RSSM-PDE condition interface is
    sequence-static, so it is not injected as a time-varying condition here.
    """

    def __init__(
        self,
        data_root: str,
        seq_len: int,
        condition_dim: int = 0,
        sequence_stride: int = 1,
        spatial_size: Optional[Tuple[int, int]] = (96, 200),
        cache_dir: Optional[str] = None,
        use_cache: bool = True,
        cache_chunk_size: int = 64,
    ):
        super().__init__()
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for prediction training.")
        if condition_dim < 0:
            raise ValueError("condition_dim must be non-negative.")
        if sequence_stride < 1:
            raise ValueError("sequence_stride must be positive.")
        if cache_chunk_size < 1:
            raise ValueError("cache_chunk_size must be positive.")

        self.data_root = Path(data_root)
        self.files_dir = self.data_root / "files" if (self.data_root / "files").exists() else self.data_root
        self.seq_len = seq_len
        self.condition_dim = condition_dim
        self.sequence_stride = sequence_stride
        self.target_spatial_size = tuple(spatial_size) if spatial_size is not None else None
        self.use_cache = use_cache
        self.cache_chunk_size = cache_chunk_size
        self.cache_dir = Path(cache_dir) if cache_dir else self.data_root / ".cache_rssm_pde_viv"

        self.cases = sorted(self.files_dir.glob("reduced_velocity_*.npz"))
        if not self.cases:
            raise FileNotFoundError(f"No VIV PIV npz files found under {self.files_dir}")

        self.case_info = [self._read_case_info(path) for path in self.cases]
        self.native_spatial_size = (self.case_info[0]["native_height"], self.case_info[0]["native_width"])
        self.height, self.width = self.target_spatial_size or self.native_spatial_size
        self.channels = 2
        self.index_map = self._build_index_map()
        if not self.index_map:
            raise ValueError(f"No valid VIV sequences with seq_len={seq_len}")

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self.height, self.width

    @staticmethod
    def _case_reduced_velocity(path: Path) -> float:
        match = re.search(r"reduced_velocity_(\d+)\.npz$", path.name)
        if not match:
            return 0.0
        return float(int(match.group(1))) / 100.0

    def _read_case_info(self, path: Path) -> Dict[str, float]:
        with np.load(path, allow_pickle=False) as data:
            velocities = data["velocities"]
            if len(velocities.shape) != 4 or velocities.shape[-1] != 2:
                raise ValueError(f"Expected velocities shape (T,Y,X,2) in {path}, got {velocities.shape}")
            time = np.asarray(data["time"])
            label = str(np.asarray(data["label"]).item()) if "label" in data else path.stem
        return {
            "time_steps": int(velocities.shape[0]),
            "native_height": int(velocities.shape[1]),
            "native_width": int(velocities.shape[2]),
            "reduced_velocity": self._case_reduced_velocity(path),
            "dt": float(np.median(np.diff(time))) if len(time) > 1 else 0.0,
            "label": label,
        }

    def _build_index_map(self) -> List[Tuple[int, int]]:
        index_map = []
        for case_idx, info in enumerate(self.case_info):
            max_start = int(info["time_steps"]) - self.seq_len
            for t_start in range(0, max_start + 1, self.sequence_stride):
                index_map.append((case_idx, t_start))
        return index_map

    def _cache_path(self, path: Path) -> Path:
        if self.target_spatial_size is None:
            size_tag = "native"
        else:
            size_tag = f"h{self.height}_w{self.width}"
        return self.cache_dir / size_tag / f"{path.stem}_velocities.npy"

    def _build_case_cache(self, path: Path) -> Path:
        cache_path = self._cache_path(path)
        if cache_path.exists():
            return cache_path

        with np.load(path, allow_pickle=False) as data:
            velocities = np.asarray(data["velocities"], dtype=np.float32)
        frames = np.transpose(velocities, (0, 3, 1, 2))
        if self.target_spatial_size is not None and tuple(frames.shape[-2:]) != self.target_spatial_size:
            chunks = []
            for start in range(0, frames.shape[0], self.cache_chunk_size):
                chunk = torch.from_numpy(frames[start : start + self.cache_chunk_size])
                chunk = F.interpolate(chunk, size=self.target_spatial_size, mode="bilinear", align_corners=False)
                chunks.append(chunk.numpy().astype(np.float32, copy=False))
            frames = np.concatenate(chunks, axis=0)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp_path, frames.astype(np.float32, copy=False))
        os.replace(tmp_path, cache_path)
        return cache_path

    def _load_case_frames(self, case_idx: int):
        path = self.cases[case_idx]
        if self.use_cache:
            return np.load(self._build_case_cache(path), mmap_mode="r")
        with np.load(path, allow_pickle=False) as data:
            frames = np.asarray(data["velocities"], dtype=np.float32)
        frames = np.transpose(frames, (0, 3, 1, 2))
        if self.target_spatial_size is not None and tuple(frames.shape[-2:]) != self.target_spatial_size:
            tensor = torch.from_numpy(frames)
            tensor = F.interpolate(tensor, size=self.target_spatial_size, mode="bilinear", align_corners=False)
            frames = tensor.numpy().astype(np.float32, copy=False)
        return frames

    def _condition(self, case_idx: int) -> torch.Tensor:
        if self.condition_dim == 0:
            return torch.zeros(0, dtype=torch.float32)
        condition = torch.zeros(self.condition_dim, dtype=torch.float32)
        condition[0] = float(self.case_info[case_idx]["reduced_velocity"]) / 15.0
        return condition

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_idx, t_start = self.index_map[idx]
        frames = np.array(self._load_case_frames(case_idx)[t_start : t_start + self.seq_len], dtype=np.float32, copy=True)
        with np.load(self.cases[case_idx], allow_pickle=False) as data:
            cyl_displ = np.asarray(data["cyl_displ"][t_start : t_start + self.seq_len], dtype=np.float32)
            time_values = np.asarray(data["time"][t_start : t_start + self.seq_len], dtype=np.float64)
        return {
            "frames": torch.from_numpy(frames).float(),
            "condition": self._condition(case_idx),
            "case_id": torch.tensor(case_idx, dtype=torch.long),
            "t_start": torch.tensor(t_start, dtype=torch.long),
            "cyl_displ": torch.from_numpy(cyl_displ).float(),
            "time": torch.from_numpy(time_values).double(),
        }


def split_case_ids(num_cases: int, val_split: float, test_split: float, seed: int):
    case_ids = list(range(num_cases))
    rng = random.Random(seed)
    rng.shuffle(case_ids)
    val_count = max(1, int(num_cases * val_split)) if val_split > 0.0 else 0
    test_count = max(1, int(num_cases * test_split)) if test_split > 0.0 else 0
    train_count = num_cases - val_count - test_count
    if train_count <= 0:
        raise ValueError("Not enough cases after train/val/test split.")
    train_ids = case_ids[:train_count]
    val_ids = case_ids[train_count : train_count + val_count]
    test_ids = case_ids[train_count + val_count :]
    return train_ids, val_ids, test_ids


def subset_indices_for_cases(dataset: Dataset, case_ids):
    case_set = set(case_ids)
    return [idx for idx, (case_idx, _) in enumerate(dataset.index_map) if case_idx in case_set]


def create_rssm_pde_dataloaders(config: dict):
    dataset_type = config.get("dataset", "pdebench_h5")
    if dataset_type == "enma_h5":
        from enma_h5_loader import create_enma_h5_rssm_dataloaders

        return create_enma_h5_rssm_dataloaders(config)
    if dataset_type == "cfdbench":
        train_context = int(config.get("train_rollout_context", 10))
        train_steps = int(config.get("train_rollout_steps", 1))
        state_window = max(1, int(config.get("state_window", 1)))
        train_seq_len = int(config.get("train_seq_len") or (state_window + train_context + train_steps - 1))
        eval_seq_len = int(config["seq_len"])
        train_stride = int(config.get("cfdbench_train_sequence_stride") or train_seq_len)
        eval_stride = int(config.get("cfdbench_eval_sequence_stride") or eval_seq_len)
        if config.get("cfdbench_format", "dirs") == "h5":
            data_root = Path(config["data_root"])
            train_path = Path(config.get("cfdbench_train_path") or (data_root / "ns2d_cdb_train.hdf5"))
            test_path = Path(config.get("cfdbench_test_path") or (data_root / "ns2d_cdb_test.hdf5"))
            train_source = RSSMPDECFDBenchH5Dataset(
                data_path=str(train_path),
                seq_len=train_seq_len,
                condition_dim=config.get("condition_dim", 0),
                sequence_stride=train_stride,
                h5_key=config.get("cfdbench_h5_key"),
                max_samples=config.get("cfdbench_train_size"),
            )
            eval_source = RSSMPDECFDBenchH5Dataset(
                data_path=str(train_path),
                seq_len=eval_seq_len,
                condition_dim=config.get("condition_dim", 0),
                sequence_stride=eval_stride,
                h5_key=config.get("cfdbench_h5_key"),
                max_samples=config.get("cfdbench_train_size"),
            )
            test_source = RSSMPDECFDBenchH5Dataset(
                data_path=str(test_path),
                seq_len=eval_seq_len,
                condition_dim=config.get("condition_dim", 0),
                sequence_stride=eval_stride,
                h5_key=config.get("cfdbench_h5_key"),
                max_samples=config.get("cfdbench_test_size"),
            )
            dataset = eval_source
        else:
            train_source = RSSMPDECFDBenchDataset(
                data_root=config["data_root"],
                task=config["cfdbench_task"],
                subset=config["subset"],
                seq_len=train_seq_len,
                condition_dim=config.get("condition_dim", 0),
                auto_extract=config.get("auto_extract", True),
                sequence_stride=train_stride,
            )
            eval_source = RSSMPDECFDBenchDataset(
                data_root=config["data_root"],
                task=config["cfdbench_task"],
                subset=config["subset"],
                seq_len=eval_seq_len,
                condition_dim=config.get("condition_dim", 0),
                auto_extract=False,
                sequence_stride=eval_stride,
            )
            test_source = None
            dataset = eval_source
    elif dataset_type == "pdebench_h5":
        train_context = int(config.get("train_rollout_context", 10))
        train_steps = int(config.get("train_rollout_steps", 1))
        state_window = max(1, int(config.get("state_window", 1)))
        train_seq_len = int(config.get("train_seq_len") or (state_window + train_context + train_steps - 1))
        eval_seq_len = int(config["seq_len"])
        train_stride = int(config.get("pdebench_train_sequence_stride") or train_seq_len)
        eval_stride = int(config.get("pdebench_eval_sequence_stride") or eval_seq_len)
        train_source = RSSMPDEH5Dataset(
            data_path=config["data_root"],
            seq_len=train_seq_len,
            condition_dim=config.get("condition_dim", 0),
            sequence_stride=train_stride,
        )
        eval_source = RSSMPDEH5Dataset(
            data_path=config["data_root"],
            seq_len=eval_seq_len,
            condition_dim=config.get("condition_dim", 0),
            sequence_stride=eval_stride,
        )
        dataset = eval_source
    elif dataset_type == "pdebench_cfd_h5":
        train_context = int(config.get("train_rollout_context", 10))
        train_steps = int(config.get("train_rollout_steps", 1))
        state_window = max(1, int(config.get("state_window", 1)))
        train_seq_len = int(config.get("train_seq_len") or (state_window + train_context + train_steps - 1))
        eval_seq_len = int(config["seq_len"])
        train_stride = int(config.get("pdebench_train_sequence_stride") or train_seq_len)
        eval_stride = int(config.get("pdebench_eval_sequence_stride") or eval_seq_len)
        field_keys = tuple(config.get("pdebench_cfd_field_keys") or RSSMPDEPDEBenchCFDH5Dataset.DEFAULT_FIELD_KEYS)
        train_source = RSSMPDEPDEBenchCFDH5Dataset(
            data_path=config["data_root"],
            seq_len=train_seq_len,
            condition_dim=config.get("condition_dim", 0),
            sequence_stride=train_stride,
            field_keys=field_keys,
        )
        eval_source = RSSMPDEPDEBenchCFDH5Dataset(
            data_path=config["data_root"],
            seq_len=eval_seq_len,
            condition_dim=config.get("condition_dim", 0),
            sequence_stride=eval_stride,
            field_keys=field_keys,
        )
        dataset = eval_source
    elif dataset_type == "fno_ns_mat":
        train_context = int(config.get("train_rollout_context", 10))
        train_steps = int(config.get("train_rollout_steps", 1))
        state_window = max(1, int(config.get("state_window", 1)))
        train_seq_len = int(config.get("train_seq_len") or (state_window + train_context + train_steps - 1))
        eval_seq_len = int(config["seq_len"])
        train_stride = int(config.get("fno_ns_train_sequence_stride") or train_seq_len)
        eval_stride = int(config.get("fno_ns_eval_sequence_stride") or eval_seq_len)
        train_source = RSSMPDEFNONSMatDataset(
            data_path=config["data_root"],
            seq_len=train_seq_len,
            condition_dim=config.get("condition_dim", 0),
            sequence_stride=train_stride,
            field_key=config.get("fno_ns_field_key", "u"),
        )
        eval_source = RSSMPDEFNONSMatDataset(
            data_path=config["data_root"],
            seq_len=eval_seq_len,
            condition_dim=config.get("condition_dim", 0),
            sequence_stride=eval_stride,
            field_key=config.get("fno_ns_field_key", "u"),
        )
        dataset = eval_source
    elif dataset_type == "pi_cvit_burgers":
        train_context = int(config.get("train_rollout_context", 10))
        train_steps = int(config.get("train_rollout_steps", 1))
        state_window = max(1, int(config.get("state_window", 1)))
        train_seq_len = int(config.get("train_seq_len") or (state_window + train_context + train_steps - 1))
        eval_seq_len = int(config["seq_len"])
        train_stride = int(
            config.get("pi_cvit_burgers_train_sequence_stride")
            or config.get("pi_cvit_burgers_sequence_stride")
            or 1
        )
        eval_stride = int(
            config.get("pi_cvit_burgers_eval_sequence_stride")
            or eval_seq_len
        )
        train_source = RSSMPDEPIBurgersH5Dataset(
            data_path=config.get("pi_cvit_burgers_path") or config["data_root"],
            seq_len=train_seq_len,
            condition_dim=config.get("condition_dim", 0),
            sequence_stride=train_stride,
            h5_key=config.get("pi_cvit_burgers_h5_key", "solution"),
        )
        eval_source = RSSMPDEPIBurgersH5Dataset(
            data_path=config.get("pi_cvit_burgers_path") or config["data_root"],
            seq_len=eval_seq_len,
            condition_dim=config.get("condition_dim", 0),
            sequence_stride=eval_stride,
            h5_key=config.get("pi_cvit_burgers_h5_key", "solution"),
        )
        dataset = eval_source
    elif dataset_type == "burgers1d_mat":
        common = {
            "data_path": config.get("burgers1d_path") or config["data_root"],
            "condition_dim": config.get("condition_dim", 0),
            "time_stride": int(config.get("burgers1d_time_stride", 10)),
            "spatial_stride": int(config.get("burgers1d_spatial_stride", 4)),
            "sequence_start_stride": config.get("burgers1d_sequence_start_stride"),
            "input_key": config.get("burgers1d_input_key", "input"),
            "output_key": config.get("burgers1d_output_key", "output"),
        }
        train_source = RSSMPDEBurgers1DMatDataset(
            seq_len=int(config.get("train_seq_len") or config["seq_len"]),
            **common,
        )
        eval_source = RSSMPDEBurgers1DMatDataset(
            seq_len=int(config["seq_len"]),
            **common,
        )
        dataset = eval_source
    elif dataset_type == "piv_re3900":
        dataset = RSSMPDEPIVCylinderDataset(
            data_root=config["data_root"],
            seq_len=config["seq_len"],
            condition_dim=config.get("condition_dim", 0),
            case_len=config.get("piv_case_len", 128),
            sequence_stride=config.get("piv_sequence_stride", 1),
            spatial_size=tuple(config["piv_spatial_size"]) if config.get("piv_spatial_size") else None,
            velocity_scale=config.get("piv_velocity_scale", 20.0),
            cache_dir=config.get("piv_cache_dir"),
            use_cache=config.get("piv_use_cache", True),
        )
    elif dataset_type == "viv_piv":
        dataset = RSSMPDEVIVPIVDataset(
            data_root=config["data_root"],
            seq_len=config["seq_len"],
            condition_dim=config.get("condition_dim", 0),
            sequence_stride=config.get("viv_sequence_stride", 1),
            spatial_size=tuple(config["viv_spatial_size"]) if config.get("viv_spatial_size") else None,
            cache_dir=config.get("viv_cache_dir"),
            use_cache=config.get("viv_use_cache", True),
            cache_chunk_size=config.get("viv_cache_chunk_size", 64),
        )
    else:
        raise ValueError(f"Unsupported RSSM-PDE dataset type: {dataset_type}")
    if dataset_type == "cfdbench" and config.get("cfdbench_format", "dirs") == "h5":
        train_ids, val_ids, _ = split_case_ids(
            num_cases=len(eval_source.cases),
            val_split=config["val_split"],
            test_split=0.0,
            seed=config["seed"],
        )
        test_ids = list(range(len(test_source.cases)))
        train_dataset = Subset(train_source, subset_indices_for_cases(train_source, train_ids))
        val_dataset = Subset(eval_source, subset_indices_for_cases(eval_source, val_ids))
        test_dataset = Subset(test_source, subset_indices_for_cases(test_source, test_ids))
    elif dataset_type in {"pi_cvit_burgers", "burgers1d_mat", "fno_ns_mat"}:
        train_ids, val_ids, test_ids = split_case_ids(
            num_cases=len(eval_source.cases),
            val_split=config["val_split"],
            test_split=config["test_split"],
            seed=config["seed"],
        )
        train_dataset = Subset(train_source, subset_indices_for_cases(train_source, train_ids))
        val_dataset = Subset(eval_source, subset_indices_for_cases(eval_source, val_ids))
        test_dataset = Subset(eval_source, subset_indices_for_cases(eval_source, test_ids))
    else:
        train_ids, val_ids, test_ids = split_case_ids(
            num_cases=len(dataset.cases),
            val_split=config["val_split"],
            test_split=config["test_split"],
            seed=config["seed"],
        )
    if dataset_type == "cfdbench" and config.get("cfdbench_format", "dirs") != "h5":
        train_dataset = Subset(train_source, subset_indices_for_cases(train_source, train_ids))
        val_dataset = Subset(eval_source, subset_indices_for_cases(eval_source, val_ids))
        test_dataset = Subset(eval_source, subset_indices_for_cases(eval_source, test_ids))
    elif dataset_type in {"pdebench_h5", "pdebench_cfd_h5"}:
        train_dataset = Subset(train_source, subset_indices_for_cases(train_source, train_ids))
        val_dataset = Subset(eval_source, subset_indices_for_cases(eval_source, val_ids))
        test_dataset = Subset(eval_source, subset_indices_for_cases(eval_source, test_ids))
    elif dataset_type not in {"cfdbench", "pi_cvit_burgers", "burgers1d_mat", "fno_ns_mat"}:
        train_dataset = Subset(dataset, subset_indices_for_cases(dataset, train_ids))
        val_dataset = Subset(dataset, subset_indices_for_cases(dataset, val_ids))
        test_dataset = Subset(dataset, subset_indices_for_cases(dataset, test_ids))

    normalization_stats = None
    if config.get("normalize", False):
        cache_path = config.get("normalization_cache_path")
        if cache_path and Path(cache_path).is_file():
            normalization_stats = load_normalization_stats(cache_path)
            if int(normalization_stats["mean"].numel()) != int(dataset.channels):
                raise ValueError(
                    f"Normalization cache {cache_path} has "
                    f"{normalization_stats['mean'].numel()} channels; expected {dataset.channels}."
                )
            print(f"[normalization] loaded cached stats: {cache_path}")
        else:
            normalization_stats = compute_sequence_normalization_stats(
                train_dataset,
                max_samples=config.get("normalization_max_samples"),
            )
            if cache_path:
                save_normalization_stats(cache_path, normalization_stats)
                print(f"[normalization] saved stats cache: {cache_path}")
        train_dataset = NormalizedSequenceDataset(train_dataset, normalization_stats)
        val_dataset = NormalizedSequenceDataset(val_dataset, normalization_stats)
        test_dataset = NormalizedSequenceDataset(test_dataset, normalization_stats)

    loader_kwargs = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": config["pin_memory"],
    }
    loaders = (
        DataLoader(train_dataset, shuffle=True, **loader_kwargs),
        DataLoader(val_dataset, shuffle=False, **loader_kwargs),
        DataLoader(test_dataset, shuffle=False, **loader_kwargs),
    )
    summary = {
        "dataset": dataset_type,
        "data_root": str(config["data_root"]),
        "cfdbench_task": config.get("cfdbench_task"),
        "subset": config.get("subset"),
        "cfdbench_format": config.get("cfdbench_format"),
        "cfdbench_train_path": str(getattr(train_source, "data_path", "")) if dataset_type == "cfdbench" else None,
        "cfdbench_test_path": str(getattr(test_source, "data_path", "")) if dataset_type == "cfdbench" and config.get("cfdbench_format", "dirs") == "h5" else None,
        "pi_cvit_burgers_path": str(getattr(dataset, "data_path", "")) if dataset_type == "pi_cvit_burgers" else None,
        "burgers1d_path": str(getattr(dataset, "data_path", "")) if dataset_type == "burgers1d_mat" else None,
        "burgers1d_time_stride": getattr(dataset, "time_stride", None),
        "burgers1d_spatial_stride": getattr(dataset, "spatial_stride", None),
        "burgers1d_native_dt": getattr(dataset, "native_dt", None),
        "burgers1d_viscosity": getattr(dataset, "viscosity", None),
        "fno_ns_path": str(getattr(dataset, "data_path", "")) if dataset_type == "fno_ns_mat" else None,
        "pdebench_cfd_field_keys": list(getattr(dataset, "field_keys", ())),
        "h5_key": getattr(dataset, "h5_key", None),
        "h5_layout": getattr(dataset, "layout", None),
        "num_cases": len(dataset.cases),
        "num_samples": len(dataset),
        "seq_len": dataset.seq_len,
        "train_seq_len": getattr(train_source, "seq_len", dataset.seq_len) if dataset_type in {"cfdbench", "pi_cvit_burgers", "burgers1d_mat", "pdebench_h5", "pdebench_cfd_h5", "fno_ns_mat"} else dataset.seq_len,
        "eval_seq_len": dataset.seq_len,
        "train_sequence_stride": getattr(train_source, "sequence_stride", getattr(dataset, "sequence_stride", None)) if dataset_type in {"cfdbench", "pi_cvit_burgers", "burgers1d_mat", "pdebench_h5", "pdebench_cfd_h5", "fno_ns_mat"} else getattr(dataset, "sequence_stride", None),
        "eval_sequence_stride": getattr(dataset, "sequence_stride", None),
        "channels": dataset.channels,
        "pred_channels": getattr(dataset, "pred_channels", dataset.channels),
        "spatial_size": list(dataset.spatial_size),
        "condition_dim": dataset.condition_dim,
        "condition_names": getattr(dataset, "condition_names", []),
        "condition_map_channels": 0,
        "native_spatial_size": list(getattr(dataset, "native_spatial_size", dataset.spatial_size)),
        "piv_case_len": getattr(dataset, "case_len", None),
        "piv_sequence_stride": getattr(dataset, "sequence_stride", None),
        "piv_velocity_scale": getattr(dataset, "velocity_scale", None),
        "viv_case_labels": [info.get("label") for info in getattr(dataset, "case_info", [])],
        "viv_reduced_velocities": [info.get("reduced_velocity") for info in getattr(dataset, "case_info", [])],
        "viv_dt": [info.get("dt") for info in getattr(dataset, "case_info", [])],
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "train_case_count": len(train_ids),
        "val_case_count": len(val_ids),
        "test_case_count": len(test_ids),
        "split_strategy": (
            "fixed_hdf5_train_val_test"
            if dataset_type == "cfdbench" and config.get("cfdbench_format", "dirs") == "h5"
            else ("case_level_non_overlapping_sequences" if dataset_type == "cfdbench" else "case_level")
        ),
        "normalization": normalization_summary(normalization_stats),
    }
    return loaders, summary
