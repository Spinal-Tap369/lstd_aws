from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Literal, Optional

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from .scalers import StandardScalerNumpy
from .schema import BINANCE_MODEL_COLUMNS, TARGET_COLUMN, normalize_binance_frame, resolve_model_columns


SplitFlag = Literal["train", "val", "test"]
FeatureMode = Literal["M"]


class LSTDDataset(Dataset):
    """Supervised raw-Binance windows for the locked LSTD pred_len=1 setup."""

    def __init__(
        self,
        root_path: str,
        data_path: str,
        flag: SplitFlag = "train",
        delay_fb: bool = False,
        size: Optional[Sequence[int]] = None,
        features: FeatureMode = "M",
        target: str = TARGET_COLUMN,
        scale: bool = True,
        inverse: bool = False,
        timeenc: int = 0,
        freq: str = "1min",
        cols: Optional[list[str]] = None,
        train_ratio: float = 0.20,
        val_ratio: float = 0.05,
        test_ratio: float = 0.75,
        scaler: Optional[StandardScalerNumpy] = None,
        validate_contiguity: bool = True,
    ) -> None:
        del timeenc
        self.seq_len, self.label_len, self.pred_len = _resolve_size(size)
        _validate_locked_contract(self.seq_len, self.label_len, self.pred_len, features)
        _validate_split_ratios(train_ratio, val_ratio, test_ratio)
        if flag not in {"train", "val", "test"}:
            raise ValueError("flag must be one of: train, val, test")

        self.flag = flag
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]
        self.features = features
        self.target = target
        self.scale = bool(scale)
        self.inverse = bool(inverse)
        self.freq = freq
        self.delay_fb = bool(delay_fb)
        self.root_path = root_path
        self.data_path = data_path
        self.train_ratio = float(train_ratio)
        self.val_ratio = float(val_ratio)
        self.test_ratio = float(test_ratio)
        self.model_columns = resolve_model_columns(cols, target=target)
        self.target_index = self.model_columns.index(target)

        self.scaler = scaler if scaler is not None else StandardScalerNumpy()
        self.data_x = np.empty((0, len(self.model_columns)), dtype=np.float32)
        self.data_y = np.empty((0, len(self.model_columns)), dtype=np.float32)
        self.data_stamp = np.empty((0, 0), dtype=np.float32)
        self.open_times = np.empty((0,), dtype=np.int64)
        self.target_open_times = np.empty((0,), dtype=np.int64)
        self.valid_indices: list[int] = []

        raw_df = pd.read_csv(os.path.join(root_path, data_path))
        normalized = normalize_binance_frame(
            raw_df,
            model_columns=self.model_columns,
            target=target,
            validate_contiguity=validate_contiguity,
            interval=freq,
        )
        self._read_data(normalized, scaler_was_provided=scaler is not None)

    def _read_data(self, normalized: pd.DataFrame, *, scaler_was_provided: bool) -> None:
        n_rows = len(normalized)
        n_train = int(n_rows * self.train_ratio)
        n_val = int(n_rows * self.val_ratio)
        split_start, split_end = _split_bounds(self.flag, n_rows, n_train, n_val)
        source_start = 0 if self.flag == "train" else max(0, split_start - self.seq_len)

        if n_train <= self.seq_len:
            raise ValueError("Training split must contain more rows than seq_len.")
        if split_end <= split_start:
            raise ValueError(f"Split '{self.flag}' contains no rows.")

        all_values = normalized[self.model_columns].to_numpy(dtype=np.float32, copy=True)
        train_values = all_values[:n_train]

        if self.scale:
            if not scaler_was_provided:
                self.scaler.fit(train_values)
            scaled_values = self.scaler.transform(all_values)
        else:
            scaled_values = all_values

        self.data_x = np.asarray(scaled_values[source_start:split_end], dtype=np.float32)
        target_values = all_values if self.inverse else scaled_values
        self.data_y = np.asarray(target_values[source_start:split_end], dtype=np.float32)
        self.open_times = normalized["open_time"].iloc[source_start:split_end].to_numpy(dtype=np.int64, copy=True)
        self.data_stamp = np.empty((len(self.data_x), 0), dtype=np.float32)

        effective_start = split_start - source_start
        effective_end = split_end - source_start
        max_start = len(self.data_x) - self.seq_len - self.pred_len + 1
        for s_begin in range(max(0, max_start)):
            target_start = s_begin + self.seq_len
            target_end = target_start + self.pred_len
            if target_start >= effective_start and target_end <= effective_end:
                self.valid_indices.append(s_begin)

        self.target_open_times = np.asarray(
            [self.open_times[index + self.seq_len] for index in self.valid_indices],
            dtype=np.int64,
        )
        if not self.valid_indices:
            raise ValueError(
                f"Split '{self.flag}' does not contain a complete seq_len={self.seq_len}, pred_len=1 window."
            )

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_begin = self.valid_indices[index]
        s_end = s_begin + self.seq_len
        y_begin = s_end
        y_end = y_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[y_begin:y_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[y_begin:y_end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return self.scaler.inverse_transform(data)


class LSTDInferenceDataset(Dataset):
    """Rolling model inputs that can only use a scaler fitted during training."""

    def __init__(
        self,
        raw_df: pd.DataFrame,
        scaler: StandardScalerNumpy,
        *,
        seq_len: int = 60,
        model_columns: Optional[Sequence[str]] = None,
        target: str = TARGET_COLUMN,
        scale: bool = True,
        freq: str = "1min",
        validate_contiguity: bool = True,
    ) -> None:
        if seq_len != 60:
            raise ValueError("The locked official LSTD profile requires seq_len=60.")

        self.seq_len = int(seq_len)
        self.model_columns = resolve_model_columns(model_columns, target=target)
        self.target = target
        self.target_index = self.model_columns.index(target)
        self.scaler = scaler
        self.scale = bool(scale)

        normalized = normalize_binance_frame(
            raw_df,
            model_columns=self.model_columns,
            target=target,
            validate_contiguity=validate_contiguity,
            interval=freq,
        )
        values = normalized[self.model_columns].to_numpy(dtype=np.float32, copy=True)
        self.data_x = np.asarray(self.scaler.transform(values) if self.scale else values, dtype=np.float32)
        self.open_times = normalized["open_time"].to_numpy(dtype=np.int64, copy=True)
        self.dates = normalized["date"].astype(str).tolist()

        if len(self.data_x) < self.seq_len:
            raise ValueError(f"Inference data must contain at least {self.seq_len} rows.")

    def __len__(self) -> int:
        return len(self.data_x) - self.seq_len + 1

    def __getitem__(self, index: int) -> np.ndarray:
        if index < 0:
            index = len(self) + index
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return self.data_x[index:index + self.seq_len]

    def latest_input(self) -> np.ndarray:
        return self.data_x[-self.seq_len:]


def _resolve_size(size: Optional[Sequence[int]]) -> tuple[int, int, int]:
    if size is None:
        return 60, 0, 1
    if len(size) != 3:
        raise ValueError("size must contain exactly [seq_len, label_len, pred_len].")
    return int(size[0]), int(size[1]), int(size[2])


def _validate_locked_contract(seq_len: int, label_len: int, pred_len: int, features: str) -> None:
    if seq_len != 60:
        raise ValueError("The locked official LSTD profile requires seq_len=60.")
    if label_len != 0:
        raise ValueError("The locked official LSTD profile requires label_len=0.")
    if pred_len != 1:
        raise ValueError("The locked official LSTD profile requires pred_len=1.")
    if features != "M":
        raise ValueError("The locked official LSTD profile requires features='M'.")


def _validate_split_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    if any(ratio < 0 for ratio in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("Split ratios must be non-negative.")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")


def _split_bounds(flag: SplitFlag, n_rows: int, n_train: int, n_val: int) -> tuple[int, int]:
    if flag == "train":
        return 0, n_train
    if flag == "val":
        return n_train, n_train + n_val
    return n_train + n_val, n_rows


__all__ = [
    "BINANCE_MODEL_COLUMNS",
    "FeatureMode",
    "LSTDDataset",
    "LSTDInferenceDataset",
    "SplitFlag",
]
