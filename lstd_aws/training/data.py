from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd
from torch.utils.data import DataLoader

from datasets.lstd_dataset import LSTDDataset
from datasets.scalers import StandardScalerNumpy
from datasets.schema import BINANCE_MODEL_COLUMNS
from datasets.split import ChronologicalSplitConfig

from .config import FitTrainConfig


@dataclass
class TrainValLoaderBundle:
    train_dataset: LSTDDataset
    train_loader: DataLoader
    val_dataset: LSTDDataset
    val_loader: DataLoader
    enc_in: int
    target_index: int
    model_columns: list[str]
    target_column: str
    input_scaler: StandardScalerNumpy
    initial_live_state: dict[str, Any]
    artifact_last_completed_open_time: Optional[int]
    artifact_last_completed_date: Optional[str]
    train_raw_last_open_time: Optional[int]
    split_config: ChronologicalSplitConfig


def build_train_val_loaders(
    cfg: FitTrainConfig,
    split_config: Optional[ChronologicalSplitConfig] = None,
) -> TrainValLoaderBundle:
    cfg.validate()
    resolved_split = split_config or ChronologicalSplitConfig()
    resolved_split.validate()
    dataset_kwargs = {
        "root_path": cfg.root_path,
        "data_path": cfg.data_path,
        "size": [cfg.windows.seq_len, cfg.windows.label_len, cfg.windows.pred_len],
        "features": cfg.windows.features,
        "target": cfg.windows.target,
        "scale": cfg.windows.scale,
        "freq": cfg.windows.freq,
        "cols": list(BINANCE_MODEL_COLUMNS),
        "train_ratio": resolved_split.train_ratio,
        "val_ratio": resolved_split.val_ratio,
        "test_ratio": resolved_split.test_ratio,
        "validate_contiguity": True,
    }
    train_dataset = LSTDDataset(flag="train", **dataset_kwargs)
    val_dataset = LSTDDataset(flag="val", scaler=train_dataset.scaler, **dataset_kwargs)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.optim.batch_size,
        shuffle=True,
        num_workers=cfg.optim.num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.optim.batch_size,
        shuffle=False,
        num_workers=cfg.optim.num_workers,
        drop_last=False,
    )
    if len(train_loader) <= 0:
        raise RuntimeError("Training loader is empty. Increase the training data range.")
    if len(val_loader) <= 0:
        raise RuntimeError("Validation loader is empty. Increase the validation data range.")

    initial_live_state = _build_initial_live_state(val_dataset, cfg.windows.seq_len)
    train_last_open_time = int(train_dataset.open_times[-1])

    return TrainValLoaderBundle(
        train_dataset=train_dataset,
        train_loader=train_loader,
        val_dataset=val_dataset,
        val_loader=val_loader,
        enc_in=len(BINANCE_MODEL_COLUMNS),
        target_index=len(BINANCE_MODEL_COLUMNS) - 1,
        model_columns=list(BINANCE_MODEL_COLUMNS),
        target_column=cfg.windows.target,
        input_scaler=train_dataset.scaler,
        initial_live_state=initial_live_state,
        artifact_last_completed_open_time=initial_live_state["last_completed_open_time"],
        artifact_last_completed_date=initial_live_state["history_dates"][-1],
        train_raw_last_open_time=train_last_open_time,
        split_config=resolved_split,
    )


def _build_initial_live_state(val_dataset: LSTDDataset, seq_len: int) -> dict[str, Any]:
    history_scaled = val_dataset.data_x[-seq_len:]
    history_open_times = val_dataset.open_times[-seq_len:]
    if len(history_scaled) != seq_len:
        raise RuntimeError("Insufficient validation-boundary history for the initial live state.")

    history_dates = [
        str(pd.to_datetime(int(open_time), unit="ms", utc=True))
        for open_time in history_open_times
    ]
    return {
        "history_scaled_rows": history_scaled.tolist(),
        "history_dates": history_dates,
        "pending_predictions": [],
        "last_completed_open_time": int(history_open_times[-1]),
    }


__all__ = ["TrainValLoaderBundle", "build_train_val_loaders"]
