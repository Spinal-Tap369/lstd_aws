from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - keeps pure-numpy metric imports cheap.
    torch = None  # type: ignore[assignment]

from datasets.scalers import StandardScalerNumpy


def regression_metrics(y_pred: np.ndarray, y_true: np.ndarray, eps: float = 1e-8) -> Dict[str, float]:
    """
    y_pred, y_true: same shape, e.g. [N, pred_len, C] or [N, D].
    """
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)

    if yp.shape != yt.shape:
        raise ValueError(f"Shape mismatch: y_pred={yp.shape}, y_true={yt.shape}")

    err = yp - yt
    abs_err = np.abs(err)

    mse = float(np.mean(err ** 2))
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(mse))

    denom = np.where(np.abs(yt) < eps, eps, np.abs(yt))
    mape = float(np.mean(abs_err / denom))
    mspe = float(np.mean((err / denom) ** 2))

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mape": mape,
        "mspe": mspe,
    }


class RunningAverages:
    """Weighted running averages for tqdm postfixes and epoch summaries."""

    def __init__(self) -> None:
        self._totals: dict[str, float] = {}
        self._weights: dict[str, float] = {}

    def update(self, metrics: Mapping[str, Any], *, weight: float = 1.0) -> None:
        w = float(weight)
        if w <= 0:
            return
        for key, value in metrics.items():
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(numeric):
                continue
            self._totals[key] = self._totals.get(key, 0.0) + numeric * w
            self._weights[key] = self._weights.get(key, 0.0) + w

    def mean(self, key: str, default: Optional[float] = None) -> Optional[float]:
        weight = self._weights.get(key, 0.0)
        if weight <= 0:
            return default
        return self._totals[key] / weight

    def as_dict(self) -> dict[str, float]:
        return {
            key: total / self._weights[key]
            for key, total in self._totals.items()
            if self._weights.get(key, 0.0) > 0
        }


def lstd_batch_metrics(
    *,
    pred_flat: Any,
    true_flat: Any,
    x_rec: Any,
    batch_x: Any,
    other_loss: Any,
    scaler: Optional[StandardScalerNumpy],
    pred_len: int,
    enc_in: int,
    target_index: int,
    total_loss: Any = None,
) -> dict[str, float]:
    """Scaled objective metrics plus inverse-scaled value-space diagnostics."""

    pred_seq = _to_numpy(pred_flat).reshape(-1, int(pred_len), int(enc_in))
    true_seq = _to_numpy(true_flat).reshape(-1, int(pred_len), int(enc_in))
    x_rec_np = _to_numpy(x_rec)
    batch_x_np = _to_numpy(batch_x)

    scaled_pred = _mse_mae(pred_seq, true_seq)
    scaled_rec = _mse_mae(x_rec_np, batch_x_np)
    out: dict[str, float] = {
        "scaled_pred_mse": scaled_pred["mse"],
        "scaled_pred_mae": scaled_pred["mae"],
        "scaled_rec_mse": scaled_rec["mse"],
        "scaled_rec_mae": scaled_rec["mae"],
        "scaled_close_mae": float(np.mean(np.abs(pred_seq[..., target_index] - true_seq[..., target_index]))),
        "scaled_close_bias": float(np.mean(pred_seq[..., target_index] - true_seq[..., target_index])),
        "other_loss": _scalar(other_loss),
    }
    out["total_loss"] = _scalar(total_loss) if total_loss is not None else (
        out["scaled_pred_mse"] + out["scaled_rec_mse"] + out["other_loss"]
    )

    if scaler is not None:
        pred_raw = scaler.inverse_transform(pred_seq)
        true_raw = scaler.inverse_transform(true_seq)
        rec_raw = scaler.inverse_transform(x_rec_np)
        x_raw = scaler.inverse_transform(batch_x_np)

        raw_pred = _mse_mae(pred_raw, true_raw)
        raw_rec = _mse_mae(rec_raw, x_raw)
        close_err = pred_raw[..., target_index] - true_raw[..., target_index]
        out.update(
            {
                "raw_pred_mse": raw_pred["mse"],
                "raw_pred_mae": raw_pred["mae"],
                "raw_rec_mse": raw_rec["mse"],
                "raw_rec_mae": raw_rec["mae"],
                "raw_close_mae": float(np.mean(np.abs(close_err))),
                "raw_close_bias": float(np.mean(close_err)),
            }
        )

    return out


def inverse_scale_lstd(
    values: Any,
    scaler: StandardScalerNumpy,
    *,
    pred_len: Optional[int] = None,
    enc_in: Optional[int] = None,
) -> np.ndarray:
    arr = _to_numpy(values)
    if pred_len is not None and enc_in is not None and arr.ndim == 2 and arr.shape[-1] == pred_len * enc_in:
        arr = arr.reshape(-1, int(pred_len), int(enc_in))
    return scaler.inverse_transform(arr)


def progress_postfix(metrics: Mapping[str, Any], keys: Mapping[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for source_key, display_key in keys.items():
        value = metrics.get(source_key)
        if value is None:
            continue
        try:
            out[display_key] = _format_float(float(value))
        except (TypeError, ValueError):
            out[display_key] = str(value)
    return out


def _mse_mae(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    err = np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)
    return {
        "mse": float(np.mean(err ** 2)),
        "mae": float(np.mean(np.abs(err))),
    }


def _to_numpy(value: Any) -> np.ndarray:
    if torch is not None and torch.is_tensor(value):
        return value.detach().cpu().float().numpy()
    return np.asarray(value, dtype=np.float32)


def _scalar(value: Any) -> float:
    if value is None:
        return 0.0
    if torch is not None and torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(np.asarray(value).reshape(()))


def _format_float(value: float) -> str:
    abs_value = abs(value)
    if abs_value != 0.0 and (abs_value >= 100000 or abs_value < 0.001):
        return f"{value:.2e}"
    if abs_value >= 1000:
        return f"{value:.2f}"
    return f"{value:.5f}"
