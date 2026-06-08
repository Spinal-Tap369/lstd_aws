from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .utils import interval_to_millis


BINANCE_MODEL_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
    "close",
)
TARGET_COLUMN = "close"

_INTERVAL_ALIASES = {
    "1min": "1m",
    "3min": "3m",
    "5min": "5m",
    "15min": "15m",
    "30min": "30m",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
    "6h": "6h",
    "8h": "8h",
    "12h": "12h",
    "1d": "1d",
}


def resolve_model_columns(
    columns: Sequence[str] | None = None,
    *,
    target: str = TARGET_COLUMN,
) -> list[str]:
    resolved = list(BINANCE_MODEL_COLUMNS if columns is None else columns)
    if not resolved:
        raise ValueError("At least one model column is required.")
    if len(set(resolved)) != len(resolved):
        raise ValueError("Model columns must be unique.")
    if target not in resolved:
        raise ValueError(f"Target '{target}' must be present in model columns.")

    resolved.remove(target)
    resolved.append(target)
    return resolved


def normalize_binance_frame(
    raw_df: pd.DataFrame,
    *,
    model_columns: Sequence[str] | None = None,
    target: str = TARGET_COLUMN,
    validate_contiguity: bool = True,
    interval: str = "1m",
) -> pd.DataFrame:
    columns = resolve_model_columns(model_columns, target=target)
    required = ["open_time", *columns]
    missing = [column for column in required if column not in raw_df.columns]
    if missing:
        raise ValueError(f"Raw Binance dataframe is missing required columns: {missing}")

    out = raw_df[required].copy()
    out["open_time"] = pd.to_numeric(out["open_time"], errors="coerce")
    if out["open_time"].isna().any():
        raise ValueError("Column 'open_time' contains invalid values.")

    for column in columns:
        out[column] = pd.to_numeric(out[column], errors="coerce")

    invalid_columns = [
        column
        for column in columns
        if out[column].isna().any() or not np.isfinite(out[column].to_numpy(dtype=np.float64)).all()
    ]
    if invalid_columns:
        raise ValueError(f"Model columns contain missing or non-finite values: {invalid_columns}")

    out["open_time"] = out["open_time"].astype(np.int64)
    out = (
        out.drop_duplicates(subset=["open_time"], keep="last")
        .sort_values("open_time")
        .reset_index(drop=True)
    )

    if validate_contiguity and len(out) > 1:
        normalized_interval = _INTERVAL_ALIASES.get(interval.lower(), interval.lower())
        expected_step = interval_to_millis(normalized_interval)
        diffs = out["open_time"].diff().dropna().to_numpy(dtype=np.int64)
        bad_steps = np.flatnonzero(diffs != expected_step)
        if len(bad_steps) > 0:
            first_bad = int(bad_steps[0] + 1)
            previous_open = int(out.iloc[first_bad - 1]["open_time"])
            current_open = int(out.iloc[first_bad]["open_time"])
            raise ValueError(
                "Raw Binance candles are not contiguous: "
                f"expected {expected_step} ms between {previous_open} and {current_open}."
            )

    out.insert(
        1,
        "date",
        pd.to_datetime(out["open_time"], unit="ms", utc=True),
    )
    return out[["open_time", "date", *columns]]


__all__ = [
    "BINANCE_MODEL_COLUMNS",
    "TARGET_COLUMN",
    "normalize_binance_frame",
    "resolve_model_columns",
]
