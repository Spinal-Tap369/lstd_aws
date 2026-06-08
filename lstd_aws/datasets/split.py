from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class ChronologicalSplitConfig:
    train_ratio: float = 0.20
    val_ratio: float = 0.05
    test_ratio: float = 0.75
    context_bars: int = 60
    test_warmup_bars: Optional[int] = None

    def validate(self) -> None:
        ratios = (self.train_ratio, self.val_ratio, self.test_ratio)
        if any(ratio < 0 for ratio in ratios):
            raise ValueError("train_ratio, val_ratio, and test_ratio must be non-negative.")
        if abs(sum(ratios) - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
        if self.train_ratio <= 0:
            raise ValueError("train_ratio must be positive.")
        if self.val_ratio <= 0:
            raise ValueError("val_ratio must be positive.")
        if self.context_bars < 0 or self.resolved_test_context_bars() < 0:
            raise ValueError("Context bars must be non-negative.")

    def resolved_test_context_bars(self) -> int:
        if self.test_warmup_bars is not None:
            return int(self.test_warmup_bars)
        return int(self.context_bars)


@dataclass(frozen=True)
class RawSplitResult:
    train_raw: pd.DataFrame
    val_raw: pd.DataFrame
    test_raw: pd.DataFrame
    val_raw_with_context: pd.DataFrame
    test_raw_with_context: pd.DataFrame
    val_effective_start_open_time: Optional[int]
    test_effective_start_open_time: Optional[int]

    @property
    def test_raw_with_warmup(self) -> pd.DataFrame:
        return self.test_raw_with_context


def split_raw_for_train_test(raw_df: pd.DataFrame, cfg: ChronologicalSplitConfig) -> RawSplitResult:
    cfg.validate()
    if "open_time" not in raw_df.columns:
        raise ValueError("Raw dataframe must contain 'open_time'.")

    ordered = (
        raw_df.drop_duplicates(subset=["open_time"], keep="last")
        .sort_values("open_time")
        .reset_index(drop=True)
    )
    n_rows = len(ordered)
    n_train = int(n_rows * cfg.train_ratio)
    n_val = int(n_rows * cfg.val_ratio)
    test_start = n_train + n_val

    train_raw = ordered.iloc[:n_train].copy()
    val_raw = ordered.iloc[n_train:test_start].copy()
    test_raw = ordered.iloc[test_start:].copy()

    val_context_start = max(0, n_train - int(cfg.context_bars))
    test_context_start = max(0, test_start - cfg.resolved_test_context_bars())

    return RawSplitResult(
        train_raw=train_raw,
        val_raw=val_raw,
        test_raw=test_raw,
        val_raw_with_context=ordered.iloc[val_context_start:test_start].copy(),
        test_raw_with_context=ordered.iloc[test_context_start:].copy(),
        val_effective_start_open_time=_first_open_time(val_raw),
        test_effective_start_open_time=_first_open_time(test_raw),
    )


def _first_open_time(df: pd.DataFrame) -> Optional[int]:
    if df.empty:
        return None
    return int(df.iloc[0]["open_time"])


__all__ = [
    "ChronologicalSplitConfig",
    "RawSplitResult",
    "split_raw_for_train_test",
]
