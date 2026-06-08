# lstd_core/config.py

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LSTDModelConfig:
    """Official Exchange pred_len=1 LSTD configuration."""

    seq_len: int = 60
    pred_len: int = 1
    enc_in: int = 9
    mode: str = "time"

    hidden_dim: int = 448
    hidden_layers: int = 1
    dropout: float = 0.0
    activation: str = "gelu"
    depth: int = 10
    lags: int = 1
    tau: float = 0.7

    zd_kl_weight: float = 0.001
    zc_kl_weight: float = 0.001
    L1_weight: float = 0.001
    L2_weight: float = 0.001

    def __post_init__(self) -> None:
        if self.pred_len != 1:
            raise ValueError("This integration is intentionally restricted to pred_len=1.")
        if self.mode != "time":
            raise ValueError("This integration is intentionally restricted to mode='time'.")
        if self.seq_len < 2:
            raise ValueError("seq_len must be at least 2.")
        if self.enc_in < 1:
            raise ValueError("enc_in must be positive.")
