from __future__ import annotations

from dataclasses import dataclass, field

from datasets.lstd_dataset import FeatureMode
from lstd_core.config import LSTDModelConfig


@dataclass
class WindowConfig:
    """Locked official Exchange pred_len=1 data profile."""

    seq_len: int = 60
    label_len: int = 0
    pred_len: int = 1

    features: FeatureMode = "M"
    target: str = "close"
    scale: bool = True
    freq: str = "1min"

    def validate(self) -> None:
        if (self.seq_len, self.label_len, self.pred_len) != (60, 0, 1):
            raise ValueError("Official LSTD training is locked to seq_len=60, label_len=0, pred_len=1.")
        if self.features != "M":
            raise ValueError("Official LSTD training is locked to features='M'.")
        if self.target != "close":
            raise ValueError("The Binance LSTD pipeline requires target='close'.")
        if not self.scale:
            raise ValueError("Official LSTD training requires scaled inputs.")


@dataclass
class OptimizerConfig:
    """Official Exchange pred_len=1 optimization profile."""

    train_epochs: int = 6
    batch_size: int = 4
    learning_rate: float = 0.003
    lradj: str = "type1"
    num_workers: int = 0
    use_amp: bool = False

    def validate(self) -> None:
        if self.train_epochs < 1:
            raise ValueError("train_epochs must be positive.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.lradj != "type1":
            raise ValueError("Official LSTD training is locked to lradj='type1'.")


@dataclass
class RuntimeConfig:
    seed: int = 42
    device: str = "auto"
    show_progress: bool = True
    checkpoints_dir: str = "checkpoints"
    outputs_dir: str = "outputs"
    experiment_name: str = "lstd_btc_fit"
    artifact_bundle_name: str = "artifact_bundle.pt"


@dataclass
class S3ArtifactConfig:
    enabled: bool = False
    bucket: str = "my-lstd-data"
    region: str = "eu-central-1"
    prefix: str = "training-artifacts"
    upload_best_checkpoint: bool = True
    upload_fit_summary: bool = True


@dataclass
class FitTrainConfig:
    root_path: str = "data"
    data_path: str = ""

    windows: WindowConfig = field(default_factory=WindowConfig)
    model: LSTDModelConfig = field(default_factory=LSTDModelConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    s3_artifacts: S3ArtifactConfig = field(default_factory=S3ArtifactConfig)
    patience: int = 3

    def validate(self) -> None:
        if not self.data_path:
            raise ValueError("data_path is required.")
        if self.patience < 1:
            raise ValueError("patience must be positive.")
        self.windows.validate()
        self.optim.validate()


__all__ = [
    "FitTrainConfig",
    "OptimizerConfig",
    "RuntimeConfig",
    "S3ArtifactConfig",
    "WindowConfig",
]
