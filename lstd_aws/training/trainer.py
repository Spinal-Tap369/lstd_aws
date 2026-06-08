from __future__ import annotations

import os
import time
from copy import deepcopy
from dataclasses import asdict
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm.auto import tqdm

from lstd_core.model import LSTDNet
from datasets.split import ChronologicalSplitConfig

from .config import FitTrainConfig
from .data import TrainValLoaderBundle, build_train_val_loaders
from .metrics import RunningAverages, lstd_batch_metrics, progress_postfix
from .s3_artifacts import upload_training_outputs
from .utils import choose_device, ensure_dir, save_json, set_seed, timestamp_tag


class LSTDFitTrainer:
    """Official exp_LSTD training/validation with deployment artifacts."""

    def __init__(
        self,
        cfg: FitTrainConfig,
        split_config: Optional[ChronologicalSplitConfig] = None,
    ):
        self.cfg = deepcopy(cfg)
        self.cfg.validate()
        self.split_config = deepcopy(split_config or ChronologicalSplitConfig())
        self.split_config.validate()

        set_seed(self.cfg.runtime.seed)
        self.device = choose_device(self.cfg.runtime.device)
        self.bundle: TrainValLoaderBundle = build_train_val_loaders(self.cfg, self.split_config)

        self.cfg.model.seq_len = self.cfg.windows.seq_len
        self.cfg.model.pred_len = self.cfg.windows.pred_len
        self.cfg.model.enc_in = self.bundle.enc_in

        self.model = LSTDNet(self.cfg.model, device=self.device)
        self.criterion = nn.MSELoss()
        # The official experiment does not pass its parsed weight_decay argument.
        self.optimizer = AdamW(self.model.parameters(), lr=self.cfg.optim.learning_rate)

        self.use_amp = bool(self.cfg.optim.use_amp) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.run_id = f"{self.cfg.runtime.experiment_name}_{timestamp_tag()}"
        self.ckpt_dir = os.path.join(self.cfg.runtime.checkpoints_dir, self.run_id)
        self.out_dir = os.path.join(self.cfg.runtime.outputs_dir, self.run_id)
        ensure_dir(self.ckpt_dir)
        ensure_dir(self.out_dir)

        self.best_ckpt_path = os.path.join(self.ckpt_dir, "checkpoint.pth")
        self.artifact_bundle_path = os.path.join(self.out_dir, self.cfg.runtime.artifact_bundle_name)
        self.fit_summary_path = os.path.join(self.out_dir, "fit_summary.json")

    def _process_one_batch(
        self,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = batch_x.to(self.device)
        batch_y = batch_y.float()

        if self.use_amp:
            with torch.amp.autocast(device_type="cuda"):
                x_rec, outputs, other_loss = self.model(x, True)
        else:
            x_rec, outputs, other_loss = self.model(x, True)

        true = batch_y[:, -self.cfg.windows.pred_len:, :].to(self.device)
        true_flat = true.reshape(true.shape[0], -1)
        return x_rec.to(self.device).float(), outputs, true_flat, other_loss

    def _batch_metrics(
        self,
        *,
        batch_x: torch.Tensor,
        x_rec: torch.Tensor,
        pred: torch.Tensor,
        true: torch.Tensor,
        other_loss: torch.Tensor,
        total_loss: torch.Tensor,
    ) -> dict[str, float]:
        return lstd_batch_metrics(
            pred_flat=pred,
            true_flat=true,
            x_rec=x_rec,
            batch_x=batch_x,
            other_loss=other_loss,
            total_loss=total_loss,
            scaler=self.bundle.input_scaler,
            pred_len=self.cfg.windows.pred_len,
            enc_in=self.bundle.enc_in,
            target_index=self.bundle.target_index,
        )

    def _train_one_epoch(self, epoch: int) -> dict[str, float]:
        official_losses: list[float] = []
        averages = RunningAverages()
        self.model.train()
        pbar = tqdm(
            self.bundle.train_loader,
            total=len(self.bundle.train_loader),
            desc=f"Epoch {epoch + 1}/{self.cfg.optim.train_epochs} train",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            disable=not self.cfg.runtime.show_progress,
        )

        for batch_x, batch_y, batch_x_mark, batch_y_mark in pbar:
            del batch_x_mark, batch_y_mark
            self.optimizer.zero_grad(set_to_none=True)

            x_rec, pred, true, other_loss = self._process_one_batch(batch_x, batch_y)
            pred_loss = self.criterion(pred, true)
            rec_loss = self.criterion(x_rec, batch_x.to(self.device).float())
            loss = pred_loss + rec_loss + other_loss
            official_losses.append(float(loss.item()))

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
            self.model.store_grad()

            metrics = self._batch_metrics(
                batch_x=batch_x,
                x_rec=x_rec,
                pred=pred,
                true=true,
                other_loss=other_loss,
                total_loss=loss,
            )
            averages.update(metrics, weight=batch_x.shape[0])
            postfix = progress_postfix(
                averages.as_dict(),
                {
                    "total_loss": "total",
                    "scaled_pred_mse": "pred_mse",
                    "scaled_pred_mae": "pred_mae",
                    "scaled_rec_mse": "rec_mse",
                    "scaled_rec_mae": "rec_mae",
                    "other_loss": "other",
                    "raw_pred_mae": "raw_mae",
                    "raw_rec_mae": "raw_rec",
                    "raw_close_mae": "close_mae",
                },
            )
            postfix["lr"] = f"{self.optimizer.param_groups[0]['lr']:.2e}"
            pbar.set_postfix(postfix, refresh=False)

        summary = averages.as_dict()
        summary["official_train_loss"] = float(np.average(official_losses))
        return summary

    def _validate(self, epoch: int) -> dict[str, float]:
        # Matches exp_LSTD.vali: model.eval(), but still model(x, True), and only
        # prediction MSE contributes to the validation score.
        self.model.eval()
        official_losses: list[float] = []
        averages = RunningAverages()
        pbar = tqdm(
            self.bundle.val_loader,
            total=len(self.bundle.val_loader),
            desc=f"Epoch {epoch + 1}/{self.cfg.optim.train_epochs} val",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            disable=not self.cfg.runtime.show_progress,
        )
        with torch.no_grad():
            for batch_x, batch_y, batch_x_mark, batch_y_mark in pbar:
                del batch_x_mark, batch_y_mark
                x_rec, pred, true, other_loss = self._process_one_batch(batch_x, batch_y)
                pred_loss = self.criterion(pred, true)
                rec_loss = self.criterion(x_rec, batch_x.to(self.device).float())
                total_loss = pred_loss + rec_loss + other_loss
                official_losses.append(float(pred_loss.item()))

                metrics = self._batch_metrics(
                    batch_x=batch_x,
                    x_rec=x_rec,
                    pred=pred,
                    true=true,
                    other_loss=other_loss,
                    total_loss=total_loss,
                )
                averages.update(metrics, weight=batch_x.shape[0])
                pbar.set_postfix(
                    progress_postfix(
                        averages.as_dict(),
                        {
                            "scaled_pred_mse": "pred_mse",
                            "scaled_pred_mae": "pred_mae",
                            "scaled_rec_mse": "rec_mse",
                            "scaled_rec_mae": "rec_mae",
                            "other_loss": "other",
                            "raw_pred_mae": "raw_mae",
                            "raw_rec_mae": "raw_rec",
                            "raw_close_mae": "close_mae",
                        },
                    ),
                    refresh=False,
                )

        self.model.train()
        summary = averages.as_dict()
        summary["monitor_loss"] = float(np.average(official_losses))
        return summary

    def _adjust_learning_rate(self, epoch: int) -> None:
        if self.cfg.optim.lradj != "type1":
            return
        learning_rate = self.cfg.optim.learning_rate * (0.5 ** (epoch - 1))
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = learning_rate

    def _capture_training_state(self) -> dict[str, Any]:
        amp_state = self.scaler.state_dict() if self.use_amp else None
        return {
            "model_state_dict": deepcopy(self.model.state_dict()),
            "optimizer_state_dict": deepcopy(self.optimizer.state_dict()),
            "amp_scaler_state_dict": deepcopy(amp_state),
        }

    def _restore_training_state(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if self.use_amp and state.get("amp_scaler_state_dict") is not None:
            self.scaler.load_state_dict(state["amp_scaler_state_dict"])

    def _build_artifact_bundle(
        self,
        best_state: dict[str, Any],
        best_monitor: float,
        history: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "bundle_version": 2,
            "created_at": timestamp_tag(),
            "raw_csv_path": os.path.join(self.cfg.root_path, self.cfg.data_path),
            "window_config": asdict(self.cfg.windows),
            "model_config": asdict(self.cfg.model),
            "optimizer_config": asdict(self.cfg.optim),
            "dataset_split_config": asdict(self.bundle.split_config),
            "model_state_dict": best_state["model_state_dict"],
            "optimizer_state_dict": best_state["optimizer_state_dict"],
            "amp_scaler_state_dict": best_state.get("amp_scaler_state_dict"),
            "input_scaler_state": self.bundle.input_scaler.to_state().__dict__,
            "model_columns": list(self.bundle.model_columns),
            "target_column": self.bundle.target_column,
            "initial_live_state": deepcopy(self.bundle.initial_live_state),
            "artifact_last_completed_open_time": self.bundle.artifact_last_completed_open_time,
            "artifact_last_completed_date": self.bundle.artifact_last_completed_date,
            "train_raw_last_open_time": self.bundle.train_raw_last_open_time,
            "best_monitor": best_monitor,
            "fit_history": history,
        }

    def fit(self) -> dict[str, Any]:
        history: dict[str, Any] = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
            "train_metrics": [],
            "val_metrics": [],
        }

        tqdm.write("\n=== LSTD Official-Style Offline Fit ===")
        tqdm.write(f"Run ID        : {self.run_id}")
        tqdm.write(f"Device        : {self.device}")
        tqdm.write(f"RAW CSV       : {os.path.join(self.cfg.root_path, self.cfg.data_path)}")
        tqdm.write(f"Enc channels  : {self.bundle.enc_in}")
        tqdm.write(f"Train windows : {len(self.bundle.train_dataset)}")
        tqdm.write(f"Val windows   : {len(self.bundle.val_dataset)}")
        tqdm.write(f"Artifact path : {self.artifact_bundle_path}\n")

        best_monitor: Optional[float] = None
        best_state: Optional[dict[str, Any]] = None
        early_stop_counter = 0
        train_steps = len(self.bundle.train_loader)

        epoch_bar = tqdm(
            range(self.cfg.optim.train_epochs),
            total=self.cfg.optim.train_epochs,
            desc="LSTD fit",
            unit="epoch",
            dynamic_ncols=True,
            disable=not self.cfg.runtime.show_progress,
        )
        for epoch in epoch_bar:
            epoch_started = time.time()
            epoch_lr = float(self.optimizer.param_groups[0]["lr"])
            train_metrics = self._train_one_epoch(epoch)
            val_metrics = self._validate(epoch)
            train_loss = train_metrics["official_train_loss"]
            val_loss = val_metrics["monitor_loss"]

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["learning_rate"].append(epoch_lr)
            history["train_metrics"].append(train_metrics)
            history["val_metrics"].append(val_metrics)

            improved = best_monitor is None or val_loss < best_monitor
            if improved:
                previous = float("inf") if best_monitor is None else best_monitor
                best_monitor = val_loss
                best_state = self._capture_training_state()
                torch.save(best_state["model_state_dict"], self.best_ckpt_path)
                early_stop_counter = 0
                checkpoint_status = f"saved {previous:.5g}->{val_loss:.5g}"
            else:
                early_stop_counter += 1
                checkpoint_status = f"no improvement ({early_stop_counter}/{self.cfg.patience})"

            epoch_bar.set_postfix(
                {
                    "train_total": f"{train_loss:.5g}",
                    "val_pred": f"{val_loss:.5g}",
                    "raw_close_mae": f"{val_metrics.get('raw_close_mae', float('nan')):.5g}",
                    "best": f"{best_monitor:.5g}",
                    "lr": f"{epoch_lr:.2e}",
                },
                refresh=True,
            )
            tqdm.write(
                f"Epoch {epoch + 1}/{self.cfg.optim.train_epochs} | steps={train_steps} | "
                f"train total={train_loss:.6g} pred={train_metrics['scaled_pred_mse']:.6g} "
                f"rec={train_metrics['scaled_rec_mse']:.6g} other={train_metrics['other_loss']:.6g} | "
                f"val pred={val_loss:.6g} raw_mae={val_metrics.get('raw_pred_mae', float('nan')):.6g} "
                f"close_mae={val_metrics.get('raw_close_mae', float('nan')):.6g} | "
                f"{checkpoint_status} | {time.time() - epoch_started:.1f}s"
            )

            if not improved:
                if early_stop_counter >= self.cfg.patience:
                    tqdm.write("Early stopping")
                    break

            self._adjust_learning_rate(epoch + 1)

        if best_state is None or best_monitor is None:
            raise RuntimeError("Training completed without producing a best checkpoint.")

        self._restore_training_state(best_state)
        artifact_bundle = self._build_artifact_bundle(best_state, best_monitor, history)
        torch.save(artifact_bundle, self.artifact_bundle_path)

        summary: dict[str, Any] = {
            "run_id": self.run_id,
            "best_checkpoint": self.best_ckpt_path,
            "artifact_bundle_path": self.artifact_bundle_path,
            "bundle_version": artifact_bundle["bundle_version"],
            "best_monitor": best_monitor,
            "device": str(self.device),
            "raw_csv_path": os.path.join(self.cfg.root_path, self.cfg.data_path),
            "enc_in": self.bundle.enc_in,
            "target_index": self.bundle.target_index,
            "history": history,
            "window_config": asdict(self.cfg.windows),
            "model_config": asdict(self.cfg.model),
            "optimizer_config": asdict(self.cfg.optim),
            "dataset_split_config": asdict(self.bundle.split_config),
            "artifact_last_completed_open_time": self.bundle.artifact_last_completed_open_time,
            "artifact_last_completed_date": self.bundle.artifact_last_completed_date,
            "train_raw_last_open_time": self.bundle.train_raw_last_open_time,
            "s3_uploads": {},
        }
        save_json(self.fit_summary_path, summary)

        if self.cfg.s3_artifacts.enabled:
            summary["s3_uploads"] = upload_training_outputs(
                s3_cfg=self.cfg.s3_artifacts,
                experiment_name=self.cfg.runtime.experiment_name,
                run_id=self.run_id,
                artifact_bundle_path=self.artifact_bundle_path,
                best_checkpoint_path=self.best_ckpt_path,
                fit_summary_path=self.fit_summary_path,
            )
            save_json(self.fit_summary_path, summary)

        return summary


__all__ = ["LSTDFitTrainer"]
