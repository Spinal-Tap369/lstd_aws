from __future__ import annotations

import os
import time
from copy import deepcopy
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm.auto import tqdm

from binanace_history.client import BinanceHistoricalKlinesClient
from datasets.scalers import StandardScalerNumpy
from datasets.schema import BINANCE_MODEL_COLUMNS, normalize_binance_frame
from datasets.utils import interval_to_millis
from lstd_core.config import LSTDModelConfig
from lstd_core.model import LSTDNet
from training.metrics import RunningAverages, lstd_batch_metrics, progress_postfix, regression_metrics
from training.utils import choose_device, ensure_dir, save_json, timestamp_tag

from .config import LiveInferenceConfig
from .state import LiveRuntimeState, PendingPredictionState


class LSTDLiveInferenceService:
    """
    Causal pred_len=1 live inference using the official LSTD online update.

    A forecast is issued from the latest 60 completed candles. When the next
    candle closes, that stored forecast is scored and the revealed candle is
    used once for the official deterministic predict/reconstruct/update step.
    """

    def __init__(self, cfg: LiveInferenceConfig):
        self.cfg = deepcopy(cfg)
        if not self.cfg.artifact_bundle_path:
            raise ValueError("LiveInferenceConfig.artifact_bundle_path is required.")
        if self.cfg.adapt.n_inner != 1:
            raise ValueError("Causal pred_len=1 live inference is locked to n_inner=1.")

        self.device = choose_device(self.cfg.runtime.device)
        self.bundle = torch.load(self.cfg.artifact_bundle_path, map_location="cpu")
        self._validate_artifact_bundle()

        self.window_cfg = dict(self.bundle["window_config"])
        self.model_cfg = LSTDModelConfig(**self.bundle["model_config"])
        self.seq_len = int(self.window_cfg["seq_len"])
        self.label_len = int(self.window_cfg["label_len"])
        self.pred_len = int(self.window_cfg["pred_len"])
        self.features_mode = str(self.window_cfg["features"]).upper()
        self.freq = str(self.window_cfg.get("freq", "1min"))
        self.target_column = str(self.bundle["target_column"])
        self.model_columns = list(self.bundle["model_columns"])
        self.enc_in = len(self.model_columns)
        self.target_index = self.model_columns.index(self.target_column)

        self.input_scaler = StandardScalerNumpy.from_state(self.bundle["input_scaler_state"])
        self.model = LSTDNet(self.model_cfg, device=self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.cfg.adapt.learning_rate,
            weight_decay=self.cfg.adapt.weight_decay,
        )

        self.use_amp = bool(self.cfg.adapt.use_amp) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.live_state = LiveRuntimeState.from_dict(self.bundle["initial_live_state"])
        self._restore_from_bundle_or_snapshot()
        self.model.eval()
        self._set_online_trainable_mode(self.cfg.adapt.mode)

        self.run_id = f"{self.cfg.runtime.run_name}_{timestamp_tag()}"
        self.out_dir = os.path.join(self.cfg.runtime.outputs_dir, self.run_id)
        ensure_dir(self.out_dir)

    @staticmethod
    def _to_float_row(arr: np.ndarray) -> list[float]:
        row = np.asarray(arr, dtype=np.float32).reshape(-1)
        return [float(x) for x in row]

    @staticmethod
    def _to_float_matrix(arr: np.ndarray) -> list[list[float]]:
        mat = np.asarray(arr, dtype=np.float32)
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {mat.shape}.")
        return [[float(x) for x in row] for row in mat]

    def _validate_artifact_bundle(self) -> None:
        required = {
            "bundle_version",
            "window_config",
            "model_config",
            "model_state_dict",
            "input_scaler_state",
            "model_columns",
            "target_column",
            "initial_live_state",
        }
        missing = sorted(required.difference(self.bundle))
        if missing:
            raise ValueError(f"Artifact bundle is missing required v2 fields: {missing}.")
        if int(self.bundle["bundle_version"]) != 2:
            raise ValueError("Live inference requires an artifact bundle with bundle_version=2.")

        window = dict(self.bundle["window_config"])
        actual_contract = (
            int(window.get("seq_len", -1)),
            int(window.get("label_len", -1)),
            int(window.get("pred_len", -1)),
            str(window.get("features", "")).upper(),
            bool(window.get("scale", False)),
        )
        if actual_contract != (60, 0, 1, "M", True):
            raise ValueError(
                "Live inference requires seq_len=60, label_len=0, pred_len=1, features='M', scale=True."
            )
        if list(self.bundle["model_columns"]) != list(BINANCE_MODEL_COLUMNS):
            raise ValueError("Artifact model_columns do not match the locked Binance feature order.")
        if str(self.bundle["target_column"]) != "close":
            raise ValueError("Artifact target_column must be 'close'.")

    def _restore_from_bundle_or_snapshot(self) -> None:
        if self.cfg.resume_state_path:
            snapshot = torch.load(self.cfg.resume_state_path, map_location="cpu")
            self.model.load_state_dict(snapshot["model_state_dict"])
            self.optimizer.load_state_dict(snapshot["optimizer_state_dict"])
            if self.use_amp and snapshot.get("amp_scaler_state_dict") is not None:
                self.scaler.load_state_dict(snapshot["amp_scaler_state_dict"])
            self.live_state = LiveRuntimeState.from_dict(snapshot["live_state"])
            return

        self.model.load_state_dict(self.bundle["model_state_dict"])
        if self.cfg.adapt.restore_optimizer_state and self.bundle.get("optimizer_state_dict") is not None:
            self.optimizer.load_state_dict(self.bundle["optimizer_state_dict"])
        if self.use_amp and self.bundle.get("amp_scaler_state_dict") is not None:
            self.scaler.load_state_dict(self.bundle["amp_scaler_state_dict"])

    def _load_live_raw_df(self, raw_df: Optional[pd.DataFrame]) -> pd.DataFrame:
        if raw_df is not None:
            df = raw_df.copy()
        else:
            if not self.cfg.live_root_path or not self.cfg.live_data_path:
                raise ValueError("Provide raw_df directly or set live_root_path + live_data_path.")
            df = pd.read_csv(os.path.join(self.cfg.live_root_path, self.cfg.live_data_path))

        if df.empty:
            return df
        if "open_time" not in df.columns:
            raise ValueError("Live raw dataframe must contain 'open_time'.")

        df["open_time"] = pd.to_numeric(df["open_time"], errors="raise").astype(np.int64)
        return df.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time").reset_index(drop=True)

    def _maybe_fill_gap(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        if raw_df.empty or self.live_state.last_completed_open_time is None:
            return raw_df

        last_completed = int(self.live_state.last_completed_open_time)
        raw_df = raw_df[raw_df["open_time"] > last_completed].copy().reset_index(drop=True)
        if raw_df.empty:
            return raw_df

        step_ms = interval_to_millis(self.cfg.gap_fill.interval or "1m")
        expected_next_open = last_completed + step_ms
        first_live_open = int(raw_df.iloc[0]["open_time"])
        if first_live_open == expected_next_open:
            return raw_df
        if first_live_open < expected_next_open:
            raise RuntimeError("Incoming live candles overlap the persisted runtime state.")
        if not self.cfg.gap_fill.enabled:
            raise RuntimeError(
                "Gap detected between persisted state and incoming raw data. "
                "Enable gap_fill or provide all missing completed candles."
            )

        client = BinanceHistoricalKlinesClient(
            base_url=self.cfg.gap_fill.base_url,
            timeout=self.cfg.gap_fill.timeout,
            max_retries=self.cfg.gap_fill.max_retries,
        )
        gap_df = client.fetch_historical_klines(
            symbol=self.cfg.gap_fill.symbol,
            interval=self.cfg.gap_fill.interval,
            start_ms=expected_next_open,
            end_ms=first_live_open,
            request_limit=self.cfg.gap_fill.request_limit,
            sleep_seconds=self.cfg.gap_fill.sleep_seconds,
        )
        out = pd.concat([gap_df, raw_df], ignore_index=True)
        out["open_time"] = pd.to_numeric(out["open_time"], errors="raise").astype(np.int64)
        out = out[out["open_time"] > last_completed]
        return out.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time").reset_index(drop=True)

    def _slice_eval_channels(self, arr: np.ndarray) -> np.ndarray:
        return np.asarray(arr, dtype=np.float32)

    def _inverse_scale_for_eval(
        self,
        pred_np: np.ndarray,
        true_np: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not bool(self.window_cfg.get("scale", True)):
            return None
        return (
            self.input_scaler.inverse_transform(np.asarray(pred_np, dtype=np.float32)),
            self.input_scaler.inverse_transform(np.asarray(true_np, dtype=np.float32)),
        )

    def _freeze_encoders(self) -> None:
        for param in self.model.encoder.parameters():
            param.requires_grad_(False)

    def _set_online_trainable_mode(self, mode: str) -> None:
        mode_l = mode.lower()
        if mode_l not in {"none", "full", "regressor"}:
            raise ValueError("online mode must be one of: none, full, regressor.")
        for param in self.model.parameters():
            param.requires_grad_(True)
        if mode_l == "regressor":
            self._freeze_encoders()

    def _process_raw_into_lstd_rows(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        if raw_df.empty:
            return raw_df.copy(), pd.DataFrame()
        normalized = normalize_binance_frame(
            raw_df,
            model_columns=self.model_columns,
            target=self.target_column,
            validate_contiguity=True,
            interval=self.freq,
        )
        return normalized.copy(), normalized.copy()

    def _scale_lstd_rows(self, lstd_df: pd.DataFrame) -> np.ndarray:
        values = lstd_df[self.model_columns].to_numpy(dtype=np.float32, copy=True)
        return np.asarray(self.input_scaler.transform(values), dtype=np.float32)

    def _enqueue_prediction(self) -> Optional[PendingPredictionState]:
        if self.live_state.pending_predictions:
            return None
        if len(self.live_state.history_scaled_rows) < self.seq_len:
            return None

        batch_x_np = np.asarray(self.live_state.history_scaled_rows[-self.seq_len:], dtype=np.float32)
        with torch.no_grad():
            x = torch.from_numpy(batch_x_np[None, :, :]).to(self.device)
            _, outputs, _ = self.model(x, False)
            predicted_seq = outputs.reshape(1, self.pred_len, self.enc_in).detach().cpu().numpy()[0]

        issued_after = self.live_state.last_completed_open_time
        target_open_time = None
        if issued_after is not None:
            target_open_time = int(issued_after) + interval_to_millis(self.cfg.gap_fill.interval or "1m")
        pending = PendingPredictionState(
            batch_x=self._to_float_matrix(batch_x_np),
            predicted_seq=self._to_float_matrix(predicted_seq),
            issued_after_open_time=issued_after,
            target_open_time=target_open_time,
        )
        self.live_state.pending_predictions.append(pending)
        return pending

    def _append_future_row_to_pending(self, scaled_row: np.ndarray) -> None:
        row_list = self._to_float_row(scaled_row)
        for pending in self.live_state.pending_predictions:
            pending.future_rows.append(row_list)

    def _append_history_row(self, scaled_row: np.ndarray, row_date: str, open_time: int) -> None:
        open_time = int(open_time)
        if self.live_state.last_completed_open_time is not None:
            last_open = int(self.live_state.last_completed_open_time)
            expected_open = last_open + interval_to_millis(self.cfg.gap_fill.interval or "1m")
            if open_time != expected_open:
                raise RuntimeError(f"Non-contiguous live candle: expected {expected_open}, received {open_time}.")

        row = np.asarray(scaled_row, dtype=np.float32).reshape(-1)
        if row.shape != (self.enc_in,):
            raise ValueError(f"Expected scaled live row shape {(self.enc_in,)}, got {row.shape}.")

        self.live_state.history_scaled_rows.append(self._to_float_row(row))
        self.live_state.history_dates.append(str(row_date))
        self.live_state.history_scaled_rows = self.live_state.history_scaled_rows[-self.seq_len:]
        self.live_state.history_dates = self.live_state.history_dates[-self.seq_len:]
        self.live_state.last_completed_open_time = open_time

    def _pending_ready(self, pending: PendingPredictionState) -> bool:
        return len(pending.future_rows) >= self.pred_len

    def _official_online_forward(
        self,
        batch_x: torch.Tensor,
        batch_y: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = batch_x.to(self.device).float()
        true = batch_y.to(self.device).float().reshape(batch_y.shape[0], -1)
        x_rec, outputs, other_loss = self.model(x, False)
        pred_loss = self.criterion(outputs, true)
        rec_loss = self.criterion(x_rec.to(self.device).float(), x)
        total_loss = pred_loss + rec_loss + other_loss
        return {
            "x": x,
            "x_rec": x_rec,
            "outputs": outputs,
            "true": true,
            "pred_loss": pred_loss,
            "rec_loss": rec_loss,
            "other_loss": other_loss,
            "total_loss": total_loss,
        }

    def _update_model_from_realized_target(
        self,
        batch_x_np: np.ndarray,
        label_context_np: np.ndarray,
        future_rows_np: np.ndarray,
        mode: str,
        n_inner: int,
    ) -> dict[str, float]:
        del label_context_np
        if int(n_inner) != 1:
            raise ValueError("Causal official-style live inference is locked to n_inner=1.")
        mode_l = mode.lower()
        if mode_l not in {"none", "full", "regressor"}:
            raise ValueError("online mode must be one of: none, full, regressor.")

        batch_x = torch.from_numpy(np.asarray(batch_x_np, dtype=np.float32)[None, :, :])
        batch_y = torch.from_numpy(np.asarray(future_rows_np, dtype=np.float32)[None, :, :])
        self.optimizer.zero_grad(set_to_none=True)

        if mode_l == "none":
            with torch.no_grad():
                out = self._official_online_forward(batch_x, batch_y)
        elif self.use_amp:
            with torch.amp.autocast(device_type="cuda"):
                out = self._official_online_forward(batch_x, batch_y)
            self.scaler.scale(out["total_loss"]).backward()
            if self.cfg.adapt.grad_clip_norm is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.adapt.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.model.store_grad()
            self.live_state.online_updates += 1
        else:
            out = self._official_online_forward(batch_x, batch_y)
            out["total_loss"].backward()
            if self.cfg.adapt.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.adapt.grad_clip_norm)
            self.optimizer.step()
            self.model.store_grad()
            self.live_state.online_updates += 1

        self.optimizer.zero_grad(set_to_none=True)
        return lstd_batch_metrics(
            pred_flat=out["outputs"],
            true_flat=out["true"],
            x_rec=out["x_rec"],
            batch_x=out["x"],
            other_loss=out["other_loss"],
            total_loss=out["total_loss"],
            scaler=self.input_scaler,
            pred_len=self.pred_len,
            enc_in=self.enc_in,
            target_index=self.target_index,
        )

    def _realize_pending_prediction(
        self,
        pending: PendingPredictionState,
        *,
        mode: str,
        n_inner: int,
    ) -> dict[str, Any]:
        batch_x_np = np.asarray(pending.batch_x, dtype=np.float32)
        future_rows_np = np.asarray(pending.future_rows[:self.pred_len], dtype=np.float32)
        predicted_scaled = np.asarray(pending.predicted_seq, dtype=np.float32)
        loss_metrics = self._update_model_from_realized_target(
            batch_x_np=batch_x_np,
            label_context_np=np.empty((0, self.enc_in), dtype=np.float32),
            future_rows_np=future_rows_np,
            mode=mode,
            n_inner=n_inner,
        )

        scaled_metrics = regression_metrics(predicted_scaled, future_rows_np)
        predicted_raw = self.input_scaler.inverse_transform(predicted_scaled)
        true_raw = self.input_scaler.inverse_transform(future_rows_np)
        unscaled_metrics = regression_metrics(predicted_raw, true_raw)
        predicted_close = float(predicted_raw[-1, self.target_index])
        actual_close = float(true_raw[-1, self.target_index])
        close_error = predicted_close - actual_close
        self.live_state.realized_predictions += 1

        return {
            "predicted_scaled": predicted_scaled,
            "true_scaled": future_rows_np,
            "predicted_raw": predicted_raw,
            "true_raw": true_raw,
            "scaled_metrics": scaled_metrics,
            "unscaled_metrics": unscaled_metrics,
            "loss_metrics": loss_metrics,
            "predicted_close": predicted_close,
            "actual_close": actual_close,
            "close_error": close_error,
            "target_open_time": pending.target_open_time,
        }

    def _capture_runtime_snapshot(self) -> dict[str, Any]:
        amp_state = self.scaler.state_dict() if self.use_amp else None
        return {
            "snapshot_version": 2,
            "model_state_dict": deepcopy(self.model.state_dict()),
            "optimizer_state_dict": deepcopy(self.optimizer.state_dict()),
            "amp_scaler_state_dict": deepcopy(amp_state),
            "live_state": deepcopy(self.live_state.to_dict()),
        }

    def _restore_runtime_snapshot(self, snapshot: dict[str, Any]) -> None:
        self.model.load_state_dict(snapshot["model_state_dict"])
        self.optimizer.load_state_dict(snapshot["optimizer_state_dict"])
        if self.use_amp and snapshot.get("amp_scaler_state_dict") is not None:
            self.scaler.load_state_dict(snapshot["amp_scaler_state_dict"])
        self.live_state = LiveRuntimeState.from_dict(snapshot["live_state"])

    def _save_runtime_snapshot(self, filename: str) -> str:
        path = os.path.join(self.out_dir, filename)
        torch.save(self._capture_runtime_snapshot(), path)
        return path

    def _run_stream(
        self,
        *,
        raw_df: Optional[pd.DataFrame],
        online_mode: str,
        n_inner: int,
        persist_state: bool,
        summary_name: str,
        arrays_prefix: str,
    ) -> Dict[str, Any]:
        mode = online_mode.lower()
        if mode not in {"none", "full", "regressor"}:
            raise ValueError("mode must be one of: none, full, regressor.")
        if int(n_inner) != 1:
            raise ValueError("Causal pred_len=1 live inference is locked to n_inner=1.")

        raw_input_df = self._maybe_fill_gap(self._load_live_raw_df(raw_df))
        if raw_input_df.empty:
            raise RuntimeError("No new completed live candles were available.")
        _, lstd_df = self._process_raw_into_lstd_rows(raw_input_df)
        scaled_rows = self._scale_lstd_rows(lstd_df)

        self.model.eval()
        self._set_online_trainable_mode(mode)
        self._enqueue_prediction()

        pred_scaled_batches: list[np.ndarray] = []
        true_scaled_batches: list[np.ndarray] = []
        pred_raw_batches: list[np.ndarray] = []
        true_raw_batches: list[np.ndarray] = []
        loss_averages = RunningAverages()
        last_realized: Optional[dict[str, Any]] = None
        started = time.time()

        pbar = tqdm(
            range(len(lstd_df)),
            total=len(lstd_df),
            desc=summary_name,
            unit="candle",
            dynamic_ncols=True,
            disable=not self.cfg.runtime.show_progress,
        )
        for i in pbar:
            row_open_time = int(lstd_df.iloc[i]["open_time"])
            row_date = str(lstd_df.iloc[i]["date"])
            scaled_row = np.asarray(scaled_rows[i], dtype=np.float32)

            self._append_future_row_to_pending(scaled_row)
            self._append_history_row(scaled_row, row_date, row_open_time)

            while self.live_state.pending_predictions and self._pending_ready(self.live_state.pending_predictions[0]):
                pending = self.live_state.pending_predictions.pop(0)
                last_realized = self._realize_pending_prediction(pending, mode=mode, n_inner=n_inner)
                pred_scaled_batches.append(last_realized["predicted_scaled"])
                true_scaled_batches.append(last_realized["true_scaled"])
                pred_raw_batches.append(last_realized["predicted_raw"])
                true_raw_batches.append(last_realized["true_raw"])
                loss_averages.update(last_realized["loss_metrics"])

            self._enqueue_prediction()
            averages = loss_averages.as_dict()
            postfix: dict[str, str] = {
                "state": "updated" if last_realized is not None and mode != "none" else "no-update",
                "realized": str(self.live_state.realized_predictions),
                "pending": str(len(self.live_state.pending_predictions)),
                "updates": str(self.live_state.online_updates),
                "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
            }
            postfix.update(
                progress_postfix(
                    averages,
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
            )
            if last_realized is not None:
                postfix.update(
                    {
                        "pred_close": f"{last_realized['predicted_close']:.2f}",
                        "actual": f"{last_realized['actual_close']:.2f}",
                        "err": f"{last_realized['close_error']:+.2f}",
                    }
                )
            pbar.set_postfix(postfix, refresh=False)

        if not pred_scaled_batches:
            raise RuntimeError("No realized predictions were produced from the live stream.")

        preds = np.concatenate(pred_scaled_batches, axis=0)
        trues = np.concatenate(true_scaled_batches, axis=0)
        preds_raw = np.concatenate(pred_raw_batches, axis=0)
        trues_raw = np.concatenate(true_raw_batches, axis=0)
        scaled_metrics = regression_metrics(preds, trues)
        unscaled_metrics = regression_metrics(preds_raw, trues_raw)
        close_errors = preds_raw[:, self.target_index] - trues_raw[:, self.target_index]
        elapsed = time.time() - started

        result: Dict[str, Any] = {
            "run_id": self.run_id,
            "artifact_bundle_path": self.cfg.artifact_bundle_path,
            "resume_state_path": self.cfg.resume_state_path or None,
            "evaluation_protocol": "causal_predict_then_official_update" if mode != "none" else "causal_static",
            "online_mode": mode,
            "n_inner": n_inner,
            "num_realized_windows": int(preds.shape[0]),
            "num_windows": int(preds.shape[0]),
            "pred_shape": list(preds.shape),
            "true_shape": list(trues.shape),
            "loss_metrics": loss_averages.as_dict(),
            "scaled_metrics": scaled_metrics,
            "unscaled_metrics": unscaled_metrics if self.cfg.eval.compute_unscaled_metrics else None,
            "raw_close_mae": float(np.mean(np.abs(close_errors))),
            "raw_close_bias": float(np.mean(close_errors)),
            "last_prediction": (
                None
                if last_realized is None
                else {
                    "target_open_time": last_realized["target_open_time"],
                    "predicted_close": last_realized["predicted_close"],
                    "actual_close": last_realized["actual_close"],
                    "close_error": last_realized["close_error"],
                }
            ),
            "online_updates_total": self.live_state.online_updates,
            "pending_predictions": len(self.live_state.pending_predictions),
            "last_completed_open_time": self.live_state.last_completed_open_time,
            "elapsed_seconds": float(elapsed),
            "candles_per_second": float(len(lstd_df) / elapsed) if elapsed > 0 else None,
        }

        if self.cfg.runtime.save_arrays:
            np.save(os.path.join(self.out_dir, f"{arrays_prefix}_preds.npy"), preds)
            np.save(os.path.join(self.out_dir, f"{arrays_prefix}_trues.npy"), trues)
            np.save(os.path.join(self.out_dir, f"{arrays_prefix}_preds_unscaled.npy"), preds_raw)
            np.save(os.path.join(self.out_dir, f"{arrays_prefix}_trues_unscaled.npy"), trues_raw)

        if mode != "none" and self.cfg.adapt.save_adapted_checkpoint:
            adapted_ckpt_path = os.path.join(self.out_dir, f"{arrays_prefix}_adapted_model.pth")
            torch.save(self.model.state_dict(), adapted_ckpt_path)
            result["adapted_checkpoint"] = adapted_ckpt_path
        if persist_state and self.cfg.runtime.save_state_snapshot:
            result["live_state_path"] = self._save_runtime_snapshot(f"{arrays_prefix}_live_state.pt")

        save_json(os.path.join(self.out_dir, f"{arrays_prefix}_summary.json"), result)
        return result

    def run_online(
        self,
        raw_df: Optional[pd.DataFrame] = None,
        mode: Optional[str] = None,
        n_inner: Optional[int] = None,
    ) -> Dict[str, Any]:
        online_mode = (mode or self.cfg.adapt.mode).lower()
        inner_steps = int(self.cfg.adapt.n_inner if n_inner is None else n_inner)
        return self._run_stream(
            raw_df=raw_df,
            online_mode=online_mode,
            n_inner=inner_steps,
            persist_state=True,
            summary_name=f"Live[{online_mode}]",
            arrays_prefix=f"live_{online_mode}",
        )

    def run_static(self, raw_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        snapshot = self._capture_runtime_snapshot()
        try:
            return self._run_stream(
                raw_df=raw_df,
                online_mode="none",
                n_inner=1,
                persist_state=False,
                summary_name="Live[static]",
                arrays_prefix="live_static",
            )
        finally:
            self._restore_runtime_snapshot(snapshot)
