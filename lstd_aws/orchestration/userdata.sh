#!/bin/bash
set -euxo pipefail

exec > >(tee /var/log/lstd-bootstrap.log | logger -t lstd-bootstrap -s 2>/dev/console) 2>&1

EC2_USER="ec2-user"
USER_HOME="/home/${EC2_USER}"
PY_VER="3.10.19"
PY_PREFIX="/opt/python/${PY_VER}"
VENV_DIR="${USER_HOME}/venvs/lstd-aws"
RUN_DIR="${USER_HOME}/lstd_runs/btc_1y_single_ec2"
REPO_URL="https://github.com/Spinal-Tap369/lstd_aws.git"

dnf update -y
dnf groupinstall -y "Development Tools"
dnf install -y git wget tar gzip make gcc openssl-devel bzip2-devel libffi-devel zlib-devel xz-devel sqlite-devel readline-devel tk-devel tmux

if [ ! -x "${PY_PREFIX}/bin/python3.10" ]; then
  cd /tmp
  wget -nc "https://www.python.org/ftp/python/${PY_VER}/Python-${PY_VER}.tgz"
  tar -xzf "Python-${PY_VER}.tgz"
  cd "Python-${PY_VER}"
  ./configure --prefix="${PY_PREFIX}" --with-ensurepip=install
  make -j "$(nproc)"
  make altinstall
fi

mkdir -p "${USER_HOME}/venvs"
chown -R "${EC2_USER}:${EC2_USER}" "${USER_HOME}/venvs"

runuser -l "${EC2_USER}" -c "${PY_PREFIX}/bin/python3.10 -m venv ${VENV_DIR}"
runuser -l "${EC2_USER}" -c "${VENV_DIR}/bin/python -m pip install --upgrade pip setuptools wheel"

runuser -l "${EC2_USER}" -c "${VENV_DIR}/bin/pip install git+${REPO_URL}"

runuser -l "${EC2_USER}" -c "mkdir -p ${RUN_DIR}/configs ${RUN_DIR}/run_logs ${RUN_DIR}/data ${RUN_DIR}/outputs ${RUN_DIR}/checkpoints ${RUN_DIR}/live_outputs"

cat > "${RUN_DIR}/configs/btc_1m_1y_orchestration.json" <<'JSON'
{
  "download": {
    "symbol": "BTCUSDT",
    "interval": "1m",
    "lookback_days": 200,
    "output_dir": "data",
    "validate_contiguity": true,
    "allow_missing_candles": false,
    "request_limit": 1000,
    "sleep_seconds": 0.15
  },
  "dataset_split": {
    "train_ratio": 0.20,
    "val_ratio": 0.05,
    "test_ratio": 0.75,
    "context_bars": 60,
    "test_warmup_bars": null
  },
  "train": {
    "root_path": "data",
    "data_path": "",
    "windows": {
      "seq_len": 60,
      "label_len": 0,
      "pred_len": 1,
      "features": "M",
      "target": "close",
      "scale": true,
      "freq": "1min"
    },
    "model": {
      "seq_len": 60,
      "pred_len": 1,
      "enc_in": 9,
      "mode": "time",
      "hidden_dim": 448,
      "hidden_layers": 1,
      "dropout": 0.0,
      "activation": "gelu",
      "depth": 10,
      "lags": 1,
      "tau": 0.7,
      "zc_kl_weight": 0.001,
      "zd_kl_weight": 0.001,
      "L1_weight": 0.001,
      "L2_weight": 0.001
    },
    "optim": {
      "train_epochs": 6,
      "batch_size": 4,
      "learning_rate": 0.003,
      "lradj": "type1",
      "num_workers": 0,
      "use_amp": false
    },
    "runtime": {
      "seed": 42,
      "device": "cuda",
      "show_progress": true,
      "checkpoints_dir": "checkpoints",
      "outputs_dir": "outputs",
      "experiment_name": "btc_lstd_1y_single_ec2",
      "artifact_bundle_name": "artifact_bundle.pt"
    },
    "s3_artifacts": {
      "enabled": false
    },
    "patience": 3
  },
  "live": {
    "artifact_bundle_path": "",
    "resume_state_path": "",
    "live_root_path": "",
    "live_data_path": "",
    "eval": {
      "compute_unscaled_metrics": true
    },
    "adapt": {
      "mode": "full",
      "n_inner": 1,
      "learning_rate": 0.003,
      "weight_decay": 0.01,
      "grad_clip_norm": null,
      "use_amp": false,
      "require_batch_size_one": true,
      "restore_optimizer_state": true,
      "save_adapted_checkpoint": true
    },
    "gap_fill": {
      "enabled": false,
      "symbol": "BTCUSDT",
      "interval": "1m"
    },
    "runtime": {
      "device": "cuda",
      "outputs_dir": "live_outputs",
      "run_name": "btc_lstd_1y_single_ec2_live",
      "show_progress": true,
      "save_arrays": false,
      "save_state_snapshot": true
    }
  },
  "execution": {
    "run_download": true,
    "run_train": true,
    "run_live": true,
    "live_mode": "online",
    "use_training_test_split_for_live": true,
    "pipeline_summary_name": "pipeline_summary.json"
  },
  "local_replay": {
    "enabled": false
  }
}
JSON

chown -R "${EC2_USER}:${EC2_USER}" "${RUN_DIR}"

runuser -l "${EC2_USER}" -c "${VENV_DIR}/bin/python --version"
runuser -l "${EC2_USER}" -c "${VENV_DIR}/bin/lstd-aws --help"

echo "LSTD bootstrap complete. SSH in and run:"
echo "source ${VENV_DIR}/bin/activate"
echo "cd ${RUN_DIR}"
echo "lstd-aws run --config configs/btc_1m_1y_orchestration.json"
