#!/bin/bash
set -Eeuo pipefail

exec > >(tee /var/log/user-data-inference.log | logger -t user-data-inference -s 2>/dev/console) 2>&1

REPO_URL="https://github.com/Spinal-Tap369/lstd_aws.git"
REPO_BRANCH="main"

APP_ROOT="/opt/lstd_inference"
REPO_DIR="${APP_ROOT}/repo"
APP_DIR="${APP_ROOT}/app"
ARTIFACT_DIR="${APP_ROOT}/artifacts/latest"
OUTPUTS_DIR="${APP_ROOT}/outputs"
TELEMETRY_DIR="${APP_ROOT}/telemetry"
LOG_DIR="${APP_ROOT}/logs"

VENV_DIR="/opt/lstd_inference-venv"
RUN_USER="ec2-user"
PYTHON_BIN="/usr/bin/python3.11"

AWS_REGION="eu-central-1"
ARTIFACT_BUCKET="my-lstd-data"
PROMOTED_PREFIX="promoted-artifacts/latest"

RAW_QUEUE_URL="https://sqs.eu-central-1.amazonaws.com/189599797847/raw-candles.fifo"
STREAM_STATE_TABLE="stream_state"

log() {
  echo "[$(date -u +'%Y-%m-%dT%H:%M:%SZ')] $*"
}

retry() {
  local tries="$1"
  shift
  local attempt=1
  until "$@"; do
    if [ "$attempt" -ge "$tries" ]; then
      return 1
    fi
    log "command failed, retry ${attempt}/${tries}: $*"
    attempt=$((attempt + 1))
    sleep 5
  done
}

log "starting inference instance bootstrap"

if command -v dnf >/dev/null 2>&1; then
  PKG_MGR="dnf"
else
  echo "dnf not found; this userdata expects Amazon Linux 2023" >&2
  exit 1
fi

log "installing system packages"
retry 3 sudo ${PKG_MGR} install -y \
  git \
  python3.11 \
  python3.11-pip \
  python3.11-setuptools \
  python3.11-wheel \
  tmux

log "verifying python version"
${PYTHON_BIN} - <<'PY'
import sys
assert sys.version_info >= (3, 10), sys.version
print(sys.version)
PY

log "creating application directories"
sudo mkdir -p \
  "${APP_ROOT}" \
  "${REPO_DIR}" \
  "${APP_DIR}" \
  "${ARTIFACT_DIR}" \
  "${OUTPUTS_DIR}" \
  "${TELEMETRY_DIR}" \
  "${LOG_DIR}"

sudo chown -R ${RUN_USER}:${RUN_USER} "${APP_ROOT}"

if [ -d "${REPO_DIR}/.git" ]; then
  log "repo already exists; refreshing"
  sudo -u ${RUN_USER} git -C "${REPO_DIR}" fetch --all --prune
  sudo -u ${RUN_USER} git -C "${REPO_DIR}" checkout "${REPO_BRANCH}"
  sudo -u ${RUN_USER} git -C "${REPO_DIR}" pull --ff-only origin "${REPO_BRANCH}"
else
  log "cloning repo"
  retry 3 sudo -u ${RUN_USER} git clone --branch "${REPO_BRANCH}" "${REPO_URL}" "${REPO_DIR}"
fi

log "recreating venv"
sudo rm -rf "${VENV_DIR}"
${PYTHON_BIN} -m venv --system-site-packages "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

log "upgrading pip tooling"
python -m pip install --upgrade pip setuptools wheel

if [ -f "${REPO_DIR}/requirements.txt" ]; then
  log "installing repo requirements"
  python -m pip install -r "${REPO_DIR}/requirements.txt"
fi

log "installing package"
python -m pip install -e "${REPO_DIR}"

log "copying app files"
sudo rsync -a --delete "${REPO_DIR}/lstd_aws/" "${APP_DIR}/lstd_aws/"
sudo chown -R ${RUN_USER}:${RUN_USER} "${APP_ROOT}"

log "writing inference env file"
sudo tee "${APP_ROOT}/lstd_sqs_worker.env" >/dev/null <<EOF
AWS_REGION=${AWS_REGION}
LOG_LEVEL=INFO

RAW_QUEUE_URL=${RAW_QUEUE_URL}
STREAM_STATE_TABLE=${STREAM_STATE_TABLE}

LIVE_SYMBOL=BTCUSDT
LIVE_INTERVAL=1m

ARTIFACT_BUNDLE_PATH=${ARTIFACT_DIR}/artifact_bundle.pt
RESUME_STATE_PATH=

DEVICE=auto
OUTPUTS_DIR=${OUTPUTS_DIR}
RUN_NAME=lstd_live_worker

LIVE_MODE=full
N_INNER=1
ADAPT_LEARNING_RATE=1e-3
ADAPT_WEIGHT_DECAY=0.0
ADAPT_GRAD_CLIP_NORM=1.0

COMPUTE_UNSCALED_METRICS=true
SAVE_ARRAYS=false
SAVE_STATE_SNAPSHOT=true
STATE_SNAPSHOT_NAME=worker_latest_state.pt

POLL_WAIT_SECONDS=20
BACKLOG_DRAIN_WAIT_SECONDS=1
VISIBILITY_TIMEOUT_SECONDS=900

BINANCE_REST_BASE=https://api.binance.com
GAP_FILL_TIMEOUT=20
GAP_FILL_MAX_RETRIES=5
GAP_FILL_REQUEST_LIMIT=1000
GAP_FILL_SLEEP_SECONDS=0.15

TELEMETRY_ENABLED=true
TELEMETRY_BUCKET=${ARTIFACT_BUCKET}
TELEMETRY_PREFIX=live-telemetry
TELEMETRY_LOCAL_DIR=${TELEMETRY_DIR}
EOF

sudo chown ${RUN_USER}:${RUN_USER} "${APP_ROOT}/lstd_sqs_worker.env"
sudo chmod 640 "${APP_ROOT}/lstd_sqs_worker.env"

log "writing systemd service file"
sudo tee /etc/systemd/system/lstd-sqs-worker.service >/dev/null <<EOF
[Unit]
Description=LSTD Live Inference SQS Worker
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
WorkingDirectory=${APP_ROOT}
EnvironmentFile=${APP_ROOT}/lstd_sqs_worker.env
ExecStart=${VENV_DIR}/bin/python -m lstd_aws.live_inference.sqs_worker
Restart=always
RestartSec=5
KillSignal=SIGINT
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload

log "attempting to download latest promoted artifact"
set +e
sudo -u ${RUN_USER} "${VENV_DIR}/bin/python" - <<PY
import boto3
from botocore.exceptions import ClientError
from pathlib import Path

bucket = "${ARTIFACT_BUCKET}"
prefix = "${PROMOTED_PREFIX}"
out_dir = Path("${ARTIFACT_DIR}")
out_dir.mkdir(parents=True, exist_ok=True)

s3 = boto3.client("s3", region_name="${AWS_REGION}")

for name in ["artifact_bundle.pt", "fit_summary.json", "latest.json"]:
    key = f"{prefix}/{name}"
    dest = out_dir / name
    try:
        s3.download_file(bucket, key, str(dest))
        print(f"downloaded s3://{bucket}/{key} -> {dest}")
    except ClientError as exc:
        print(f"could not download s3://{bucket}/{key}: {exc}")
PY
ARTIFACT_DOWNLOAD_STATUS=$?
set -e

if [ "${ARTIFACT_DOWNLOAD_STATUS}" -ne 0 ]; then
  log "artifact download check failed, but bootstrap will continue"
fi

log "running import checks"
sudo -u ${RUN_USER} "${VENV_DIR}/bin/python" - <<'PY'
import sys
print("python_executable=", sys.executable)
import lstd_aws
print("lstd_aws=", lstd_aws.__file__)
try:
    import torch
    print("torch=", torch.__version__)
    print("cuda_available=", torch.cuda.is_available())
except Exception as exc:
    print("torch_import_failed=", repr(exc))
import boto3
print("boto3 ok")
PY

log "writing helper activation file"
sudo tee /etc/profile.d/lstd_aws_inference.sh >/dev/null <<EOF
export LSTD_INFERENCE_APP_ROOT=${APP_ROOT}
source ${VENV_DIR}/bin/activate
cd ${APP_ROOT}
EOF

log "writing bootstrap summary"
sudo tee "${APP_ROOT}/BOOTSTRAP_OK.txt" >/dev/null <<EOF
bootstrap_completed_utc=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
repo_url=${REPO_URL}
repo_branch=${REPO_BRANCH}
repo_dir=${REPO_DIR}
app_root=${APP_ROOT}
artifact_dir=${ARTIFACT_DIR}
venv_dir=${VENV_DIR}
service_name=lstd-sqs-worker.service
EOF

sudo chown -R ${RUN_USER}:${RUN_USER} "${APP_ROOT}"

log "bootstrap finished successfully"
log "service was installed but not started"
log "SSH in as ec2-user and run:"
log "source ${VENV_DIR}/bin/activate"
log "cd ${APP_ROOT}"
log "ls -lh ${ARTIFACT_DIR}"
log "sudo systemctl status lstd-sqs-worker"
log "sudo systemctl start lstd-sqs-worker"