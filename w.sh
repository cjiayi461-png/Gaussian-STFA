#!/usr/bin/env bash
# Launch background ModelScope auto-sync daemon (`watch_up.py`) safely via `setsid` (idempotent).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TMPDIR="/2TB/cjy/tmp"
export TEMP="/2TB/cjy/tmp"
export TMP="/2TB/cjy/tmp"
export TORCH_HOME="/2TB/cjy/cache/torch"
export HF_HOME="/2TB/cjy/cache/hf"
export MODELSCOPE_CACHE="/2TB/cjy/cache/modelscope"
export MPLCONFIGDIR="/2TB/cjy/cache/mpl"
export XDG_CACHE_HOME="/2TB/cjy/cache/xdg"
export PYTHONPYCACHEPREFIX="/2TB/cjy/cache/pycache"

mkdir -p "$TMPDIR" "$TORCH_HOME" "$HF_HOME" "$MODELSCOPE_CACHE" "$MPLCONFIGDIR" \
         "$XDG_CACHE_HOME" "$PYTHONPYCACHEPREFIX" \
         "/2TB/cjy/ms_cache" "/2TB/cjy/logs" "/2TB/cjy/logs/Gaussian-STFA" "/2TB/cjy/work_dirs/Gaussian-STFA"

PID_FILE="/2TB/cjy/ms_cache/watch_up_gaussian_stfa.pid"
LOG_FILE="/2TB/cjy/logs/watch_up.log"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(tr -d '[:space:]' < "${PID_FILE}" || true)"
  if [[ -n "${OLD_PID}" ]] && kill -0 "${OLD_PID}" 2>/dev/null; then
    if [[ -r "/proc/${OLD_PID}/cmdline" ]] && tr '\0' ' ' < "/proc/${OLD_PID}/cmdline" | grep -q "watch_up.py"; then
      echo "[w.sh] watch_up.py is already running (PID=${OLD_PID}). Log: ${LOG_FILE}"
      exit 0
    fi
  fi
fi

# Also guard against any orphan watch_up.py for this repo
EXISTING_PID="$(pgrep -f "${REPO_ROOT}/watch_up.py" | head -n 1 || true)"
if [[ -n "${EXISTING_PID}" ]]; then
  echo "${EXISTING_PID}" > "${PID_FILE}"
  echo "[w.sh] watch_up.py is already running (PID=${EXISTING_PID}). Log: ${LOG_FILE}"
  exit 0
fi

PYTHON_BIN="/2TB/cjy/envs/stfa_cjy/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

setsid "${PYTHON_BIN}" -B -u "${REPO_ROOT}/watch_up.py" \
  --repo-root "${REPO_ROOT}" \
  --uploader "/2TB/cjy/u" \
  --state-file "/2TB/cjy/ms_cache/gaussian_stfa_upload_state.json" \
  --interval 600 \
  --stability-sec 10 \
  >> "${LOG_FILE}" 2>&1 < /dev/null &

NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"
echo "[w.sh] Started watch_up.py in background | PID=${NEW_PID}"
echo "[w.sh] Monitor: tail -f ${LOG_FILE}"
