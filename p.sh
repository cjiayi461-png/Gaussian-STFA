#!/usr/bin/env bash
# Ultra-short mirror-aware git pull helper (`bash p.sh`) for clipboard-less lab server:
# tries direct GitHub first (5s connect timeout), then falls back automatically across verified mirrors.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

REPO_URL="https://github.com/cjiayi461-png/Gaussian-STFA.git"
CANDIDATES=(
  "${REPO_URL}"
  "https://ghproxy.net/${REPO_URL}"
  "https://gh-proxy.com/${REPO_URL}"
  "https://hk.gh-proxy.com/${REPO_URL}"
)

for U in "${CANDIDATES[@]}"; do
  echo "[p.sh] Trying: ${U}"
  if GIT_HTTP_LOW_SPEED_LIMIT=1000 GIT_HTTP_LOW_SPEED_TIME=8 git pull "${U}" main; then
    echo "[p.sh] Pull succeeded via ${U} -> HEAD=$(git rev-parse --short HEAD)"
    exit 0
  fi
done

echo "[p.sh] ERROR: All direct + mirror endpoints failed."
exit 1
