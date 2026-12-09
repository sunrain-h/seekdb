#!/usr/bin/env bash
# End-to-end SQL timing for one proxy dataset.
# Usage: sql_e2e.sh <dataset> [--keep] [--fresh]
set -euo pipefail

ROOT=${ROOT:-/workspace/amd}
DS=${1:?dataset name required}
shift || true

export LD_LIBRARY_PATH="$ROOT/bridge:/opt/hipvs/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$ROOT/logs"

python3 "$ROOT/kit/sql_e2e.py" \
  --src "$ROOT/seekdb" \
  --bridge "$ROOT/bridge/libseekdb_cuvs_bridge.so" \
  --base "$ROOT/data/${DS}-base.npy" \
  --query "$ROOT/data/${DS}-query.npy" \
  --workdir "$ROOT/run-${DS}" \
  "$@"
