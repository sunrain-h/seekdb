#!/usr/bin/env bash
# Sweep CAGRA build/search parameters on one proxy dataset.
# Usage: run_sweep.sh <dataset> <config> [config ...]
#   dataset: sift250k | mix256 | sphere256
#   config:  see CONFIGS in cagra_sweep.py (baseline, niter50, inter128, ...)
set -euo pipefail

ROOT=${ROOT:-/workspace/amd}
DS=${1:?dataset name required}
shift || true

export LD_LIBRARY_PATH="$ROOT/bridge:/opt/hipvs/lib:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
export SEEKDB_CUVS_LOG=${SEEKDB_CUVS_LOG:-1}
mkdir -p "$ROOT/logs"

python3 "$ROOT/kit/cagra_sweep.py" \
  --bridge "$ROOT/bridge/libseekdb_cuvs_bridge.so" \
  --base "$ROOT/data/${DS}-base.npy" \
  --query "$ROOT/data/${DS}-query.npy" \
  --configs "$@" \
  --out "$ROOT/logs/sweep-${DS}.json"
