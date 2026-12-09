#!/usr/bin/env bash
# Configure + build seekdb exactly like the official grading command, with a
# development -j override. Compile time is not part of any score.
set -euo pipefail

ROOT=${ROOT:-/workspace/amd}
SRC=${SRC:-$ROOT/seekdb}
JOBS=${JOBS:-48}
BRIDGE=${BRIDGE:-$ROOT/bridge/libseekdb_cuvs_bridge.so}

[ -f "$BRIDGE" ] || { echo "bridge missing: $BRIDGE (run setup.sh first)" >&2; exit 2; }

cd "$SRC"
echo "== cmake configure =="
cmake -S . -B build_release -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DOB_ENABLE_UNITY=ON \
  -DOB_USE_LLD=ON \
  -DOB_BUILD_CUVS=ON \
  -DOB_BUILD_CUVS_TRACE=OFF \
  -DCUVS_BRIDGE_LIB="$BRIDGE"

echo "== cmake build (jobs=$JOBS) =="
cmake --build build_release --target seekdb -j "$JOBS"
ls -l build_release/src/observer/seekdb
echo "BUILD_OK"
