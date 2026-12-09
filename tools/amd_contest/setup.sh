#!/usr/bin/env bash
# Prepare the AMD workspace: source checkout, bridge build, proxy datasets.
set -euo pipefail

ROOT=${ROOT:-/workspace/amd}
SRC=${SRC:-$ROOT/seekdb}
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
V5=634888d9b037153fa143d2c913ba4b25503e1d62
BRANCH=competition/amd-cagra-optimization-v5

mkdir -p "$ROOT"/bridge "$ROOT"/data "$ROOT"/logs

if [ ! -d "$SRC/.git" ]; then
  echo "== cloning official V5 source =="
  git clone --branch amd-oceanbase-official-contest-base-v5 \
    https://github.com/zihaomu/seekdb.git "$SRC"
fi

cd "$SRC"
if [ "$(git rev-parse HEAD)" != "$V5" ] && ! git merge-base --is-ancestor "$V5" HEAD; then
  echo "checkout does not contain the frozen V5 commit" >&2
  exit 2
fi
git switch "$BRANCH" 2>/dev/null || git switch -c "$BRANCH" "$V5"
echo "source HEAD=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD)"

echo "== installing bridge source =="
cp "$KIT/seekdb_cuvs_bridge.c" "$SRC/tools/hipvs_bridge/seekdb_cuvs_bridge.c"

echo "== building bridge =="
HIPVS_ROOT=/opt/hipvs ROCM_ROOT=/opt/rocm \
  bash "$SRC/tools/hipvs_bridge/build.sh" "$ROOT/bridge/libseekdb_cuvs_bridge.so"
sha256sum "$ROOT/bridge/libseekdb_cuvs_bridge.so"

echo "== generating 250K proxy datasets =="
python3 "$KIT/gen_data.py" --out "$ROOT/data"

echo "SETUP_OK"
