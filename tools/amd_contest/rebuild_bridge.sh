#!/usr/bin/env bash
# Rebuild the dev bridge from the kit source (default profile unchanged).
set -euo pipefail
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:-/workspace/amd/bridge/libseekdb_cuvs_bridge.so}
/opt/rocm/bin/hipcc -shared -fPIC -O2 -D__HIP_PLATFORM_AMD__ \
  -I/opt/hipvs/include -I/opt/rocm/include -I/workspace/amd/seekdb/tools/hipvs_bridge \
  "$KIT/seekdb_cuvs_bridge.c" -L/opt/hipvs/lib \
  -Wl,-soname,libseekdb_cuvs_bridge.so -Wl,-rpath,/opt/hipvs/lib:/opt/rocm/lib \
  -lcuvs_c -o "$OUT"
ls -l "$OUT"
echo "BRIDGE_REBUILT"
