#!/usr/bin/env bash
# Create deps/3rd (third-party toolchain, ~1GB download) for a local seekdb build.
set -euo pipefail

SRC=${SRC:-/workspace/amd/seekdb}
[ -d "$SRC/.git" ] || { echo "source missing: $SRC" >&2; exit 2; }
cd "$SRC"

if [ -d deps/3rd/usr/local/oceanbase/devtools ]; then
  echo "deps3rd already present"
  exit 0
fi

echo "== downloading third-party deps (this is a large download) =="
bash deps/init/dep_create.sh
[ -d deps/3rd/usr/local/oceanbase/devtools ] && echo "DEPS_OK" || { echo "DEPS_FAILED" >&2; exit 3; }
