#!/usr/bin/env bash
# Read-only workspace state check for the AMD contest instance.
set -u

ROOT=${ROOT:-/workspace/amd}
echo "== shell/host =="
echo "shell=$0 bash=$(command -v bash) python3=$(command -v python3)"
nproc; free -g | head -2

echo "== paths =="
for p in "$ROOT" "$ROOT/seekdb" "$ROOT/bridge" "$ROOT/data" "$ROOT/kit"; do
  if [ -e "$p" ]; then echo "OK   $p"; else echo "MISS $p"; fi
done

echo "== source =="
if [ -d "$ROOT/seekdb/.git" ]; then
  git -C "$ROOT/seekdb" rev-parse --abbrev-ref HEAD
  git -C "$ROOT/seekdb" rev-parse HEAD
  git -C "$ROOT/seekdb" status --porcelain=v1 | head -5
  if [ -d "$ROOT/seekdb/deps/3rd/usr/local/oceanbase/devtools" ]; then
    echo "deps3rd=present"
  else
    echo "deps3rd=missing"
  fi
fi

echo "== prebuilt seekdb (template) =="
command -v seekdb 2>/dev/null || echo "seekdb not on PATH"
for d in /opt/seekdb /usr/local/seekdb /opt/oceanbase /root/seekdb /workspace/seekdb; do
  [ -e "$d" ] && echo "candidate: $d"
done
find /opt /usr/local /root -maxdepth 4 -type f -name seekdb 2>/dev/null | head -5
echo "-- bridge linkage of any prebuilt binary --"
for exe in $(find /opt /usr/local /root -maxdepth 4 -type f -name seekdb 2>/dev/null | head -3); do
  echo "$exe:"; ldd "$exe" 2>/dev/null | grep -i "cuvs\|vsag" | head -3
done

echo "== gpu =="
rocm-smi --showmeminfo vram 2>/dev/null | grep -i "total\|used" | head -4

echo "== build =="
ls -l "$ROOT/seekdb/build_release/src/observer/seekdb" 2>/dev/null || echo "no local build yet"
tail -3 "$ROOT/logs/build.log" 2>/dev/null

echo "== data =="
ls -lh "$ROOT/data" 2>/dev/null | head -10
df -h /workspace | tail -1
echo "STATE_DONE"
