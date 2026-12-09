#!/usr/bin/env bash
# AMD track: read-only environment probe. Usage: bash probe.sh
out="/workspace/amd-probe-$(date -u +%Y%m%dT%H%M%SZ).txt"
exec > >(tee "$out") 2>&1
echo "===== 1. GPU / ROCm ====="
rocm-smi --showproductname --showmeminfo vram 2>/dev/null | head -20 || echo "rocm-smi missing"
/opt/rocm/bin/hipcc --version 2>/dev/null | tail -3 || echo "hipcc missing at /opt/rocm"
echo "===== 2. hipVS ====="
ls -la /opt/hipvs/lib 2>/dev/null | head -10
echo "-- fp16 hint in cagra C API --"
grep -rn "float16\|kDLFloat16\|half" /opt/hipvs/include/cuvs/neighbors/cagra.h 2>/dev/null | head -5 || echo "none"
echo "===== 3. source repo ====="
for d in /workspace/seekdb-amd /workspace/seekdb /root/seekdb; do
  [ -d "$d/.git" ] || continue
  echo "-- $d"
  git -C "$d" rev-parse --abbrev-ref HEAD 2>/dev/null
  git -C "$d" rev-parse HEAD 2>/dev/null
  git -C "$d" status --porcelain=v1 2>/dev/null | head -10
  git -C "$d" remote -v 2>/dev/null
  git -C "$d" cat-file -e 634888d9b037153fa143d2c913ba4b25503e1d62 2>/dev/null \
    && echo "HAS_V5_COMMIT=yes" || echo "HAS_V5_COMMIT=no"
  git -C "$d" branch -a 2>/dev/null | head -10
done
echo "===== 4. datasets ====="
ls -la /workspace 2>/dev/null | head -20
find /workspace /data /opt/datasets -maxdepth 3 -type f \
  \( -iname '*sift*' -o -iname '*.fvecs' -o -iname '*.bvecs' -o -iname '*.tsv' -o -iname '*.npy' \) \
  -size +1M 2>/dev/null | head -20
echo "===== 5. toolchain ====="
cmake --version 2>/dev/null | head -1; gcc --version 2>/dev/null | head -1
command -v cargo && cargo --version; command -v mysql && mysql --version
python3 -c "import numpy,sys;print('numpy',numpy.__version__)" 2>/dev/null || echo "no numpy"
echo "===== 6. resources ====="
nproc; free -g | head -2
df -h /workspace /tmp /dev/shm 2>/dev/null
echo "===== 7. network ====="
curl -s -o /dev/null -m 8 -w 'github.com=%{http_code}\n' https://github.com || echo "github unreachable"
curl -s -o /dev/null -m 8 -w 'raw.githubusercontent.com=%{http_code}\n' https://raw.githubusercontent.com || echo "raw unreachable"
echo "===== 8. result file ====="
echo "$out"
