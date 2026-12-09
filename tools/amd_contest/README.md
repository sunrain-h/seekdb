# AMD contest dev kit (instance side)

Everything here is a **development harness** for the OceanBase/AMD track. The
official grader rebuilds the answer repo from source and produces the real
score; nothing in this kit is part of the scored artifact except the bridge
source it installs.

The instance shell is `/usr/bin/sh` (dash): run every command with `bash`.

## 1. Put the kit in place

Upload `amd-kit.tar.gz` through the JupyterLab file browser into `/workspace`,
then:

```bash
mkdir -p /workspace/amd && tar xzf /workspace/amd-kit.tar.gz -C /workspace/amd && bash /workspace/amd/kit/state.sh
```

## 2. Prepare source + bridge + data

```bash
bash /workspace/amd/kit/setup.sh
```

This clones the official V5 branch when `<root>/seekdb` is missing, installs the
env-tunable bridge, builds `libseekdb_cuvs_bridge.so`, and writes the three
250K proxy datasets plus their 4096 queries.

## 3. Full seekdb build (only when a source build is needed)

The Radeon `seekdb-hipvs` template may already ship a prebuilt `seekdb`; if
`ldd` shows it links `libseekdb_cuvs_bridge.so`, an end-to-end run can use that
binary with this bridge through `LD_LIBRARY_PATH`. A source build needs the
third-party tree first:

```bash
bash /workspace/amd/kit/deps.sh
nohup bash /workspace/amd/kit/build_seekdb.sh > /workspace/amd/logs/build.log 2>&1 &
```

## 4. Sweep parameters (runs while seekdb builds)

```bash
bash /workspace/amd/kit/run_sweep.sh sift250k baseline niter50 inter128 inter128n50 deg64
```

Each line reports `build_sec`, `recall_at_10`, `recall_at_100`, and the
single-row latency. Configs live in `cagra_sweep.py`:

| name | degree | intermediate | niter | width | itopk min |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 128 | 256 | 100 | 4 | 512 |
| niter70 / niter50 / niter35 / niter25 | 128 | 256 | 70/50/35/25 | 4 | 512 |
| inter128 | 128 | 128 | 100 | 4 | 512 |
| inter128n50 / n35 | 128 | 128 | 50/35 | 4 | 512 |
| deg96 / deg96n50 | 96 | 192 | 100/50 | 4 | 512 |
| deg64 / deg64w8 / deg64w16 | 64 | 128 | 100 | 4/8/16 | 512/1024/2048 |
| ivfpq | IVF-PQ build | — | — | 4 | 512 |

With no `SEEKDB_CUVS_*` environment variables the bridge uses the tuned
production profile (degree 128 / intermediate 128 / niter 50), which is the
configuration measured in `docs/amd-cagra-build-optimization.md`. Setting the
variables reproduces the frozen V5 profile for A/B runs, e.g.
`SEEKDB_CUVS_INTERMEDIATE_DEGREE=256 SEEKDB_CUVS_NN_DESCENT_NITER=100`.

## 5. End-to-end SQL timing (after the build finishes)

```bash
bash /workspace/amd/kit/sql_e2e.sh sift250k
```

It times `CREATE VECTOR INDEX ... lib=cuvs` plus the first fixed query, then
measures recall and QPS over 4096 single-row queries, and prints the
`[OBVSAG][cuVS]` lines from the observer log.

## Files

- `kit/seekdb_cuvs_bridge.c` — canonical copy of
  `tools/hipvs_bridge/seekdb_cuvs_bridge.c` in the answer repo.
- `kit/gen_data.py` — deterministic proxy datasets (SIFT-like 128d, clustered
  256d, sphere 256d).
- `kit/cagra_sweep.py` — ctypes sweep over the bridge.
- `kit/sql_e2e.py` — end-to-end SQL harness.
- `kit/setup.sh`, `kit/build_seekdb.sh`, `kit/run_sweep.sh`, `kit/state.sh`.

## Caveats

- Proxy data is not contest data; conclusions are about relative recall deltas
  and relative build time.
- `Hidden250K` is invisible by design, so a parameter change that lowers recall
  on any 256d proxy is treated as unsafe regardless of its speed win.
