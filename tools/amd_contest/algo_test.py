import os
import sys

sys.path.insert(0, "/workspace/amd/kit")

import numpy as np

import cagra_sweep as cs

ROOT = "/workspace/amd/data"
SO = "/workspace/amd/bridge/libseekdb_cuvs_bridge.so"

# (dataset, label, dtype, (algo, degree, intermediate, niter, width, itopk))
CASES = [
    ("sift250kreal", "fp16_n50", "fp16", (2, 128, 128, 50, 4, 512)),
    ("sift250kreal", "algo3_n50", None, (3, 128, 128, 50, 4, 512)),
    ("sift250kreal", "algo3_base", None, (3, 128, 256, 100, 4, 512)),
    ("mix256", "fp16_n50", "fp16", (2, 128, 128, 50, 4, 512)),
    ("sphere256", "fp16_n50", "fp16", (2, 128, 128, 50, 4, 512)),
    ("sphere256", "algo3_n50", None, (3, 128, 128, 50, 4, 512)),
]

br = cs.Bridge(SO)
cache = {}
for ds, name, dtype, cfg in CASES:
    base_path = os.path.join(ROOT, ds + "-base.npy")
    if ds not in cache:
        B = np.load(base_path)
        Q = np.load(os.path.join(ROOT, ds + "-query.npy"))
        tp = os.path.splitext(base_path)[0] + "-truth100.npy"
        T = np.load(tp) if os.path.exists(tp) else cs.exact_topk(B, Q, 100)
        cache[ds] = (B, Q, T)
        print("loaded", ds, B.shape, flush=True)
    B, Q, T = cache[ds]
    if dtype:
        os.environ["SEEKDB_CUVS_DTYPE"] = dtype
    else:
        os.environ.pop("SEEKDB_CUVS_DTYPE", None)
    cs.apply_config(cfg)
    try:
        h, t = br.build(B)
    except RuntimeError as exc:
        print("%-13s %-10s BUILD_FAILED %s" % (ds, name, exc), flush=True)
        continue
    I, _ = br.search(h, Q, 100)
    print("%-13s %-10s build=%6.2f r10=%.5f r100=%.5f" % (
        ds, name, t, cs.recall(I, T, 10), cs.recall(I, T, 100)), flush=True)
    br.free(h)
print("ALGO_TEST_DONE", flush=True)
