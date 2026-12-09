#!/usr/bin/env python3
"""Standalone CAGRA sweep over the seekdb hipVS bridge (development harness).

It measures, for every parameter configuration:
  * CAGRA build wall time (GPU, includes host->device copy)
  * Recall@10 / Recall@100 against exact numpy ground truth
  * single-row query latency (the unit the contest SQL path pays)
  * batched throughput

The bridge reads SEEKDB_CUVS_* environment variables per call, so one compiled
.so is enough to sweep every configuration.

Usage:
  python3 cagra_sweep.py --base sift250k-base.npy --query sift250k-query.npy \
      --configs baseline niter50 inter128 --out sweep-sift.json
"""
import argparse
import ctypes
import json
import os
import statistics
import sys
import time

import numpy as np

ENV_KEYS = (
    "SEEKDB_CUVS_BUILD_ALGO",
    "SEEKDB_CUVS_GRAPH_DEGREE",
    "SEEKDB_CUVS_INTERMEDIATE_DEGREE",
    "SEEKDB_CUVS_NN_DESCENT_NITER",
    "SEEKDB_CUVS_SEARCH_WIDTH",
    "SEEKDB_CUVS_SEARCH_ITOPK_MIN",
    "SEEKDB_CUVS_SEARCH_ITOPK_FACTOR",
)

# name -> (build_algo, degree, intermediate, niter, width, itopk_min)
CONFIGS = {
    "baseline":  (1, 128, 256, 100, 4, 512),
    "niter70":   (1, 128, 256, 70, 4, 512),
    "niter50":   (1, 128, 256, 50, 4, 512),
    "niter35":   (1, 128, 256, 35, 4, 512),
    "niter25":   (1, 128, 256, 25, 4, 512),
    "inter128":  (1, 128, 128, 100, 4, 512),
    "inter128n50": (1, 128, 128, 50, 4, 512),
    "inter128n35": (1, 128, 128, 35, 4, 512),
    "deg96":     (1, 96, 192, 100, 4, 512),
    "deg64":     (1, 64, 128, 100, 4, 512),
    "deg64w8":   (1, 64, 128, 100, 8, 1024),
    "deg64w16":  (1, 64, 128, 100, 16, 2048),
    "deg96n50":  (1, 96, 192, 50, 4, 512),
    "ivfpq":     (0, 128, 256, 100, 4, 512),
}


class Bridge:
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        f32 = ctypes.POINTER(ctypes.c_float)
        u32 = ctypes.POINTER(ctypes.c_uint)
        self.lib.seekdb_cuvs_build.restype = ctypes.c_void_p
        self.lib.seekdb_cuvs_build.argtypes = [f32, ctypes.c_long, ctypes.c_long]
        self.lib.seekdb_cuvs_search.restype = ctypes.c_int
        self.lib.seekdb_cuvs_search.argtypes = [
            ctypes.c_void_p, f32, ctypes.c_long, ctypes.c_long, u32, f32]
        self.lib.seekdb_cuvs_free.restype = None
        self.lib.seekdb_cuvs_free.argtypes = [ctypes.c_void_p]

    def build(self, base):
        n, dim = base.shape
        ptr = base.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        t0 = time.perf_counter()
        handle = self.lib.seekdb_cuvs_build(ptr, n, dim)
        elapsed = time.perf_counter() - t0
        if not handle:
            raise RuntimeError("seekdb_cuvs_build returned NULL")
        return handle, elapsed

    def search(self, handle, queries, topk):
        nq = queries.shape[0]
        ids = np.empty((nq, topk), dtype=np.uint32)
        dist = np.empty((nq, topk), dtype=np.float32)
        rc = self.lib.seekdb_cuvs_search(
            handle,
            queries.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nq, topk,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint)),
            dist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        if rc != 0:
            raise RuntimeError(f"seekdb_cuvs_search rc={rc} nq={nq} topk={topk}")
        return ids, dist

    def free(self, handle):
        self.lib.seekdb_cuvs_free(handle)


def exact_topk(base, queries, k):
    """Exact L2 top-k ids per query, in chunks to bound host memory."""
    n, dim = base.shape
    base_sq = np.einsum("ij,ij->i", base, base, dtype=np.float32)
    out = np.empty((queries.shape[0], k), dtype=np.int64)
    step = 256
    for start in range(0, queries.shape[0], step):
        q = queries[start:start + step]
        dist = q @ base.T
        dist *= np.float32(-2.0)
        dist += base_sq[None, :]
        part = np.argpartition(dist, k - 1, axis=1)[:, :k]
        sub = np.take_along_axis(dist, part, axis=1)
        order = np.argsort(sub, axis=1)
        out[start:start + step] = np.take_along_axis(part, order, axis=1)
    return out


def recall(found, truth, k):
    hits = 0
    for row in range(found.shape[0]):
        hits += len(set(found[row, :k].tolist()) & set(truth[row, :k].tolist()))
    return hits / float(found.shape[0] * k)


def latency_ms(bridge, handle, queries, topk, repeats):
    times = []
    for i in range(repeats):
        q = np.ascontiguousarray(queries[i % queries.shape[0]:i % queries.shape[0] + 1])
        t0 = time.perf_counter()
        bridge.search(handle, q, topk)
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def apply_config(cfg):
    algo, degree, inter, niter, width, itopk = cfg
    os.environ["SEEKDB_CUVS_BUILD_ALGO"] = str(algo)
    os.environ["SEEKDB_CUVS_GRAPH_DEGREE"] = str(degree)
    os.environ["SEEKDB_CUVS_INTERMEDIATE_DEGREE"] = str(inter)
    os.environ["SEEKDB_CUVS_NN_DESCENT_NITER"] = str(niter)
    os.environ["SEEKDB_CUVS_SEARCH_WIDTH"] = str(width)
    os.environ["SEEKDB_CUVS_SEARCH_ITOPK_MIN"] = str(itopk)
    return dict(algo=algo, degree=degree, intermediate=inter, niter=niter,
                width=width, itopk_min=itopk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default="/workspace/amd/bridge/libseekdb_cuvs_bridge.so")
    ap.add_argument("--base", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--configs", nargs="+", default=["baseline"])
    ap.add_argument("--truth", default="")
    ap.add_argument("--build-repeat", type=int, default=2)
    ap.add_argument("--latency-repeat", type=int, default=120)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = np.load(args.base)
    queries = np.load(args.query)
    print(f"base={base.shape} queries={queries.shape}", flush=True)

    truth_path = args.truth or (os.path.splitext(args.base)[0] + "-truth100.npy")
    if os.path.exists(truth_path):
        truth = np.load(truth_path)
        print(f"truth loaded from {truth_path}", flush=True)
    else:
        t0 = time.perf_counter()
        truth = exact_topk(base, queries, 100)
        np.save(truth_path, truth)
        print(f"truth computed in {time.perf_counter() - t0:.1f}s -> {truth_path}", flush=True)

    bridge = Bridge(args.bridge)
    results = []
    for name in args.configs:
        if name not in CONFIGS:
            raise SystemExit(f"unknown config {name}; known: {', '.join(sorted(CONFIGS))}")
        params = apply_config(CONFIGS[name])
        handle, first = bridge.build(base)
        build_times = [first]
        for _ in range(max(0, args.build_repeat - 1)):
            bridge.free(handle)
            handle, dt = bridge.build(base)
            build_times.append(dt)
        ids, _ = bridge.search(handle, queries, 100)
        r10 = recall(ids, truth, 10)
        r100 = recall(ids, truth, 100)
        lat10 = latency_ms(bridge, handle, queries, 10, args.latency_repeat)
        lat100 = latency_ms(bridge, handle, queries, 100,
                            max(20, args.latency_repeat // 4))
        row = dict(config=name, **params,
                   build_sec=min(build_times),
                   build_secs=[round(x, 3) for x in build_times],
                   recall_at_10=round(r10, 5), recall_at_100=round(r100, 5),
                   latency_top10_ms=round(lat10, 3), latency_top100_ms=round(lat100, 3))
        results.append(row)
        print(json.dumps(row), flush=True)
        bridge.free(handle)

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)
    print("SWEEP_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
