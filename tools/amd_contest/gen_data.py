#!/usr/bin/env python3
"""Generate deterministic 250K proxy datasets for local tuning.

No contest data is used or needed: three distributions cover the shapes the
official evaluator measures (SIFT-like 128d integer descriptors, clustered
256d embeddings, and high-intrinsic-dimension 256d unit vectors).
"""
import argparse
import os

import numpy as np


def sift_like(n, dim, nq, seed):
    """SIFT-like: clustered, sparse, integer 0..255 descriptor values."""
    rng = np.random.default_rng(seed)
    centers = rng.random((1024, dim)) * 255.0

    def sample(m):
        assign = rng.integers(0, centers.shape[0], m)
        v = centers[assign] + rng.normal(0.0, 14.0, (m, dim))
        keep = rng.random((m, dim)) < 0.30
        v = np.where(keep, v, 0.0)
        return np.clip(np.rint(v), 0, 255).astype(np.float32)

    return sample(n), sample(nq)


def mixture(n, dim, nq, clusters, noise, seed):
    """Clustered unit vectors, a stand-in for real embedding sets."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.0, (clusters, dim)).astype(np.float32)

    def sample(m):
        assign = rng.integers(0, clusters, m)
        v = centers[assign] + rng.normal(0.0, noise, (m, dim)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + np.float32(1e-9)
        return v

    return sample(n), sample(nq)


def sphere(n, dim, nq, seed):
    """Uniform on the unit sphere: the hard, high-intrinsic-dim case."""
    rng = np.random.default_rng(seed)

    def sample(m):
        v = rng.normal(0.0, 1.0, (m, dim)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + np.float32(1e-9)
        return v

    return sample(n), sample(nq)


DATASETS = {
    "sift250k": lambda: sift_like(250_000, 128, 4096, 20261029),
    "mix256": lambda: mixture(250_000, 256, 4096, 4096, 0.35, 7),
    "sphere256": lambda: sphere(250_000, 256, 4096, 11),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/amd/data")
    ap.add_argument("--datasets", nargs="+", default=sorted(DATASETS))
    ap.add_argument("--tsv", action="store_true", help="also write LOAD DATA TSV")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name in args.datasets:
        base, queries = DATASETS[name]()
        np.save(os.path.join(args.out, name + "-base.npy"),
                np.ascontiguousarray(base, dtype=np.float32))
        np.save(os.path.join(args.out, name + "-query.npy"),
                np.ascontiguousarray(queries, dtype=np.float32))
        print(name, base.shape, queries.shape, flush=True)
        if args.tsv:
            path = os.path.join(args.out, name + ".tsv")
            with open(path, "w") as fh:
                for row in range(base.shape[0]):
                    vals = ",".join(format(float(x), ".6g") for x in base[row])
                    fh.write(f"{row}\t[{vals}]\n")
            print("tsv", path, flush=True)
    print("DATA_OK", flush=True)


if __name__ == "__main__":
    main()
