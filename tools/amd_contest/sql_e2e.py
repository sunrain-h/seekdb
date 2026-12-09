#!/usr/bin/env python3
"""End-to-end SQL benchmark of the contest DDL/query path (development harness).

It reproduces the scored sequence as closely as the public material allows:
  1. start observer with the hipVS bridge,
  2. create table + LOAD DATA of the base vectors (before the clock starts),
  3. time CREATE VECTOR INDEX ... lib=cuvs plus the first fixed query,
  4. recall@10 / recall@100 and QPS for 4096 single-row ANN queries.

The official grader remains the only source of a contest score.
"""
import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

import numpy as np

MYSQL = ["mysql", "--protocol=TCP", "--connect-timeout=5", "--local-infile=1",
         "-h127.0.0.1", "-uroot", "-N", "-B", "-A", "--default-character-set=utf8mb4"]
CUDS_MARK = "[OBVSAG][cuVS]"
# Every statement runs in a fresh client session, so session timeouts are
# re-applied on each call.
SESSION_PREFIX = ("set ob_query_timeout=300000000; set ob_trx_timeout=300000000;\n")


def sql(port, text, timeout=1800):
    cmd = MYSQL + [f"-P{port}"]
    res = subprocess.run(cmd, input=SESSION_PREFIX + text, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         timeout=timeout)
    if res.returncode:
        raise RuntimeError(f"mysql failed ({res.returncode}): {res.stderr[-4000:]}")
    return res.stdout


def vector_literal(row):
    return "[" + ",".join(format(float(x), ".6g") for x in row) + "]"


def write_tsv(base, path):
    if os.path.exists(path):
        return
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        for row in range(base.shape[0]):
            fh.write(f"{row}\t{vector_literal(base[row])}\n")
    os.replace(tmp, path)


def wait_ready(port, log_path, timeout=240):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            sql(port, "select 1;", timeout=10)
            return
        except Exception:
            time.sleep(1)
    tail = ""
    if os.path.exists(log_path):
        with open(log_path, "r", errors="replace") as fh:
            tail = fh.read()[-6000:]
    raise RuntimeError("observer did not become ready\n" + tail)


def start_observer(args):
    exe = os.path.join(args.src, "build_release", "src", "observer", "seekdb")
    if not os.path.exists(exe):
        raise SystemExit(f"missing seekdb binary: {exe}")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(
        [os.path.dirname(os.path.abspath(args.bridge)), "/opt/hipvs/lib", "/opt/rocm/lib",
         env.get("LD_LIBRARY_PATH", "")])
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", args.port))
    os.makedirs(args.workdir, exist_ok=True)
    log_path = os.path.join(args.workdir, "observer.stdout.log")
    cmd = [exe, "--nodaemon", "--port", str(args.port),
           "--base-dir", args.workdir,
           "--data-dir", os.path.join(args.workdir, "store"),
           "--parameter", "__min_full_resource_pool_memory=2147483648",
           "--parameter", "memory_budget=16G",
           "--parameter", "cpu_count=16",
           "--parameter", "datafile_size=8G",
           "--parameter", "datafile_maxsize=48G",
           "--parameter", "log_disk_size=8G",
           "--parameter", "local_ip=127.0.0.1"]
    stream = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    stream.close()
    return proc, env


def stop_observer(proc):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)


def cuvs_log_lines(workdir):
    out = []
    log_dir = os.path.join(workdir, "log")
    if not os.path.isdir(log_dir):
        return out
    for name in sorted(os.listdir(log_dir)):
        if not name.endswith(".log"):
            continue
        path = os.path.join(log_dir, name)
        try:
            with open(path, "r", errors="replace") as fh:
                for line in fh:
                    if CUDS_MARK in line or "seekdb_cuvs" in line:
                        out.append(line.rstrip())
        except OSError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/workspace/amd/seekdb")
    ap.add_argument("--bridge", default="/workspace/amd/bridge/libseekdb_cuvs_bridge.so")
    ap.add_argument("--base", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--truth", default="")
    ap.add_argument("--workdir", default="/workspace/amd/run-e2e")
    ap.add_argument("--port", type=int, default=2982)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="delete the workdir first")
    args = ap.parse_args()

    base = np.load(args.base)
    queries = np.load(args.query)
    truth_path = args.truth or (os.path.splitext(args.base)[0] + "-truth100.npy")
    truth = np.load(truth_path)
    rows, dim = base.shape
    print(f"base={base.shape} queries={queries.shape}", flush=True)

    if args.fresh and os.path.isdir(args.workdir):
        shutil.rmtree(args.workdir)
    tsv = os.path.join(args.workdir, "base.tsv")
    os.makedirs(args.workdir, exist_ok=True)
    t0 = time.time()
    write_tsv(base, tsv)
    print(f"tsv ready in {time.time() - t0:.1f}s: {tsv}", flush=True)

    proc, _env = start_observer(args)
    summary = dict(dataset=os.path.basename(args.base), rows=rows, dim=dim)
    try:
        wait_ready(args.port, os.path.join(args.workdir, "observer.stdout.log"))
        print("observer ready", flush=True)
        sql(args.port, "alter system set ob_vector_memory_limit_percentage=30;"
                       " drop database if exists amd; create database amd;")
        sql(args.port, f"use amd; drop table if exists items;"
                       f" create table items(id bigint primary key, v vector({dim}));")
        t0 = time.time()
        sql(args.port, f"use amd; load data local infile '{tsv}' into table items"
                       " fields terminated by '\\t' lines terminated by '\\n' (id,v);",
            timeout=3600)
        summary["load_sec"] = round(time.time() - t0, 2)
        count = sql(args.port, "select count(*) from amd.items;").strip()
        print(f"loaded rows={count} load_sec={summary['load_sec']}", flush=True)
        if int(count) != rows:
            raise RuntimeError(f"row count mismatch: {count} != {rows}")

        probe = vector_literal(queries[0])
        t0 = time.perf_counter()
        sql(args.port, "use amd; create vector index idx on items(v)"
                       " with (distance=l2,type=hnsw,lib=cuvs,m=16,ef_construction=200,ef_search=64);",
            timeout=3600)
        summary["ddl_sec"] = round(time.perf_counter() - t0, 3)
        t1 = time.perf_counter()
        first = sql(args.port, f"use amd; select id from items order by l2_distance(v,'{probe}')"
                               " approximate limit 10;", timeout=1800)
        summary["first_query_sec"] = round(time.perf_counter() - t1, 3)
        summary["build_and_first_query_sec"] = round(time.perf_counter() - t0, 3)
        first_ids = [int(x) for x in first.split()]
        if len(first_ids) != 10 or len(set(first_ids)) != 10:
            raise RuntimeError(f"first query returned invalid ids: {first_ids}")
        print(json.dumps(summary), flush=True)

        qps = {}
        recalls = {}
        for k in (10, 100):
            statements = "\n".join(
                f"select id from amd.items order by l2_distance(v,'{vector_literal(q)}')"
                f" approximate limit {k};" for q in queries)
            t0 = time.perf_counter()
            out = sql(args.port, statements, timeout=3600)
            elapsed = time.perf_counter() - t0
            found = np.array(out.split(), dtype=np.int64)
            if found.size != queries.shape[0] * k:
                raise RuntimeError(f"top{k}: got {found.size} ids, want {queries.shape[0] * k}")
            found = found.reshape(queries.shape[0], k)
            hits = 0
            for i in range(queries.shape[0]):
                hits += len(set(found[i].tolist()) & set(truth[i, :k].tolist()))
            recalls[f"recall_at_{k}"] = round(hits / float(queries.shape[0] * k), 5)
            qps[f"qps_top{k}"] = round(queries.shape[0] / elapsed, 2)
            print(json.dumps(dict(k=k, recall=recalls[f"recall_at_{k}"],
                                  qps=qps[f"qps_top{k}"], sec=round(elapsed, 2))), flush=True)
        summary.update(recalls)
        summary.update(qps)
        summary["qps_geo"] = round(float(np.sqrt(qps["qps_top10"] * qps["qps_top100"])), 2)
        summary["cuvs_log"] = cuvs_log_lines(args.workdir)
        print("E2E_SUMMARY " + json.dumps(summary), flush=True)
    finally:
        if args.keep:
            print("observer left running on port", args.port, flush=True)
        else:
            stop_observer(proc)
    print("E2E_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
