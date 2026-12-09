# seekdb 在 AMD GPU 上的 CAGRA 索引优化

这项优化面向 AMD Radeon GPU 上的 seekdb 向量索引。通过 SQL 创建 `lib=cuvs` 索引时，seekdb 使用 hipVS/cuVS CAGRA 建图。本分支调整建图迭代次数与搜索参数，并减少快照写入时的重复数据。

## 优化内容

| 环节 | 实现 |
| --- | --- |
| GPU 建图 | 使用 NN-Descent，将中间图度数从 256 调到 128，最终图度数为 128。向量维度不超过 128 时迭代上限为 6，超过 128 时为 18。 |
| GPU 查询 | 使用 `MULTI_CTA` 分摊单条查询的搜索工作，搜索宽度为 32，团队大小为 8。桥接层为同一个索引复用设备缓冲和查询参数。 |
| 快照写入 | 将序列化输出缓冲从 2 MiB 增至 8 MiB。当 hipVS 支持从 CAGRA 索引取回向量时，快照省去适配层的一份重复向量数据。 |

## 本地数据对照

每组数据在同一 AMD GPU 上运行三轮。建图耗时取 GPU 桥接层建图调用的中位数，Recall@100 差值为优化配置的最低值减去对照配置的中位数。

| 合成数据 | 对照 / 优化迭代上限 | 对照建图 | 优化建图 | Recall@100 差值 |
| --- | ---: | ---: | ---: | ---: |
| SIFT 风格 128 维 | 12 / 6 | 6.157 秒 | 4.316 秒 | −0.00306 |
| 聚类向量 256 维 | 25 / 18 | 10.104 秒 | 8.231 秒 | +0.00006 |
| 单位球面 256 维 | 25 / 18 | 10.525 秒 | 8.115 秒 | −0.00331 |

## 构建与验证

在配有 AMD GPU 的 Linux 环境中安装 ROCm、hipVS、seekdb 构建依赖、Python 3（含 NumPy）和 MySQL 客户端。检出当前分支后，在源码根目录运行以下命令。

```bash
src_dir="$PWD"
bridge_dir="$src_dir/build_hipvs"
bridge="$bridge_dir/libseekdb_cuvs_bridge.so"

bash tools/hipvs_bridge/build.sh "$bridge"
(cd deps/init && bash dep_create.sh)
SRC="$src_dir" BRIDGE="$bridge" bash tools/amd_contest/build_seekdb.sh
```

端到端脚本创建独立的 seekdb 实例，测量从 `CREATE VECTOR INDEX` 到首条查询返回的时间，以及后续单条 SQL 查询的 Recall@10、Recall@100 和 QPS。以下示例使用 250,000 条合成向量。

```bash
run_dir=$(mktemp -d "$src_dir/amd-e2e.XXXXXX")
data_dir="$run_dir/data"
python3 tools/amd_contest/gen_data.py --out "$data_dir" --datasets mix256

OPENBLAS_NUM_THREADS=16 python3 - "$data_dir" <<'PY'
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "tools/amd_contest")
from cagra_sweep import exact_topk

data = Path(sys.argv[1])
base = np.load(data / "mix256-base.npy")
queries = np.load(data / "mix256-query.npy")
np.save(data / "mix256-base-truth100.npy", exact_topk(base, queries, 100))
PY

SEEKDB_CUVS_LOG=1 python3 -u tools/amd_contest/sql_e2e.py \
  --src "$src_dir" --bridge "$bridge" \
  --base "$data_dir/mix256-base.npy" --query "$data_dir/mix256-query.npy" \
  --workdir "$run_dir/sql"
```

终端的 `E2E_SUMMARY` 包含建图阶段、首查、召回率与查询吞吐结果。测试目录会保存数据库、日志和数据集，建议预留至少 20 GiB 可用空间。

## 代码入口

- [hipVS 桥接层](tools/hipvs_bridge/seekdb_cuvs_bridge.c)负责建图参数、检索和设备缓冲。
- [seekdb 向量索引适配层](src/oblib/lib/vector/ob_vsag_adaptor.cpp)处理 CAGRA 快照的写入与加载。
- [端到端验证脚本](tools/amd_contest/sql_e2e.py)通过 SQL 驱动索引构建与检索。

许可证沿用上游的 [Apache License 2.0](LICENSE)。参见 [NOTICE](NOTICE)。
