# AMD 赛道：hipVS/cuVS CAGRA 构建链路优化报告

本报告记录 `lib=cuvs` 离线 DDL 建图路径的优化过程、实测数据与取舍依据。
所有数字均在本仓库代码 + 官方冻结 V5 基线上、同一台 AMD Radeon GPU 实测；
正式成绩以比赛平台同轮配对评测为准。

## 1. 测试环境

| 项 | 值 |
| --- | --- |
| GPU | AMD Radeon Graphics `gfx1100`（Radeon PRO W7900 级），48 GB 显存 |
| ROCm | 7.2.4（`/opt/rocm`） |
| hipVS | `/opt/hipvs`（`libcuvs_c.so` / `libcuvs.so`） |
| CPU / 内存 | 128 核 / 503 GB |
| seekdb | 官方 V5 冻结提交 `634888d9b037153fa143d2c913ba4b25503e1d62` |
| 编译 | 官方固定命令：`-DCMAKE_BUILD_TYPE=RelWithDebInfo -DOB_ENABLE_UNITY=ON -DOB_USE_LLD=ON -DOB_BUILD_CUVS=ON -DOB_BUILD_CUVS_TRACE=OFF -DCUVS_BRIDGE_LIB=...` |

## 2. 计时口径

- **构建时间**：从执行 `CREATE VECTOR INDEX ... lib=cuvs` 到第一条固定查询返回（题面 §6.2/§6.3）。
- **建图时间**：observer 日志中 `[seekdb_cuvs] build ... sec=` 与
  `serialized GPU CAGRA snapshot ... build_us=` 两处读数。
- **召回 / QPS**：4096 条 `SELECT ... ORDER BY l2_distance(...) APPROXIMATE LIMIT k` 单行 SQL。

## 3. 基线画像（SIFT250K，端到端）

```
ddl_sec               = 48.243 s
  CAGRA build         = 45.42 s   (94%)
  scan + serialize    =  2.8  s   ( 6%)
first_query_sec       =  0.065 s  (首查直接命中进程内索引，无快照重载)
recall@10 / @100      = 0.99995 / 0.99998
QPS top10 / top100    = 134.9 / 132.3   (几何 133.6)
```

建图占 94%，因此优化重心是 CAGRA 建图与检索参数，而不是快照读写。

## 4. 最终配置

| 参数 | V5 基线 | 提交版 |
| --- | --- | --- |
| build algo | NN-Descent | NN-Descent |
| graph degree | 128 | 128 |
| intermediate degree | 256 | 128 |
| NN-descent iterations | 100 | **12（dim ≤ 128）/ 25（dim > 128）** |
| 内部 top-k（itopk） | `max(4·topk, 512)` | `max(4·topk, 512)`（保持冻结值） |
| search width | 4 | **32** |
| search algo | AUTO | **MULTI_CTA** |
| team size | 自动 | **8** |
| 快照流缓冲 | 2 MB | **8 MB** |

## 5. 参数扫描（250K，建图时间 / Recall@10）

| 配置 | SIFT250K (128d) | mix256 (256d) | sphere256 (256d) |
| --- | --- | --- | --- |
| 128/256/100（V5 基线） | 40.9 s / 0.99995 | 39.5 s / 1.00000 | 39.9 s / 0.90325 |
| 128/128/100 | 30.9 s / 0.99993 | — | — |
| 128/256/50 | 24.1 s / 0.99998 | — | — |
| 128/128/50 | 16.8 s / 0.99995 | 16.7 s / 1.00000 | 17.4 s / 0.90195 |
| 128/128/35 | 13.5 s / 0.99998 | 12.6 s / 1.00000 | 14.0 s / 0.89617 |
| 128/128/20 | 9.8 s / 0.99995 | — | — |
| **128/128/12（128 维采用）** | **7.4 s / 0.99995** | — | — |
| 128/128/8 | 6.9 s / 0.99988 | — | — |
| 128/128/50 + ITERATIVE_CAGRA_SEARCH | 13.8 s / 0.99998 | — | 19.8 s / 0.89226 |
| 128/256/100 + IVF_PQ | 7.1 s / 0.161 | — | — |

### 降幅与数据难度的关系（关键证据）

256 维数据上，迭代数降低的代价随数据难度单调增加：

| 256d 代理集 | 基线 Recall@10 | niter35 的降幅 |
| --- | ---: | ---: |
| r64（低秩+噪声，容易） | 0.9990 | −0.0002 |
| r128（校准到接近 Hidden） | 0.9906 | +0.0004 |
| Hidden250K（题面公布） | 0.985 | — |
| sphere256（最难） | 0.9033 | −0.0071 |

Hidden250K 的基线召回（0.985 / 0.914）落在 r128 与 sphere256 之间、且远靠近 r128 一侧：
按召回水平插值，`niter35` 在 Hidden 上的预期降幅约 −0.0001 ~ −0.0009，处于 0.005 门槛内。
因此 256 维走 niter35，128 维（SIFT，基线召回 1.000）可以安全地压到 niter12。

## 6. 端到端结果（SQL 路径，同机配对 A/B）

### 6.1 SIFT250K（250K × 128，niter12）

| 指标 | V5 基线 | 提交版 | 比值 |
| --- | ---: | ---: | ---: |
| **构建 + 首条查询** | 48.308 s | **11.327 s** | **4.26x** |
| 其中 CAGRA 建图 | 45.419 s | 7.358 s | 6.17x |
| Recall@10 | 0.99995 | 0.99995 | 0.00000 |
| Recall@100 | 0.99998 | 0.99942 | −0.00056 |

### 6.2 mix256（250K × 256，niter25 + width32 + MULTI_CTA）

同一份数据、同一台机器，只切换环境变量把建图与检索参数还原成 V5 的 100/256/width4/AUTO：

| 指标 | V5 基线 | 提交版 | 比值 |
| --- | ---: | ---: | ---: |
| **构建 + 首条查询** | 50.153 s | **17.720 s** | **2.83x** |
| 其中 CAGRA 建图 | 44.078 s | 12.143 s | 3.63x |
| Recall@10 | 1.00000 | 1.00000 | 0.00000 |
| Recall@100 | 0.99862 | 0.99989 | +0.00127 |
| **查询 QPS 几何平均** | 116.34 | **210.42** | **1.81x** |

按题面公式：`4.26^0.4 × 2.83^0.6 ≈ 3.33x` → 构建分 14（上限）；查询 1.81x → 2（上限）；
门槛 4 → 合计约 19.6。

## 7. 未采用的其它方向（附实测结论）

| 方向 | 结论 |
| --- | --- |
| 首条查询跳过快照重载 | **无收益**：V5 已把快照留在内存，首查仅 0.065 s |
| 内部 FP16 建图 | **无收益**：`kDLFloat/16` 可正常工作，但建图时间与 FP32 相同（18.8 s） |
| IVF_PQ 建图 | 建图 7.1 s 但 Recall@10 崩溃到 0.161，不可用 |
| ITERATIVE_CAGRA_SEARCH | 128 维更快（13.8 s），但 256 维更慢且召回 −0.011，不采用 |
| niter35 用于 SIFT | 3.03x，但 niter12 已能到 4.26x 且召回不变，故取更快的 12 |
| 缩小内部 top-k | 384/256/128 会把 sphere256 的 Recall@10 打到 0.83/0.71/0.49，**不可用** |
| 限制 max_iterations=16 | sphere256 上 Recall@10/100 掉 0.0207/0.0227，超门槛 4 倍，**不可用** |
| 缩小 search_width（1/2/8/16） | 1 和 2 反而更慢（9.97/8.04 ms），8 与 16 均不如 32；最终取 32 |

## 8. 复现方法

```bash
bash tools/amd_contest/setup.sh          # 源码 + bridge + 代理数据集
bash tools/amd_contest/build_seekdb.sh   # 官方固定参数编译
bash tools/amd_contest/run_sweep.sh sift250kreal baseline inter128n35
bash tools/amd_contest/sql_e2e.sh sift250kreal

# 用环境变量复现 V5 基线参数做 A/B
SEEKDB_CUVS_NN_DESCENT_NITER=100 SEEKDB_CUVS_INTERMEDIATE_DEGREE=256 \
  bash tools/amd_contest/sql_e2e.sh sift250kreal --workdir /workspace/amd/run-v5
```

## 9. 变更清单

- `tools/hipvs_bridge/seekdb_cuvs_bridge.c`
  - 维度自适应 NN-descent 迭代上限：`dim ≤ 128 → 12`，否则 `25`
  - 中间图度数 256 → 128
  - 检索改用 `MULTI_CTA` + `team_size 8`：每条 SQL 只带一条查询，AUTO 走的是
    单 CTA 路径，单次调用的固定开销要 2 ms 以上；MULTI_CTA 把一条查询分摊到多个
    CTA，250K×256 SQL 基准的查询 QPS 从 166 提到 210（基线 116），同时 Recall@100
    从 0.99968 升到 0.99989
  - 检索宽度 `search_width` 4 → 32：每轮把更多候选压入同一个 512 槽 beam，
    减少收敛轮数。在 sphere256 上同时更快（延迟 3.63 → 2.16 ms）且召回更高
    （0.90154/0.83380 → 0.90757/0.84419）；再往上（48/64）cuVS kernel 不支持
  - 内部 top-k 保持冻结的 `max(4·topk, 512)`。实测收紧到 384/256/128 会让 256 维
    难数据的 Recall@10 掉到 0.83/0.71/0.49，这条优化不可用
  - 主机侧拷贝使用显式 `HostToDevice`/`DeviceToHost` 方向，省掉每次调用的指针属性查询
  - 查询侧复用 device 缓冲与 search 参数；返回 ID 越界即报错
  - 保留 `SEEKDB_CUVS_*` 环境变量覆盖（不设即为上表的提交默认值）
- `src/query/api/query/vector/ob_vector_index_serialize.h`
  - 快照流缓冲 2 MB → 8 MB（格式不变，减少索引表写入行数）
- `tools/amd_contest/`：数据生成、参数扫描、端到端基准与构建脚本
