# 检索阈值校准记录（2026-10-22，P4-4）

> 用途：RET-001 的绝对下限校准证据。所有数字来自本地真实 TEI（`bge-large-zh-v1.5`，1024 维）
> + 真实 PostgreSQL（5434 容器，独立测试库 `aca_rag_calib_test`）的一次性实验，脚本为
> 临时探针，未提交。**结论包含未达成项，不能只摘取有利数字。**

## 实现口径

`Retriever.search` 在最小—最大归一化**之前**先做绝对下限过滤：

- dense：原始余弦 `>= retrieval_min_dense`（默认 `0.35`）；
- sparse：`ts_rank`（PG）或命中率（内存）`>= retrieval_min_sparse`（默认 `0.01`）；
- 过滤后的候选才归一化、按 0.7/0.3 混合，最后仍按 `retrieval_min_score=0.25` 过滤。

这修掉了 RET-001 的根因：唯一弱正候选会被 `_normalise` 抬成 1.0，绕过下限。

## 语料与查询集

- 语料：8 条文档（`rag/retriever.py`、`rag/store.py`、`rag/indexer.py`、`rag/chunker.py`、
  `memory/embeddings.py`、`graph/verification.py`、`workspace/watcher.py`、`tools/shell.py`），
  每条约 4 行说明。
- 查询集 20 条：精确标识符 6、改写表达 6、无关查询 8。

## 实测分值（top1）

| 类别 | 查询数 | dense 原始余弦范围 | sparse 范围 | 备注 |
|---|---|---|---|---|
| 精确标识符 | 6 | 0.3813 – 0.5800 | 0.0991 – 0.2562（5 条命中） | `load_balancer_retry_policy` 在语料中不存在，sparse 为空（语料问题，不算失败） |
| 改写表达 | 6 | 0.4510 – 0.5335 | 0.4450 – 0.4606（3 条命中） | 语义命中 6/6（dense top1 指向正确来源） |
| 无关查询 | 8 | 0.2513 – 0.4922 | 全部为空 | 8/8 的 sparse 为空 |

## 校准结论（含未达成项）

1. **`min_dense=0.35` 能拦截最弱候选，但拦不住大部分无关查询**：无关查询 dense top1 有 7/8
   落在 0.3979–0.4922，与命中查询区间（0.3813–0.58）重叠。提高阈值到 0.5 会误杀改写表达
   （0.4510/0.4732/0.4887/0.4979）与精确标识符（0.3813），因此**单一 dense 绝对下限在当前
   模型与语料上无法同时满足"无关查询 0 召回"和"精确标识符召回不降"**。
2. **`min_sparse=0.01` 是安全的**：精确标识符的 sparse 命中最低 0.0991，远离 0.01；无关查询
   sparse 全为空，不会误放。
3. 诚实边界：`bge-large-zh-v1.5` 是中文模型，英文代码文本的余弦分布被压缩（无关查询也在
   0.25–0.49），不能当作英文代码检索的最优校准基准。真正要满足 RET-001 的验收条件，需要
   换英文 embedding 模型（如 bge-small-en 一类）或引入 rerank/联合门（dense 高阈值或 sparse
   命中），这属于后续单元，本单元只交付"绝对下限在归一化前生效"的机制与默认值。

## 阈值选择

| 配置 | 值 | 依据 |
|---|---|---|
| `ACA_RETRIEVAL_MIN_DENSE` | 0.35 | 设计建议值；拦截最弱候选（`kubernetes ingress tls` 0.2513），不改小 |
| `ACA_RETRIEVAL_MIN_SPARSE` | 0.01 | 远低于精确标识符最低 sparse 0.0991，保留标识符召回 |
| `ACA_RETRIEVAL_MIN_SCORE` | 0.25 | 混合分下限，保持不变 |

## 复跑方式

本轮探针为一次性脚本（真实 TEI + 5434 容器 + 独立库 `aca_rag_calib_test`），未提交。
可复跑的单元级验证：

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_retriever_floor.py -q
```

该文件用 fake store 固定分数，验证"归一化前的绝对下限"机制本身；真实分布需按本文件
记录的语料/查询集重新采集。

## 遗留

- 无关查询 0 召回未达成（7/8 的 dense top1 ≥ 0.3979）；需要英文 embedding 或联合门/rerank，
  不在 P4-4 白名单内。
- `load_balancer_retry_policy` 是语料缺失导致 sparse 为空，不算阈值失败；重建语料后要重测。
