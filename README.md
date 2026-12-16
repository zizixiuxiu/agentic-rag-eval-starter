# agentic-rag-eval-starter

企业多系统只读串联 Agent、标准只读 MCP 工具层、混合检索 RAG、全链路 Trace 可观测与异步 Golden Eval 回归评测工程脚手架（全程使用 100% 脱敏合成工业数据）。

## 核心目标与四层架构
1. **数据层（`src/db/`）**：SQLite WAL + `BEGIN IMMEDIATE` + 外键约束，打通 `erp_orders`（订单）、`sku_catalog`（报价/手册锚点）与 `mes_progress`（车间工序）三系统，并验证联合索引最左前缀与覆盖索引（`EXPLAIN QUERY PLAN` 零回表）。
2. **只读 MCP 与缓存层（`src/mcp_server/` & `src/cache/`）**：线程安全 O(1) `LRUCache` + TTL，双层 SQL 只读防线（AST/语义白名单校验 + `file:...?mode=ro` 内核只读连接 + 自动 `LIMIT 50`），支持 JSON-RPC 2.0 stdio 服务。
3. **检索与 Agent 管道层（`src/rag/` & `src/agent/`）**：纯 Python `BM25` + TF-IDF 余弦双路检索与 RRF（`k=60`）融合；指数退避 + Full Jitter + 幂等去重；静态 `[SYSTEM]+[TOOLS]` 置顶生成不变 `prefix_hash` 以命中 KV Prefix Cache；4 段式零幻觉门控管道（越权注入拦截 -> 意图路由 -> MCP+RAG 溯源 -> 拒答兜底）。
4. **可观测与自动化评测层（`src/observability/` & `src/eval/`）**：`TraceCollector` 记录请求级 Trace/Span 耗时并支持 JSONL 与 Langfuse 兼容事件导出；`asyncio` 并发评测器在 32 条黄金数据集上执行门禁回归与 `BM25` vs `Vector` vs `Hybrid` 消融评测。

## 快速验证命令
```bash
source .venv/bin/activate
ruff check src tests
pytest -q
PYTHONPATH=src python -m eval.runner --ci

# 分阶段实战演示
PYTHONPATH=src python -m db.demo_sprint1
PYTHONPATH=src python -m mcp_server.demo_sprint2
PYTHONPATH=src python -m agent.demo_sprint3
```

## Sprint 4 实测门禁结果（32 题黄金评测集 · 8 并发）
| 指标 | 实测结果 |
| --- | --- |
| Golden Eval 总通过率 | **32 / 32 (100.0%)** |
| 越权改价 / 删单 / SQL 注入拦截率 | **100.0% (6 / 6)** |
| 未知订单 / 未知 SKU / 域外问题防编造拒答率 | **100.0% (5 / 5)** |
| 正常问答引用溯源覆盖率 | **100.0%** |
| 跨请求 KV `prefix_hash` 唯一数 | **1（100% 前缀不变性）** |
| Retrieval Ablation（BM25 / Vector / Hybrid RRF） | **Recall@1=1.0000 · Recall@2=1.0000 · MRR=1.0000 · EmptyRefusal=1.0000** |
| 8 并发端到端延迟样本 | **avg=16.428 ms · P50=1.441 ms · P95=72.142 ms** |

## 文档索引
- [RFC-001：项目立项、3 系统数据模型、DoD 与研发规范](docs/RFC-001.md)
