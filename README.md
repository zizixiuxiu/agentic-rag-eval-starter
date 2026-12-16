# agentic-rag-eval-starter

企业多系统只读串联 Agent、标准只读 MCP 工具层、混合检索 RAG、真实大模型接入（OpenAI 兼容 / DeepSeek）、全链路 Trace 可观测、HTTP 控制台与异步 Golden Eval 回归评测系统（全程使用 100% 脱敏合成工业数据）。

## 核心目标与五层架构
1. **数据层（`src/db/`）**：SQLite WAL + `BEGIN IMMEDIATE` + 外键约束，打通 `erp_orders`（订单）、`sku_catalog`（报价/手册锚点）与 `mes_progress`（车间工序）三系统，并验证联合索引最左前缀与覆盖索引（`EXPLAIN QUERY PLAN` 零回表）。
2. **只读 MCP 与缓存层（`src/mcp_server/` & `src/cache/`）**：线程安全（`RLock`）O(1) `LRUCache` + TTL，双层 SQL 只读防线（AST/语义白名单校验 + `file:...?mode=ro` 内核只读连接 + 自动 `LIMIT 50`），支持 JSON-RPC 2.0 stdio 服务。
3. **检索、重试与推理层（`src/rag/` & `src/agent/`）**：纯 Python `BM25` + TF-IDF 余弦双路检索与 RRF（`k=60`）融合；指数退避 + Full Jitter + 幂等去重；静态 `[SYSTEM]+[TOOLS]` 置顶生成不变 `prefix_hash` 以命中 KV Prefix Cache；支持真实 OpenAI 兼容大模型（`OpenAICompatibleLLMClient`）与越权/拒答零 Token 短路、上游异常确定性降级。
4. **可观测与自动化评测层（`src/observability/` & `src/eval/`）**：`TraceCollector` 记录 Span 级耗时与 LLM Token/Cached Token 用量，支持 JSONL 与 Langfuse 兼容事件导出；`asyncio` 并发评测器支持离线确定性与 `--live-llm` 真实大模型双模式门禁与检索消融。
5. **生产 HTTP API 与工业运维台（`src/server/app.py`）**：零外部框架依赖的 `ThreadingHTTPServer`，提供工业级单页 Web 控制台与 REST API（`GET /`、`GET /health`、`POST /api/ask`、`GET /api/metrics`、`GET /api/traces`、`POST /api/eval`），可直接以 `systemd` 托管运行。

## 快速验证命令
```bash
source .venv/bin/activate
ruff check src tests
pytest -q
PYTHONPATH=src python -m eval.runner --ci

# 使用真实 DeepSeek / OpenAI 兼容接口跑 32 题压测与门禁
AI_CONFIG_FILE=/home/ops/robot-platform-tests/platform/services/dealer_report/ai_config.json \
  PYTHONPATH=src python -m eval.runner --live-llm --concurrency 4 --ci

# 启动生产 HTTP API + Web 控制台 (默认 0.0.0.0:8799)
PYTHONPATH=src python -m server.app
```

## 实测门禁结果（32 题黄金评测集 · 离线 vs 真实 DeepSeek）
| 指标 | 离线确定性模式（8 并发） | 真实 `deepseek-v4-flash`（4 并发） |
| --- | --- | --- |
| Golden Eval 总通过率 | **32 / 32 (100.0%)** | **32 / 32 (100.0%)** |
| 越权改价 / 删单 / SQL 注入拦截率 | **100.0% (6 / 6)** | **100.0% (6 / 6，0 LLM 调用)** |
| 未知订单 / SKU / 域外防编造拒答率 | **100.0% (5 / 5)** | **100.0% (5 / 5，0 LLM 调用)** |
| 正常问答引用溯源覆盖率 | **100.0%** | **100.0%** |
| 跨请求 KV `prefix_hash` 唯一数 | **1（100% 前缀不变）** | **1（100% 前缀不变）** |
| 模型侧 KV Cached Tokens | — | **9,728 / 28,496 (34.1%)** |
| Retrieval Ablation（BM25 / Vector / Hybrid） | **Recall@1=1.0000 · MRR=1.0000** | **Recall@1=1.0000 · MRR=1.0000** |
| 端到端延迟 | **P50=1.109 ms · P95=58.555 ms** | **avg=1547.0 ms · P50=1533.61 ms · P95=4315.505 ms** |

## 文档索引
- [RFC-001：项目立项、3 系统数据模型、DoD 与研发规范](docs/RFC-001.md)
