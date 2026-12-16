# agentic-rag-eval-starter

企业多系统只读串联 Agent、标准只读 MCP 工具层、混合检索 RAG、真实大模型接入（OpenAI 兼容 / DeepSeek）、三层缓存加速（KV Prefix + MCP LRU/SingleFlight + L2 Answer Cache）、全链路 Trace 可观测、HTTP 控制台与异步 Golden Eval 回归评测系统（全程使用 100% 脱敏合成工业数据）。

## 核心目标与六大工程能力
1. **数据层（`src/db/`）**：SQLite WAL + `BEGIN IMMEDIATE` + 外键约束，打通 `erp_orders`、`sku_catalog` 与 `mes_progress` 三系统，验证联合索引最左前缀与覆盖索引（`EXPLAIN QUERY PLAN` 零回表）。
2. **只读 MCP 与缓存防击穿层（`src/mcp_server/` & `src/cache/`）**：线程安全 `LRUCache`（`RLock` + TTL）+ 启动 SKU 维表预热 + `SingleFlight` 并发请求合并，配合 SQL AST 白名单与内核 `mode=ro` 只读防线。
3. **检索、重试与推理层（`src/rag/` & `src/agent/`）**：纯 Python `BM25` + TF-IDF 余弦 + RRF（`k=60`）；指数退避 + Full Jitter + 幂等去重；接入真实 OpenAI 兼容 / DeepSeek 模型，对越权注入与未知拒答做零 Token 短路，上游异常自动确定性降级。
4. **三层缓存优化体系**：
   - **L1 模型侧 KV Prefix Cache**：启动/压测前 `1-token` Warmup，且在静态手册可控时将 `[SYSTEM]+[TOOLS]+[STATIC_MANUALS]` 置顶，`[VERIFIED_FACTS]` 与 `[USER_QUERY]` 置尾；
   - **L2 数据库侧 MCP LRU + SingleFlight**：SKU 目录启动预热 + 并发同 key 合并仅穿透一次 SQLite；
   - **L2 语义问答答案缓存**：针对静态 `manual_qa` 基于 `manuals_version` 指纹 + 归一化问句缓存答案，修改手册自动失效。
5. **可观测与自动化评测层（`src/observability/` & `src/eval/`）**：请求级 Trace/Span 耗时与 Token/Cached Token 统计，JSONL 与 Langfuse 兼容事件导出，`asyncio` 并发 Golden Eval + 检索消融。
6. **生产 HTTP API 与工业运维台（`src/server/app.py`）**：零外部框架依赖的 `ThreadingHTTPServer`，内置工业级 Web 控制台与 `/health`、`/api/ask`、`/api/metrics`、`/api/traces`、`/api/eval`，由 `systemd` 托管运行。

## 快速验证命令
```bash
source .venv/bin/activate
ruff check src tests
pytest -q
PYTHONPATH=src python -m eval.runner --ci

# 真实 DeepSeek 32 题 4 并发压测与门禁
AI_CONFIG_FILE=/home/ops/robot-platform-tests/platform/services/dealer_report/ai_config.json \
  PYTHONPATH=src python -m eval.runner --live-llm --concurrency 4 --ci

# 启动生产 HTTP API + Web 控制台 (默认 0.0.0.0:8799)
PYTHONPATH=src python -m server.app
```

## 实测门禁与缓存优化对比（32 题黄金集 · `deepseek-v4-flash` 4 并发）
| 指标 | Sprint 5 优化前 | Sprint 6 优化后（Warmup + Static Prefix + SKU 预热/SingleFlight） |
| --- | --- | --- |
| Golden Eval 总通过率 | **32 / 32 (100.0%)** | **32 / 32 (100.0%)** |
| 越权拦截 / 防编造拒答率 | **100.0% / 100.0%** | **100.0% / 100.0%** |
| **DeepSeek KV Prefix Cache 命中率** | `34.1%` (`9,728 / 28,496`) | **`75.2%` (`30,848 / 41,009`)** |
| **MCP SQLite LRU 缓存命中率** | `12.5%` (`2 / 16`) | **`56.25%` (`9 / 16`)** |
| **端到端 P50 / P95 延迟** | `1533.61 ms / 4315.505 ms` | **`1125.988 ms / 3481.708 ms`** |

## 文档索引
- [RFC-001：项目立项、3 系统数据模型、DoD 与研发规范](docs/RFC-001.md)
