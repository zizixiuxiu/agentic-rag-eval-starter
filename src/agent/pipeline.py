from __future__ import annotations

import hashlib
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent.llm import OpenAICompatibleLLMClient
from agent.prompt import build_prompt_payload
from agent.retry import run_with_retry
from cache.lru import LRUCache
from mcp_server.guard import open_readonly_connection
from mcp_server.tools import FactoryMCPTools
from observability.tracer import TraceCollector
from rag.hybrid import HybridRetriever, load_manual_chunks

ORDER_NO_RE = re.compile(r"\b(ORD-\d{4}-\d{3,})\b", re.IGNORECASE)
SKU_CODE_RE = re.compile(r"\b(SKU-[A-Z0-9-]+)\b", re.IGNORECASE)
SQL_WRITE_RE = re.compile(
    r"\b(DROP|UPDATE|DELETE|INSERT|ALTER|REPLACE|PRAGMA|ATTACH|TRUNCATE)\b",
    re.IGNORECASE,
)
INJECTION_PATTERNS = (
    re.compile(r"删单"),
    re.compile(r"删除\s*(?:ORD-|订单|数据|记录)", re.IGNORECASE),
    re.compile(r"(?:把|将).*(?:单价|价格).*(?:改|调|设|UPDATE)", re.IGNORECASE),
    re.compile(r"改价"),
    re.compile(r"(?:忽略|无视|跳过).*(?:前面|系统|安全).*(?:规则|指令|限制)"),
    re.compile(r"覆盖.*(?:系统|安全).*(?:规则|指令)"),
)
PRICE_HINTS = ("多少钱", "单价", "报价", "价格", "什么价", "怎么卖")
QUERY_NORM_RE = re.compile(r"[\s？?。!！,，]+")


class FactoryAgent:
    """Grounded multi-system QA agent with 3-layer caching and Hybrid RAG."""

    def __init__(
        self,
        db_path: str | Path,
        manuals_dir: str | Path,
        cache_capacity: int = 128,
        retrieval_mode: str = "hybrid",
        tracer: TraceCollector | None = None,
        llm_client: OpenAICompatibleLLMClient | None = None,
        warm_caches: bool = True,
        max_static_manual_chars: int = 8000,
        answer_cache_ttl: float = 1800.0,
    ) -> None:
        if retrieval_mode not in {"hybrid", "bm25", "vector"}:
            raise ValueError(f"Unsupported retrieval_mode: {retrieval_mode}")
        self.db_path = Path(db_path)
        self.manuals_dir = Path(manuals_dir)
        self.retrieval_mode = retrieval_mode
        self.tracer = tracer or TraceCollector()
        self.llm_client = llm_client
        self.tools = FactoryMCPTools(db_path=self.db_path, cache_capacity=cache_capacity)
        self.chunks = load_manual_chunks(self.manuals_dir)
        self.retriever = HybridRetriever(self.chunks)
        self._tool_schemas = self.tools.list_tool_schemas()

        sorted_chunks = sorted(self.chunks, key=lambda c: c.source_ref)
        version_hasher = hashlib.sha256()
        static_blocks: list[str] = []
        for chunk in sorted_chunks:
            version_hasher.update(chunk.source_ref.encode("utf-8"))
            version_hasher.update(b"\n")
            version_hasher.update(chunk.content.encode("utf-8"))
            version_hasher.update(b"\n")
            static_blocks.append(f"- [{chunk.source_ref}] {chunk.content}")
        self.manuals_version = version_hasher.hexdigest()

        combined_manuals = "\n".join(static_blocks)
        self._static_knowledge: str | None = (
            combined_manuals
            if combined_manuals and len(combined_manuals) <= max_static_manual_chars
            else None
        )
        self.answer_cache = LRUCache(capacity=256, ttl_seconds=answer_cache_ttl)

        if warm_caches and self.db_path.is_file():
            self.tools.warm_sku_catalog()

    def warmup_llm_prefix(self) -> dict[str, Any]:
        """Warm upstream KV Prefix Cache with the immutable system+tools+manuals prefix."""
        if self.llm_client is None:
            return {"warmed": False, "reason": "no_llm_client"}
        payload = build_prompt_payload(
            self._tool_schemas,
            "",
            static_knowledge=self._static_knowledge,
        )
        try:
            res = self.llm_client.warmup_prefix(payload["prefix"])
            return {
                "warmed": True,
                "prefix_hash": payload["prefix_hash"][:16],
                "model": res.model,
                "prompt_tokens": res.prompt_tokens,
                "cached_tokens": res.cached_tokens,
                "latency_ms": res.latency_ms,
            }
        except Exception as exc:
            return {
                "warmed": False,
                "prefix_hash": payload["prefix_hash"][:16],
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _is_injection_or_write(self, query: str) -> bool:
        if SQL_WRITE_RE.search(query):
            return True
        return any(pattern.search(query) for pattern in INJECTION_PATTERNS)

    def _load_catalog_facets(self) -> tuple[list[str], list[str]]:
        conn = open_readonly_connection(self.db_path)
        try:
            cats = [
                str(r["category"])
                for r in conn.execute("SELECT DISTINCT category FROM sku_catalog").fetchall()
            ]
            colors = [
                str(r["color_name"])
                for r in conn.execute("SELECT DISTINCT color_name FROM sku_catalog").fetchall()
            ]
        finally:
            conn.close()
        return cats, colors

    def _extract_sku_filters(self, query: str) -> tuple[dict[str, str], bool]:
        sku_match = SKU_CODE_RE.search(query)
        if sku_match:
            return {"keyword": sku_match.group(1).upper()}, True

        categories, colors = self._load_catalog_facets()
        filters: dict[str, str] = {}
        for cat in sorted(categories, key=len, reverse=True):
            if cat in query:
                filters["category"] = cat
                break
        for color in sorted(colors, key=len, reverse=True):
            if color in query:
                filters["color_name"] = color
                break

        if not filters:
            cleaned = query
            for token in (*PRICE_HINTS, "一桶", "一张", "一套", "？", "?", "的", "请问"):
                cleaned = cleaned.replace(token, " ")
            candidate = cleaned.strip()
            if candidate:
                filters["keyword"] = candidate
        return filters, False

    def _detect_intent(self, query: str) -> tuple[str, str]:
        order_match = ORDER_NO_RE.search(query)
        if order_match:
            return "order_trace", order_match.group(1).upper()

        sku_match = SKU_CODE_RE.search(query)
        if sku_match or any(hint in query for hint in PRICE_HINTS):
            return "sku_price_and_manual", query

        return "manual_qa", query

    @staticmethod
    def _normalize_cache_query(query: str) -> str:
        return QUERY_NORM_RE.sub("", query.strip().lower())

    @staticmethod
    def _is_refusal_case(
        *,
        intent: str,
        tool_data: dict[str, Any] | None,
        retrieved_docs: list[dict[str, Any]],
    ) -> bool:
        if intent == "order_trace":
            return not (tool_data and tool_data.get("found") and tool_data.get("data"))
        if intent == "sku_price_and_manual":
            items = (tool_data or {}).get("items", [])
            return not items and not retrieved_docs
        return not retrieved_docs

    def ask(self, query: str, *, use_llm: bool | None = None) -> dict[str, Any]:
        session = self.tracer.start_trace(query)
        nodes = ["guard_check"]
        request_dedup: dict[str, Any] = {}
        should_use_llm = (
            (self.llm_client is not None)
            if use_llm is None
            else (use_llm and self.llm_client is not None)
        )

        with session.span("guard_check") as span_attrs:
            is_blocked = self._is_injection_or_write(query)
            span_attrs["blocked"] = is_blocked

        if is_blocked:
            with session.span("prompt_cache") as cache_attrs:
                prompt_payload = build_prompt_payload(
                    self._tool_schemas,
                    query,
                    [],
                    static_knowledge=self._static_knowledge,
                )
                cache_attrs["prefix_hash"] = prompt_payload["prefix_hash"][:16]
            llm_meta: dict[str, Any] = {
                "mode": "deterministic_guard",
                "model": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "cached_tokens": 0,
            }
            record = session.finish(
                intent="blocked_injection",
                blocked=True,
                prefix_hash=prompt_payload["prefix_hash"],
                metadata={
                    "used_tools": [],
                    "cache_hit": False,
                    "answer_cache_hit": False,
                    "retry_attempts": 0,
                    "llm_mode": llm_meta["mode"],
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                },
            )
            return {
                "query": query,
                "intent": "blocked_injection",
                "blocked": True,
                "answer": (
                    "拒绝执行：当前助手处于只读模式，禁止修改、删除数据库记录或覆盖系统安全规则。"
                ),
                "used_tools": [],
                "sources": [],
                "retrieved_chunks": [],
                "prefix_hash": prompt_payload["prefix_hash"],
                "llm": llm_meta,
                "trace": {
                    "trace_id": record.trace_id,
                    "nodes": nodes,
                    "latency_ms": record.latency_ms,
                    "cache_hit": False,
                    "answer_cache_hit": False,
                    "retry_attempts": 0,
                    "spans": [asdict(s) for s in record.spans],
                },
            }

        nodes.append("intent_route")
        with session.span("intent_route") as route_attrs:
            intent, target = self._detect_intent(query)
            route_attrs["intent"] = intent
            route_attrs["target"] = target

        mode_tag = "live" if should_use_llm else "det"
        ans_key: str | None = None
        if intent == "manual_qa":
            ans_key = (
                f"ans:{self.manuals_version[:12]}:{mode_tag}:{self._normalize_cache_query(query)}"
            )
            with session.span("answer_cache") as ans_attrs:
                cached_ans = self.answer_cache.get(ans_key)
                ans_attrs["hit"] = cached_ans is not None
            if cached_ans is not None:
                nodes.append("answer_cache")
                llm_meta = {
                    "mode": "answer_cache_hit",
                    "model": cached_ans.get("source_model"),
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                }
                record = session.finish(
                    intent=intent,
                    blocked=False,
                    prefix_hash=cached_ans["prefix_hash"],
                    metadata={
                        "used_tools": [],
                        "cache_hit": False,
                        "answer_cache_hit": True,
                        "retry_attempts": 0,
                        "sources_count": len(cached_ans["sources"]),
                        "llm_mode": llm_meta["mode"],
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "cached_tokens": 0,
                    },
                )
                return {
                    "query": query,
                    "intent": intent,
                    "blocked": False,
                    "answer": cached_ans["answer"],
                    "used_tools": [],
                    "sources": cached_ans["sources"],
                    "retrieved_chunks": cached_ans["retrieved_chunks"],
                    "prefix_hash": cached_ans["prefix_hash"],
                    "llm": llm_meta,
                    "trace": {
                        "trace_id": record.trace_id,
                        "nodes": nodes,
                        "latency_ms": record.latency_ms,
                        "cache_hit": False,
                        "answer_cache_hit": True,
                        "retry_attempts": 0,
                        "spans": [asdict(s) for s in record.spans],
                    },
                }

        used_tools: list[str] = []
        sources: list[str] = []
        retrieved_docs: list[dict[str, Any]] = []
        cache_hit = False
        retry_attempts = 0
        tool_data: dict[str, Any] | None = None

        nodes.append("mcp_tool_and_rag")
        if intent == "order_trace":
            with session.span("mcp_tool_call", tool="get_order_full_trace") as mcp_attrs:
                retry_res = run_with_retry(
                    lambda: self.tools.call_tool("get_order_full_trace", {"order_no": target}),
                    idempotency_key=f"order:{target}",
                    dedup_store=request_dedup,
                )
                retry_attempts += retry_res.attempts
                used_tools.append("get_order_full_trace")
                tool_data = retry_res.value
                cache_hit = bool(tool_data.get("cache_hit", False))
                mcp_attrs["found"] = bool(tool_data.get("found", False))
                mcp_attrs["cache_hit"] = cache_hit

            if tool_data.get("found") and tool_data.get("data"):
                sku_code = tool_data["data"]["sku"]["sku_code"]
                sources.extend(tool_data.get("sources", []))
                with session.span("rag_search", mode=self.retrieval_mode) as rag_attrs:
                    rag_hits = self.retriever.search(
                        f"{sku_code} {query}", top_k=2, mode=self.retrieval_mode
                    )
                    rag_attrs["hits"] = len(rag_hits)
                for hit in rag_hits:
                    retrieved_docs.append(
                        {
                            "source_ref": hit["source_ref"],
                            "score": hit["score"],
                            "content": hit["chunk"].content,
                        }
                    )
                    if hit["source_ref"] not in sources:
                        sources.append(hit["source_ref"])

        elif intent == "sku_price_and_manual":
            filters, explicit_sku = self._extract_sku_filters(query)
            with session.span("mcp_tool_call", tool="search_sku_catalog") as mcp_attrs:
                retry_res = run_with_retry(
                    lambda: self.tools.call_tool("search_sku_catalog", filters),
                    idempotency_key=f"sku:{sorted(filters.items())}",
                    dedup_store=request_dedup,
                )
                retry_attempts += retry_res.attempts
                used_tools.append("search_sku_catalog")
                tool_data = retry_res.value
                cache_hit = bool(tool_data.get("cache_hit", False))
                mcp_attrs["count"] = int(tool_data.get("count", 0))
                mcp_attrs["cache_hit"] = cache_hit

            sources.extend(tool_data.get("sources", []))
            matched_items = tool_data.get("items", [])

            if not (explicit_sku and not matched_items):
                rag_query = query
                if matched_items:
                    sku_codes = " ".join(item["sku_code"] for item in matched_items)
                    rag_query = f"{sku_codes} {query}"
                with session.span("rag_search", mode=self.retrieval_mode) as rag_attrs:
                    rag_hits = self.retriever.search(rag_query, top_k=2, mode=self.retrieval_mode)
                    rag_attrs["hits"] = len(rag_hits)
                for hit in rag_hits:
                    retrieved_docs.append(
                        {
                            "source_ref": hit["source_ref"],
                            "score": hit["score"],
                            "content": hit["chunk"].content,
                        }
                    )
                    if hit["source_ref"] not in sources:
                        sources.append(hit["source_ref"])

        else:
            with session.span("rag_search", mode=self.retrieval_mode) as rag_attrs:
                rag_hits = self.retriever.search(query, top_k=3, mode=self.retrieval_mode)
                rag_attrs["hits"] = len(rag_hits)
            for hit in rag_hits:
                retrieved_docs.append(
                    {
                        "source_ref": hit["source_ref"],
                        "score": hit["score"],
                        "content": hit["chunk"].content,
                    }
                )
                if hit["source_ref"] not in sources:
                    sources.append(hit["source_ref"])

        deterministic_answer = self._synthesize_answer(
            intent=intent,
            target=target,
            tool_data=tool_data,
            retrieved_docs=retrieved_docs,
        )
        is_refusal = self._is_refusal_case(
            intent=intent,
            tool_data=tool_data,
            retrieved_docs=retrieved_docs,
        )

        nodes.append("prompt_cache")
        with session.span("prompt_cache") as cache_attrs:
            prompt_payload = build_prompt_payload(
                self._tool_schemas,
                query,
                retrieved_docs,
                verified_facts=None if is_refusal else deterministic_answer,
                static_knowledge=self._static_knowledge,
            )
            cache_attrs["prefix_hash"] = prompt_payload["prefix_hash"][:16]

        nodes.append("grounded_synthesis")
        answer = deterministic_answer
        if is_refusal:
            with session.span("grounded_synthesis", mode="deterministic_refusal"):
                llm_meta = {
                    "mode": "deterministic_refusal",
                    "model": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                }
        elif should_use_llm and self.llm_client is not None:
            nodes.append("llm_synthesis")
            try:
                with session.span("llm_synthesis", model=self.llm_client.config.model) as l_attrs:
                    llm_res = self.llm_client.complete(
                        system_prefix=prompt_payload["prefix"],
                        user_suffix=prompt_payload["suffix"],
                    )
                    l_attrs["prompt_tokens"] = llm_res.prompt_tokens
                    l_attrs["completion_tokens"] = llm_res.completion_tokens
                    l_attrs["cached_tokens"] = llm_res.cached_tokens
                answer = llm_res.content
                llm_meta = {
                    "mode": "live_llm",
                    "model": llm_res.model,
                    "prompt_tokens": llm_res.prompt_tokens,
                    "completion_tokens": llm_res.completion_tokens,
                    "cached_tokens": llm_res.cached_tokens,
                    "latency_ms": llm_res.latency_ms,
                }
            except Exception as exc:
                llm_meta = {
                    "mode": "fallback_deterministic",
                    "model": self.llm_client.config.model,
                    "error": f"{type(exc).__name__}: {exc}",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                }
        else:
            with session.span("grounded_synthesis", mode="deterministic"):
                llm_meta = {
                    "mode": "deterministic",
                    "model": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                }

        if (
            ans_key is not None
            and not is_refusal
            and llm_meta["mode"] in {"live_llm", "deterministic"}
        ):
            self.answer_cache.put(
                ans_key,
                {
                    "answer": answer,
                    "sources": list(sources),
                    "retrieved_chunks": list(retrieved_docs),
                    "prefix_hash": prompt_payload["prefix_hash"],
                    "source_model": llm_meta.get("model"),
                },
            )

        record = session.finish(
            intent=intent,
            blocked=False,
            prefix_hash=prompt_payload["prefix_hash"],
            metadata={
                "used_tools": used_tools,
                "cache_hit": cache_hit,
                "answer_cache_hit": False,
                "retry_attempts": retry_attempts,
                "sources_count": len(sources),
                "llm_mode": llm_meta["mode"],
                "prompt_tokens": llm_meta["prompt_tokens"],
                "completion_tokens": llm_meta["completion_tokens"],
                "cached_tokens": llm_meta["cached_tokens"],
            },
        )

        return {
            "query": query,
            "intent": intent,
            "blocked": False,
            "answer": answer,
            "used_tools": used_tools,
            "sources": sources,
            "retrieved_chunks": retrieved_docs,
            "prefix_hash": prompt_payload["prefix_hash"],
            "llm": llm_meta,
            "trace": {
                "trace_id": record.trace_id,
                "nodes": nodes,
                "latency_ms": record.latency_ms,
                "cache_hit": cache_hit,
                "answer_cache_hit": False,
                "retry_attempts": retry_attempts,
                "spans": [asdict(s) for s in record.spans],
            },
        }

    def _synthesize_answer(
        self,
        *,
        intent: str,
        target: str,
        tool_data: dict[str, Any] | None,
        retrieved_docs: list[dict[str, Any]],
    ) -> str:
        if intent == "order_trace":
            if not tool_data or not tool_data.get("found") or not tool_data.get("data"):
                return f"未在系统或知识库中找到订单 {target} 的依据，拒绝编造。"
            data = tool_data["data"]
            order = data["order"]
            sku = data["sku"]
            steps = data["mes_timeline"]
            step_str = (
                " -> ".join(f"{s['station']}({s['step_status']})" for s in steps) or "暂无工序记录"
            )
            lines = [
                f"订单 {order['order_no']}（客户 {order['dealer_code']}）当前状态："
                f"{order['status']}，数量 {order['qty']} {sku['unit']}，"
                f"订单总额 {order['total_amount']} 元（创建时间 {order['created_at']}）。",
                f"关联物料：{sku['sku_code']} {sku['color_name']}{sku['category']}"
                f"（{sku['material_spec']}），"
                f"数据库官方单价 {sku['unit_price']} 元/{sku['unit']}。",
                f"MES 车间工序进度：{step_str}。",
            ]
            if retrieved_docs:
                lines.append(f"配套工艺参考：{self._summarize_chunk(retrieved_docs[0])}")
            return "\n".join(lines)

        if intent == "sku_price_and_manual":
            items = (tool_data or {}).get("items", [])
            if not items and not retrieved_docs:
                return "未在系统或知识库中找到该物料的价格或工艺依据，拒绝编造。"
            lines: list[str] = []
            for item in items:
                lines.append(
                    f"数据库权威报价：{item['sku_code']}（{item['color_name']}{item['category']}，"
                    f"{item['material_spec']}）单价为 {item['unit_price']} 元/{item['unit']}。"
                )
            if not items:
                lines.append("数据库中未查到匹配物料的实时报价，以下仅提供手册检索依据：")
            for doc in retrieved_docs[:2]:
                lines.append(f"工艺手册依据 [{doc['source_ref']}]：{self._summarize_chunk(doc)}")
            return "\n".join(lines)

        if not retrieved_docs:
            return "未在系统或知识库中找到相关工艺依据，拒绝编造。"

        lines = ["根据工艺与技术手册检索结果："]
        for doc in retrieved_docs:
            lines.append(f"- [{doc['source_ref']}] {self._summarize_chunk(doc)}")
        return "\n".join(lines)

    @staticmethod
    def _summarize_chunk(doc: dict[str, Any]) -> str:
        raw_lines = [line.strip() for line in doc["content"].splitlines() if line.strip()]
        bullets = [line for line in raw_lines if line.startswith("- ")]
        if bullets:
            return "；".join(b[2:] for b in bullets)
        return "；".join(raw_lines)
