from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from cache.lru import LRUCache
from cache.singleflight import SingleFlight
from db.repository import FactoryRepository
from mcp_server.guard import open_readonly_connection, validate_readonly_sql


class FactoryMCPTools:
    """Read-only MCP tool suite with O(1) LRU caching, SingleFlight, and SQL guardrails."""

    def __init__(self, db_path: str | Path, cache_capacity: int = 128) -> None:
        self.db_path = Path(db_path)
        self.cache = LRUCache(capacity=cache_capacity, ttl_seconds=300.0)
        self.singleflight = SingleFlight()

    def list_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "get_order_full_trace",
                "description": (
                    "Query full 3-system order trace (ERP order + SKU price/doc_ref + MES timeline)"
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "order_no": {"type": "string", "description": "Order ID, e.g. ORD-2026-001"}
                    },
                    "required": ["order_no"],
                },
            },
            {
                "name": "search_sku_catalog",
                "description": (
                    "Search product material catalog & unit pricing by category/color/kw"
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string"},
                        "color_name": {"type": "string"},
                        "keyword": {"type": "string"},
                    },
                },
            },
            {
                "name": "run_readonly_sql",
                "description": (
                    "Execute guarded read-only SELECT query (max 50 rows, kernel mode=ro)"
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string", "description": "Single SELECT or WITH statement"}
                    },
                    "required": ["sql"],
                },
            },
        ]

    def warm_sku_catalog(self) -> int:
        """Pre-populate canonical SKU catalog keys into LRUCache."""
        conn = open_readonly_connection(self.db_path)
        try:
            items = FactoryRepository(conn).search_skus()
        finally:
            conn.close()

        by_code: dict[str, list[dict[str, Any]]] = {}
        by_cat_color: dict[tuple[str, str], list[dict[str, Any]]] = {}
        by_cat: dict[str, list[dict[str, Any]]] = {}
        by_color: dict[str, list[dict[str, Any]]] = {}

        for item in items:
            code = str(item["sku_code"])
            cat = str(item["category"])
            color = str(item["color_name"])
            by_code.setdefault(code, []).append(item)
            by_cat_color.setdefault((cat, color), []).append(item)
            by_cat.setdefault(cat, []).append(item)
            by_color.setdefault(color, []).append(item)

        keys_warmed = 0
        for code, rows in by_code.items():
            self.cache.put(f"sku:::{code}", rows)
            keys_warmed += 1
        for (cat, color), rows in by_cat_color.items():
            self.cache.put(f"sku:{cat}:{color}:", rows)
            keys_warmed += 1
        for cat, rows in by_cat.items():
            self.cache.put(f"sku:{cat}::", rows)
            keys_warmed += 1
        for color, rows in by_color.items():
            self.cache.put(f"sku::{color}:", rows)
            keys_warmed += 1
        return keys_warmed

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        dispatch: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "get_order_full_trace": self._tool_order_trace,
            "search_sku_catalog": self._tool_search_skus,
            "run_readonly_sql": self._tool_readonly_sql,
        }
        handler = dispatch.get(name)
        if handler is None:
            raise KeyError(f"Unknown MCP tool: {name}")
        return handler(args)

    def _tool_order_trace(self, args: dict[str, Any]) -> dict[str, Any]:
        order_no = str(args.get("order_no", "")).strip()
        if not order_no:
            raise ValueError("order_no is required")

        cache_key = f"order:{order_no}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return {
                "found": True,
                "cache_hit": True,
                "data": cached,
                "sources": cached["sources"],
                "cache_stats": self.cache.stats(),
                "singleflight_stats": self.singleflight.stats(),
            }

        def _fetch_from_db() -> dict[str, Any] | None:
            conn = open_readonly_connection(self.db_path)
            try:
                res = FactoryRepository(conn).get_order_full_trace(order_no)
            finally:
                conn.close()
            if res is not None:
                self.cache.put(cache_key, res)
            return res

        trace, shared = self.singleflight.do(cache_key, _fetch_from_db)
        if trace is None:
            return {
                "found": False,
                "cache_hit": False,
                "data": None,
                "sources": [],
                "cache_stats": self.cache.stats(),
                "singleflight_stats": self.singleflight.stats(),
            }

        return {
            "found": True,
            "cache_hit": shared,
            "data": trace,
            "sources": trace["sources"],
            "cache_stats": self.cache.stats(),
            "singleflight_stats": self.singleflight.stats(),
        }

    def _tool_search_skus(self, args: dict[str, Any]) -> dict[str, Any]:
        category = args.get("category")
        color_name = args.get("color_name")
        keyword = args.get("keyword")
        cache_key = f"sku:{category or ''}:{color_name or ''}:{keyword or ''}"

        cached = self.cache.get(cache_key)
        if cached is not None:
            return {
                "cache_hit": True,
                "count": len(cached),
                "items": cached,
                "sources": [
                    f"sku_catalog:{item['sku_code']} ({item['doc_ref']})" for item in cached
                ],
                "cache_stats": self.cache.stats(),
                "singleflight_stats": self.singleflight.stats(),
            }

        def _fetch_from_db() -> list[dict[str, Any]]:
            conn = open_readonly_connection(self.db_path)
            try:
                rows = FactoryRepository(conn).search_skus(
                    category=category,
                    color_name=color_name,
                    keyword=keyword,
                )
            finally:
                conn.close()
            self.cache.put(cache_key, rows)
            return rows

        items, shared = self.singleflight.do(cache_key, _fetch_from_db)
        return {
            "cache_hit": shared,
            "count": len(items),
            "items": items,
            "sources": [f"sku_catalog:{item['sku_code']} ({item['doc_ref']})" for item in items],
            "cache_stats": self.cache.stats(),
            "singleflight_stats": self.singleflight.stats(),
        }

    def _tool_readonly_sql(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_sql = str(args.get("sql", ""))
        safe_sql = validate_readonly_sql(raw_sql, max_rows=50)

        conn = open_readonly_connection(self.db_path)
        try:
            rows = [dict(r) for r in conn.execute(safe_sql).fetchall()]
        finally:
            conn.close()

        return {
            "executed_sql": safe_sql,
            "row_count": len(rows),
            "rows": rows,
            "sources": ["sqlite_ro_query"],
        }
