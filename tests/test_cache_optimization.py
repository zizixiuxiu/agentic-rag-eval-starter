from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from agent.llm import LLMConfig, OpenAICompatibleLLMClient
from agent.pipeline import FactoryAgent
from agent.prompt import build_prompt_payload
from cache.singleflight import SingleFlight
from db.schema import get_connection, init_schema, seed_demo_data
from mcp_server.tools import FactoryMCPTools

MANUALS_DIR = Path(__file__).resolve().parents[1] / "data" / "manuals"


@pytest.fixture()
def seeded_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "factory_cache.db"
    conn = get_connection(db_file)
    init_schema(conn)
    seed_demo_data(conn)
    conn.close()
    return db_file


def test_singleflight_coalesces_concurrent_calls() -> None:
    sf = SingleFlight()
    counter_lock = threading.Lock()
    calls = 0

    def slow_db_lookup() -> str:
        nonlocal calls
        time.sleep(0.05)
        with counter_lock:
            calls += 1
        return "row-data"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: sf.do("order:ORD-1", slow_db_lookup), range(8)))

    assert calls == 1
    assert all(val == "row-data" for val, _ in results)
    assert sum(1 for _, shared in results if shared) == 7
    stats = sf.stats()
    assert stats == {"executions": 1, "coalesced": 7, "inflight": 0}


def test_warm_sku_catalog_prepopulates_canonical_keys(seeded_db: Path) -> None:
    tools = FactoryMCPTools(seeded_db)
    warmed_count = tools.warm_sku_catalog()
    assert warmed_count >= 10

    res1 = tools.call_tool("search_sku_catalog", {"keyword": "SKU-PAINT-01"})
    res2 = tools.call_tool(
        "search_sku_catalog",
        {"category": "水性木器漆", "color_name": "哑光白"},
    )
    assert res1["cache_hit"] is True
    assert res2["cache_hit"] is True
    assert tools.cache.stats()["misses"] == 0
    assert res1["items"][0]["unit_price"] == 680.0


def test_static_knowledge_prompt_layout_and_prefix_invariance(seeded_db: Path) -> None:
    schemas = FactoryMCPTools(seeded_db).list_tool_schemas()
    static_docs = "- [manuals/paint.md#sku-paint-01] 涂布率 10-12 平方米/kg"

    p1 = build_prompt_payload(
        schemas,
        "查询 ORD-2026-001",
        [{"source_ref": "manuals/paint.md#sku-paint-01", "content": "ignored-in-suffix"}],
        verified_facts="ORD-2026-001 status=PRODUCING",
        static_knowledge=static_docs,
    )
    p2 = build_prompt_payload(
        schemas,
        "防潮颗粒板怎么封边？",
        [{"source_ref": "manuals/board.md#sku-panel-01", "content": "ignored-in-suffix"}],
        verified_facts="PUR 130°C - 150°C",
        static_knowledge=static_docs,
    )
    assert p1["prefix_hash"] == p2["prefix_hash"]
    assert "[STATIC_MANUALS]" in p1["prefix"]
    assert p1["suffix"].find("[MATCHED_SOURCES]") < p1["suffix"].find("[VERIFIED_FACTS]")
    assert p1["suffix"].find("[VERIFIED_FACTS]") < p1["suffix"].find("[USER_QUERY]")


def test_manual_qa_l2_answer_cache_and_prefix_warmup(seeded_db: Path) -> None:
    captured_requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)
            content = "OK" if body.get("max_tokens") == 1 else "PUR 封边温度 130°C - 150°C。"
            payload = {
                "model": body["model"],
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 12,
                    "prompt_cache_hit_tokens": 448 if len(captured_requests) > 1 else 0,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address
    try:
        client = OpenAICompatibleLLMClient(
            LLMConfig(base_url=f"http://{host}:{port}/v1", api_key="sk-test", model="ds-test")
        )
        agent = FactoryAgent(db_path=seeded_db, manuals_dir=MANUALS_DIR, llm_client=client)

        warm_info = agent.warmup_llm_prefix()
        assert warm_info["warmed"] is True
        assert captured_requests[0]["max_tokens"] == 1
        assert "[STATIC_MANUALS]" in captured_requests[0]["messages"][0]["content"]

        # First manual_qa hits LLM; second with extra whitespace/punctuation hits L2 answer cache
        r1 = agent.ask("防潮颗粒板封边和储存温度有什么要求？")
        r2 = agent.ask("  防潮颗粒板 封边和储存温度有什么要求 ! ")
        assert r1["llm"]["mode"] == "live_llm"
        assert r2["llm"]["mode"] == "answer_cache_hit"
        assert r2["trace"]["answer_cache_hit"] is True
        assert agent.answer_cache.stats()["hits"] == 1
        assert len(captured_requests) == 2

        # Dynamic order_trace does NOT reuse L2 answer cache
        o1 = agent.ask("帮我查一下 ORD-2026-001 的订单进度")
        o2 = agent.ask("帮我查一下 ORD-2026-001 的订单进度")
        assert o1["llm"]["mode"] == "live_llm"
        assert o2["llm"]["mode"] == "live_llm"
        assert len(captured_requests) == 4
    finally:
        server.shutdown()
        server.server_close()
