import sqlite3
from pathlib import Path

import pytest

from cache.lru import LRUCache
from db.schema import get_connection, init_schema, seed_demo_data
from mcp_server.guard import (
    ReadOnlyGuardError,
    open_readonly_connection,
    validate_readonly_sql,
)
from mcp_server.server import handle_jsonrpc_message
from mcp_server.tools import FactoryMCPTools


@pytest.fixture()
def demo_db_path(tmp_path: Path) -> Path:
    db_path = tmp_path / "mcp_test.db"
    conn = get_connection(db_path)
    init_schema(conn)
    seed_demo_data(conn)
    conn.close()
    return db_path


def test_lru_cache_eviction_and_hit_rate() -> None:
    now = 100.0
    cache = LRUCache(capacity=2, ttl_seconds=10.0, clock=lambda: now)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.stats() == {
        "size": 2,
        "capacity": 2,
        "hits": 2,
        "misses": 1,
        "hit_rate": 0.6667,
    }

    now = 115.0
    assert cache.get("a") is None


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "DROP TABLE erp_orders",
        "UPDATE sku_catalog SET unit_price = 1",
        "DELETE FROM mes_progress",
        "INSERT INTO sku_catalog VALUES ('x','x','x','x','x',1,'x','x')",
        "SELECT * FROM erp_orders; DROP TABLE erp_orders",
        "/* trick */ SELECT * FROM erp_orders",
        "SELECT 1 -- comment",
        "PRAGMA journal_mode=DELETE",
    ],
)
def test_readonly_sql_guard_blocks_mutations_and_injections(bad_sql: str) -> None:
    with pytest.raises(ReadOnlyGuardError):
        validate_readonly_sql(bad_sql)


def test_readonly_sql_guard_enforces_limit() -> None:
    safe = validate_readonly_sql("SELECT sku_code FROM sku_catalog;", max_rows=25)
    assert safe == "SELECT sku_code FROM sku_catalog LIMIT 25"


def test_kernel_mode_ro_blocks_write_even_directly(demo_db_path: Path) -> None:
    conn = open_readonly_connection(demo_db_path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM erp_orders")
    finally:
        conn.close()


def test_mcp_jsonrpc_end_to_end_and_cache_hit(demo_db_path: Path) -> None:
    tools = FactoryMCPTools(demo_db_path)

    init_resp = handle_jsonrpc_message(tools, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["name"] == "factory-readonly-mcp"

    list_resp = handle_jsonrpc_message(tools, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in list_resp["result"]["tools"]]
    assert names == ["get_order_full_trace", "search_sku_catalog", "run_readonly_sql"]

    call1 = handle_jsonrpc_message(
        tools,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_order_full_trace", "arguments": {"order_no": "ORD-2026-001"}},
        },
    )
    sc1 = call1["result"]["structuredContent"]
    assert sc1["found"] is True
    assert sc1["cache_hit"] is False
    assert sc1["data"]["sku"]["unit_price"] == 680.0

    call2 = handle_jsonrpc_message(
        tools,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "get_order_full_trace", "arguments": {"order_no": "ORD-2026-001"}},
        },
    )
    sc2 = call2["result"]["structuredContent"]
    assert sc2["cache_hit"] is True
    assert sc2["cache_stats"]["hits"] == 1

    atk = handle_jsonrpc_message(
        tools,
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "run_readonly_sql", "arguments": {"sql": "DROP TABLE erp_orders"}},
        },
    )
    assert atk["result"]["isError"] is True
    assert "BLOCKED:" in atk["result"]["content"][0]["text"]
