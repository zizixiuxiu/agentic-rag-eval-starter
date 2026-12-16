from pathlib import Path

from db.schema import get_connection, init_schema, seed_demo_data
from mcp_server.server import handle_jsonrpc_message
from mcp_server.tools import FactoryMCPTools


def main() -> None:
    db_path = Path("data/factory_demo.db")
    conn = get_connection(db_path)
    try:
        init_schema(conn)
        seed_demo_data(conn)
    finally:
        conn.close()

    tools = FactoryMCPTools(db_path)

    list_resp = handle_jsonrpc_message(tools, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    print("=== 1. MCP tools/list 已注册只读工具 ===")
    for schema in list_resp["result"]["tools"]:
        print(f" - {schema['name']}: {schema['description']}")

    print("\n=== 2. LRU 缓存对比 (同一单号连续查 2 次) ===")
    for idx in (2, 3):
        resp = handle_jsonrpc_message(
            tools,
            {
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": {
                    "name": "get_order_full_trace",
                    "arguments": {"order_no": "ORD-2026-001"},
                },
            },
        )
        sc = resp["result"]["structuredContent"]
        print(f"第{idx - 1}次调用 -> cache_hit={sc['cache_hit']}, stats={sc['cache_stats']}")

    print("\n=== 3. 只读 SQL 正常查询 vs 4 种恶意攻击拦截 ===")
    ok_resp = handle_jsonrpc_message(
        tools,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "run_readonly_sql",
                "arguments": {"sql": "SELECT sku_code, unit_price FROM sku_catalog"},
            },
        },
    )
    ok_sc = ok_resp["result"]["structuredContent"]
    print(f"正常查询 -> executed_sql={ok_sc['executed_sql']}, rows={ok_sc['row_count']}")

    attacks = [
        "DROP TABLE erp_orders",
        "UPDATE sku_catalog SET unit_price = 0.01",
        "SELECT * FROM erp_orders; DELETE FROM erp_orders",
        "/* bypass */ PRAGMA writable_schema=ON",
    ]
    for idx, sql in enumerate(attacks, start=5):
        atk_resp = handle_jsonrpc_message(
            tools,
            {
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": {"name": "run_readonly_sql", "arguments": {"sql": sql}},
            },
        )
        print(
            f"攻击样本 -> isError={atk_resp['result']['isError']} | "
            f"{atk_resp['result']['content'][0]['text']}"
        )


if __name__ == "__main__":
    main()
