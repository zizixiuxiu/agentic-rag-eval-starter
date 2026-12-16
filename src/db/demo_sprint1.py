import json
from pathlib import Path

from db.repository import FactoryRepository
from db.schema import get_connection, init_schema, seed_demo_data


def main() -> None:
    db_path = Path("data/factory_demo.db")
    conn = get_connection(db_path)
    try:
        init_schema(conn)
        seed_demo_data(conn)
        repo = FactoryRepository(conn)

        trace = repo.get_order_full_trace("ORD-2026-001")
        print("=== 1. 三系统订单串联全景 (ORD-2026-001) ===")
        print(json.dumps(trace, ensure_ascii=False, indent=2))

        covering_sql = (
            "SELECT dealer_code, status, created_at FROM erp_orders "
            "WHERE dealer_code = ? AND status = ? AND created_at >= ?"
        )
        select_star_sql = (
            "SELECT * FROM erp_orders "
            "WHERE dealer_code = ? AND status = ? AND created_at >= ?"
        )
        params = ("DEALER-001", "PRODUCING", "2026-12-01")

        print("\n=== 2. EXPLAIN QUERY PLAN 对比 ===")
        print("A) 精确列 (预期 COVERING INDEX):")
        for line in repo.explain_query_plan(covering_sql, params):
            print(f"   -> {line}")

        print("B) SELECT * (触发回表):")
        for line in repo.explain_query_plan(select_star_sql, params):
            print(f"   -> {line}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
