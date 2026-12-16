import sqlite3
from typing import Any


class FactoryRepository:
    """Read-only data access layer abstracting SQLite (swap-ready for PostgreSQL)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def get_order_full_trace(self, order_no: str) -> dict[str, Any] | None:
        """Join ERP order, SKU catalog pricing/spec, and MES station timeline."""
        row = self.conn.execute(
            """
            SELECT
                o.order_no,
                o.dealer_code,
                o.status AS order_status,
                o.qty,
                o.total_amount,
                o.created_at AS order_created_at,
                s.sku_code,
                s.category,
                s.color_name,
                s.material_spec,
                s.unit,
                s.unit_price,
                s.doc_ref
            FROM erp_orders AS o
            JOIN sku_catalog AS s ON o.sku_code = s.sku_code
            WHERE o.order_no = ?
            """,
            (order_no,),
        ).fetchone()

        if row is None:
            return None

        mes_rows = self.conn.execute(
            """
            SELECT task_id, workshop, station, step_status, operator_role, updated_at
            FROM mes_progress
            WHERE order_no = ?
            ORDER BY updated_at ASC, task_id ASC
            """,
            (order_no,),
        ).fetchall()

        steps = [dict(m) for m in mes_rows]
        sources = [
            f"erp_orders:{row['order_no']}",
            f"sku_catalog:{row['sku_code']} ({row['doc_ref']})",
            *[f"mes_progress:{step['task_id']}" for step in steps],
        ]

        return {
            "order": {
                "order_no": row["order_no"],
                "dealer_code": row["dealer_code"],
                "status": row["order_status"],
                "qty": row["qty"],
                "total_amount": row["total_amount"],
                "created_at": row["order_created_at"],
            },
            "sku": {
                "sku_code": row["sku_code"],
                "category": row["category"],
                "color_name": row["color_name"],
                "material_spec": row["material_spec"],
                "unit": row["unit"],
                "unit_price": row["unit_price"],
                "doc_ref": row["doc_ref"],
            },
            "mes_timeline": steps,
            "sources": sources,
        }

    def search_skus(
        self,
        category: str | None = None,
        color_name: str | None = None,
        keyword: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query SKU catalog with leftmost-prefix friendly filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if category:
            clauses.append("category = ?")
            params.append(category)
        if color_name:
            clauses.append("color_name = ?")
            params.append(color_name)
        if keyword:
            clauses.append("(sku_code LIKE ? OR material_spec LIKE ?)")
            like_kw = f"%{keyword}%"
            params.extend([like_kw, like_kw])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT sku_code, category, color_name, material_spec,
                   unit, unit_price, doc_ref, updated_at
            FROM sku_catalog
            {where_sql}
            ORDER BY sku_code ASC
        """
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def list_orders_by_dealer(
        self,
        dealer_code: str,
        status: str,
        since_date: str,
    ) -> list[dict[str, Any]]:
        """Select only indexed columns so SQLite serves via COVERING INDEX."""
        rows = self.conn.execute(
            """
            SELECT dealer_code, status, created_at
            FROM erp_orders
            WHERE dealer_code = ? AND status = ? AND created_at >= ?
            ORDER BY created_at ASC
            """,
            (dealer_code, status, since_date),
        ).fetchall()
        return [dict(r) for r in rows]

    def explain_query_plan(self, sql: str, params: tuple[Any, ...] = ()) -> list[str]:
        """Return SQLite EXPLAIN QUERY PLAN detail lines for index verification."""
        rows = self.conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
        return [str(r["detail"]) for r in rows]
