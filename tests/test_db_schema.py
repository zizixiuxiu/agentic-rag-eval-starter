import sqlite3
from pathlib import Path

import pytest

from db.repository import FactoryRepository
from db.schema import get_connection, init_schema, seed_demo_data


@pytest.fixture()
def repo(tmp_path: Path):
    conn = get_connection(tmp_path / "test_factory.db")
    init_schema(conn)
    seed_demo_data(conn)
    yield FactoryRepository(conn)
    conn.close()


def test_wal_and_foreign_keys_enabled(repo: FactoryRepository) -> None:
    mode = repo.conn.execute("PRAGMA journal_mode;").fetchone()[0]
    fk = repo.conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    assert str(mode).lower() == "wal"
    assert fk == 1


def test_foreign_key_blocks_orphan_mes_record(repo: FactoryRepository) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        repo.conn.execute(
            """
            INSERT INTO mes_progress (
                task_id, order_no, workshop, station, step_status, operator_role, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "MES-ORPHAN",
                "ORD-NOT-EXISTS",
                "油漆一车间",
                "自动调色",
                "COMPLETED",
                "tinter",
                "2026-12-07 00:00:00",
            ),
        )


def test_order_full_trace_three_systems(repo: FactoryRepository) -> None:
    trace = repo.get_order_full_trace("ORD-2026-001")
    assert trace is not None
    assert trace["order"]["dealer_code"] == "DEALER-001"
    assert trace["sku"]["sku_code"] == "SKU-PAINT-01"
    assert trace["sku"]["unit_price"] == 680.0
    assert "manuals/paint_catalog_2026.md#sku-paint-01" in trace["sku"]["doc_ref"]
    assert len(trace["mes_timeline"]) == 3
    assert trace["mes_timeline"][-1]["station"] == "面漆喷涂"
    assert len(trace["sources"]) == 5

    assert repo.get_order_full_trace("ORD-9999-999") is None


def test_covering_index_vs_select_star(repo: FactoryRepository) -> None:
    params = ("DEALER-001", "PRODUCING", "2026-12-01")
    covering_plan = " ".join(
        repo.explain_query_plan(
            "SELECT dealer_code, status, created_at FROM erp_orders "
            "WHERE dealer_code = ? AND status = ? AND created_at >= ?",
            params,
        )
    )
    star_plan = " ".join(
        repo.explain_query_plan(
            "SELECT * FROM erp_orders "
            "WHERE dealer_code = ? AND status = ? AND created_at >= ?",
            params,
        )
    )
    assert "COVERING INDEX idx_erp_dealer_status_created" in covering_plan
    assert "USING INDEX idx_erp_dealer_status_created" in star_plan
    assert "COVERING INDEX" not in star_plan

    rows = repo.list_orders_by_dealer(*params)
    assert len(rows) == 1
    assert rows[0]["created_at"] == "2026-12-05 08:30:00"


def test_search_skus_by_category_and_color(repo: FactoryRepository) -> None:
    rows = repo.search_skus(category="水性木器漆", color_name="深胡桃")
    assert len(rows) == 1
    assert rows[0]["sku_code"] == "SKU-PAINT-02"


def test_seed_idempotent(repo: FactoryRepository) -> None:
    before_skus = repo.conn.execute("SELECT COUNT(*) FROM sku_catalog").fetchone()[0]
    before_orders = repo.conn.execute("SELECT COUNT(*) FROM erp_orders").fetchone()[0]
    before_mes = repo.conn.execute("SELECT COUNT(*) FROM mes_progress").fetchone()[0]

    seed_demo_data(repo.conn)

    assert repo.conn.execute("SELECT COUNT(*) FROM sku_catalog").fetchone()[0] == before_skus
    assert repo.conn.execute("SELECT COUNT(*) FROM erp_orders").fetchone()[0] == before_orders
    assert repo.conn.execute("SELECT COUNT(*) FROM mes_progress").fetchone()[0] == before_mes
