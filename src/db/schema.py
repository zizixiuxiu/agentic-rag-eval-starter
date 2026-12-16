import sqlite3
from pathlib import Path


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Create a WAL-enabled SQLite connection with foreign keys and busy_timeout."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Create the 3 simulated enterprise system tables and composite indexes."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sku_catalog (
            sku_code TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            color_name TEXT NOT NULL,
            material_spec TEXT NOT NULL,
            unit TEXT NOT NULL,
            unit_price REAL NOT NULL,
            doc_ref TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS erp_orders (
            order_no TEXT PRIMARY KEY,
            dealer_code TEXT NOT NULL,
            status TEXT NOT NULL,
            sku_code TEXT NOT NULL,
            qty INTEGER NOT NULL,
            total_amount REAL NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (sku_code) REFERENCES sku_catalog(sku_code)
        );

        CREATE TABLE IF NOT EXISTS mes_progress (
            task_id TEXT PRIMARY KEY,
            order_no TEXT NOT NULL,
            workshop TEXT NOT NULL,
            station TEXT NOT NULL,
            step_status TEXT NOT NULL,
            operator_role TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (order_no) REFERENCES erp_orders(order_no)
        );

        CREATE INDEX IF NOT EXISTS idx_erp_dealer_status_created
            ON erp_orders (dealer_code, status, created_at);

        CREATE INDEX IF NOT EXISTS idx_sku_category_color
            ON sku_catalog (category, color_name);

        CREATE INDEX IF NOT EXISTS idx_mes_order_updated
            ON mes_progress (order_no, updated_at);
        """
    )


def seed_demo_data(conn: sqlite3.Connection) -> None:
    """Idempotently populate desensitized synthetic records across all 3 systems."""
    skus = [
        (
            "SKU-PAINT-01",
            "水性木器漆",
            "哑光白",
            "20KG/桶 · 净味双组份面漆",
            "桶",
            680.0,
            "manuals/paint_catalog_2026.md#sku-paint-01",
            "2026-12-01 09:00:00",
        ),
        (
            "SKU-PAINT-02",
            "水性木器漆",
            "深胡桃",
            "20KG/桶 · 高丰满度封闭底漆",
            "桶",
            740.0,
            "manuals/paint_catalog_2026.md#sku-paint-02",
            "2026-12-01 09:00:00",
        ),
        (
            "SKU-PANEL-01",
            "防潮颗粒板",
            "暖橡木",
            "18mm E0级 · 1220x2440mm",
            "张",
            195.0,
            "manuals/board_specs_2026.md#sku-panel-01",
            "2026-12-02 10:30:00",
        ),
        (
            "SKU-PANEL-02",
            "防潮颗粒板",
            "深胡桃",
            "18mm E0级 · 1220x2440mm",
            "张",
            210.0,
            "manuals/board_specs_2026.md#sku-panel-02",
            "2026-12-02 10:30:00",
        ),
        (
            "SKU-HW-01",
            "静音五金包",
            "枪灰色",
            "缓冲铰链+三节滑轨套装",
            "套",
            128.0,
            "manuals/hardware_price_2026.md#sku-hw-01",
            "2026-12-03 14:15:00",
        ),
    ]

    orders = [
        (
            "ORD-2026-001",
            "DEALER-001",
            "PRODUCING",
            "SKU-PAINT-01",
            12,
            8160.0,
            "2026-12-05 08:30:00",
        ),
        (
            "ORD-2026-002",
            "DEALER-001",
            "SHIPPED",
            "SKU-PANEL-01",
            40,
            7800.0,
            "2026-12-03 11:20:00",
        ),
        (
            "ORD-2026-003",
            "DEALER-002",
            "PRODUCING",
            "SKU-PAINT-02",
            8,
            5920.0,
            "2026-12-06 14:00:00",
        ),
        (
            "ORD-2026-004",
            "DEALER-001",
            "PENDING",
            "SKU-HW-01",
            25,
            3200.0,
            "2026-12-07 09:45:00",
        ),
    ]

    progress_rows = [
        (
            "MES-001-1",
            "ORD-2026-001",
            "油漆一车间",
            "原料领料",
            "COMPLETED",
            "keeper",
            "2026-12-05 09:10:00",
        ),
        (
            "MES-001-2",
            "ORD-2026-001",
            "油漆一车间",
            "自动调色",
            "COMPLETED",
            "tinter",
            "2026-12-05 13:40:00",
        ),
        (
            "MES-001-3",
            "ORD-2026-001",
            "涂装二车间",
            "面漆喷涂",
            "IN_PROGRESS",
            "painter",
            "2026-12-06 10:15:00",
        ),
        (
            "MES-002-1",
            "ORD-2026-002",
            "开料车间",
            "电子锯裁切",
            "COMPLETED",
            "operator",
            "2026-12-03 15:00:00",
        ),
        (
            "MES-002-2",
            "ORD-2026-002",
            "成品仓",
            "扫码装车",
            "COMPLETED",
            "keeper",
            "2026-12-04 16:30:00",
        ),
        (
            "MES-003-1",
            "ORD-2026-003",
            "油漆一车间",
            "配漆复核",
            "IN_PROGRESS",
            "tinter",
            "2026-12-06 15:20:00",
        ),
        (
            "MES-004-1",
            "ORD-2026-004",
            "五金仓",
            "待排产波次",
            "QUEUED",
            "lead",
            "2026-12-07 10:00:00",
        ),
    ]

    with conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO sku_catalog (
                sku_code, category, color_name, material_spec,
                unit, unit_price, doc_ref, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            skus,
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO erp_orders (
                order_no, dealer_code, status, sku_code, qty, total_amount, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            orders,
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO mes_progress (
                task_id, order_no, workshop, station, step_status, operator_role, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            progress_rows,
        )
