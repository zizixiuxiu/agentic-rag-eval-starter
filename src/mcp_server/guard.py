import re
import sqlite3
from pathlib import Path


class ReadOnlyGuardError(ValueError):
    """Raised when an incoming SQL query violates read-only guardrails."""


_FORBIDDEN_KEYWORDS = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "PRAGMA",
    "ATTACH",
    "DETACH",
    "VACUUM",
    "REINDEX",
    "TRUNCATE",
)
_FORBIDDEN_RE = re.compile(r"\b(" + "|".join(_FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\bLIMIT\s+\d+\b", re.IGNORECASE)


def validate_readonly_sql(sql: str, max_rows: int = 50) -> str:
    """Validate that SQL is a single comment-free SELECT/WITH statement with a row cap."""
    cleaned = sql.strip()
    if not cleaned:
        raise ReadOnlyGuardError("SQL statement cannot be empty.")

    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ReadOnlyGuardError("SQL comments are blocked by read-only guard.")

    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    if ";" in cleaned or not cleaned:
        raise ReadOnlyGuardError("Multiple SQL statements are blocked by read-only guard.")

    first_token = cleaned.split(None, 1)[0].upper()
    if first_token not in {"SELECT", "WITH"}:
        raise ReadOnlyGuardError(f"Only SELECT/WITH queries are allowed, got: {first_token}")

    match = _FORBIDDEN_RE.search(cleaned)
    if match:
        raise ReadOnlyGuardError(f"Forbidden SQL keyword detected: {match.group(1).upper()}")

    if not _LIMIT_RE.search(cleaned):
        cleaned = f"{cleaned} LIMIT {max_rows}"

    return cleaned


def open_readonly_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite in kernel-enforced URI mode=ro so writes fail at OS/engine level."""
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Database file does not exist: {resolved}")
    uri = f"file:{resolved}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn
