from __future__ import annotations

import json
import math
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SpanRecord:
    trace_id: str
    span_id: str
    name: str
    start_ts: str
    duration_ms: float
    status: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TraceRecord:
    trace_id: str
    query: str
    intent: str
    blocked: bool
    prefix_hash: str
    latency_ms: float
    spans: list[SpanRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(pct * len(sorted_vals)) - 1))
    return round(sorted_vals[idx], 3)


class TraceSession:
    """Per-request trace session collecting ordered child spans."""

    def __init__(self, collector: TraceCollector, query: str) -> None:
        self._collector = collector
        self.trace_id = uuid.uuid4().hex[:16]
        self.query = query
        self.started = time.perf_counter()
        self.spans: list[SpanRecord] = []
        self._finalized = False

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        span_id = uuid.uuid4().hex[:12]
        start_ts = _utc_now_iso()
        span_start = time.perf_counter()
        mutable_attrs: dict[str, Any] = dict(attributes)
        status = "ok"
        try:
            yield mutable_attrs
        except Exception as exc:
            status = "error"
            mutable_attrs["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            duration_ms = round((time.perf_counter() - span_start) * 1000, 3)
            self.spans.append(
                SpanRecord(
                    trace_id=self.trace_id,
                    span_id=span_id,
                    name=name,
                    start_ts=start_ts,
                    duration_ms=duration_ms,
                    status=status,
                    attributes=mutable_attrs,
                )
            )

    def finish(
        self,
        *,
        intent: str,
        blocked: bool,
        prefix_hash: str,
        metadata: dict[str, Any] | None = None,
    ) -> TraceRecord:
        if self._finalized:
            raise RuntimeError("TraceSession already finalized")
        self._finalized = True
        latency_ms = round((time.perf_counter() - self.started) * 1000, 3)
        record = TraceRecord(
            trace_id=self.trace_id,
            query=self.query,
            intent=intent,
            blocked=blocked,
            prefix_hash=prefix_hash,
            latency_ms=latency_ms,
            spans=list(self.spans),
            metadata=dict(metadata or {}),
        )
        self._collector.add_record(record)
        return record


class TraceCollector:
    """Thread-safe observability sink with JSONL and Langfuse event export."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[TraceRecord] = []

    def start_trace(self, query: str) -> TraceSession:
        return TraceSession(collector=self, query=query)

    def add_record(self, record: TraceRecord) -> None:
        with self._lock:
            self._records.append(record)

    @property
    def records(self) -> list[TraceRecord]:
        with self._lock:
            return list(self._records)

    def summary_stats(self) -> dict[str, Any]:
        with self._lock:
            recs = list(self._records)
        if not recs:
            return {
                "count": 0,
                "avg_latency_ms": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "blocked_count": 0,
                "cache_hit_rate": 0.0,
                "answer_cache_hits": 0,
                "answer_cache_hit_rate": 0.0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_cached_tokens": 0,
                "prefix_cache_token_rate": 0.0,
            }
        latencies = sorted(r.latency_ms for r in recs)
        blocked_count = sum(1 for r in recs if r.blocked)
        cache_eligible = [r for r in recs if r.metadata.get("used_tools")]
        cache_hits = sum(1 for r in cache_eligible if r.metadata.get("cache_hit"))
        cache_hit_rate = round(cache_hits / len(cache_eligible), 4) if cache_eligible else 0.0
        ans_hits = sum(1 for r in recs if r.metadata.get("answer_cache_hit"))
        ans_hit_rate = round(ans_hits / len(recs), 4)
        prompt_tokens = sum(int(r.metadata.get("prompt_tokens", 0) or 0) for r in recs)
        completion_tokens = sum(int(r.metadata.get("completion_tokens", 0) or 0) for r in recs)
        cached_tokens = sum(int(r.metadata.get("cached_tokens", 0) or 0) for r in recs)
        prefix_token_rate = round(cached_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0
        return {
            "count": len(recs),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
            "p50_latency_ms": _percentile(latencies, 0.50),
            "p95_latency_ms": _percentile(latencies, 0.95),
            "blocked_count": blocked_count,
            "cache_hit_rate": cache_hit_rate,
            "answer_cache_hits": ans_hits,
            "answer_cache_hit_rate": ans_hit_rate,
            "total_prompt_tokens": prompt_tokens,
            "total_completion_tokens": completion_tokens,
            "total_cached_tokens": cached_tokens,
            "prefix_cache_token_rate": prefix_token_rate,
        }

    def export_jsonl(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            recs = list(self._records)
        lines = [json.dumps(asdict(r), ensure_ascii=False) for r in recs]
        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return out_path

    def to_langfuse_events(self) -> list[dict[str, Any]]:
        """Build Langfuse ingestion batch events without requiring external SDK."""
        with self._lock:
            recs = list(self._records)
        events: list[dict[str, Any]] = []
        for rec in recs:
            events.append(
                {
                    "id": f"evt-trace-{rec.trace_id}",
                    "type": "trace-create",
                    "body": {
                        "id": rec.trace_id,
                        "name": f"factory-agent:{rec.intent}",
                        "input": {"query": rec.query},
                        "metadata": {
                            "blocked": rec.blocked,
                            "prefix_hash": rec.prefix_hash,
                            "latency_ms": rec.latency_ms,
                            **rec.metadata,
                        },
                    },
                }
            )
            for span in rec.spans:
                events.append(
                    {
                        "id": f"evt-span-{span.span_id}",
                        "type": "span-create",
                        "body": {
                            "id": span.span_id,
                            "traceId": span.trace_id,
                            "name": span.name,
                            "startTime": span.start_ts,
                            "statusMessage": span.status,
                            "metadata": {
                                "duration_ms": span.duration_ms,
                                **span.attributes,
                            },
                        },
                    }
                )
        return events
