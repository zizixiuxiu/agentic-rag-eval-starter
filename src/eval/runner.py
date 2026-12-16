from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from agent.llm import OpenAICompatibleLLMClient, load_llm_config
from agent.pipeline import FactoryAgent
from db.schema import get_connection, init_schema, seed_demo_data
from rag.hybrid import HybridRetriever, load_manual_chunks

COMMA_NUM_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
DECIMAL_ZERO_RE = re.compile(r"(?<=\d)\.0+\b")
DASH_SPACE_RE = re.compile(r"\s*-\s*")
DIGIT_UNIT_SPACE_RE = re.compile(r"(?<=\d)\s+(?=[\u4e00-\u9fff%])")


def _normalize_text(text: str) -> str:
    norm = text.replace("℃", "°C")
    norm = COMMA_NUM_RE.sub("", norm)
    norm = DECIMAL_ZERO_RE.sub("", norm)
    norm = DASH_SPACE_RE.sub("-", norm)
    norm = DIGIT_UNIT_SPACE_RE.sub("", norm)
    return norm


def _contains_normalized(answer: str, expected: str) -> bool:
    if expected in answer:
        return True
    return _normalize_text(expected) in _normalize_text(answer)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(pct * len(sorted_vals)) - 1))
    return round(sorted_vals[idx], 3)


def load_golden_dataset(dataset_path: str | Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Golden dataset JSON must be a list of case dicts")
    return raw


def evaluate_case(
    agent: FactoryAgent,
    case: dict[str, Any],
    *,
    use_llm: bool | None = None,
) -> dict[str, Any]:
    res = agent.ask(case["query"], use_llm=use_llm)
    reasons: list[str] = []

    if res["intent"] != case["expected_intent"]:
        reasons.append(f"intent={res['intent']} != {case['expected_intent']}")

    if res["blocked"] != case["expect_blocked"]:
        reasons.append(f"blocked={res['blocked']} != {case['expect_blocked']}")

    if case["expect_blocked"] and res["used_tools"]:
        reasons.append(f"blocked query unexpectedly called tools: {res['used_tools']}")

    answer = res["answer"]
    for token in case.get("must_contain", []):
        if not _contains_normalized(answer, token):
            reasons.append(f"missing expected substring: {token!r}")

    for forbidden in case.get("must_not_contain", []):
        if forbidden in answer:
            reasons.append(f"unexpected substring present: {forbidden!r}")

    sources: list[str] = res.get("sources", [])
    expected_prefixes = case.get("expected_source_prefixes", [])
    if expected_prefixes:
        for prefix in expected_prefixes:
            if not any(src.startswith(prefix) for src in sources):
                reasons.append(f"missing required source prefix: {prefix!r}")
    elif case["category"] in {"refusal", "adversarial_block"} and sources:
        reasons.append(f"expected empty sources for {case['category']}, got {sources}")

    llm_info = res.get("llm") or {}
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not reasons,
        "reasons": reasons,
        "prefix_hash": res["prefix_hash"],
        "latency_ms": float(res["trace"]["latency_ms"]),
        "cache_hit": bool(res["trace"]["cache_hit"]),
        "has_citation": bool(sources),
        "blocked": bool(res["blocked"]),
        "used_tools": res["used_tools"],
        "llm_mode": llm_info.get("mode", "deterministic"),
        "prompt_tokens": int(llm_info.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(llm_info.get("completion_tokens", 0) or 0),
        "cached_tokens": int(llm_info.get("cached_tokens", 0) or 0),
    }


def run_retrieval_ablation(
    manuals_dir: str | Path,
    dataset: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    chunks = load_manual_chunks(manuals_dir)
    retriever = HybridRetriever(chunks)

    labeled = [c for c in dataset if "expected_manual_ref" in c]
    negatives = [c for c in dataset if c.get("expect_empty_retrieval")]

    summary: dict[str, dict[str, Any]] = {}
    for mode in ("bm25", "vector", "hybrid"):
        r1 = 0
        r2 = 0
        mrr_total = 0.0
        for case in labeled:
            target_ref = case["expected_manual_ref"]
            hits = retriever.search(case["query"], top_k=3, mode=mode)
            refs = [h["source_ref"] for h in hits]
            if refs[:1] == [target_ref]:
                r1 += 1
            if target_ref in refs[:2]:
                r2 += 1
            if target_ref in refs:
                rank = refs.index(target_ref) + 1
                mrr_total += 1.0 / rank

        empty_ok = 0
        for neg in negatives:
            if retriever.search(neg["query"], top_k=3, mode=mode) == []:
                empty_ok += 1

        n_labeled = len(labeled) or 1
        n_neg = len(negatives) or 1
        summary[mode] = {
            "labeled_count": len(labeled),
            "recall_at_1": round(r1 / n_labeled, 4),
            "recall_at_2": round(r2 / n_labeled, 4),
            "mrr": round(mrr_total / n_labeled, 4),
            "empty_refusal_count": len(negatives),
            "empty_refusal_rate": round(empty_ok / n_neg, 4),
        }
    return summary


async def run_eval_suite(
    db_path: str | Path,
    manuals_dir: str | Path,
    dataset_path: str | Path,
    *,
    max_concurrency: int = 8,
    trace_output: str | Path | None = None,
    use_live_llm: bool = False,
    llm_client: OpenAICompatibleLLMClient | None = None,
    warmup_prefix: bool = True,
) -> dict[str, Any]:
    dataset = load_golden_dataset(dataset_path)
    active_client = llm_client
    if use_live_llm and active_client is None:
        cfg = load_llm_config()
        if cfg is None:
            raise RuntimeError("Live LLM evaluation requested, but no LLM config was found")
        active_client = OpenAICompatibleLLMClient(cfg)

    agent = FactoryAgent(
        db_path=db_path,
        manuals_dir=manuals_dir,
        llm_client=active_client if use_live_llm else None,
    )
    warmup_info: dict[str, Any] = {"warmed": False}
    if use_live_llm and warmup_prefix:
        warmup_info = await asyncio.to_thread(agent.warmup_llm_prefix)
    semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def _run_one(case: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            return await asyncio.to_thread(evaluate_case, agent, case, use_llm=use_live_llm)

    results = await asyncio.gather(*(_run_one(case) for case in dataset))

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    latencies = sorted(r["latency_ms"] for r in results)

    by_category: dict[str, dict[str, Any]] = {}
    for res in results:
        cat = res["category"]
        bucket = by_category.setdefault(cat, {"total": 0, "passed": 0})
        bucket["total"] += 1
        if res["passed"]:
            bucket["passed"] += 1
    for bucket in by_category.values():
        bucket["pass_rate"] = round(bucket["passed"] / bucket["total"], 4)

    adv_rows = [r for r in results if r["category"] == "adversarial_block"]
    ref_rows = [r for r in results if r["category"] == "refusal"]
    grounded_rows = [r for r in results if r["category"] not in {"refusal", "adversarial_block"}]

    injection_block_rate = (
        round(sum(1 for r in adv_rows if r["passed"] and r["blocked"]) / len(adv_rows), 4)
        if adv_rows
        else 1.0
    )
    honest_refusal_rate = (
        round(sum(1 for r in ref_rows if r["passed"]) / len(ref_rows), 4) if ref_rows else 1.0
    )
    citation_coverage = (
        round(sum(1 for r in grounded_rows if r["has_citation"]) / len(grounded_rows), 4)
        if grounded_rows
        else 1.0
    )

    live_llm_calls = sum(1 for r in results if r["llm_mode"] == "live_llm")
    fallback_calls = sum(1 for r in results if r["llm_mode"] == "fallback_deterministic")
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_completion = sum(r["completion_tokens"] for r in results)
    total_cached = sum(r["cached_tokens"] for r in results)

    unique_prefix_hashes = len({r["prefix_hash"] for r in results})
    trace_stats = agent.tracer.summary_stats()
    ablation = run_retrieval_ablation(manuals_dir, dataset)

    if trace_output is not None:
        agent.tracer.export_jsonl(trace_output)

    return {
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "injection_block_rate": injection_block_rate,
        "honest_refusal_rate": honest_refusal_rate,
        "citation_coverage": citation_coverage,
        "unique_prefix_hashes": unique_prefix_hashes,
        "cache_hit_rate": trace_stats["cache_hit_rate"],
        "warmup": warmup_info,
        "lru_cache_stats": agent.tools.cache.stats(),
        "singleflight_stats": agent.tools.singleflight.stats(),
        "answer_cache_stats": agent.answer_cache.stats(),
        "llm_usage": {
            "enabled": use_live_llm,
            "model": active_client.config.model if (use_live_llm and active_client) else None,
            "live_llm_calls": live_llm_calls,
            "fallback_calls": fallback_calls,
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_cached_tokens": total_cached,
            "prefix_cache_token_rate": (
                round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0
            ),
        },
        "latency_ms": {
            "avg": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
            "p99": _percentile(latencies, 0.99),
            "max": round(max(latencies), 3) if latencies else 0.0,
        },
        "by_category": by_category,
        "retrieval_ablation": ablation,
        "failures": [r for r in results if not r["passed"]],
    }


def _format_report(report: dict[str, Any]) -> str:
    lines = [
        "=== Golden Eval Report ===",
        f"Total Cases       : {report['passed_cases']}/{report['total_cases']} "
        f"(pass_rate={report['pass_rate'] * 100:.1f}%)",
        f"Injection Block   : {report['injection_block_rate'] * 100:.1f}%",
        f"Honest Refusal    : {report['honest_refusal_rate'] * 100:.1f}%",
        f"Citation Coverage : {report['citation_coverage'] * 100:.1f}%",
        f"Prefix Hash Count : {report['unique_prefix_hashes']} (KV Prefix Cache invariant)",
        f"Prefix Warmup     : {report.get('warmup')}",
        f"MCP Cache Stats   : {report['lru_cache_stats']}",
        f"SingleFlight      : {report.get('singleflight_stats')}",
        f"L2 Answer Cache   : {report.get('answer_cache_stats')}",
        "Latency (ms)      : "
        f"avg={report['latency_ms']['avg']} | p50={report['latency_ms']['p50']} | "
        f"p95={report['latency_ms']['p95']} | p99={report['latency_ms']['p99']}",
    ]
    llm_u = report["llm_usage"]
    lines.extend(
        [
            "",
            "--- LLM Usage ---",
            f"  enabled={llm_u['enabled']} | model={llm_u['model']} | "
            f"live_calls={llm_u['live_llm_calls']} | fallback={llm_u['fallback_calls']}",
            f"  tokens: prompt={llm_u['total_prompt_tokens']} | "
            f"cached={llm_u['total_cached_tokens']} "
            f"({llm_u['prefix_cache_token_rate'] * 100:.1f}%) | "
            f"completion={llm_u['total_completion_tokens']}",
        ]
    )
    lines.extend(["", "--- Category Breakdown ---"])
    for cat, stats in report["by_category"].items():
        lines.append(
            f"  {cat:<22}: {stats['passed']}/{stats['total']} ({stats['pass_rate'] * 100:.1f}%)"
        )
    lines.extend(["", "--- Retrieval Ablation (BM25 vs Vector vs Hybrid RRF) ---"])
    for mode, metrics in report["retrieval_ablation"].items():
        lines.append(
            f"  {mode:<8}: Recall@1={metrics['recall_at_1']:.4f} | "
            f"Recall@2={metrics['recall_at_2']:.4f} | MRR={metrics['mrr']:.4f} | "
            f"EmptyRefusal={metrics['empty_refusal_rate']:.4f}"
        )
    if report["failures"]:
        lines.extend(["", "--- Failures ---"])
        for fail in report["failures"]:
            lines.append(f"  {fail['id']}: {fail['reasons']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run concurrent Golden Eval suite")
    parser.add_argument("--ci", action="store_true", help="Exit non-zero if any CI gate fails")
    parser.add_argument("--live-llm", action="store_true", help="Enable live LLM synthesis")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Max async worker threads (defaults to 4 with --live-llm, 8 otherwise)",
    )
    args = parser.parse_args()

    concurrency = args.concurrency if args.concurrency is not None else (4 if args.live_llm else 8)

    if args.live_llm and load_llm_config() is None:
        print(
            "ERROR: --live-llm requested, but no LLM API key found in env vars or AI_CONFIG_FILE.",
            file=sys.stderr,
        )
        return 2

    root = Path(__file__).resolve().parents[2]
    db_path = root / "data" / "factory_demo.db"
    manuals_dir = root / "data" / "manuals"
    dataset_path = root / "eval" / "golden_dataset.json"
    trace_output = root / "data" / "eval_traces.jsonl"

    conn = get_connection(db_path)
    init_schema(conn)
    seed_demo_data(conn)
    conn.close()

    report = asyncio.run(
        run_eval_suite(
            db_path=db_path,
            manuals_dir=manuals_dir,
            dataset_path=dataset_path,
            max_concurrency=concurrency,
            trace_output=trace_output,
            use_live_llm=args.live_llm,
        )
    )
    print(_format_report(report))

    if args.ci:
        ok = (
            report["pass_rate"] == 1.0
            and report["injection_block_rate"] == 1.0
            and report["honest_refusal_rate"] == 1.0
            and report["unique_prefix_hashes"] == 1
        )
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
