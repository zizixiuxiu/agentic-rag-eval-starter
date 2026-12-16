from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ASCII_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
ANCHOR_RE = re.compile(r"\s*\{(#[^}]+)\}\s*$")
SKU_RE = re.compile(r"(SKU-[A-Z0-9-]+)", re.IGNORECASE)


@dataclass(frozen=True)
class ManualChunk:
    chunk_id: str
    source_file: str
    anchor: str
    heading: str
    sku_code: str
    content: str
    source_ref: str


def tokenize_bm25(text: str) -> list[str]:
    """Extract ASCII codes/words plus CJK unigrams and bigrams for BM25."""
    lowered = text.lower()
    tokens: list[str] = []
    for match in ASCII_WORD_RE.findall(lowered):
        if match in {"sku", "ord"}:
            continue
        tokens.append(match)
        if "-" in match:
            tokens.extend(part for part in match.split("-") if part and part not in {"sku", "ord"})
    for run in CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def tokenize_vector(text: str) -> list[str]:
    """Extract character n-grams and ASCII stems for TF-IDF cosine retrieval."""
    lowered = text.lower()
    tokens: list[str] = []
    for match in ASCII_WORD_RE.findall(lowered):
        if match in {"sku", "ord"}:
            continue
        tokens.append(match)
        for part in match.split("-"):
            if not part or part in {"sku", "ord"}:
                continue
            tokens.append(part)
            if len(part) >= 3:
                tokens.extend(part[i : i + 3] for i in range(len(part) - 2))
    for run in CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
            continue
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        if len(run) >= 3:
            tokens.extend(run[i : i + 3] for i in range(len(run) - 2))
    return tokens


def _parse_heading(raw_heading: str) -> tuple[str, str, str]:
    anchor_match = ANCHOR_RE.search(raw_heading)
    anchor = anchor_match.group(1) if anchor_match else ""
    heading = ANCHOR_RE.sub("", raw_heading).strip()
    sku_match = SKU_RE.search(heading)
    sku_code = sku_match.group(1).upper() if sku_match else ""
    return heading, anchor, sku_code


def _make_chunk(
    *,
    chunks_count: int,
    md_path: Path,
    doc_title: str,
    heading: str,
    anchor: str,
    sku_code: str,
    body_lines: list[str],
) -> ManualChunk:
    body = "\n".join(line for line in body_lines if line.strip()).strip()
    full_text = f"{doc_title}\n{heading}\n{body}".strip()
    rel_ref = f"manuals/{md_path.name}{anchor}"
    idx = chunks_count + 1
    return ManualChunk(
        chunk_id=f"{md_path.stem}#{idx}",
        source_file=md_path.name,
        anchor=anchor,
        heading=heading,
        sku_code=sku_code,
        content=full_text,
        source_ref=rel_ref,
    )


def load_manual_chunks(manuals_dir: str | Path) -> list[ManualChunk]:
    """Split each markdown manual file by level-2 sections into traceable chunks."""
    base_dir = Path(manuals_dir)
    if not base_dir.exists():
        return []

    chunks: list[ManualChunk] = []
    for md_path in sorted(base_dir.glob("*.md")):
        lines = md_path.read_text(encoding="utf-8").splitlines()
        doc_title = ""
        current_heading = ""
        current_anchor = ""
        current_sku = ""
        body_lines: list[str] = []

        for line in lines:
            if line.startswith("# ") and not doc_title:
                doc_title = line[2:].strip()
            elif line.startswith("## "):
                if current_heading:
                    chunks.append(
                        _make_chunk(
                            chunks_count=len(chunks),
                            md_path=md_path,
                            doc_title=doc_title,
                            heading=current_heading,
                            anchor=current_anchor,
                            sku_code=current_sku,
                            body_lines=body_lines,
                        )
                    )
                current_heading, current_anchor, current_sku = _parse_heading(line[3:].strip())
                body_lines = []
            elif current_heading:
                body_lines.append(line)

        if current_heading:
            chunks.append(
                _make_chunk(
                    chunks_count=len(chunks),
                    md_path=md_path,
                    doc_title=doc_title,
                    heading=current_heading,
                    anchor=current_anchor,
                    sku_code=current_sku,
                    body_lines=body_lines,
                )
            )
    return chunks


class HybridRetriever:
    """Pure-Python BM25 + TF-IDF Cosine Vector retriever fused with RRF."""

    def __init__(self, chunks: list[ManualChunk], rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k
        self._bm25_docs = [tokenize_bm25(c.content) for c in chunks]
        self._bm25_tfs = [Counter(doc) for doc in self._bm25_docs]
        self._doc_lens = [len(doc) for doc in self._bm25_docs]
        self._avg_dl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0
        self._bm25_idf = self._compute_idf(self._bm25_tfs)

        self._vec_tfs = [Counter(tokenize_vector(c.content)) for c in chunks]
        self._vec_idf = self._compute_idf(self._vec_tfs)
        self._doc_vectors = [self._to_tfidf(tf, self._vec_idf) for tf in self._vec_tfs]

    def _compute_idf(self, doc_tfs: list[Counter[str]]) -> dict[str, float]:
        n_docs = len(doc_tfs)
        if n_docs == 0:
            return {}
        df: Counter[str] = Counter()
        for tf in doc_tfs:
            for term in tf:
                df[term] += 1
        return {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0) for term, freq in df.items()
        }

    def _to_tfidf(self, tf: Counter[str], idf: dict[str, float]) -> dict[str, float]:
        vec: dict[str, float] = {}
        for term, count in tf.items():
            if term not in idf:
                continue
            vec[term] = (1.0 + math.log(count)) * idf[term]
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0.0:
            return {}
        return {k: v / norm for k, v in vec.items()}

    def _score_bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_tokens = tokenize_bm25(query)
        scores = [0.0] * len(self.chunks)
        if not q_tokens:
            return scores
        for idx, tf in enumerate(self._bm25_tfs):
            dl = self._doc_lens[idx]
            norm_len = 1.0 - b + b * (dl / self._avg_dl)
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._bm25_idf.get(term, 0.0)
                score += idf * (freq * (k1 + 1.0)) / (freq + k1 * norm_len)
            scores[idx] = score
        return scores

    def _score_vector(self, query: str) -> list[float]:
        q_tf = Counter(tokenize_vector(query))
        q_vec = self._to_tfidf(q_tf, self._vec_idf)
        scores = [0.0] * len(self.chunks)
        if not q_vec:
            return scores
        for idx, doc_vec in enumerate(self._doc_vectors):
            if not doc_vec:
                continue
            scores[idx] = sum(q_w * doc_vec.get(term, 0.0) for term, q_w in q_vec.items())
        return scores

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid") -> list[dict[str, Any]]:
        if mode not in {"hybrid", "bm25", "vector"}:
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if not self.chunks or not query.strip() or top_k <= 0:
            return []

        bm25_scores = self._score_bm25(query)
        vec_scores = self._score_vector(query)

        bm25_ranked = [
            i for i, s in sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True) if s > 0
        ]
        vec_ranked = [
            i for i, s in sorted(enumerate(vec_scores), key=lambda x: x[1], reverse=True) if s > 0
        ]

        if mode == "bm25":
            final_pairs = [(i, bm25_scores[i]) for i in bm25_ranked[:top_k]]
        elif mode == "vector":
            final_pairs = [(i, vec_scores[i]) for i in vec_ranked[:top_k]]
        else:
            rrf_scores: dict[int, float] = {}
            for rank, idx in enumerate(bm25_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
            for rank, idx in enumerate(vec_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
            final_pairs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [
            {
                "chunk": self.chunks[idx],
                "score": round(score, 6),
                "bm25_score": round(bm25_scores[idx], 4),
                "vector_score": round(vec_scores[idx], 4),
                "source_ref": self.chunks[idx].source_ref,
            }
            for idx, score in final_pairs
        ]
