"""Retrieval logic: vector search, reciprocal-rank fusion, and MMR reranking.

Pure functions here (no I/O) so ranking behaviour is unit-testable without a
running Qdrant instance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ScoredChunk:
    id: str
    text: str
    score: float
    metadata: dict | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "score": round(self.score, 6),
            "metadata": self.metadata or {},
        }


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two dense vectors."""
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} != {len(b)}")

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(
    rankings: list[list[str]], *, k: int = 60
) -> list[tuple[str, float]]:
    """Fuse multiple ranked ID lists (e.g. dense + keyword) into one.

    RRF is rank-based rather than score-based, so it combines retrievers whose
    scores are on incomparable scales without any normalisation step.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def mmr_rerank(
    query_vector: list[float],
    candidates: list[ScoredChunk],
    candidate_vectors: dict[str, list[float]],
    *,
    top_k: int = 5,
    lambda_param: float = 0.7,
) -> list[ScoredChunk]:
    """Maximal Marginal Relevance reranking.

    Pure top-k similarity often returns five near-duplicate chunks. MMR trades
    a little relevance for diversity, which measurably improves the context
    passed to the LLM.

    lambda_param: 1.0 = pure relevance, 0.0 = pure diversity.
    """
    if not candidates:
        return []

    selected: list[ScoredChunk] = []
    remaining = list(candidates)

    while remaining and len(selected) < top_k:
        best_chunk: ScoredChunk | None = None
        best_score = float("-inf")

        for chunk in remaining:
            vec = candidate_vectors.get(chunk.id)
            if vec is None:
                continue

            relevance = cosine_similarity(query_vector, vec)

            redundancy = 0.0
            if selected:
                redundancy = max(
                    cosine_similarity(vec, candidate_vectors[s.id])
                    for s in selected
                    if s.id in candidate_vectors
                )

            mmr = lambda_param * relevance - (1.0 - lambda_param) * redundancy

            if mmr > best_score:
                best_score = mmr
                best_chunk = chunk

        if best_chunk is None:
            break

        selected.append(best_chunk)
        remaining.remove(best_chunk)

    return selected


def chunk_text(
    text: str, *, chunk_size: int = 512, overlap: int = 64
) -> list[str]:
    """Split text into overlapping chunks on word boundaries.

    Overlap prevents an answer that straddles a chunk boundary from being
    split in half and lost by the retriever.
    """
    if chunk_size <= overlap:
        raise ValueError("chunk_size must exceed overlap")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if window:
            chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break

    return chunks
