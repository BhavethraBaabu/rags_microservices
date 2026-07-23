"""Tests for retrieval ranking logic and resilience primitives."""

from __future__ import annotations

import asyncio

import pytest

from app.core.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    retry_async,
)
from app.services.cache import content_hash
from app.services.retrieval import (
    ScoredChunk,
    chunk_text,
    cosine_similarity,
    mmr_rerank,
    reciprocal_rank_fusion,
)

# --------------------------------------------------------------------------
# Similarity
# --------------------------------------------------------------------------


def test_cosine_identical_vectors_is_one():
    v = [1.0, 2.0, 3.0]
    assert cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors_is_zero():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_zero_vector_does_not_divide_by_zero():
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_cosine_rejects_dimension_mismatch():
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine_similarity([1.0, 2.0], [1.0])


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------


def test_chunk_text_respects_overlap():
    text = " ".join(str(i) for i in range(100))
    chunks = chunk_text(text, chunk_size=30, overlap=10)

    assert len(chunks) > 1
    # consecutive chunks must share the overlap window
    first_tail = chunks[0].split()[-10:]
    second_head = chunks[1].split()[:10]
    assert first_tail == second_head


def test_chunk_text_empty_input():
    assert chunk_text("") == []


def test_chunk_text_rejects_bad_params():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=10, overlap=10)


# --------------------------------------------------------------------------
# Fusion + reranking
# --------------------------------------------------------------------------


def test_rrf_ranks_consensus_document_first():
    dense = ["a", "b", "c"]
    keyword = ["b", "a", "d"]

    fused = reciprocal_rank_fusion([dense, keyword])
    top_ids = [doc_id for doc_id, _ in fused[:2]]

    # 'a' and 'b' appear in both lists near the top
    assert set(top_ids) == {"a", "b"}


def test_mmr_penalises_near_duplicates():
    query = [1.0, 0.0]
    vectors = {
        "x1": [1.0, 0.0],    # highly relevant
        "x2": [0.99, 0.01],  # near-duplicate of x1
        "y1": [0.0, 1.0],    # diverse
    }
    candidates = [
        ScoredChunk("x1", "first", 0.99),
        ScoredChunk("x2", "near dup", 0.98),
        ScoredChunk("y1", "diverse", 0.30),
    ]

    # lambda=0.3 weights diversity heavily; at 0.5 the two candidates tie
    # exactly (relevance gain offsets redundancy penalty), so we use 0.3.
    picked = mmr_rerank(query, candidates, vectors, top_k=2, lambda_param=0.3)
    picked_ids = [c.id for c in picked]

    assert picked_ids[0] == "x1"
    # with diversity weighting, the near-duplicate should lose to y1
    assert picked_ids[1] == "y1"


def test_mmr_pure_relevance_keeps_duplicate():
    query = [1.0, 0.0]
    vectors = {"x1": [1.0, 0.0], "x2": [0.99, 0.01], "y1": [0.0, 1.0]}
    candidates = [
        ScoredChunk("x1", "first", 0.99),
        ScoredChunk("x2", "near dup", 0.98),
        ScoredChunk("y1", "diverse", 0.30),
    ]

    picked = mmr_rerank(query, candidates, vectors, top_k=2, lambda_param=1.0)
    assert [c.id for c in picked] == ["x1", "x2"]


def test_mmr_handles_empty_candidates():
    assert mmr_rerank([1.0], [], {}, top_k=3) == []


# --------------------------------------------------------------------------
# Idempotency key
# --------------------------------------------------------------------------


def test_content_hash_is_stable_and_unique():
    assert content_hash("hello") == content_hash("hello")
    assert content_hash("hello") != content_hash("world")


def test_content_hash_prefix():
    assert content_hash("hello", prefix="emb:").startswith("emb:")


# --------------------------------------------------------------------------
# Circuit breaker
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_circuit_opens_after_threshold():
    breaker = CircuitBreaker(failure_threshold=3, name="test")

    async def failing():
        raise RuntimeError("upstream down")

    for _ in range(3):
        with pytest.raises(RuntimeError):
            await breaker.call(failing)

    assert breaker.state is CircuitState.OPEN

    # further calls are rejected without touching the dependency
    with pytest.raises(CircuitOpenError):
        await breaker.call(failing)


@pytest.mark.asyncio
async def test_circuit_recovers_after_timeout():
    breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=0.05)

    async def failing():
        raise RuntimeError("boom")

    async def succeeding():
        return "ok"

    with pytest.raises(RuntimeError):
        await breaker.call(failing)
    assert breaker.state is CircuitState.OPEN

    await asyncio.sleep(0.06)
    assert breaker.state is CircuitState.HALF_OPEN

    assert await breaker.call(succeeding) == "ok"
    assert breaker.state is CircuitState.CLOSED


@pytest.mark.asyncio
async def test_success_resets_failure_count():
    breaker = CircuitBreaker(failure_threshold=3)

    async def failing():
        raise RuntimeError("x")

    async def succeeding():
        return 1

    with pytest.raises(RuntimeError):
        await breaker.call(failing)
    await breaker.call(succeeding)

    # counter reset, so two more failures must not trip it
    for _ in range(2):
        with pytest.raises(RuntimeError):
            await breaker.call(failing)
    assert breaker.state is CircuitState.CLOSED


# --------------------------------------------------------------------------
# Retry
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retry_succeeds_on_later_attempt():
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("transient")
        return "recovered"

    result = await retry_async(flaky, attempts=5, base_delay=0.001)

    assert result == "recovered"
    assert calls["n"] == 3


@pytest.mark.asyncio
async def test_retry_exhausts_and_reraises():
    async def always_fails():
        raise TimeoutError("gone")

    with pytest.raises(TimeoutError):
        await retry_async(always_fails, attempts=3, base_delay=0.001)


@pytest.mark.asyncio
async def test_retry_only_catches_listed_exceptions():
    async def wrong_error():
        raise ValueError("not retryable")

    with pytest.raises(ValueError):
        await retry_async(
            wrong_error,
            attempts=3,
            base_delay=0.001,
            retry_on=(ConnectionError,),
        )
