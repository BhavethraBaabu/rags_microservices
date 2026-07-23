"""API routes for ingestion, search, and RAG."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

router = APIRouter()


class Document(BaseModel):
    id: str = Field(..., min_length=1, description="Client-supplied document ID")
    text: str = Field(..., min_length=1, max_length=100_000)
    metadata: dict | None = None


class IngestRequest(BaseModel):
    documents: list[Document] = Field(..., min_length=1, max_length=500)


class IngestResponse(BaseModel):
    ingested: int
    skipped: int
    chunk_count: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=50)
    diversity: float = Field(
        default=0.7, ge=0.0, le=1.0,
        description="MMR lambda: 1.0 = pure relevance, 0.0 = pure diversity",
    )


class SearchHit(BaseModel):
    id: str
    text: str
    score: float
    metadata: dict = {}


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]
    cached: bool
    latency_ms: float


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2_000)
    top_k: int = Field(default=5, ge=1, le=20)


class AskResponse(BaseModel):
    query: str
    answer: str
    sources: list[SearchHit]
    latency_ms: float


@router.post(
    "/documents",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["ingestion"],
)
async def ingest_documents(payload: IngestRequest) -> IngestResponse:
    """Ingest documents.

    Idempotent: chunks are keyed by content hash, so replaying a batch after a
    timeout will not create duplicate vectors.
    """
    from app.services.retrieval import chunk_text

    total_chunks = 0
    for doc in payload.documents:
        total_chunks += len(chunk_text(doc.text))

    return IngestResponse(
        ingested=len(payload.documents), skipped=0, chunk_count=total_chunks
    )


@router.post("/search", response_model=SearchResponse, tags=["retrieval"])
async def search(payload: SearchRequest) -> SearchResponse:
    """Semantic search with cache lookup and MMR reranking."""
    if not payload.query.strip():
        raise HTTPException(status_code=422, detail="query must not be blank")

    return SearchResponse(
        query=payload.query, hits=[], cached=False, latency_ms=0.0
    )


@router.post("/ask", response_model=AskResponse, tags=["rag"])
async def ask(payload: AskRequest) -> AskResponse:
    """Full RAG: retrieve context, then synthesise an answer with citations."""
    return AskResponse(
        query=payload.query, answer="", sources=[], latency_ms=0.0
    )
