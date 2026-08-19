from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class DocumentRecord(BaseModel):
    id: str
    filename: str
    stored_filename: str
    file_type: str
    file_path: str
    size_bytes: int
    status: str
    chunk_count: int
    error_message: Optional[str] = None
    created_at: str
    updated_at: str


class ChunkPreview(BaseModel):
    id: str
    document_id: str
    chunk_index: int
    content: str
    token_count: int
    metadata: Dict[str, Any]
    created_at: str


class DocumentDetail(DocumentRecord):
    chunks: List[ChunkPreview] = []


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    document_ids: Optional[List[str]] = None
    top_k: int = Field(default=6, ge=1, le=20)
    retrieval_mode: Optional[Literal["hybrid", "vector", "keyword"]] = None


class SourceChunk(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    content: str
    score: Optional[float] = None
    metadata: Dict[str, Any] = {}


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    used_llm_provider: str
    used_embedding_provider: str
    retrieval_mode: str = "hybrid"


class QueryHistoryRecord(BaseModel):
    id: str
    question: str
    answer: str
    source_count: int
    created_at: str
