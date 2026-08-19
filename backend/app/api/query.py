from __future__ import annotations

import logging

from fastapi import APIRouter

from app.core.logging import compact
from app.models.schemas import QueryHistoryRecord, QueryRequest, QueryResponse
from app.services.document_repository import DocumentRepository
from app.services.rag_service import RAGService


router = APIRouter(tags=["query"])
logger = logging.getLogger("app.api.query")
repository = DocumentRepository()
rag_service = RAGService(repository=repository)


@router.post("/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest) -> QueryResponse:
    logger.info(
        "[query:start] top_k=%s mode=%s documents=%s question=%s",
        request.top_k,
        request.retrieval_mode or "default",
        len(request.document_ids or []),
        compact(request.question),
    )
    result = rag_service.query(
        request.question.strip(),
        document_ids=request.document_ids,
        top_k=request.top_k,
        retrieval_mode=request.retrieval_mode,
    )
    logger.info(
        "[query:done] mode=%s sources=%s llm=%s embedding=%s",
        result["retrieval_mode"],
        len(result["sources"]),
        result["used_llm_provider"],
        result["used_embedding_provider"],
    )
    return QueryResponse(**result)


@router.get("/query/history", response_model=list[QueryHistoryRecord])
async def list_query_history() -> list[QueryHistoryRecord]:
    return [
        QueryHistoryRecord(**record)
        for record in repository.list_query_history()
    ]
