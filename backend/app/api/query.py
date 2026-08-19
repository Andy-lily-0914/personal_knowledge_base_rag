from __future__ import annotations

from fastapi import APIRouter

from app.models.schemas import QueryHistoryRecord, QueryRequest, QueryResponse
from app.services.document_repository import DocumentRepository
from app.services.rag_service import RAGService


router = APIRouter(tags=["query"])
repository = DocumentRepository()
rag_service = RAGService(repository=repository)


@router.post("/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest) -> QueryResponse:
    result = rag_service.query(
        request.question.strip(),
        document_ids=request.document_ids,
        top_k=request.top_k,
        retrieval_mode=request.retrieval_mode,
    )
    return QueryResponse(**result)


@router.get("/query/history", response_model=list[QueryHistoryRecord])
async def list_query_history() -> list[QueryHistoryRecord]:
    return [
        QueryHistoryRecord(**record)
        for record in repository.list_query_history()
    ]
