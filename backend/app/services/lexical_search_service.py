from __future__ import annotations

import logging
from typing import List, Optional

from app.core.config import Settings, get_settings
from app.parsers.base import Document
from app.services.document_repository import DocumentRepository
from app.services.vector_store_service import RetrievedDocument


logger = logging.getLogger("app.services.lexical_search")


class LexicalSearchService:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        repository: Optional[DocumentRepository] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repository = repository or DocumentRepository()

    def search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: Optional[List[str]] = None,
    ) -> List[RetrievedDocument]:
        logger.info(
            "[keyword:search_start] top_k=%s documents=%s query=%s",
            top_k,
            len(document_ids or []),
            query[:160],
        )
        rows = self.repository.search_chunks_by_keywords(
            query,
            limit=top_k,
            document_ids=document_ids,
        )
        results = [
            RetrievedDocument(
                document=Document(
                    page_content=row["content"],
                    metadata=dict(row["metadata"] or {}),
                ),
                score=float(row["score"]),
            )
            for row in rows
        ]
        logger.info("[keyword:search_done] hits=%s", len(results))
        return results
