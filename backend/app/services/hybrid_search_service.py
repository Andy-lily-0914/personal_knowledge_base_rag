from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from app.core.config import Settings, get_settings
from app.services.document_repository import DocumentRepository
from app.services.lexical_search_service import LexicalSearchService
from app.services.vector_store_service import RetrievedDocument, VectorStoreService


RETRIEVAL_MODES = {"hybrid", "vector", "keyword"}


class HybridSearchService:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        repository: Optional[DocumentRepository] = None,
        vector_store: Optional[VectorStoreService] = None,
        lexical_search: Optional[LexicalSearchService] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repository = repository or DocumentRepository()
        self.vector_store = vector_store or VectorStoreService(self.settings)
        self.lexical_search = lexical_search or LexicalSearchService(
            self.settings,
            self.repository,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: Optional[List[str]] = None,
        mode: Optional[str] = None,
    ) -> Tuple[List[RetrievedDocument], str]:
        retrieval_mode = (mode or self.settings.retrieval_mode).lower()
        if retrieval_mode not in RETRIEVAL_MODES:
            raise ValueError(
                f"Unsupported retrieval mode '{retrieval_mode}'. "
                f"Supported: {', '.join(sorted(RETRIEVAL_MODES))}"
            )

        if retrieval_mode == "vector":
            return (
                self.vector_store.similarity_search(
                    query,
                    top_k=top_k,
                    document_ids=document_ids,
                ),
                retrieval_mode,
            )

        if retrieval_mode == "keyword":
            return (
                self.lexical_search.search(
                    query,
                    top_k=top_k,
                    document_ids=document_ids,
                ),
                retrieval_mode,
            )

        candidate_k = max(top_k, top_k * max(self.settings.retrieval_candidate_multiplier, 1))
        vector_results = self._try_vector_search(
            query,
            top_k=candidate_k,
            document_ids=document_ids,
        )
        keyword_results = self._try_keyword_search(
            query,
            top_k=candidate_k,
            document_ids=document_ids,
        )

        if not vector_results and not keyword_results:
            return [], retrieval_mode

        return (
            self._fuse_results(vector_results, keyword_results, top_k=top_k),
            retrieval_mode,
        )

    def _try_vector_search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: Optional[List[str]],
    ) -> List[RetrievedDocument]:
        try:
            return self.vector_store.similarity_search(
                query,
                top_k=top_k,
                document_ids=document_ids,
            )
        except Exception:
            return []

    def _try_keyword_search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: Optional[List[str]],
    ) -> List[RetrievedDocument]:
        try:
            return self.lexical_search.search(
                query,
                top_k=top_k,
                document_ids=document_ids,
            )
        except Exception:
            return []

    def _fuse_results(
        self,
        vector_results: List[RetrievedDocument],
        keyword_results: List[RetrievedDocument],
        *,
        top_k: int,
    ) -> List[RetrievedDocument]:
        scores: Dict[str, float] = {}
        documents: Dict[str, RetrievedDocument] = {}

        for rank, result in enumerate(vector_results, start=1):
            chunk_id = self._chunk_id(result)
            if not chunk_id:
                continue
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (
                self.settings.hybrid_vector_weight
                / (self.settings.hybrid_rrf_k + rank)
            )
            documents.setdefault(chunk_id, result)

        for rank, result in enumerate(keyword_results, start=1):
            chunk_id = self._chunk_id(result)
            if not chunk_id:
                continue
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (
                self.settings.hybrid_keyword_weight
                / (self.settings.hybrid_rrf_k + rank)
            )
            documents.setdefault(chunk_id, result)

        ranked_ids = sorted(
            scores,
            key=lambda chunk_id: (-scores[chunk_id], chunk_id),
        )
        return [
            RetrievedDocument(
                document=documents[chunk_id].document,
                score=scores[chunk_id],
            )
            for chunk_id in ranked_ids[:top_k]
        ]

    @staticmethod
    def _chunk_id(result: RetrievedDocument) -> str:
        return str(result.document.metadata.get("chunk_id", ""))
