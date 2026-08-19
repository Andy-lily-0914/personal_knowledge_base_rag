from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from app.core.config import Settings, get_settings
from app.parsers.base import Document
from app.parsers.registry import parser_registry
from app.services.chunk_service import ChunkService
from app.services.document_repository import DocumentRepository
from app.services.embedding_service import EmbeddingService
from app.services.hybrid_search_service import HybridSearchService
from app.services.llm_service import LLMService
from app.services.vector_store_service import VectorStoreService, clean_metadata


logger = logging.getLogger("app.services.rag")


class RAGService:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        repository: Optional[DocumentRepository] = None,
        chunk_service: Optional[ChunkService] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStoreService] = None,
        search_service: Optional[HybridSearchService] = None,
        llm_service: Optional[LLMService] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repository = repository or DocumentRepository()
        self.chunk_service = chunk_service or ChunkService(self.settings)
        self.embedding_service = embedding_service or EmbeddingService(self.settings)
        self.vector_store = vector_store or VectorStoreService(
            self.settings,
            self.embedding_service,
        )
        self.search_service = search_service or HybridSearchService(
            self.settings,
            self.repository,
            self.vector_store,
        )
        self.llm_service = llm_service or LLMService(self.settings)

    def index_document(self, document_id: str) -> Dict[str, Any]:
        logger.info("[index:start] document_id=%s", document_id)
        document_record = self.repository.get_document(document_id)
        if not document_record:
            logger.warning("[index:not_found] document_id=%s", document_id)
            raise ValueError("Document not found")

        try:
            logger.info(
                "[index:document_loaded] document_id=%s filename=%s path=%s",
                document_id,
                document_record["filename"],
                document_record["file_path"],
            )
            self.repository.update_status(document_id, "parsing", error_message=None)
            parsed_documents = parser_registry.parse(Path(document_record["file_path"]))
            logger.info(
                "[index:parsed] document_id=%s parsed_documents=%s",
                document_id,
                len(parsed_documents),
            )
            parsed_documents = self._add_document_metadata(parsed_documents, document_record)
            chunks = self.chunk_service.split(parsed_documents)
            logger.info("[index:chunked] document_id=%s chunks=%s", document_id, len(chunks))
            prepared_documents, chunk_rows = self._prepare_chunks(chunks, document_record)
            logger.info(
                "[index:prepared] document_id=%s prepared_documents=%s chunk_rows=%s",
                document_id,
                len(prepared_documents),
                len(chunk_rows),
            )

            if not prepared_documents:
                raise ValueError("No text content was extracted from the file")

            old_chunk_ids = self.repository.list_chunk_ids(document_id)
            logger.info("[index:cleanup_old_vectors] document_id=%s chunks=%s", document_id, len(old_chunk_ids))
            self.vector_store.delete_chunks(old_chunk_ids)
            logger.info("[index:store_chunks] document_id=%s chunks=%s", document_id, len(chunk_rows))
            self.repository.replace_chunks(document_id, chunk_rows)

            self.repository.update_status(
                document_id,
                "indexing",
                error_message=None,
                chunk_count=len(chunk_rows),
            )
            logger.info("[index:store_vectors] document_id=%s chunks=%s", document_id, len(prepared_documents))
            self.vector_store.add_documents(
                prepared_documents,
                ids=[chunk["id"] for chunk in chunk_rows],
            )
            self.repository.update_status(
                document_id,
                "indexed",
                error_message=None,
                chunk_count=len(chunk_rows),
            )
            logger.info("[index:done] document_id=%s chunks=%s", document_id, len(chunk_rows))
        except Exception as exc:
            logger.exception("[index:failed] document_id=%s", document_id)
            self.repository.update_status(
                document_id,
                "failed",
                error_message=str(exc),
            )

        updated = self.repository.get_document(document_id)
        if not updated:
            raise RuntimeError("Document disappeared during indexing")
        return updated

    def query(
        self,
        question: str,
        *,
        document_ids: Optional[List[str]] = None,
        top_k: int = 6,
        retrieval_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        logger.info(
            "[rag_query:start] top_k=%s mode=%s documents=%s question=%s",
            top_k,
            retrieval_mode or self.settings.retrieval_mode,
            len(document_ids or []),
            question[:160],
        )
        retrieved, used_retrieval_mode = self.search_service.search(
            question,
            top_k=top_k,
            document_ids=document_ids,
            mode=retrieval_mode,
        )
        contexts = [self._context_from_retrieved(item) for item in retrieved]
        answer = self.llm_service.answer(question, contexts)
        sources = [self._source_from_context(item) for item in contexts]
        self.repository.record_query(question, answer, len(sources))
        logger.info(
            "[rag_query:done] mode=%s retrieved=%s sources=%s answer_chars=%s",
            used_retrieval_mode,
            len(retrieved),
            len(sources),
            len(answer),
        )
        return {
            "answer": answer,
            "sources": sources,
            "used_llm_provider": self.llm_service.provider_name,
            "used_embedding_provider": self.embedding_service.provider_name,
            "retrieval_mode": used_retrieval_mode,
        }

    @staticmethod
    def _add_document_metadata(
        documents: List[Document],
        document_record: Dict[str, Any],
    ) -> List[Document]:
        enriched: List[Document] = []
        for document in documents:
            metadata = dict(document.metadata or {})
            metadata.update(
                {
                    "document_id": document_record["id"],
                    "filename": document_record["filename"],
                    "file_type": document_record["file_type"],
                    "source": document_record["file_path"],
                }
            )
            enriched.append(Document(page_content=document.page_content, metadata=metadata))
        return enriched

    @staticmethod
    def _prepare_chunks(
        chunks: List[Document],
        document_record: Dict[str, Any],
    ) -> tuple[List[Document], List[Dict[str, Any]]]:
        prepared_documents: List[Document] = []
        chunk_rows: List[Dict[str, Any]] = []

        for chunk_index, chunk in enumerate(chunks):
            content = chunk.page_content.strip()
            if not content:
                continue

            chunk_id = uuid4().hex
            metadata = clean_metadata(
                {
                    **dict(chunk.metadata or {}),
                    "document_id": document_record["id"],
                    "chunk_id": chunk_id,
                    "chunk_index": chunk_index,
                    "filename": document_record["filename"],
                    "file_type": document_record["file_type"],
                }
            )
            prepared_documents.append(Document(page_content=content, metadata=metadata))
            chunk_rows.append(
                {
                    "id": chunk_id,
                    "chunk_index": chunk_index,
                    "content": content,
                    "token_count": len(content),
                    "metadata": metadata,
                }
            )

        return prepared_documents, chunk_rows

    @staticmethod
    def _context_from_retrieved(item: Any) -> Dict[str, Any]:
        metadata = dict(item.document.metadata or {})
        return {
            "chunk_id": metadata.get("chunk_id", ""),
            "document_id": metadata.get("document_id", ""),
            "filename": metadata.get("filename", ""),
            "chunk_index": int(metadata.get("chunk_index", 0)),
            "content": item.document.page_content[:1600],
            "score": item.score,
            "metadata": metadata,
        }

    @staticmethod
    def _source_from_context(context: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "chunk_id": context["chunk_id"],
            "document_id": context["document_id"],
            "filename": context["filename"],
            "chunk_index": context["chunk_index"],
            "content": context["content"],
            "score": context["score"],
            "metadata": context["metadata"],
        }
