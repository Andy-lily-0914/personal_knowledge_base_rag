from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.core.config import Settings, get_settings
from app.parsers.base import Document
from app.services.embedding_service import EmbeddingService


@dataclass
class RetrievedDocument:
    document: Document
    score: Optional[float] = None


def clean_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    cleaned: Dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = json.dumps(value, ensure_ascii=False)
    return cleaned


class VectorStoreService:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_service: Optional[EmbeddingService] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or EmbeddingService(self.settings)
        self._store: Any = None

    def _get_store(self) -> Any:
        if self._store is not None:
            return self._store

        os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

        try:
            from langchain_chroma import Chroma
        except ImportError:
            try:
                from langchain_community.vectorstores import Chroma
            except ImportError as exc:
                raise RuntimeError(
                    "Chroma integration is not installed. Install langchain-chroma "
                    "or langchain-community with chromadb."
                ) from exc

        kwargs = {
            "collection_name": self.settings.chroma_collection,
            "embedding_function": self.embedding_service.get_embeddings(),
            "persist_directory": str(self.settings.chroma_dir),
        }
        try:
            from chromadb.config import Settings as ChromaSettings

            kwargs["client_settings"] = ChromaSettings(anonymized_telemetry=False)
        except Exception:
            pass

        try:
            self._store = Chroma(**kwargs)
        except TypeError:
            kwargs.pop("client_settings", None)
            self._store = Chroma(**kwargs)
        return self._store

    def add_documents(self, documents: List[Document], ids: List[str]) -> None:
        if not documents:
            return
        store = self._get_store()
        store.add_documents(documents=documents, ids=ids)
        persist = getattr(store, "persist", None)
        if callable(persist):
            persist()

    def delete_chunks(self, chunk_ids: List[str]) -> None:
        if not chunk_ids:
            return
        store = self._get_store()
        try:
            store.delete(ids=chunk_ids)
        except Exception:
            return

    def similarity_search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: Optional[List[str]] = None,
    ) -> List[RetrievedDocument]:
        store = self._get_store()
        filter_expr = self._document_filter(document_ids)

        try:
            results = store.similarity_search_with_score(query, k=top_k, filter=filter_expr)
        except TypeError:
            results = store.similarity_search_with_score(query, k=top_k)

        retrieved = [
            RetrievedDocument(document=document, score=score)
            for document, score in results
            if self._matches_document_filter(document, document_ids)
        ]
        return retrieved[:top_k]

    @staticmethod
    def _document_filter(document_ids: Optional[List[str]]) -> Optional[Dict[str, Any]]:
        if not document_ids:
            return None
        if len(document_ids) == 1:
            return {"document_id": document_ids[0]}
        return {"document_id": {"$in": document_ids}}

    @staticmethod
    def _matches_document_filter(
        document: Document,
        document_ids: Optional[List[str]],
    ) -> bool:
        if not document_ids:
            return True
        return str(document.metadata.get("document_id")) in set(document_ids)
