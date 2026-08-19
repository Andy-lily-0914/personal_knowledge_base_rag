from __future__ import annotations

import logging
from typing import List, Optional

from app.core.config import Settings, get_settings
from app.parsers.base import Document


logger = logging.getLogger("app.services.chunk")


class ChunkService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def split(self, documents: List[Document]) -> List[Document]:
        logger.info(
            "[chunk:split_start] input_documents=%s chunk_size=%s chunk_overlap=%s",
            len(documents),
            self.settings.chunk_size,
            self.settings.chunk_overlap,
        )
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError:
            chunks = self._fallback_split(documents)
            logger.info("[chunk:split_done] splitter=fallback chunks=%s", len(chunks))
            return chunks

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=min(self.settings.chunk_overlap, self.settings.chunk_size // 2),
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
            length_function=len,
        )
        chunks = splitter.split_documents(documents)
        logger.info("[chunk:split_done] splitter=recursive chunks=%s", len(chunks))
        return chunks

    def _fallback_split(self, documents: List[Document]) -> List[Document]:
        logger.info("[chunk:fallback_start] input_documents=%s", len(documents))
        chunks: List[Document] = []
        chunk_size = max(self.settings.chunk_size, 1)
        overlap = min(self.settings.chunk_overlap, chunk_size // 2)
        step = max(chunk_size - overlap, 1)

        for document in documents:
            text = document.page_content
            for start in range(0, len(text), step):
                content = text[start : start + chunk_size].strip()
                if not content:
                    continue
                metadata = dict(document.metadata or {})
                metadata["char_start"] = start
                chunks.append(Document(page_content=content, metadata=metadata))
        logger.info("[chunk:fallback_done] chunks=%s", len(chunks))
        return chunks
