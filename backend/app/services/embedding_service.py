from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Iterable, List, Optional

from app.core.config import Settings, get_settings

try:
    from langchain_core.embeddings import Embeddings
except Exception:

    class Embeddings:  # type: ignore[no-redef]
        pass


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


class HashingEmbeddings(Embeddings):
    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimension
        counts = Counter(self._tokens(text))
        if not counts:
            return vector

        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 else -1.0
            vector[index] += sign * (1.0 + math.log(count))

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    @staticmethod
    def _tokens(text: str) -> Iterable[str]:
        normalized = text.lower()
        for match in TOKEN_RE.finditer(normalized):
            yield match.group(0)


class EmbeddingService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._embeddings: Optional[Embeddings] = None

    @property
    def provider_name(self) -> str:
        return self.settings.embedding_provider

    def get_embeddings(self) -> Embeddings:
        if self._embeddings is None:
            self._embeddings = self._build_embeddings()
        return self._embeddings

    def _build_embeddings(self) -> Embeddings:
        provider = self.settings.embedding_provider

        if provider == "openai":
            try:
                from langchain_openai import OpenAIEmbeddings
            except ImportError as exc:
                raise RuntimeError("Install langchain-openai to use OpenAI embeddings") from exc

            kwargs = {"model": self.settings.openai_embedding_model}
            if self.settings.openai_api_key:
                kwargs["api_key"] = self.settings.openai_api_key
            if self.settings.openai_base_url:
                kwargs["base_url"] = self.settings.openai_base_url
            return OpenAIEmbeddings(**kwargs)

        if provider == "huggingface":
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError as exc:
                raise RuntimeError(
                    "Install langchain-huggingface and sentence-transformers "
                    "to use local HuggingFace embeddings"
                ) from exc
            return HuggingFaceEmbeddings(model_name=self.settings.huggingface_embedding_model)

        return HashingEmbeddings(dimension=self.settings.hash_embedding_dimension)
