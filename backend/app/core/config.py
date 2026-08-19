from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class Settings:
    def __init__(self) -> None:
        self.backend_dir = Path(__file__).resolve().parents[2]
        _load_env_file(self.backend_dir / ".env")

        self.app_name = os.getenv("RAG_APP_NAME", "Personal Knowledge RAG")
        self.log_level = os.getenv("RAG_LOG_LEVEL", "INFO")
        self.api_prefix = os.getenv("RAG_API_PREFIX", "/api")
        self.cors_origins = self._csv_env(
            "RAG_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        )

        self.data_dir = self._path_env("RAG_DATA_DIR", self.backend_dir / "data")
        self.upload_dir = self._path_env("RAG_UPLOAD_DIR", self.data_dir / "uploads")
        self.sqlite_path = self._path_env("RAG_SQLITE_PATH", self.data_dir / "rag.sqlite3")
        self.chroma_dir = self._path_env("RAG_CHROMA_DIR", self.data_dir / "chroma")
        self.chroma_collection = os.getenv("RAG_CHROMA_COLLECTION", "personal_kb")

        self.upload_max_mb = int(os.getenv("RAG_UPLOAD_MAX_MB", "50"))
        self.chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
        self.chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))
        self.retrieval_mode = os.getenv("RAG_RETRIEVAL_MODE", "hybrid").lower()
        self.hybrid_vector_weight = float(os.getenv("RAG_HYBRID_VECTOR_WEIGHT", "0.6"))
        self.hybrid_keyword_weight = float(os.getenv("RAG_HYBRID_KEYWORD_WEIGHT", "0.4"))
        self.hybrid_rrf_k = int(os.getenv("RAG_HYBRID_RRF_K", "60"))
        self.retrieval_candidate_multiplier = int(
            os.getenv("RAG_RETRIEVAL_CANDIDATE_MULTIPLIER", "5")
        )

        self.embedding_provider = os.getenv("RAG_EMBEDDING_PROVIDER", "hash").lower()
        self.hash_embedding_dimension = int(os.getenv("RAG_HASH_EMBEDDING_DIMENSION", "384"))
        self.openai_embedding_model = os.getenv(
            "RAG_OPENAI_EMBEDDING_MODEL",
            "text-embedding-3-small",
        )
        self.huggingface_embedding_model = os.getenv(
            "RAG_HUGGINGFACE_EMBEDDING_MODEL",
            "BAAI/bge-small-zh-v1.5",
        )

        self.llm_provider = os.getenv("RAG_LLM_PROVIDER", "ollama").lower()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        self.openai_base_url = os.getenv("OPENAI_BASE_URL", "")
        self.openai_chat_model = os.getenv("RAG_OPENAI_CHAT_MODEL", "gpt-4o-mini")
        self.ollama_base_url = os.getenv("RAG_OLLAMA_BASE_URL", "http://localhost:11434")
        self.ollama_model = os.getenv("RAG_OLLAMA_MODEL", "qwen3:8b")

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

    def _path_env(self, name: str, default: Path) -> Path:
        raw = os.getenv(name)
        if not raw:
            return default.resolve()

        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = self.backend_dir / path
        return path.resolve()

    @staticmethod
    def _csv_env(name: str, default: str) -> List[str]:
        raw = os.getenv(name, default)
        return [item.strip() for item in raw.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
