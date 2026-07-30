from __future__ import annotations

import os
import tempfile
from pathlib import Path


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        os.environ["RAG_DATA_DIR"] = tmp_dir
        os.environ["RAG_LLM_PROVIDER"] = "mock"
        os.environ["RAG_EMBEDDING_PROVIDER"] = "hash"

        from app.db.database import init_db
        from app.services.document_repository import DocumentRepository
        from app.services.rag_service import RAGService

        init_db()
        source = Path(tmp_dir) / "demo.md"
        source.write_text(
            "# RAG Demo\n\n个人知识库支持文件上传、分片、向量检索和 LLM 问答。",
            encoding="utf-8",
        )

        repository = DocumentRepository()
        document = repository.create_document(
            filename="demo.md",
            stored_filename="demo.md",
            file_type="md",
            file_path=str(source),
            size_bytes=source.stat().st_size,
        )

        rag = RAGService(repository=repository)
        indexed = rag.index_document(document["id"])
        assert indexed["status"] == "indexed", indexed
        assert indexed["chunk_count"] >= 1, indexed

        result = rag.query("个人知识库支持什么？", top_k=3)
        assert result["sources"], result
        assert "demo.md" in result["sources"][0]["filename"]
        print("smoke test passed")


if __name__ == "__main__":
    main()
