from __future__ import annotations

import os
import tempfile
from pathlib import Path


def _document(chunk_id: str, content: str, document_id: str = "doc-1"):
    from app.parsers.base import Document

    return Document(
        page_content=content,
        metadata={
            "chunk_id": chunk_id,
            "document_id": document_id,
            "filename": f"{document_id}.md",
            "chunk_index": 0,
        },
    )


def test_keyword_index_lifecycle() -> None:
    from app.core.config import get_settings

    with tempfile.TemporaryDirectory() as tmp_dir:
        os.environ["RAG_DATA_DIR"] = tmp_dir
        get_settings.cache_clear()

        from app.db.database import init_db
        from app.services.document_repository import DocumentRepository
        from app.services.lexical_search_service import LexicalSearchService

        init_db()
        repository = DocumentRepository()
        document = repository.create_document(
            filename="知识库.md",
            stored_filename="知识库.md",
            file_type="md",
            file_path=str(Path(tmp_dir) / "知识库.md"),
            size_bytes=10,
        )
        document_id = document["id"]

        repository.replace_chunks(
            document_id,
            [
                {
                    "id": "chunk-a",
                    "chunk_index": 0,
                    "content": "SQLite FTS5 支持关键词搜索和 BM25 排序。",
                    "token_count": 20,
                    "metadata": {
                        "document_id": document_id,
                        "chunk_id": "chunk-a",
                        "filename": "知识库.md",
                    },
                },
                {
                    "id": "chunk-b",
                    "chunk_index": 1,
                    "content": "向量检索适合寻找语义相近的内容。",
                    "token_count": 16,
                    "metadata": {
                        "document_id": document_id,
                        "chunk_id": "chunk-b",
                        "filename": "知识库.md",
                    },
                },
            ],
        )

        lexical = LexicalSearchService(repository=repository)
        keyword_results = lexical.search("BM25 关键词", top_k=5)
        assert [item.document.metadata["chunk_id"] for item in keyword_results] == ["chunk-a"]
        short_keyword_results = lexical.search("支", top_k=5)
        assert [item.document.metadata["chunk_id"] for item in short_keyword_results] == [
            "chunk-a"
        ]

        repository.replace_chunks(
            document_id,
            [
                {
                    "id": "chunk-c",
                    "chunk_index": 0,
                    "content": "新的内容只包含混合检索。",
                    "token_count": 10,
                    "metadata": {
                        "document_id": document_id,
                        "chunk_id": "chunk-c",
                        "filename": "知识库.md",
                    },
                }
            ],
        )
        assert lexical.search("BM25", top_k=5) == []
        assert [item.document.metadata["chunk_id"] for item in lexical.search(
            "混合检索",
            top_k=5,
        )] == ["chunk-c"]

        repository.delete_document(document_id)
        assert lexical.search("混合检索", top_k=5) == []


def test_hybrid_rrf_fusion() -> None:
    from app.core.config import get_settings
    from app.services.hybrid_search_service import HybridSearchService
    from app.services.vector_store_service import RetrievedDocument

    class FakeVectorStore:
        def similarity_search(self, query, *, top_k, document_ids=None):
            return [
                RetrievedDocument(_document("chunk-a", "向量第一")),
                RetrievedDocument(_document("chunk-b", "向量第二")),
            ]

    class FakeLexicalSearch:
        def search(self, query, *, top_k, document_ids=None):
            return [
                RetrievedDocument(_document("chunk-b", "关键词第一")),
                RetrievedDocument(_document("chunk-c", "关键词第二")),
            ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        os.environ["RAG_DATA_DIR"] = tmp_dir
        get_settings.cache_clear()
        settings = get_settings()
        settings.hybrid_vector_weight = 0.6
        settings.hybrid_keyword_weight = 0.4
        settings.hybrid_rrf_k = 60

        service = HybridSearchService(
            settings=settings,
            vector_store=FakeVectorStore(),
            lexical_search=FakeLexicalSearch(),
        )
        results, mode = service.search("测试", top_k=3)

        assert mode == "hybrid"
        assert [item.document.metadata["chunk_id"] for item in results] == [
            "chunk-b",
            "chunk-a",
            "chunk-c",
        ]
        assert results[0].score is not None
        assert results[0].score > results[1].score


def main() -> None:
    test_keyword_index_lifecycle()
    test_hybrid_rrf_fusion()
    print("hybrid search tests passed")


if __name__ == "__main__":
    main()
