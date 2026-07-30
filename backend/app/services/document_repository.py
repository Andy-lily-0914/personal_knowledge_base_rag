from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from uuid import uuid4

from app.db.database import get_connection


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _document_from_row(row: Any) -> Dict[str, Any]:
    return dict(row)


def _chunk_from_row(row: Any) -> Dict[str, Any]:
    chunk = dict(row)
    chunk["metadata"] = json.loads(chunk.pop("metadata_json") or "{}")
    return chunk


class DocumentRepository:
    def create_document(
        self,
        filename: str,
        stored_filename: str,
        file_type: str,
        file_path: str,
        size_bytes: int,
    ) -> Dict[str, Any]:
        document_id = uuid4().hex
        now = utc_now()
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, stored_filename, file_type, file_path,
                    size_bytes, status, chunk_count, error_message,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    filename,
                    stored_filename,
                    file_type,
                    file_path,
                    size_bytes,
                    "uploaded",
                    0,
                    None,
                    now,
                    now,
                ),
            )
        document = self.get_document(document_id)
        if document is None:
            raise RuntimeError("Document was not created")
        return document

    def list_documents(self) -> List[Dict[str, Any]]:
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [_document_from_row(row) for row in rows]

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
        return _document_from_row(row) if row else None

    def update_status(
        self,
        document_id: str,
        status: str,
        *,
        error_message: Optional[str] = None,
        chunk_count: Optional[int] = None,
    ) -> None:
        fields = ["status = ?", "error_message = ?", "updated_at = ?"]
        values: List[Any] = [status, error_message, utc_now()]
        if chunk_count is not None:
            fields.append("chunk_count = ?")
            values.append(chunk_count)
        values.append(document_id)

        with get_connection() as conn:
            conn.execute(
                f"UPDATE documents SET {', '.join(fields)} WHERE id = ?",
                values,
            )

    def replace_chunks(self, document_id: str, chunks: Iterable[Dict[str, Any]]) -> None:
        now = utc_now()
        rows = [
            (
                chunk["id"],
                document_id,
                chunk["chunk_index"],
                chunk["content"],
                chunk.get("token_count", 0),
                json.dumps(chunk.get("metadata", {}), ensure_ascii=False),
                now,
            )
            for chunk in chunks
        ]

        with get_connection() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.executemany(
                """
                INSERT INTO chunks (
                    id, document_id, chunk_index, content, token_count,
                    metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def list_chunks(self, document_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE document_id = ?
                ORDER BY chunk_index ASC
                LIMIT ?
                """,
                (document_id, limit),
            ).fetchall()
        return [_chunk_from_row(row) for row in rows]

    def list_chunk_ids(self, document_id: str) -> List[str]:
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT id FROM chunks WHERE document_id = ?",
                (document_id,),
            ).fetchall()
        return [row["id"] for row in rows]

    def delete_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        document = self.get_document(document_id)
        if not document:
            return None

        with get_connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return document

    def record_query(self, question: str, answer: str, source_count: int) -> None:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO query_history (id, question, answer, source_count, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (uuid4().hex, question, answer, source_count, utc_now()),
            )

    def list_query_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM query_history
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
