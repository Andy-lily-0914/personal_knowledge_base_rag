from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

from app.core.config import get_settings
from app.services.search_utils import build_chunk_search_content


logger = logging.getLogger("app.db")


def get_connection() -> sqlite3.Connection:
    settings = get_settings()
    settings.ensure_dirs()
    conn = sqlite3.connect(settings.sqlite_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    settings = get_settings()
    Path(settings.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    logger.info("[db:init_start] sqlite_path=%s", settings.sqlite_path)

    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_document_id
                ON chunks(document_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_keywords USING fts5(
                chunk_id UNINDEXED,
                document_id UNINDEXED,
                chunk_index UNINDEXED,
                search_content,
                tokenize = 'unicode61'
            );

            CREATE TABLE IF NOT EXISTS query_history (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                source_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            """
        )
        _backfill_keyword_index(conn)
    logger.info("[db:init_done] sqlite_path=%s", settings.sqlite_path)


def _backfill_keyword_index(conn: sqlite3.Connection) -> None:
    chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    keyword_count = conn.execute("SELECT COUNT(*) FROM chunk_keywords").fetchone()[0]
    missing_chunks = conn.execute(
        """
        SELECT 1
        FROM chunks AS c
        LEFT JOIN chunk_keywords AS k ON k.chunk_id = c.id
        WHERE k.chunk_id IS NULL
        LIMIT 1
        """
    ).fetchone()
    stale_keywords = conn.execute(
        """
        SELECT 1
        FROM chunk_keywords AS k
        LEFT JOIN chunks AS c ON c.id = k.chunk_id
        WHERE c.id IS NULL
        LIMIT 1
        """
    ).fetchone()
    if chunk_count == keyword_count and not missing_chunks and not stale_keywords:
        logger.info(
            "[db:keyword_backfill_skip] chunks=%s keyword_rows=%s",
            chunk_count,
            keyword_count,
        )
        return

    logger.info(
        "[db:keyword_backfill_start] chunks=%s keyword_rows=%s",
        chunk_count,
        keyword_count,
    )
    rows = conn.execute(
        """
        SELECT id, document_id, chunk_index, content, metadata_json
        FROM chunks
        """
    ).fetchall()
    conn.execute("DELETE FROM chunk_keywords")
    conn.executemany(
        """
        INSERT INTO chunk_keywords (
            chunk_id, document_id, chunk_index, search_content
        )
        VALUES (?, ?, ?, ?)
        """,
        [
            (
                row[0],
                row[1],
                row[2],
                build_chunk_search_content(
                    row[3],
                    json.loads(row[4] or "{}"),
                ),
            )
            for row in rows
        ],
    )
    logger.info("[db:keyword_backfill_done] indexed_chunks=%s", len(rows))
