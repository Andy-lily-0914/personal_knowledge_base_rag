from __future__ import annotations

from pathlib import Path
from typing import List

from app.parsers.base import Document, read_text_with_fallback


class TextParser:
    extensions = {".txt", ".text", ".log", ".json", ".yaml", ".yml"}

    def parse(self, file_path: Path) -> List[Document]:
        text = read_text_with_fallback(file_path).strip()
        if not text:
            return []
        return [
            Document(
                page_content=text,
                metadata={"source": str(file_path), "parser": "text"},
            )
        ]
