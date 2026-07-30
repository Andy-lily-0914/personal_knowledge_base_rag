from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Protocol

try:
    from langchain_core.documents import Document
except Exception:

    @dataclass
    class Document:  # type: ignore[no-redef]
        page_content: str
        metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentParser(Protocol):
    extensions: set[str]

    def parse(self, file_path: Path) -> List[Document]:
        ...


def read_text_with_fallback(file_path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return file_path.read_text(errors="ignore")
