from __future__ import annotations

import re
from typing import Any, Iterable, List, Mapping


_TERM_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def build_chunk_search_content(content: str, metadata: Mapping[str, Any] | None = None) -> str:
    parts = [content]
    if metadata:
        filename = metadata.get("filename")
        file_type = metadata.get("file_type")
        if filename:
            parts.append(str(filename))
        if file_type:
            parts.append(str(file_type))

    tokens = _tokenize_text(" ".join(parts))
    return " ".join(tokens)


def build_keyword_query(query: str) -> str:
    tokens = _tokenize_text(query)
    return " OR ".join(f'"{token}"' for token in tokens)


def _tokenize_text(text: str) -> List[str]:
    normalized = text.lower()
    tokens: List[str] = []
    seen: set[str] = set()

    for term in _TERM_RE.findall(normalized):
        if _CJK_RE.search(term):
            for token in _cjk_ngrams(term):
                if token not in seen:
                    seen.add(token)
                    tokens.append(token)
            continue

        if term and term not in seen:
            seen.add(term)
            tokens.append(term)

    return tokens


def _cjk_ngrams(text: str) -> Iterable[str]:
    length = len(text)
    if length == 0:
        return []
    if length == 1:
        return [text]

    tokens: List[str] = []
    for size in (1, 2, 3):
        if length < size:
            continue
        for start in range(0, length - size + 1):
            tokens.append(text[start : start + size])
    return tokens
