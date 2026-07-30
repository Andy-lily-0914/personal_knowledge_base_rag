from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Iterable, List

from app.parsers.base import Document, read_text_with_fallback


class CSVParser:
    extensions = {".csv"}

    def __init__(self, rows_per_document: int = 50) -> None:
        self.rows_per_document = rows_per_document

    def parse(self, file_path: Path) -> List[Document]:
        rows = list(self._read_rows(file_path))
        if not rows:
            return []

        documents: List[Document] = []
        for start in range(0, len(rows), self.rows_per_document):
            batch = rows[start : start + self.rows_per_document]
            content = "\n".join(batch).strip()
            if not content:
                continue
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": str(file_path),
                        "parser": "csv",
                        "row_start": start + 1,
                        "row_end": start + len(batch),
                    },
                )
            )
        return documents

    def _read_rows(self, file_path: Path) -> Iterable[str]:
        text = read_text_with_fallback(file_path)
        sample = text[:4096]
        try:
            dialect = csv.Sniffer().sniff(sample) if sample else csv.excel
        except csv.Error:
            dialect = csv.excel

        reader = csv.DictReader(io.StringIO(text), dialect=dialect)
        if reader.fieldnames:
            for row_index, row in enumerate(reader, start=1):
                pairs = [
                    f"{key}: {value}"
                    for key, value in row.items()
                    if key and value not in (None, "")
                ]
                if pairs:
                    yield f"row {row_index} | " + " | ".join(pairs)
            return

        simple_reader = csv.reader(io.StringIO(text), dialect=dialect)
        for row_index, row in enumerate(simple_reader, start=1):
            values = [value for value in row if value]
            if values:
                yield f"row {row_index} | " + " | ".join(values)
