from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from app.parsers.base import Document, DocumentParser
from app.parsers.csv_parser import CSVParser
from app.parsers.markdown_parser import MarkdownParser
from app.parsers.text_parser import TextParser
from app.parsers.unstructured_parser import UnstructuredParser


class ParserRegistry:
    def __init__(self) -> None:
        self._parsers: Dict[str, DocumentParser] = {}

    def register(self, parser: DocumentParser) -> None:
        for extension in parser.extensions:
            self._parsers[extension.lower()] = parser

    def supported_extensions(self) -> List[str]:
        return sorted(self._parsers.keys())

    def supports(self, filename: str) -> bool:
        return Path(filename).suffix.lower() in self._parsers

    def parse(self, file_path: Path) -> List[Document]:
        extension = file_path.suffix.lower()
        parser = self._parsers.get(extension)
        if parser is None:
            supported = ", ".join(self.supported_extensions())
            raise ValueError(f"Unsupported file type '{extension}'. Supported: {supported}")
        return parser.parse(file_path)


parser_registry = ParserRegistry()
parser_registry.register(TextParser())
parser_registry.register(MarkdownParser())
parser_registry.register(CSVParser())
parser_registry.register(UnstructuredParser())
