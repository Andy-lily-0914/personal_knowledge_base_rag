from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

from app.parsers.base import Document, DocumentParser
from app.parsers.csv_parser import CSVParser
from app.parsers.markdown_parser import MarkdownParser
from app.parsers.text_parser import TextParser
from app.parsers.unstructured_parser import UnstructuredParser


logger = logging.getLogger("app.parsers.registry")


class ParserRegistry:
    def __init__(self) -> None:
        self._parsers: Dict[str, DocumentParser] = {}

    def register(self, parser: DocumentParser) -> None:
        for extension in parser.extensions:
            self._parsers[extension.lower()] = parser
        logger.info(
            "[parser:registered] parser=%s extensions=%s",
            parser.__class__.__name__,
            ",".join(sorted(parser.extensions)),
        )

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
        logger.info(
            "[parser:select] file=%s extension=%s parser=%s",
            file_path.name,
            extension,
            parser.__class__.__name__,
        )
        documents = parser.parse(file_path)
        logger.info(
            "[parser:done] file=%s parser=%s documents=%s",
            file_path.name,
            parser.__class__.__name__,
            len(documents),
        )
        return documents


parser_registry = ParserRegistry()
parser_registry.register(TextParser())
parser_registry.register(MarkdownParser())
parser_registry.register(CSVParser())
parser_registry.register(UnstructuredParser())
