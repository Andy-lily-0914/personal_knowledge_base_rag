from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from app.parsers.base import Document


class UnstructuredParser:
    extensions = {
        ".pdf",
        ".doc",
        ".docx",
        ".ppt",
        ".pptx",
        ".xls",
        ".xlsx",
        ".html",
        ".htm",
        ".eml",
    }

    def parse(self, file_path: Path) -> List[Document]:
        primary_error: Optional[Exception] = None

        try:
            documents = self._parse_with_unstructured(file_path)
            if documents:
                return documents
        except Exception as exc:
            primary_error = exc

        fallback_documents = self._parse_with_builtin_fallback(file_path)
        if fallback_documents:
            for document in fallback_documents:
                document.metadata["parser_primary_error"] = str(primary_error or "")
            return fallback_documents

        if primary_error is not None:
            raise RuntimeError(
                f"Failed to parse '{file_path.name}' with Unstructured: {primary_error}"
            ) from primary_error

        return []

    def _parse_with_unstructured(self, file_path: Path) -> List[Document]:
        try:
            from unstructured.partition.auto import partition
        except ImportError as exc:
            raise RuntimeError(
                "Unstructured parser is not installed. Install backend requirements."
            ) from exc

        elements = partition(filename=str(file_path))
        documents: List[Document] = []
        for element_index, element in enumerate(elements):
            content = str(element).strip()
            if not content:
                continue

            metadata: Dict[str, Any] = {
                "source": str(file_path),
                "parser": "unstructured",
                "element_index": element_index,
                "category": element.__class__.__name__,
            }
            element_metadata = getattr(element, "metadata", None)
            if element_metadata and hasattr(element_metadata, "to_dict"):
                metadata.update(element_metadata.to_dict())
            documents.append(Document(page_content=content, metadata=metadata))

        return documents

    def _parse_with_builtin_fallback(self, file_path: Path) -> List[Document]:
        extension = file_path.suffix.lower()
        if extension == ".docx":
            text = self._extract_docx_text(file_path)
            parser = "docx_zip_fallback"
        elif extension == ".pptx":
            text = self._extract_pptx_text(file_path)
            parser = "pptx_zip_fallback"
        elif extension == ".xlsx":
            text = self._extract_xlsx_text(file_path)
            parser = "xlsx_zip_fallback"
        elif extension in {".html", ".htm"}:
            text = self._extract_html_text(file_path)
            parser = "html_fallback"
        else:
            return []

        text = text.strip()
        if not text:
            return []

        return [
            Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "parser": parser,
                },
            )
        ]

    def _extract_docx_text(self, file_path: Path) -> str:
        try:
            with ZipFile(file_path) as archive:
                xml_names = [
                    name
                    for name in archive.namelist()
                    if name == "word/document.xml"
                    or re.match(r"word/(header|footer|footnotes|endnotes)\d*\.xml$", name)
                ]
                text_blocks = [
                    self._paragraph_text_from_xml(archive.read(name))
                    for name in sorted(xml_names)
                ]
        except (BadZipFile, KeyError, ElementTree.ParseError):
            return ""
        return "\n\n".join(block for block in text_blocks if block)

    def _extract_pptx_text(self, file_path: Path) -> str:
        try:
            with ZipFile(file_path) as archive:
                slide_names = sorted(
                    (
                        name
                        for name in archive.namelist()
                        if re.match(r"ppt/slides/slide\d+\.xml$", name)
                    ),
                    key=self._numeric_suffix,
                )
                text_blocks = []
                for slide_index, name in enumerate(slide_names, start=1):
                    slide_text = self._all_text_tags_from_xml(archive.read(name))
                    if slide_text:
                        text_blocks.append(f"Slide {slide_index}\n{slide_text}")
        except (BadZipFile, KeyError, ElementTree.ParseError):
            return ""
        return "\n\n".join(text_blocks)

    def _extract_xlsx_text(self, file_path: Path) -> str:
        try:
            with ZipFile(file_path) as archive:
                shared_strings = self._xlsx_shared_strings(archive)
                sheet_names = sorted(
                    (
                        name
                        for name in archive.namelist()
                        if re.match(r"xl/worksheets/sheet\d+\.xml$", name)
                    ),
                    key=self._numeric_suffix,
                )
                sheets = [
                    self._xlsx_sheet_text(archive.read(name), shared_strings, index)
                    for index, name in enumerate(sheet_names, start=1)
                ]
        except (BadZipFile, KeyError, ElementTree.ParseError, ValueError):
            return ""
        return "\n\n".join(sheet for sheet in sheets if sheet)

    @staticmethod
    def _extract_html_text(file_path: Path) -> str:
        html = file_path.read_text(encoding="utf-8", errors="ignore")
        try:
            from bs4 import BeautifulSoup

            return BeautifulSoup(html, "html.parser").get_text("\n")
        except Exception:
            return re.sub(r"<[^>]+>", " ", html)

    @staticmethod
    def _paragraph_text_from_xml(xml_bytes: bytes) -> str:
        root = ElementTree.fromstring(xml_bytes)
        paragraphs = []
        for paragraph in root.iter():
            if not paragraph.tag.endswith("}p"):
                continue
            parts = []
            for node in paragraph.iter():
                if node.tag.endswith("}t") and node.text:
                    parts.append(node.text)
                elif node.tag.endswith("}tab"):
                    parts.append("\t")
                elif node.tag.endswith("}br"):
                    parts.append("\n")
            text = "".join(parts).strip()
            if text:
                paragraphs.append(text)
        return "\n".join(paragraphs)

    @staticmethod
    def _all_text_tags_from_xml(xml_bytes: bytes) -> str:
        root = ElementTree.fromstring(xml_bytes)
        values = [
            node.text.strip()
            for node in root.iter()
            if node.tag.endswith("}t") and node.text and node.text.strip()
        ]
        return "\n".join(values)

    def _xlsx_shared_strings(self, archive: ZipFile) -> List[str]:
        if "xl/sharedStrings.xml" not in archive.namelist():
            return []

        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
        strings = []
        for item in root:
            strings.append(
                "".join(
                    node.text or ""
                    for node in item.iter()
                    if node.tag.endswith("}t")
                )
            )
        return strings

    def _xlsx_sheet_text(
        self,
        xml_bytes: bytes,
        shared_strings: List[str],
        sheet_index: int,
    ) -> str:
        root = ElementTree.fromstring(xml_bytes)
        rows = []
        for row in root.iter():
            if not row.tag.endswith("}row"):
                continue
            values = []
            for cell in row:
                if not cell.tag.endswith("}c"):
                    continue
                value = self._xlsx_cell_value(cell, shared_strings)
                if value:
                    values.append(value)
            if values:
                rows.append(" | ".join(values))

        if not rows:
            return ""
        return f"Sheet {sheet_index}\n" + "\n".join(rows)

    @staticmethod
    def _xlsx_cell_value(cell: ElementTree.Element, shared_strings: List[str]) -> str:
        cell_type = cell.attrib.get("t")
        if cell_type == "inlineStr":
            return "".join(
                node.text or ""
                for node in cell.iter()
                if node.tag.endswith("}t")
            ).strip()

        value_node = next((node for node in cell if node.tag.endswith("}v")), None)
        if value_node is None or value_node.text is None:
            return ""

        value = value_node.text.strip()
        if cell_type == "s" and value.isdigit():
            index = int(value)
            if 0 <= index < len(shared_strings):
                return shared_strings[index].strip()
        return value

    @staticmethod
    def _numeric_suffix(path: str) -> int:
        match = re.search(r"(\d+)(?=\.xml$)", path)
        return int(match.group(1)) if match else 0
