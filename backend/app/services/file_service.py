from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional
from uuid import uuid4

from fastapi import UploadFile

from app.core.config import Settings, get_settings
from app.core.logging import compact
from app.parsers.registry import parser_registry


SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
logger = logging.getLogger("app.services.file")


@dataclass
class SavedFile:
    filename: str
    stored_filename: str
    file_type: str
    file_path: Path
    size_bytes: int


class FileService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def save_upload(self, upload: UploadFile) -> SavedFile:
        original_name = Path(upload.filename or "untitled").name
        suffix = Path(original_name).suffix.lower()
        logger.info(
            "[file:validate] filename=%s suffix=%s",
            compact(original_name),
            suffix or "<none>",
        )
        if not suffix or not parser_registry.supports(original_name):
            supported = ", ".join(parser_registry.supported_extensions())
            raise ValueError(f"Unsupported file type '{suffix}'. Supported: {supported}")

        safe_stem = SAFE_FILENAME_RE.sub("_", Path(original_name).stem).strip("._") or "file"
        stored_filename = f"{uuid4().hex}_{safe_stem}{suffix}"
        destination = self.settings.upload_dir / stored_filename
        max_bytes = self.settings.upload_max_mb * 1024 * 1024

        logger.info(
            "[file:save_start] filename=%s destination=%s max_bytes=%s",
            compact(original_name),
            destination,
            max_bytes,
        )
        size_bytes = self._copy_with_limit(upload.file, destination, max_bytes)
        logger.info(
            "[file:save_done] filename=%s stored=%s size_bytes=%s",
            compact(original_name),
            stored_filename,
            size_bytes,
        )
        return SavedFile(
            filename=original_name,
            stored_filename=stored_filename,
            file_type=suffix.lstrip("."),
            file_path=destination,
            size_bytes=size_bytes,
        )

    def delete_file(self, file_path: str) -> None:
        path = Path(file_path)
        if path.exists() and path.is_file():
            path.unlink()
            logger.info("[file:deleted] path=%s", path)
        else:
            logger.info("[file:delete_skip] path=%s reason=missing", path)

    @staticmethod
    def _copy_with_limit(source: BinaryIO, destination: Path, max_bytes: int) -> int:
        total = 0
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as target:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    target.close()
                    destination.unlink(missing_ok=True)
                    raise ValueError("Uploaded file exceeds size limit")
                target.write(chunk)
        return total
