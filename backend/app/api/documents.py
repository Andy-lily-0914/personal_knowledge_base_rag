from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.logging import compact
from app.models.schemas import DocumentDetail, DocumentRecord
from app.services.document_repository import DocumentRepository
from app.services.file_service import FileService
from app.services.rag_service import RAGService
from app.services.vector_store_service import VectorStoreService


router = APIRouter(prefix="/documents", tags=["documents"])
logger = logging.getLogger("app.api.documents")
repository = DocumentRepository()
file_service = FileService()
rag_service = RAGService(repository=repository)
vector_store = VectorStoreService()


@router.post("/upload", response_model=DocumentRecord)
async def upload_document(file: UploadFile = File(...)) -> DocumentRecord:
    logger.info("[upload:start] filename=%s", compact(file.filename or "untitled"))
    try:
        saved = file_service.save_upload(file)
        logger.info(
            "[upload:file_saved] filename=%s stored=%s type=%s size_bytes=%s",
            compact(saved.filename),
            saved.stored_filename,
            saved.file_type,
            saved.size_bytes,
        )
        document = repository.create_document(
            filename=saved.filename,
            stored_filename=saved.stored_filename,
            file_type=saved.file_type,
            file_path=str(saved.file_path),
            size_bytes=saved.size_bytes,
        )
        logger.info(
            "[upload:document_created] document_id=%s filename=%s",
            document["id"],
            compact(document["filename"]),
        )
        indexed = rag_service.index_document(document["id"])
        logger.info(
            "[upload:done] document_id=%s status=%s chunks=%s",
            indexed["id"],
            indexed["status"],
            indexed["chunk_count"],
        )
        return DocumentRecord(**indexed)
    except ValueError as exc:
        logger.warning(
            "[upload:rejected] filename=%s error=%s",
            compact(file.filename or "untitled"),
            exc,
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("[upload:failed] filename=%s", compact(file.filename or "untitled"))
        raise


@router.get("", response_model=list[DocumentRecord])
async def list_documents() -> list[DocumentRecord]:
    return [DocumentRecord(**document) for document in repository.list_documents()]


@router.get("/{document_id}", response_model=DocumentDetail)
async def get_document(document_id: str) -> DocumentDetail:
    document = repository.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    chunks = repository.list_chunks(document_id)
    return DocumentDetail(**document, chunks=chunks)


@router.post("/{document_id}/reindex", response_model=DocumentRecord)
async def reindex_document(document_id: str) -> DocumentRecord:
    logger.info("[reindex:start] document_id=%s", document_id)
    document = repository.get_document(document_id)
    if not document:
        logger.warning("[reindex:not_found] document_id=%s", document_id)
        raise HTTPException(status_code=404, detail="Document not found")
    indexed = rag_service.index_document(document_id)
    logger.info(
        "[reindex:done] document_id=%s status=%s chunks=%s",
        document_id,
        indexed["status"],
        indexed["chunk_count"],
    )
    return DocumentRecord(**indexed)


@router.delete("/{document_id}")
async def delete_document(document_id: str) -> dict[str, bool]:
    logger.info("[delete:start] document_id=%s", document_id)
    chunk_ids = repository.list_chunk_ids(document_id)
    document = repository.delete_document(document_id)
    if not document:
        logger.warning("[delete:not_found] document_id=%s", document_id)
        raise HTTPException(status_code=404, detail="Document not found")

    vector_store.delete_chunks(chunk_ids)
    file_service.delete_file(document["file_path"])
    logger.info(
        "[delete:done] document_id=%s filename=%s chunks=%s",
        document_id,
        compact(document["filename"]),
        len(chunk_ids),
    )
    return {"ok": True}
