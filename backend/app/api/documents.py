from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.schemas import DocumentDetail, DocumentRecord
from app.services.document_repository import DocumentRepository
from app.services.file_service import FileService
from app.services.rag_service import RAGService
from app.services.vector_store_service import VectorStoreService


router = APIRouter(prefix="/documents", tags=["documents"])
repository = DocumentRepository()
file_service = FileService()
rag_service = RAGService(repository=repository)
vector_store = VectorStoreService()


@router.post("/upload", response_model=DocumentRecord)
async def upload_document(file: UploadFile = File(...)) -> DocumentRecord:
    try:
        saved = file_service.save_upload(file)
        document = repository.create_document(
            filename=saved.filename,
            stored_filename=saved.stored_filename,
            file_type=saved.file_type,
            file_path=str(saved.file_path),
            size_bytes=saved.size_bytes,
        )
        indexed = rag_service.index_document(document["id"])
        return DocumentRecord(**indexed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
    document = repository.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentRecord(**rag_service.index_document(document_id))


@router.delete("/{document_id}")
async def delete_document(document_id: str) -> dict[str, bool]:
    chunk_ids = repository.list_chunk_ids(document_id)
    document = repository.delete_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    vector_store.delete_chunks(chunk_ids)
    file_service.delete_file(document["file_path"])
    return {"ok": True}
