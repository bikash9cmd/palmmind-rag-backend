"""Document Ingestion API."""

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.api.deps import ContainerDep, DbDep
from app.schemas.api import DocumentOut
from app.services.chunking import ChunkingStrategy
from app.services.extraction import (
    SUPPORTED_EXTENSIONS,
    EmptyDocumentError,
    UnsupportedFileTypeError,
    file_extension,
)
from app.services.ingestion import DuplicateDocumentError

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
def upload_document(
    container: ContainerDep,
    db: DbDep,
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    chunking_strategy: Annotated[ChunkingStrategy, Form()] = ChunkingStrategy.SENTENCE,
) -> DocumentOut:
    filename = file.filename or ""
    if file_extension(filename) not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Upload a .pdf or .txt file")
    limit = container.settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE, f"File exceeds {container.settings.max_upload_mb} MB"
        )
    try:
        document = container.ingestion.ingest(
            db,
            filename=filename,
            content_type=file.content_type or "application/octet-stream",
            data=data,
            strategy=chunking_strategy,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    except EmptyDocumentError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return DocumentOut.model_validate(document)


@router.get("", response_model=list[DocumentOut])
def list_documents(container: ContainerDep, db: DbDep) -> list[DocumentOut]:
    return [DocumentOut.model_validate(d) for d in container.ingestion.list_documents(db)]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, container: ContainerDep, db: DbDep) -> DocumentOut:
    document = container.ingestion.get_document(db, document_id)
    if document is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return DocumentOut.model_validate(document)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, container: ContainerDep, db: DbDep) -> None:
    """Removes the document's chunks from Qdrant and its metadata row."""
    if not container.ingestion.delete_document(db, document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
