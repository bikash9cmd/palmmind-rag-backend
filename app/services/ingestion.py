"""Document ingestion: extract -> chunk -> embed -> store vectors (Qdrant) -> store metadata (SQL)."""

import hashlib
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Document
from app.services.chunking import ChunkingStrategy, get_chunker
from app.services.embeddings import Embedder
from app.services.extraction import EmptyDocumentError, extract_text
from app.services.vector_store import QdrantVectorStore


class DuplicateDocumentError(ValueError):
    """The same file was already ingested with the same chunking strategy."""

    def __init__(self, existing: Document) -> None:
        super().__init__(
            f"'{existing.filename}' was already ingested with the {existing.chunking_strategy} strategy "
            f"(document {existing.id})"
        )
        self.existing = existing


class IngestionService:
    def __init__(
        self, embedder: Embedder, store: QdrantVectorStore, chunk_size: int, chunk_overlap: int
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def ingest(
        self,
        session: Session,
        *,
        filename: str,
        content_type: str,
        data: bytes,
        strategy: ChunkingStrategy,
    ) -> Document:
        digest = hashlib.sha256(data).hexdigest()
        existing = session.scalars(
            select(Document).where(
                Document.content_sha256 == digest, Document.chunking_strategy == strategy.value
            )
        ).first()
        if existing is not None:
            raise DuplicateDocumentError(existing)
        text = extract_text(filename, data)
        chunks = get_chunker(strategy, self._chunk_size, self._chunk_overlap).split(text)
        if not chunks:
            raise EmptyDocumentError("Document produced no chunks")
        vectors = self._embedder.embed_documents(chunks)

        document_id = str(uuid.uuid4())
        # Vectors first, then metadata. If the SQL write fails, remove the vectors so the two stores
        # never disagree (no orphaned, unlisted chunks answering questions).
        self._store.upsert_chunks(document_id, filename, chunks, vectors)
        document = Document(
            id=document_id,
            filename=filename,
            content_type=content_type,
            size_bytes=len(data),
            chunking_strategy=strategy.value,
            chunk_count=len(chunks),
            char_count=len(text),
            content_sha256=digest,
        )
        try:
            session.add(document)
            session.commit()
        except Exception:
            session.rollback()
            self._store.delete_document(document_id)
            raise
        session.refresh(document)
        return document

    @staticmethod
    def list_documents(session: Session) -> list[Document]:
        return list(session.scalars(select(Document).order_by(Document.created_at.desc())))

    @staticmethod
    def get_document(session: Session, document_id: str) -> Document | None:
        return session.get(Document, document_id)

    def delete_document(self, session: Session, document_id: str) -> bool:
        """Vectors first, then metadata. If the SQL delete fails, the document is still listed (with no
        chunks) and the delete can simply be retried; chunks never outlive their listing."""
        document = session.get(Document, document_id)
        if document is None:
            return False
        self._store.delete_document(document_id)
        session.delete(document)
        session.commit()
        return True
