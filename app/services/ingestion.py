"""Document ingestion: extract -> chunk -> embed -> store vectors (Qdrant) -> store metadata (SQL)."""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Document
from app.services.chunking import ChunkingStrategy, get_chunker
from app.services.embeddings import Embedder
from app.services.extraction import EmptyDocumentError, extract_text
from app.services.vector_store import QdrantVectorStore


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
