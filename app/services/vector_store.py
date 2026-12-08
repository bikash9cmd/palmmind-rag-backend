"""Qdrant-backed chunk store."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    text: str
    score: float
    document_id: str
    filename: str
    chunk_index: int


class QdrantVectorStore:
    def __init__(self, client: QdrantClient, collection: str, dimension: int) -> None:
        self._client = client
        self._collection = collection
        self._ensure_collection(dimension)

    def _ensure_collection(self, dimension: int) -> None:
        if self._client.collection_exists(self._collection):
            existing = self._client.get_collection(self._collection).config.params.vectors
            size = getattr(existing, "size", None)
            if size is not None and size != dimension:
                raise RuntimeError(
                    f"Qdrant collection '{self._collection}' has dimension {size}, but the embedding "
                    f"model produces {dimension}. Use a new collection name or re-ingest."
                )
            return
        self._client.create_collection(
            self._collection, vectors_config=VectorParams(size=dimension, distance=Distance.COSINE)
        )

    def upsert_chunks(
        self, document_id: str, filename: str, chunks: Sequence[str], vectors: Sequence[list[float]]
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        points = [
            PointStruct(
                # Deterministic ids from (document, chunk index): retrying an upsert for the same
                # document overwrites its points. Duplicate uploads are rejected earlier, by content hash.
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{i}")),
                vector=vector,
                payload={"document_id": document_id, "filename": filename, "chunk_index": i, "text": chunk},
            )
            for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        self._client.upsert(self._collection, points=points, wait=True)

    def search(self, vector: list[float], top_k: int, min_score: float = 0.0) -> list[RetrievedChunk]:
        result = self._client.query_points(
            self._collection, query=vector, limit=top_k, score_threshold=min_score, with_payload=True
        )
        chunks: list[RetrievedChunk] = []
        for point in result.points:
            payload = point.payload or {}
            chunks.append(
                RetrievedChunk(
                    text=str(payload.get("text", "")),
                    score=float(point.score),
                    document_id=str(payload.get("document_id", "")),
                    filename=str(payload.get("filename", "")),
                    chunk_index=int(payload.get("chunk_index", -1)),
                )
            )
        return chunks

    def delete_document(self, document_id: str) -> None:
        self._client.delete(
            self._collection,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])
            ),
            wait=True,
        )

    def ping(self) -> bool:
        self._client.get_collections()
        return True
