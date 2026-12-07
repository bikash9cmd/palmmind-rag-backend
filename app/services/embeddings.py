"""Embedding models behind a small interface, so the provider can be swapped (e.g. a hosted API)."""

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via FastEmbed: no API key, no per-call cost. The model (~130 MB for
    bge-small) is downloaded once on first use. bge models embed queries and passages differently,
    which FastEmbed's query_embed/passage_embed handle."""

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self._dimension = len(self.embed_query("dimension probe"))

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return [float(x) for x in next(iter(self._model.query_embed(text)))]
