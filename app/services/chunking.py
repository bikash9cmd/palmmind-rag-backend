"""Two selectable chunking strategies.

- fixed:    sliding character window with overlap. Predictable sizes; may cut mid-sentence.
- sentence: packs whole sentences (and respects paragraph breaks) up to a size limit, carrying whole
            trailing sentences (up to the overlap in characters, at least one) into the next chunk.
            Chunks read naturally, sizes vary.
"""

import re
from enum import StrEnum
from typing import Protocol


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    SENTENCE = "sentence"


class Chunker(Protocol):
    def split(self, text: str) -> list[str]: ...


class FixedSizeChunker:
    def __init__(self, chunk_size: int, overlap: int) -> None:
        if chunk_size <= 0 or not 0 <= overlap < chunk_size:
            raise ValueError("need chunk_size > 0 and 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:
        text = text.strip()
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            if end < len(text):
                # Prefer to end on whitespace so words are not cut, if one is reasonably close.
                space = text.rfind(" ", start + self.chunk_size // 2, end)
                if space != -1:
                    end = space
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(text):
                break
            start = self._next_start(text, start, end)
        return chunks

    def _next_start(self, text: str, start: int, end: int) -> int:
        """Step back by the overlap, then forward to the next word start so no chunk begins mid-word."""
        nxt = max(end - self.overlap, start + 1)
        if text[nxt - 1].isspace():
            return nxt
        space = text.find(" ", nxt, end)
        return space + 1 if space != -1 else nxt


_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")


class SentenceChunker:
    def __init__(self, max_chars: int, overlap_chars: int = 0) -> None:
        if max_chars <= 0 or not 0 <= overlap_chars < max_chars:
            raise ValueError("need max_chars > 0 and 0 <= overlap_chars < max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self._fallback = FixedSizeChunker(max_chars, max_chars // 8)

    def split(self, text: str) -> list[str]:
        sentences = self._sentences(text)
        chunks: list[str] = []
        current: list[str] = []
        for sentence in sentences:
            if len(sentence) > self.max_chars:
                # A single over-long "sentence" (tables, no punctuation): flush, then hard-split it.
                if current:
                    chunks.append(" ".join(current))
                    current = []
                chunks.extend(self._fallback.split(sentence))
                continue
            if current and len(" ".join([*current, sentence])) > self.max_chars:
                chunks.append(" ".join(current))
                carried = self._carry(current)
                # Never let the carried overlap alone push the next chunk over the limit.
                current = carried if len(" ".join([*carried, sentence])) <= self.max_chars else []
            current.append(sentence)
        if current:
            chunks.append(" ".join(current))
        return chunks

    def _carry(self, sentences: list[str]) -> list[str]:
        """Trailing whole sentences that fit in overlap_chars; at least one when overlap is on."""
        if not self.overlap_chars:
            return []
        carried = [sentences[-1]]
        for sentence in reversed(sentences[:-1]):
            if len(" ".join([sentence, *carried])) > self.overlap_chars:
                break
            carried.insert(0, sentence)
        return carried

    @staticmethod
    def _sentences(text: str) -> list[str]:
        out: list[str] = []
        for paragraph in re.split(r"\n\s*\n", text):
            paragraph = " ".join(paragraph.split())
            out.extend(s for s in _SENTENCE_END.split(paragraph) if s)
        return out


def get_chunker(strategy: ChunkingStrategy, chunk_size: int, overlap: int) -> Chunker:
    if strategy is ChunkingStrategy.FIXED:
        return FixedSizeChunker(chunk_size, overlap)
    return SentenceChunker(chunk_size, overlap)
