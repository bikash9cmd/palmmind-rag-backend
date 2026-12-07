"""Text extraction from uploaded .pdf and .txt files."""

import io
import re
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt"})


class UnsupportedFileTypeError(ValueError):
    pass


class EmptyDocumentError(ValueError):
    pass


def file_extension(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def extract_text(filename: str, data: bytes) -> str:
    """Return normalised text. Raises UnsupportedFileTypeError or EmptyDocumentError."""
    ext = file_extension(filename)
    if ext == ".pdf":
        text = _extract_pdf(data)
    elif ext == ".txt":
        text = _decode_text(data)
    else:
        raise UnsupportedFileTypeError(f"Unsupported file type {ext or '(none)'}; upload .pdf or .txt")
    text = normalise_whitespace(text)
    if not text:
        raise EmptyDocumentError(
            "No extractable text found (a scanned PDF needs OCR, which is not supported)"
        )
    return text


def _extract_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except PdfReadError as exc:
        raise UnsupportedFileTypeError(f"Could not read PDF: {exc}") from exc


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")  # never fails; last resort for legacy files


def normalise_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs, keep paragraph breaks (used by sentence chunking)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
