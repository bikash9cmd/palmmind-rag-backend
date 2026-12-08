import datetime as dt

import fakeredis
import pytest

from app.services.booking import BookingService, ask_for_details
from app.services.chunking import (
    ChunkingStrategy,
    FixedSizeChunker,
    SentenceChunker,
    get_chunker,
)
from app.services.extraction import EmptyDocumentError, UnsupportedFileTypeError, extract_text
from app.services.llm import LLMOutputError, parse_json_object, strip_reasoning
from app.services.memory import BookingDraft, ChatMemory, ChatMessage

TEXT = " ".join(f"Sentence number {i} talks about topic {i % 5}." for i in range(60))


# ---- chunking ----------------------------------------------------------------------------------


def test_fixed_chunks_respect_size_overlap_and_cover_text() -> None:
    chunks = FixedSizeChunker(200, 40).split(TEXT)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[1][:15] in chunks[0]  # consecutive chunks overlap
    assert all(word in " ".join(chunks) for word in TEXT.split())


def test_fixed_chunks_never_start_mid_word() -> None:
    words = set(TEXT.split())
    for size, overlap in [(200, 40), (150, 37), (90, 13)]:
        for chunk in FixedSizeChunker(size, overlap).split(TEXT):
            assert chunk.split()[0] in words, chunk[:30]


def test_fixed_rejects_overlap_not_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(100, 100)


def test_sentence_chunks_keep_sentences_whole() -> None:
    chunks = SentenceChunker(200).split(TEXT)
    assert all(len(c) <= 200 for c in chunks)
    for i in range(60):
        sentence = f"Sentence number {i} talks about topic {i % 5}."
        assert any(sentence in c for c in chunks)


def test_sentence_overlap_follows_the_configured_size() -> None:
    def carried(chunks: list[str]) -> int:
        # Sentences at the start of chunk 1 that also end chunk 0.
        return sum(1 for i in range(60) if f"number {i} " in chunks[0] and f"number {i} " in chunks[1])

    none = SentenceChunker(200, 0).split(TEXT)
    one = SentenceChunker(200, 10).split(TEXT)  # smaller than a sentence: still carries one
    two = SentenceChunker(200, 90).split(TEXT)  # ~40-char sentences: two fit
    assert (carried(none), carried(one), carried(two)) == (0, 1, 2)
    assert all(len(c) <= 200 for c in two)
    assert get_chunker(ChunkingStrategy.SENTENCE, 200, 90).split(TEXT) == two


def test_sentence_chunker_hard_splits_a_sentence_longer_than_the_limit() -> None:
    long = "word " * 200
    chunks = SentenceChunker(100).split(f"Short one. {long}. Another short one.")
    assert all(len(c) <= 100 for c in chunks)


def test_get_chunker_selects_strategy() -> None:
    assert isinstance(get_chunker(ChunkingStrategy.FIXED, 100, 10), FixedSizeChunker)
    assert isinstance(get_chunker(ChunkingStrategy.SENTENCE, 100, 10), SentenceChunker)


# ---- extraction ----------------------------------------------------------------------------------


def _minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return out


def test_extract_pdf_text() -> None:
    assert "Interviews run Monday to Friday" in extract_text(
        "a.pdf", _minimal_pdf("Interviews run Monday to Friday")
    )


def test_extract_txt_handles_bom_and_whitespace() -> None:
    assert extract_text("a.TXT", "﻿Hello   world\r\n\r\n\r\nBye".encode()) == "Hello world\n\nBye"


def test_extract_rejects_unsupported_and_empty() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_text("a.docx", b"data")
    with pytest.raises(EmptyDocumentError):
        extract_text("a.txt", b"   \n  ")
    with pytest.raises(UnsupportedFileTypeError):
        extract_text("a.pdf", b"not a pdf")


# ---- llm output handling -------------------------------------------------------------------------


def test_parse_json_tolerates_noise_and_reasoning() -> None:
    raw = strip_reasoning('<reasoning>think {"x": 1}</reasoning>{\n{"intent": "booking"}')
    assert parse_json_object(raw) == {"intent": "booking"}
    with pytest.raises(LLMOutputError):
        parse_json_object("no json")


# ---- booking validation --------------------------------------------------------------------------

FUTURE = (dt.date.today() + dt.timedelta(days=30)).isoformat()


def test_booking_reports_missing_fields_in_order() -> None:
    check = BookingService("Asia/Kathmandu").check(BookingDraft(name="Sita Sharma"))
    assert check.request is None
    assert check.missing == ["email", "date", "time"]
    assert ask_for_details(check) == (
        "To book your interview, please share your email address, the date and the time."
    )


def test_booking_flags_invalid_values_and_clears_them() -> None:
    service = BookingService("Asia/Kathmandu")
    draft = BookingDraft(name="Sita Sharma", email="not-an-email", date="2026-02-30", time="15:00")
    check = service.check(draft)
    assert set(check.problems) == {"email", "date"}
    cleared = service.without_invalid(draft, check)
    assert cleared.email is None and cleared.date is None and cleared.time == "15:00"


def test_booking_rejects_past_datetime() -> None:
    check = BookingService("Asia/Kathmandu").check(
        BookingDraft(name="Sita Sharma", email="s@example.com", date="2020-01-01", time="10:00")
    )
    assert "past" in check.problems["date"]


def test_booking_complete_draft_validates() -> None:
    check = BookingService("Asia/Kathmandu").check(
        BookingDraft(name="Sita Sharma", email="Sita@Example.com", date=FUTURE, time="15:30")
    )
    assert check.request is not None and check.request.time == dt.time(15, 30)


# ---- memory --------------------------------------------------------------------------------------


def test_memory_trims_expires_and_keeps_drafts() -> None:
    redis = fakeredis.FakeRedis()
    memory = ChatMemory(redis, max_messages=4, ttl_s=60)
    for i in range(3):
        memory.append(
            "s1", ChatMessage(role="user", content=f"q{i}"), ChatMessage(role="assistant", content=f"a{i}")
        )
    assert [m.content for m in memory.history("s1")] == ["q1", "a1", "q2", "a2"]
    assert 0 < redis.ttl("chat:s1:messages") <= 60
    memory.save_booking_draft("s1", BookingDraft(name="Sita Sharma"))
    assert memory.booking_draft("s1").merged(BookingDraft(email="s@example.com")).model_dump() == {
        "name": "Sita Sharma",
        "email": "s@example.com",
        "date": None,
        "time": None,
    }
    memory.clear("s1")
    assert memory.history("s1") == [] and memory.booking_draft("s1").is_empty()


def test_citations_are_normalised() -> None:
    from app.services.chat import normalise_citations

    assert (
        normalise_citations("Pays NPR 25,000【1】 and 45 min【2†handbook】.")
        == "Pays NPR 25,000[1] and 45 min[2]."
    )
