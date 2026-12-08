# RAG backend: document ingestion + conversational RAG with interview booking

A FastAPI backend with two APIs:

1. **Document ingestion.** Upload `.pdf`/`.txt` files. Text is extracted and split with one of two selectable
   chunking strategies. Chunks are embedded and stored in **Qdrant**, and document metadata goes to
   **PostgreSQL**.
2. **Conversational RAG.** A hand-written retrieval pipeline (no `RetrievalQAChain`, no LangChain) with
   **Redis** chat memory and multi-turn follow-ups. It also books interviews (name, email, date, time),
   extracted by an LLM, validated in code and stored in PostgreSQL.

> **AI use (disclosure):** built with Claude Code, Anthropic's AI coding assistant. Every commit carries a
> `Co-Authored-By: Claude` line.

## Quick start

```bash
docker compose up -d                       # PostgreSQL :5432, Qdrant :6335, Redis :6379
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                       # set LLM_API_KEY (any OpenAI-compatible endpoint)
uvicorn app.main:app --port 8001           # first start downloads the embedding model (~130 MB)
```

Interactive docs: http://localhost:8001/docs. Tests (offline, no Docker or key needed): `pytest`.
Checks: `ruff check . && mypy` (strict).

```bash
# 1. Ingest (chunking_strategy: "sentence" | "fixed")
curl -F file=@samples/acme_handbook.txt -F chunking_strategy=sentence localhost:8001/api/v1/documents

# 2. Ask, then follow up with the returned session_id
curl localhost:8001/api/v1/chat -H 'content-type: application/json' \
     -d '{"message": "What does the internship pay?"}'
curl localhost:8001/api/v1/chat -H 'content-type: application/json' \
     -d '{"session_id": "<id>", "message": "Is it for six months?"}'

# 3. Book over several turns
curl localhost:8001/api/v1/chat -H 'content-type: application/json' \
     -d '{"session_id": "<id>", "message": "I would like to book an interview, I am Sita Sharma"}'
curl localhost:8001/api/v1/chat -H 'content-type: application/json' \
     -d '{"session_id": "<id>", "message": "sita@example.com, tomorrow at 3pm"}'
curl localhost:8001/api/v1/bookings
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/documents` | Multipart `file` (.pdf/.txt, ≤ 10 MB) + `chunking_strategy` → document metadata (201) |
| `GET` | `/api/v1/documents`, `/api/v1/documents/{id}` | List / fetch metadata |
| `DELETE` | `/api/v1/documents/{id}` | Remove a document's chunks (Qdrant) and metadata (204) |
| `POST` | `/api/v1/chat` | `{session_id?, message}` → `{session_id, reply, intent, sources[], booking?, missing_fields[]}` |
| `GET` / `DELETE` | `/api/v1/chat/{session_id}/history`, `/api/v1/chat/{session_id}` | Read / clear Redis memory |
| `GET` | `/api/v1/bookings` | Stored bookings |
| `GET` | `/health` | Checks PostgreSQL, Redis and Qdrant; 503 if any is down |

Errors: 415 unsupported or unreadable file, 413 too large, 409 the same file was already ingested with the same
strategy, 422 no extractable text or bad input, 503 when the LLM is unavailable. Nothing is written to memory on a 503, so the client can simply retry.

## Architecture

```
app/
  main.py               app factory + lifespan (builds the container once)
  container.py          wires services; tests inject fakes here
  core/config.py        typed settings from env (.env)
  db/                   SQLAlchemy 2.0 typed models (documents, bookings) + engine/session
  schemas/api.py        Pydantic request/response models
  api/routes/           thin HTTP layer: documents, chat, bookings, health
  services/
    extraction.py       pypdf / text decoding, whitespace normalisation
    chunking.py         Chunker protocol: FixedSizeChunker, SentenceChunker
    embeddings.py       Embedder protocol: FastEmbed (local ONNX, bge-small-en-v1.5)
    vector_store.py     Qdrant: upsert / search / delete
    memory.py           Redis: per-session message list + booking draft, with TTL
    llm.py              OpenAI-compatible chat client, tolerant JSON parsing
    booking.py          validation, persistence, reply templates
    ingestion.py        extract → chunk → embed → Qdrant → SQL
    chat.py             the conversational RAG pipeline
```

**Ingestion:** extract → chunk → embed → upsert to Qdrant → insert a metadata row in SQL. If the SQL insert
fails, the vectors are deleted again, so Qdrant never holds chunks that the document list doesn't show. Point
ids are deterministic (`uuid5(document_id, index)`). Uploading the same bytes again with the same strategy is
rejected (409, SHA-256 of the file); the same file with the other strategy is allowed, so the two can be compared.
Deleting removes the vectors first, then the row, so a failed delete can be retried and never leaves orphaned chunks.

**One chat turn** (`app/services/chat.py`):

1. **Analyse (1 LLM call).** Returns JSON with the intent (`question` / `booking` / `chitchat`), a
   **standalone rewrite** of the question using the conversation ("is it for six months?" → "Is the
   internship for six months?"), and any booking fields, with relative dates resolved against today in
   `TIMEZONE`.
2. **Question.** Embed the rewrite → Qdrant top-k → answer from those passages only, with `[n]` citations
   (1 LLM call). If nothing clears `RETRIEVAL_MIN_SCORE`, it returns "not found" without calling the LLM.
3. **Booking.** Merge fields into a Redis draft → validate in code (`EmailStr`, a real calendar date,
   24-hour time, not in the past) → ask for what is missing or invalid, or store and confirm. These replies
   are **templates**, so the bot cannot confirm a booking that was not stored.
4. Append the user message and the reply to Redis (trimmed to the last 20 messages, 24 h TTL).

## Design decisions

- **Two chunking strategies.** `fixed` is a character window with overlap that starts and ends on word
  boundaries: sizes are predictable, but it can cut a sentence. `sentence` packs whole sentences up to the size limit,
  respects paragraphs and carries whole trailing sentences over as overlap (up to `CHUNK_OVERLAP` characters,
  at least one): chunks read naturally, but sizes vary. A sentence longer
  than the limit falls back to a fixed split.
- **Local embeddings (FastEmbed).** No API key, no per-request cost, no data leaves the machine. It sits behind
  an `Embedder` protocol, so a hosted model is a one-class swap.
- **The LLM extracts, code decides.** Validation and confirmation are deterministic, which leaves no room for
  hallucinated bookings.
- **Any OpenAI-compatible endpoint.** Developed against `gpt-oss-120b` on AWS Bedrock. Two provider quirks are
  handled: hidden `<reasoning>` text inline in replies (stripped) and stray characters around JSON (a
  tolerant parser instead of JSON mode, which is broken for gpt-oss on Bedrock).
- **The answer call gets no chat history.** Found by measurement: with history, a correct passage saying
  "for three months" was answered "could not find" **0/6** times correct for "is it for six months?"; without
  history it was **6/6**, and refusals of unanswerable questions stayed 6/6. The history is already folded into
  the standalone rewrite.

## Limitations and next steps

- **No evaluation set yet.** The checks above are small, hand-run samples. Next step: 30–50 labelled questions
  (answerable / unanswerable / follow-up), measuring retrieval recall, faithfulness and refusal rate.
- `RETRIEVAL_MIN_SCORE` is a coarse guard. With bge-small, unrelated chunks still score about 0.5 (relevant
  ones about 0.7), so the answer prompt does most of the refusing. A reranker would help.
- No auth, rate limiting or per-user document isolation. All uploads share one collection.
- Bookings don't enforce business hours or prevent double-booking a slot (a unique constraint plus a
  configurable calendar would). No email is actually sent.
- Scanned PDFs need OCR, which isn't supported. Ingestion is synchronous; large files belong in a background
  queue.
- Schema is created with `create_all`; Alembic migrations would replace it. No Dockerfile for the API yet.
