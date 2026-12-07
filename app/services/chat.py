"""Conversational RAG with interview booking, written by hand (no RetrievalQAChain).

Per turn:
  1. analyse  (1 LLM call): intent, a standalone rewrite of the question using the conversation, and
               any booking fields. This is what makes follow-ups like "how much is it?" work.
  2a. question: embed the standalone question -> Qdrant top-k -> answer from those passages only
               (1 LLM call). No passage above the score threshold -> "not found", without an LLM call.
               The answer call gets the standalone question but NOT the chat history: the history is
               already folded into the rewrite, and passing it again made the model refuse answerable
               follow-ups (0/6 correct with history vs 6/6 without, on a "for three months" question).
  2b. booking:  merge fields into the Redis draft -> validate in code -> ask for what's missing, or
               store the booking in SQL and confirm. Templates, no LLM call.
  2c. chitchat: short reply (1 LLM call).
  3. append the user message and the reply to Redis memory.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from app.db.models import Booking
from app.services.booking import BookingService, ask_for_details, confirmation
from app.services.embeddings import Embedder
from app.services.llm import ChatModel, LLMOutputError, Message, parse_json_object
from app.services.memory import BookingDraft, ChatMemory, ChatMessage
from app.services.vector_store import QdrantVectorStore, RetrievedChunk

Intent = Literal["question", "booking", "chitchat"]

ANALYSE_SYSTEM = """You route messages for an assistant that (a) answers questions about the user's uploaded \
documents and (b) books job interviews.
Today is {today} ({weekday}); timezone {tz}.
Booking details collected so far: {draft}

Return JSON only, exactly this shape:
{{"intent": "question" | "booking" | "chitchat", "standalone_question": "...", \
"booking": {{"name": null, "email": null, "date": null, "time": null}}}}

Rules:
- "booking": the user wants to book or schedule an interview, or is giving name/email/date/time for one.
- "question": anything that should be answered from the documents.
- "chitchat": greetings, thanks, small talk.
- standalone_question: for "question", rewrite the latest message as a self-contained question using the \
conversation (resolve "it", "that", "the second one"). Otherwise "".
- booking: only values the user actually stated; never guess. date as YYYY-MM-DD (resolve "tomorrow", \
"next Monday" from today's date); time as 24-hour HH:MM ("3pm" -> "15:00"). null for anything not given."""

ANSWER_SYSTEM = """You answer questions using ONLY the numbered context passages from the user's uploaded \
documents.
- If the passages do not contain the answer, say you could not find it in the uploaded documents. Do not use \
outside knowledge and do not guess.
- Cite the passages you used like [1] or [2].
- Be concise."""

CHITCHAT_SYSTEM = """You are a friendly assistant that answers questions about the user's uploaded documents \
and books job interviews. Reply in one or two sentences. Do not state facts about any document here."""

NOT_FOUND = "I couldn't find anything about that in the uploaded documents."

_FULLWIDTH_CITATION = re.compile(r"【(\d+)(?:†[^】]*)?】")


def normalise_citations(text: str) -> str:
    """gpt-oss tends to cite as 【1】 (or 【1†source】); normalise to the requested [1]."""
    return _FULLWIDTH_CITATION.sub(r"[\1]", text)


class _Analysis(BaseModel):
    intent: Intent = "question"
    standalone_question: str = ""
    booking: BookingDraft = BookingDraft()


@dataclass
class ChatResult:
    session_id: str
    reply: str
    intent: Intent
    sources: list[RetrievedChunk] = field(default_factory=list)
    booking: Booking | None = None
    missing_fields: list[str] = field(default_factory=list)


class ChatService:
    def __init__(
        self,
        llm: ChatModel,
        embedder: Embedder,
        store: QdrantVectorStore,
        memory: ChatMemory,
        bookings: BookingService,
        *,
        top_k: int,
        min_score: float,
        history_messages: int = 8,
    ) -> None:
        self._llm = llm
        self._embedder = embedder
        self._store = store
        self._memory = memory
        self._bookings = bookings
        self._top_k = top_k
        self._min_score = min_score
        self._history_messages = history_messages

    def handle(self, db: Session, session_id: str, message: str) -> ChatResult:
        history = self._memory.history(session_id)[-self._history_messages :]
        draft = self._memory.booking_draft(session_id)
        analysis = self._analyse(history, message, draft)

        booking_turn = analysis.intent == "booking" or (
            not draft.is_empty() and not analysis.booking.is_empty() and analysis.intent != "question"
        )
        if booking_turn:
            result = self._booking_turn(db, session_id, draft.merged(analysis.booking))
        elif analysis.intent == "chitchat":
            result = ChatResult(session_id, self._chitchat(history, message), "chitchat")
        else:
            result = self._answer(session_id, analysis.standalone_question or message)

        self._memory.append(
            session_id,
            ChatMessage(role="user", content=message),
            ChatMessage(role="assistant", content=result.reply),
        )
        return result

    # -- steps -------------------------------------------------------------------------------------

    def _analyse(self, history: list[ChatMessage], message: str, draft: BookingDraft) -> _Analysis:
        now = self._bookings.now()
        system = ANALYSE_SYSTEM.format(
            today=now.date().isoformat(),
            weekday=now.strftime("%A"),
            tz=now.tzname(),
            draft="none" if draft.is_empty() else draft.model_dump_json(exclude_none=True),
        )
        conversation = "\n".join(f"{m.role}: {m.content}" for m in history) or "(no earlier messages)"
        user = f"Conversation so far:\n{conversation}\n\nLatest user message:\n{message}"
        raw = self._llm.complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=300
        )
        try:
            return _Analysis.model_validate(parse_json_object(raw))
        except (LLMOutputError, ValidationError):
            # Unusable routing output: treat the message as a plain question rather than failing the turn.
            return _Analysis(intent="question", standalone_question=message)

    def _answer(self, session_id: str, question: str) -> ChatResult:
        chunks = self._store.search(self._embedder.embed_query(question), self._top_k, self._min_score)
        if not chunks:
            return ChatResult(session_id, NOT_FOUND, "question")
        context = "\n\n".join(f"[{i}] ({c.filename})\n{c.text}" for i, c in enumerate(chunks, 1))
        messages: list[Message] = [
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"Context passages:\n{context}\n\nQuestion: {question}"},
        ]
        reply = normalise_citations(self._llm.complete(messages))
        return ChatResult(session_id, reply, "question", sources=chunks)

    def _chitchat(self, history: list[ChatMessage], message: str) -> str:
        messages: list[Message] = [{"role": "system", "content": CHITCHAT_SYSTEM}]
        messages += [{"role": m.role, "content": m.content} for m in history]
        messages.append({"role": "user", "content": message})
        return self._llm.complete(messages, max_tokens=150)

    def _booking_turn(self, db: Session, session_id: str, draft: BookingDraft) -> ChatResult:
        check = self._bookings.check(draft)
        if check.request is None:
            self._memory.save_booking_draft(session_id, self._bookings.without_invalid(draft, check))
            needed = list(dict.fromkeys([*check.problems, *check.missing]))
            return ChatResult(session_id, ask_for_details(check), "booking", missing_fields=needed)
        booking = self._bookings.save(db, session_id, check.request)
        self._memory.clear_booking_draft(session_id)
        return ChatResult(session_id, confirmation(booking), "booking", booking=booking)
