"""Redis-backed conversation memory and in-progress booking drafts, per session.

Keys (both expire after `ttl_s` of inactivity):
  chat:{session_id}:messages  list of JSON messages, trimmed to the last `max_messages`
  chat:{session_id}:booking   JSON booking draft while the user is still giving details
"""

from typing import Literal

from pydantic import BaseModel
from redis import Redis

Role = Literal["user", "assistant"]


class ChatMessage(BaseModel):
    role: Role
    content: str


class BookingDraft(BaseModel):
    """Raw values as the user gave them (normalised by the LLM); validated only when complete."""

    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None

    def merged(self, update: "BookingDraft") -> "BookingDraft":
        new = {k: v for k, v in update.model_dump().items() if v not in (None, "")}
        return self.model_copy(update=new)

    def is_empty(self) -> bool:
        return not any(self.model_dump().values())


class ChatMemory:
    def __init__(self, redis: Redis, max_messages: int, ttl_s: int) -> None:
        self._redis = redis
        self._max = max_messages
        self._ttl = ttl_s

    @staticmethod
    def _messages_key(session_id: str) -> str:
        return f"chat:{session_id}:messages"

    @staticmethod
    def _booking_key(session_id: str) -> str:
        return f"chat:{session_id}:booking"

    def history(self, session_id: str) -> list[ChatMessage]:
        raw: list[bytes | str] = self._redis.lrange(self._messages_key(session_id), 0, -1)
        return [ChatMessage.model_validate_json(item) for item in raw]

    def append(self, session_id: str, *messages: ChatMessage) -> None:
        key = self._messages_key(session_id)
        pipe = self._redis.pipeline()
        pipe.rpush(key, *(m.model_dump_json() for m in messages))
        pipe.ltrim(key, -self._max, -1)
        pipe.expire(key, self._ttl)
        pipe.execute()

    def booking_draft(self, session_id: str) -> BookingDraft:
        raw = self._redis.get(self._booking_key(session_id))
        return BookingDraft.model_validate_json(raw) if raw else BookingDraft()

    def save_booking_draft(self, session_id: str, draft: BookingDraft) -> None:
        self._redis.set(self._booking_key(session_id), draft.model_dump_json(), ex=self._ttl)

    def clear_booking_draft(self, session_id: str) -> None:
        self._redis.delete(self._booking_key(session_id))

    def clear(self, session_id: str) -> None:
        self._redis.delete(self._messages_key(session_id), self._booking_key(session_id))

    def ping(self) -> bool:
        return bool(self._redis.ping())
