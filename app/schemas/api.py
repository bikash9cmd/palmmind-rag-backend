"""Request and response bodies for the HTTP API."""

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    content_type: str
    size_bytes: int
    chunking_strategy: str
    chunk_count: int
    char_count: int
    created_at: dt.datetime


class ChatRequest(BaseModel):
    session_id: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[A-Za-z0-9_\-]+$",
        description="Omit to start a new conversation; reuse the returned id for follow-ups.",
    )
    message: str = Field(min_length=1, max_length=4000)


class SourceOut(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class BookingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    name: str
    email: str
    date: dt.date
    time: dt.time
    created_at: dt.datetime


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    intent: Literal["question", "booking", "chitchat"]
    sources: list[SourceOut] = []
    booking: BookingOut | None = None
    missing_fields: list[str] = []


class MessageOut(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    checks: dict[str, str]
