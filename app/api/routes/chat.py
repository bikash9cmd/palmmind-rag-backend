"""Conversational RAG API."""

import uuid

from fastapi import APIRouter, HTTPException, status

from app.api.deps import ContainerDep, DbDep
from app.schemas.api import BookingOut, ChatRequest, ChatResponse, MessageOut, SourceOut
from app.services.llm import LLMError

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def chat(body: ChatRequest, container: ContainerDep, db: DbDep) -> ChatResponse:
    session_id = body.session_id or uuid.uuid4().hex
    try:
        result = container.chat.handle(db, session_id, body.message)
    except LLMError as exc:
        # Nothing was written to memory, so the client can simply retry the same message.
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"Language model unavailable: {exc}"
        ) from exc
    return ChatResponse(
        session_id=result.session_id,
        reply=result.reply,
        intent=result.intent,
        sources=[
            SourceOut(
                document_id=c.document_id,
                filename=c.filename,
                chunk_index=c.chunk_index,
                score=round(c.score, 4),
                text=c.text,
            )
            for c in result.sources
        ],
        booking=BookingOut.model_validate(result.booking) if result.booking else None,
        missing_fields=result.missing_fields,
    )


@router.get("/{session_id}/history", response_model=list[MessageOut])
def history(session_id: str, container: ContainerDep) -> list[MessageOut]:
    return [MessageOut(role=m.role, content=m.content) for m in container.memory.history(session_id)]


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def clear_session(session_id: str, container: ContainerDep) -> None:
    container.memory.clear(session_id)
