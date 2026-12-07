"""Chat model client for any OpenAI-compatible endpoint (AWS Bedrock, OpenAI, Groq, vLLM...)."""

import json
import re
from collections.abc import Sequence
from typing import Any, Literal, Protocol, TypedDict


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMError(RuntimeError):
    """The model provider failed (down, timed out, rejected the request) or returned no usable output."""


class LLMOutputError(LLMError):
    """The model answered, but not in the expected shape."""


class ChatModel(Protocol):
    def complete(self, messages: Sequence[Message], *, max_tokens: int = 800) -> str: ...


_REASONING = re.compile(r"<reasoning>.*?(?:</reasoning>|$)", re.DOTALL)


def strip_reasoning(text: str) -> str:
    """gpt-oss on Bedrock returns hidden reasoning inline as <reasoning>...</reasoning>."""
    return _REASONING.sub("", text).strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """First complete JSON object in `text`. Tolerates code fences, prose and stray characters
    before it. Raises LLMError if there is none."""
    decoder = json.JSONDecoder()
    i = text.find("{")
    while i >= 0:
        try:
            obj, _ = decoder.raw_decode(text, i)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        i = text.find("{", i + 1)
    raise LLMOutputError(f"model returned no JSON object: {text[:200]!r}")


class OpenAICompatibleChatModel:
    def __init__(
        self, api_key: str, model: str, base_url: str | None = None, timeout_s: float = 30.0
    ) -> None:
        from openai import OpenAI

        if not api_key:
            raise ValueError("LLM_API_KEY is not set")
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=2)
        self.model = model

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 800) -> str:
        import openai

        extra: dict[str, Any] = {}
        if "gpt-oss" in self.model:
            # Reasoning models spend hidden tokens before answering; keep it short and leave room.
            extra = {"reasoning_effort": "low"}
            max_tokens += 2000
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=list(messages),  # type: ignore[arg-type]
                temperature=0,
                max_tokens=max_tokens,
                **extra,
            )
        except openai.APIError as exc:
            raise LLMError(f"{type(exc).__name__}: {str(exc)[:300]}") from exc
        content = strip_reasoning(response.choices[0].message.content or "")
        if not content:
            raise LLMError("model returned an empty reply")
        return content
