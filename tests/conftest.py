"""Test doubles for every external service, so the suite runs offline in about a second:
Qdrant in-memory mode, fakeredis, in-memory SQLite, a hashing embedder and a scripted LLM."""

import hashlib
import math
import re
from collections.abc import Iterator, Sequence

import fakeredis
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.container import Container, build_container
from app.core.config import Settings
from app.main import create_app
from app.services.llm import LLMError, Message


class HashingEmbedder:
    """Bag-of-words vectors: texts sharing words are similar. Deterministic, no model download."""

    dimension = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) > 2:
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class ScriptedLLM:
    """Plays the three prompt roles (analyse / answer / chitchat) with simple rules, and records calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.down = False

    def complete(self, messages: Sequence[Message], *, max_tokens: int = 800) -> str:
        if self.down:
            raise LLMError("APIConnectionError: simulated outage")
        system = messages[0]["content"]
        if system.startswith("You route"):
            self.calls.append("analyse")
            return self._analyse(messages[1]["content"])
        if system.startswith("You answer"):
            self.calls.append("answer")
            first_passage = messages[-1]["content"].split("\n")[2]
            return f"According to the document: {first_passage} [1]"
        self.calls.append("chitchat")
        return "Hello! Ask me about your documents or book an interview."

    @staticmethod
    def _analyse(user: str) -> str:
        latest = user.split("Latest user message:\n", 1)[1]
        low = latest.lower()
        name = re.search(r"(?i:my name is) ([A-Z][a-z]+ [A-Z][a-z]+)", latest)
        email = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", latest)
        date = re.search(r"\d{4}-\d{2}-\d{2}", latest)
        time = re.search(r"\b\d{2}:\d{2}\b", latest)
        booking = {
            "name": name.group(1) if name else None,
            "email": email.group(0) if email else None,
            "date": date.group(0) if date else None,
            "time": time.group(0) if time else None,
        }
        import json

        if "book" in low or any(booking.values()):
            return json.dumps({"intent": "booking", "standalone_question": "", "booking": booking})
        if low.strip(" !.") in {"hi", "hello", "thanks"}:
            return json.dumps({"intent": "chitchat", "standalone_question": "", "booking": {}})
        standalone = latest
        if "how much does it cost" in low and "pro plan" in user.lower():
            standalone = "How much does the Pro plan cost per month?"  # the rewrite a real LLM does
        # Wrapped in noise, like Bedrock's gpt-oss output, to exercise the tolerant parser.
        return "{\n" + json.dumps({"intent": "question", "standalone_question": standalone, "booking": {}})


@pytest.fixture
def settings() -> Settings:
    return Settings(
        database_url="sqlite+pysqlite:///:memory:",
        llm_api_key="unused",
        max_upload_mb=1,
        retrieval_min_score=0.2,
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()


@pytest.fixture
def container(settings: Settings, llm: ScriptedLLM) -> Container:
    return build_container(
        settings,
        llm=llm,
        embedder=HashingEmbedder(),
        qdrant=QdrantClient(":memory:"),
        redis=fakeredis.FakeRedis(),
    )


@pytest.fixture
def client(container: Container) -> Iterator[TestClient]:
    with TestClient(create_app(container)) as c:
        yield c
