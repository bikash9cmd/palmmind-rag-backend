import datetime as dt

from fastapi.testclient import TestClient

from app.services.chat import NOT_FOUND
from tests.conftest import ScriptedLLM

PRICING = (
    "Pricing guide. The Basic plan costs 10 dollars per month and includes email support. "
    "The Pro plan costs 50 dollars per month and includes phone support and analytics.\n\n"
    "Refunds are available within 14 days of purchase."
)
HIRING = "Hiring process. Candidates first complete a take-home task. Interviews last about 45 minutes."


def upload(client: TestClient, name: str, text: str, strategy: str = "sentence") -> dict:
    r = client.post(
        "/api/v1/documents",
        files={"file": (name, text.encode(), "text/plain")},
        data={"chunking_strategy": strategy},
    )
    assert r.status_code == 201, r.text
    return r.json()


def chat(client: TestClient, message: str, session_id: str | None = None) -> dict:
    r = client.post("/api/v1/chat", json={"message": message, "session_id": session_id})
    assert r.status_code == 200, r.text
    return r.json()


# ---- ingestion -----------------------------------------------------------------------------------


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {
        "status": "ok",
        "checks": {"database": "ok", "redis": "ok", "qdrant": "ok"},
    }


def test_upload_both_strategies_and_read_metadata(client: TestClient) -> None:
    fixed = upload(client, "pricing.txt", PRICING, "fixed")
    sentence = upload(client, "hiring.txt", HIRING, "sentence")
    assert fixed["chunking_strategy"] == "fixed" and fixed["chunk_count"] >= 1
    assert sentence["chunking_strategy"] == "sentence" and sentence["char_count"] == len(HIRING)
    listed = {d["id"] for d in client.get("/api/v1/documents").json()}
    assert listed == {fixed["id"], sentence["id"]}
    assert client.get(f"/api/v1/documents/{fixed['id']}").json()["filename"] == "pricing.txt"
    assert client.get("/api/v1/documents/nope").status_code == 404


def test_upload_rejections(client: TestClient) -> None:
    def post(name: str, data: bytes, strategy: str = "fixed") -> int:
        files = {"file": (name, data, "application/octet-stream")}
        return client.post("/api/v1/documents", files=files, data={"chunking_strategy": strategy}).status_code

    assert post("notes.docx", b"hello") == 415
    assert post("empty.txt", b"   ") == 422
    assert post("big.txt", b"a" * (1024 * 1024 + 1)) == 413  # limit is 1 MB in tests
    assert post("ok.txt", b"hello", strategy="semantic") == 422  # unknown strategy
    assert client.get("/api/v1/documents").json() == []


def test_duplicate_upload_is_rejected_but_another_strategy_is_allowed(client: TestClient) -> None:
    first = upload(client, "pricing.txt", PRICING, "sentence")
    again = client.post(
        "/api/v1/documents",
        files={"file": ("renamed.txt", PRICING.encode(), "text/plain")},
        data={"chunking_strategy": "sentence"},
    )
    assert again.status_code == 409 and first["id"] in again.json()["detail"]
    other = upload(client, "pricing.txt", PRICING, "fixed")  # same bytes, different strategy
    assert {d["id"] for d in client.get("/api/v1/documents").json()} == {first["id"], other["id"]}


def test_delete_removes_metadata_and_chunks(client: TestClient) -> None:
    doc = upload(client, "hiring.txt", HIRING)
    assert chat(client, "How long do interviews last?")["sources"]
    assert client.delete(f"/api/v1/documents/{doc['id']}").status_code == 204
    assert client.get(f"/api/v1/documents/{doc['id']}").status_code == 404
    assert chat(client, "How long do interviews last?")["sources"] == []  # no orphaned chunks
    assert client.delete(f"/api/v1/documents/{doc['id']}").status_code == 404
    upload(client, "hiring.txt", HIRING)  # can be re-ingested after deletion


# ---- conversational RAG --------------------------------------------------------------------------


def test_question_is_answered_from_the_right_document(client: TestClient, llm: ScriptedLLM) -> None:
    upload(client, "pricing.txt", PRICING)
    upload(client, "hiring.txt", HIRING)
    body = chat(client, "How long do interviews last?")
    assert body["intent"] == "question"
    assert body["sources"][0]["filename"] == "hiring.txt"
    assert "45 minutes" in body["reply"]
    assert llm.calls == ["analyse", "answer"]
    history = client.get(f"/api/v1/chat/{body['session_id']}/history").json()
    assert [m["role"] for m in history] == ["user", "assistant"]


def test_follow_up_uses_the_rewritten_standalone_question(client: TestClient) -> None:
    upload(client, "pricing.txt", PRICING)
    upload(client, "hiring.txt", HIRING)
    first = chat(client, "Tell me about the Pro plan")
    follow = chat(client, "How much does it cost?", first["session_id"])
    # "it" alone matches nothing; the rewrite ("...Pro plan cost per month?") finds the pricing doc.
    assert follow["sources"][0]["filename"] == "pricing.txt"
    assert len(client.get(f"/api/v1/chat/{first['session_id']}/history").json()) == 4


def test_unanswerable_question_skips_the_answer_call(client: TestClient, llm: ScriptedLLM) -> None:
    upload(client, "hiring.txt", HIRING)
    body = chat(client, "What is the parking situation downtown?")
    assert body["reply"] == NOT_FOUND and body["sources"] == []
    assert llm.calls == ["analyse"]


def test_chitchat(client: TestClient) -> None:
    assert chat(client, "hello")["intent"] == "chitchat"


# ---- booking -------------------------------------------------------------------------------------


def test_booking_collected_over_three_turns_is_stored(client: TestClient) -> None:
    day = (dt.date.today() + dt.timedelta(days=10)).isoformat()
    t1 = chat(client, "I'd like to book an interview")
    sid = t1["session_id"]
    assert t1["missing_fields"] == ["name", "email", "date", "time"] and t1["booking"] is None
    t2 = chat(client, "My name is Sita Sharma and my email is sita@example.com", sid)
    assert t2["missing_fields"] == ["date", "time"]
    t3 = chat(client, f"{day} at 15:30 works", sid)
    assert t3["booking"]["name"] == "Sita Sharma" and t3["booking"]["time"] == "15:30:00"
    assert "booked" in t3["reply"]
    stored = client.get("/api/v1/bookings").json()
    assert len(stored) == 1 and stored[0]["email"] == "sita@example.com" and stored[0]["date"] == day


def test_invalid_booking_values_are_asked_again(client: TestClient) -> None:
    sid = chat(client, "book an interview, my name is Ram Thapa, ram@example.com")["session_id"]
    body = chat(client, "2020-01-01 10:00", sid)
    assert "past" in body["reply"] and "date" in body["missing_fields"]
    assert client.get("/api/v1/bookings").json() == []


def test_question_during_booking_keeps_the_draft(client: TestClient) -> None:
    upload(client, "hiring.txt", HIRING)
    sid = chat(client, "book an interview, my name is Ram Thapa")["session_id"]
    assert chat(client, "How long do interviews last?", sid)["intent"] == "question"
    day = (dt.date.today() + dt.timedelta(days=5)).isoformat()
    done = chat(client, f"ram@example.com, {day} 11:00", sid)
    assert done["booking"]["name"] == "Ram Thapa"


# ---- failure handling ----------------------------------------------------------------------------


def test_llm_outage_returns_503_and_leaves_memory_untouched(client: TestClient, llm: ScriptedLLM) -> None:
    llm.down = True
    r = client.post("/api/v1/chat", json={"message": "hi", "session_id": "s-down"})
    assert r.status_code == 503
    assert client.get("/api/v1/chat/s-down/history").json() == []
