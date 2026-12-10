"""Automatic checks of the web service. No AI calls, no API key, no cost.

Run with:  python -m pytest -q

A "fake" is a stand-in that returns a fixed reply, so we can test our own code
without calling Claude.
"""
import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient

from app.assistant import Assistant, AssistantError, build_citations
from app.ingest import load_chunks
from app.main import app

ANSWERED = {
    "answered": True,
    "answer": "10 working days.",
    "citations": [{"doc_id": "08_parental_leave_policy", "section": "2", "quote": "a quote"}],
}
REFUSED = {
    "answered": False,
    "answer": "The policy documents do not contain information about this.",
    "citations": [],
}


class FakeAssistant:
    def __init__(self, result=None, error=None):
        self.result, self.error = result, error

    def ask(self, question):
        if self.error:
            raise self.error
        return self.result


def client_with(assistant) -> TestClient:
    """A test client that uses our fake. The real assistant is never started."""
    app.state.assistant = assistant
    return TestClient(app, raise_server_exceptions=False)


def test_health():
    reply = client_with(FakeAssistant()).get("/health")
    assert reply.status_code == 200
    assert reply.json() == {"status": "ok"}


@pytest.mark.parametrize("result", [ANSWERED, REFUSED])
def test_reply_has_contract_shape_and_exact_question(result):
    question = "  How much paternity leave do I get?  "
    reply = client_with(FakeAssistant(result)).post("/ask", json={"question": question})
    assert reply.status_code == 200
    assert reply.json() == {"question": question, **result}


@pytest.mark.parametrize("body", [
    {},                        # missing
    {"question": ""},          # empty
    {"question": "   "},       # only spaces
    {"question": "a" * 1001},  # too long
    {"question": 5},           # not text
])
def test_bad_request_is_422(body):
    reply = client_with(FakeAssistant(ANSWERED)).post("/ask", json=body)
    assert reply.status_code == 422
    assert list(reply.json()) == ["error"]


def test_body_that_is_not_json_is_422():
    reply = client_with(FakeAssistant(ANSWERED)).post(
        "/ask", content="hello", headers={"Content-Type": "application/json"})
    assert reply.status_code == 422


def test_longest_allowed_question_is_accepted():
    reply = client_with(FakeAssistant(REFUSED)).post("/ask", json={"question": "a" * 1000})
    assert reply.status_code == 200


@pytest.mark.parametrize("error", [AssistantError("The language model is unavailable."),
                                   RuntimeError("something broke")])
def test_failure_is_500_and_never_looks_like_a_refusal(error):
    reply = client_with(FakeAssistant(error=error)).post("/ask", json={"question": "Hi?"})
    assert reply.status_code == 500
    assert list(reply.json()) == ["error"]


def test_quotes_are_copied_from_the_files_and_invented_ones_dropped():
    chunks = load_chunks()
    first = chunks[0]
    requested = [
        {"excerpt_id": first.chunk_id, "line": 1},        # real
        {"excerpt_id": first.chunk_id, "line": 999},      # no such line
        {"excerpt_id": "99_made_up_policy#1", "line": 1},  # no such section
    ]
    citations, invalid = build_citations(requested, chunks)
    assert invalid == 2
    assert [c["quote"] for c in citations] == [first.lines[0]]


def test_unreachable_model_raises_an_error():
    class FakeRetriever:
        def search(self, question):
            return load_chunks()[:1]

    class BrokenMessages:
        def create(self, **kwargs):
            raise anthropic.APIConnectionError(
                request=httpx.Request("POST", "https://api.anthropic.com"))

    class BrokenClient:
        messages = BrokenMessages()

    with pytest.raises(AssistantError):
        Assistant(retriever=FakeRetriever(), client=BrokenClient()).ask("Hi?")