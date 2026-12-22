"""Follow-up questions, conversation history and instant replay of repeated questions (via the API)."""
from __future__ import annotations

from test_api import AUTH, client  # noqa: F401  (fixture)
from test_pipeline import fake_hybrid, target  # noqa: F401  (fixture)

from app.db import mongo
from app.ingestion.pipeline import Ingestor

Q = "Does empagliflozin reduce cardiac fibrosis?"


def _ask(client, **body):  # noqa: F811
    r = client.post("/api/ask", json={"question": Q, **body}, headers=AUTH)
    assert r.status_code == 200, r.text
    return r.json()


def test_repeat_question_is_served_from_history(client, svc, fake_hybrid):  # noqa: F811
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    a1 = _ask(client)
    assert a1["cached"] is False and a1["conversation_id"] and a1["turn"] == 1
    n_answers = svc.llm.calls.count("answer")
    a2 = _ask(client, question="  does EMPAGLIFLOZIN reduce cardiac fibrosis ")
    assert a2["cached"] is True and a2["answer"] == a1["answer"]
    assert svc.llm.calls.count("answer") == n_answers  # no new Claude call
    a3 = _ask(client, regenerate=True)
    assert a3["cached"] is False and svc.llm.calls.count("answer") == n_answers + 1
    # a corpus change (re-ingestion) invalidates the saved answer
    svc.db[mongo.ARTICLES].update_many({}, {"$set": {"updated_at": "2099-01-01"}})
    assert _ask(client)["cached"] is False


def test_follow_up_uses_conversation_context(client, svc, fake_hybrid):  # noqa: F811
    Ingestor(svc).run([target("900002", "PMC900002"), target("900001")])
    first = _ask(client)
    svc.llm.rewrite = "Does empagliflozin reduce cardiac fibrosis in mouse models of pressure overload?"
    follow = client.post("/api/ask", json={"question": "What about in mice?", "conversation_id": first["conversation_id"]},
                         headers=AUTH).json()
    assert follow["conversation_id"] == first["conversation_id"] and follow["turn"] == 2
    assert follow["standalone_question"] == svc.llm.rewrite and follow["cached"] is False
    assert "Earlier question: " + Q in svc.llm.prompts["answer"]          # history given to the answer prompt
    assert "Interpreted as:" in svc.llm.prompts["answer"]
    assert Q in svc.llm.prompts["rewrite_followup"]
    # history listing and reload
    rows = client.get("/api/conversations", headers=AUTH).json()
    assert rows[0]["id"] == first["conversation_id"] and rows[0]["turns"] == 2
    conv = client.get(f"/api/conversations/{first['conversation_id']}", headers=AUTH).json()
    assert [t["question"] for t in conv["turns"]] == [Q, "What about in mice?"] and conv["turns"][1]["citations"]
    # delete removes the thread only
    assert client.delete(f"/api/conversations/{first['conversation_id']}", headers=AUTH).status_code == 200
    assert client.get(f"/api/conversations/{first['conversation_id']}", headers=AUTH).status_code == 404
    assert svc.db[mongo.ANSWERS].count_documents({}) == 2


def test_bad_conversation_ids(client):  # noqa: F811
    assert client.post("/api/ask", json={"question": Q, "conversation_id": "nope"}, headers=AUTH).status_code == 404
    assert client.get("/api/conversations/$where", headers=AUTH).status_code == 404
    assert client.delete("/api/conversations/abc", headers={"Authorization": AUTH["Authorization"]}).status_code == 403


def test_off_topic_question_is_answered_without_searching(client, svc, fake_hybrid):  # noqa: F811
    """SCOPE_CHECK_FIRST=1: a question outside biomedical research says so, and spends no retrieval or answer call."""
    Ingestor(svc).run([target("900002", "PMC900002")])
    svc.settings.scope_check_first = True
    svc.llm.in_scope = False
    calls = len(svc.llm.calls)
    a = _ask(client, question="What is the weather in Hyderabad tomorrow?")
    assert a["off_topic"] is True and a["insufficient_evidence"] is True
    assert "not about biomedical research" in a["answer"]
    assert a["citations"] == [] and a["context"] == [] and a["graph_facts"] == []
    # the ONLY model call is the scope check: no graph call, no answer call
    assert svc.llm.calls[calls:] == ["question_scope"]
    # repeats cost nothing at all: the verdict is cached, so not even the scope call runs again
    calls = len(svc.llm.calls)
    again = _ask(client, question="  what is the WEATHER in Hyderabad tomorrow? ")
    assert again["off_topic"] is True and svc.llm.calls[calls:] == []
    assert again["cached"] is False  # never stored as a saved answer: a later corpus can still answer it


def test_in_scope_question_is_unaffected(client, svc, fake_hybrid):  # noqa: F811
    Ingestor(svc).run([target("900002", "PMC900002")])
    a = _ask(client)
    assert a["off_topic"] is False and a["citations"]


def test_scope_check_failure_lets_the_question_through(svc, fake_hybrid):  # noqa: F811
    """A broken scope check must never block a real question."""
    from app.retrieval import scope
    Ingestor(svc).run([target("900002", "PMC900002")])

    class Boom:
        def structured(self, *a, **k):
            raise RuntimeError("model down")
    assert scope.check(Boom(), "Does empagliflozin reduce cardiac fibrosis?") == (True, "")
    assert scope.check(None, "anything") == (True, "")


def test_off_topic_in_parallel_mode_still_skips_search_and_answer(client, svc, fake_hybrid):  # noqa: F811
    """Default (parallel) mode: the graph lookup ran alongside the check, but nothing is searched or answered."""
    Ingestor(svc).run([target("900002", "PMC900002")])
    svc.llm.in_scope = False
    calls = len(svc.llm.calls)
    a = _ask(client, question="Who won the cricket match yesterday?")
    assert a["off_topic"] is True and a["citations"] == [] and a["context"] == []
    # no rerank, no answer: only the small calls that run alongside the scope check (graph entities, answer plan)
    assert sorted(svc.llm.calls[calls:]) == ["answer_plan", "question_entities", "question_scope"]


def test_each_answer_reports_its_tokens_and_cost(client, svc, fake_hybrid, monkeypatch):  # noqa: F811
    """/api/ask returns usage for THIS question (per step); a repeat served from history costs $0 now."""
    from app.core import pricing
    Ingestor(svc).run([target("900002", "PMC900002")])
    real = svc.llm.structured

    def counted(system, user, *, tool_name, schema, max_tokens=4000, model=None):
        pricing.record("claude-haiku-5-5", 1000, 100, step=tool_name)  # what ClaudeLLM records per call
        return real(system, user, tool_name=tool_name, schema=schema, max_tokens=max_tokens, model=model)
    monkeypatch.setattr(svc.llm, "structured", counted)
    a = _ask(client)
    u = a["usage"]
    assert u["calls"] >= 2 and u["input_tokens"] == 1000 * u["calls"] and u["output_tokens"] == 100 * u["calls"]
    assert u["cost_usd"] == round(u["calls"] * 0.00015, 6)
    assert "answer" in u["steps"] and u["steps"]["answer"]["model"] == "claude-haiku-5-5"
    again = _ask(client)
    assert again["cached"] is True and again["usage"]["cost_usd"] == 0 and again["usage"]["calls"] == 0
    assert again["original_usage"]["cost_usd"] == u["cost_usd"]


def test_passage_search_reports_usage(client, svc, fake_hybrid):  # noqa: F811
    Ingestor(svc).run([target("900002", "PMC900002")])
    r = client.post("/api/search", json={"query": Q}, headers=AUTH).json()
    assert set(r["usage"]) >= {"calls", "input_tokens", "output_tokens", "cost_usd", "steps"}
