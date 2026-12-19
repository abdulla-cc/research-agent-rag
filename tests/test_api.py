"""API contract: error payloads, rate limiting, streaming, readiness."""

import json
import os
import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import api
from llm import LLMConfigError, LLMRateLimitedError, LLMUnavailableError, QuotaExceededError

CHUNK = {"text": "passage", "title": "T", "distance": 0.5,
         "paper_id": "http://arxiv.org/abs/2506.06962v3"}


@pytest.fixture
def client():
    api._request_log.clear()
    # not used as a context manager, so the lifespan (real models) never runs
    return TestClient(api.app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def fake_retrieval():
    with patch("rag.retrieve", return_value=[CHUNK]), patch("agent.retrieve", return_value=[CHUNK]):
        yield


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


def test_ask_returns_numbered_linked_sources(client):
    with patch("rag.call_llm", return_value="yes [Source 1]"):
        body = client.post("/ask", json={"question": "what?"}).json()
    source = body["sources"][0]
    assert body["cited"] == [1]
    assert source["number"] == 1 and source["passage"] == "passage"
    assert source["url"] == "https://arxiv.org/abs/2506.06962v3"
    assert source["year"] == 2025 and source["authors"]


@pytest.mark.parametrize("path, target", [("/ask", "rag.call_llm"), ("/ask-agent", "agent.call_llm")])
@pytest.mark.parametrize("exc, status, code", [
    (LLMUnavailableError("org_SECRET"), 503, "llm_unavailable"),
    (LLMRateLimitedError("org_SECRET", retry_after=40), 429, "llm_rate_limited"),
    (QuotaExceededError("org_SECRET"), 429, "quota_exhausted"),
    (LLMConfigError("org_SECRET"), 503, "llm_misconfigured"),
    (RuntimeError("org_SECRET"), 500, "internal_error"),
])
def test_both_endpoints_map_errors_without_leaking(client, path, target, exc, status, code):
    with patch(target, side_effect=exc):
        response = client.post(path, json={"question": "what?"})
    assert (response.status_code, response.json()["code"]) == (status, code)
    assert "SECRET" not in response.text


def test_stream_reports_each_stage_then_the_result(client):
    replies = ['["a", "b"]', "x [Source 1]", '{"supported": true, "notes": "ok"}']
    with patch("agent.call_llm", side_effect=replies):
        got = events(client.post("/ask/stream", json={"question": "what?", "mode": "deep"}))
    assert [e["stage"] for e in got if e["type"] == "stage"] == [
        "decompose", "retrieve", "generate", "critique"]
    assert got[-1]["type"] == "result" and got[-1]["verification"]["supported"] is True


def test_stream_failure_arrives_as_a_final_error_event(client):
    with patch("rag.call_llm", side_effect=QuotaExceededError("org_SECRET")):
        response = client.post("/ask/stream", json={"question": "what?"})
    assert events(response)[-1]["code"] == "quota_exhausted"
    assert "SECRET" not in response.text


@pytest.mark.parametrize("question", ["", "  a  ", "x" * 501])
def test_bad_questions_are_rejected(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def statuses(client, headers):
    with patch("rag.call_llm", return_value="a"):
        return [client.post("/ask", json={"question": "what?"}, headers=h).status_code for h in headers]


def test_forged_forwarded_for_does_not_evade_the_limit(client):
    got = statuses(client, [{"X-Forwarded-For": f"1.1.1.{i}"} for i in range(11)])
    assert got == [200] * 10 + [429]


def test_visitors_behind_the_proxy_get_separate_limits(client, monkeypatch):
    monkeypatch.setattr(api, "CLIENT_IP_HEADER", "cf-connecting-ip")
    assert statuses(client, [{"CF-Connecting-IP": f"1.1.1.{i}"} for i in range(12)]) == [200] * 12


def test_expired_clients_are_forgotten(client, monkeypatch):
    for i in range(api.MAX_TRACKED_IPS + 1):
        api.check_rate_limit(str(i))
    later = api.time.time() + api.RATE_WINDOW + 1
    monkeypatch.setattr(api.time, "time", lambda: later)
    assert api.check_rate_limit("new")
    assert list(api._request_log) == ["new"]


def test_ready_fails_when_a_model_is_gone_but_health_stays_up(client, monkeypatch):
    monkeypatch.setitem(api._ready_cache, "at", 0.0)
    monkeypatch.setattr(api, "check_models", lambda: [{"model": "m", "code": "llm_misconfigured"}])
    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200
