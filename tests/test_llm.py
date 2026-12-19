"""Error mapping and retry rules, tested against a fake Groq HTTP server."""

import os
import sys

import groq
import httpx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import llm


@pytest.fixture
def groq_replies(monkeypatch):
    """Queue (status, body, headers) replies. The last one repeats."""
    calls = []

    def install(*replies):
        def handler(request):
            status, body, headers = replies[min(len(calls), len(replies) - 1)]
            calls.append(request)
            return httpx.Response(status, json=body, headers=headers)
        client = groq.Groq(api_key="test", max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        monkeypatch.setattr(llm, "get_client", lambda: client)
        return calls

    monkeypatch.setattr(llm.call_llm.retry, "sleep", lambda seconds: None)
    return install


def error(status, message="boom", **headers):
    return status, {"error": {"message": message}}, {k.replace("_", "-"): v for k, v in headers.items()}


def success(text):
    return 200, {"id": "1", "object": "chat.completion", "created": 1, "model": "m",
                 "choices": [{"index": 0, "finish_reason": "stop",
                              "message": {"role": "assistant", "content": text}}]}, {}


@pytest.mark.parametrize("reply, expected, attempts", [
    (error(503), llm.LLMUnavailableError, 3),
    (error(401), llm.LLMConfigError, 1),
    (error(404, "model_not_found"), llm.LLMConfigError, 1),
    (error(413, "Request too large"), llm.LLMConfigError, 1),
    (error(429, "Limit 8000 tokens per minute (TPM)", retry_after="40"), llm.LLMRateLimitedError, 1),
    (error(429, "Limit 8000 tokens per minute (TPM)", retry_after="2"), llm.LLMRateLimitedError, 3),
    (error(429, "Limit 100 requests per day (RPD)", retry_after="2"), llm.QuotaExceededError, 1),
    (success("  "), llm.LLMUnavailableError, 3),
])
def test_errors_are_mapped_and_only_transient_ones_retried(groq_replies, reply, expected, attempts):
    calls = groq_replies(reply)
    with pytest.raises(expected) as caught:
        llm.call_llm("hi")
    assert type(caught.value) is expected
    assert len(calls) == attempts


def test_recovers_after_a_transient_failure(groq_replies):
    calls = groq_replies(error(503), success("hello"))
    assert llm.call_llm("hi") == "hello"
    assert len(calls) == 2


def model_list(*ids):
    return 200, {"object": "list", "data": [
        {"id": i, "object": "model", "created": 1, "owned_by": "x"} for i in ids]}, {}


def test_check_models_passes_when_both_are_listed(groq_replies):
    groq_replies(model_list(llm.LLM_MODEL, llm.CRITIC_MODEL))
    assert llm.check_models() == []


def test_check_models_names_the_retired_model(groq_replies):
    groq_replies(model_list(llm.LLM_MODEL))
    assert llm.check_models() == [{"model": llm.CRITIC_MODEL, "code": "llm_misconfigured"}]


def test_check_models_survives_an_outage(groq_replies):
    groq_replies(error(503))
    assert {p["code"] for p in llm.check_models()} == {"llm_unavailable"}
