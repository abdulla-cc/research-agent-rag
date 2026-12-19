"""Pipeline rules: sub-question cap, context budget, citations, critic verdicts."""

import json
import os
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import agent
import rag
from llm import LLMRateLimitedError


def chunk(text, title="T"):
    return {"text": text, "title": title, "distance": 0.5,
            "paper_id": "http://arxiv.org/abs/2506.06962v3"}


def test_sub_questions_are_deduplicated_and_capped():
    reply = json.dumps(["A?", "a? ", "B?", "C?", "D?", "E?"])
    with patch("agent.call_llm", return_value=reply):
        assert agent.decompose_question("q") == ["A?", "B?", "C?"]


def test_multi_retrieve_interleaves_and_tracks_which_question_found_what():
    hits = {"q0": [chunk("a"), chunk("shared")], "q1": [chunk("b"), chunk("shared"), chunk("c")]}
    with patch("agent.retrieve", side_effect=lambda q, k: hits[q]):
        result = agent.multi_retrieve(["q0", "q1"])
    assert [(c["text"], c["sub_questions"]) for c in result] == [
        ("a", [0]), ("b", [1]), ("shared", [0, 1]), ("c", [1])]


def test_context_budget_keeps_best_chunks_and_never_returns_nothing():
    chunks = [chunk("x" * 400) for _ in range(5)]
    assert len(rag.fit_to_budget(chunks, max_tokens=250)) == 2
    assert len(rag.fit_to_budget(chunks, max_tokens=1)) == 1


@pytest.mark.parametrize("raw, text, cited, invalid", [
    ("x [Source 1].", "x [Source 1].", [1], []),
    ("x [Source\u202f2]", "x [Source 2]", [2], []),
    ("x [Sources 1, 2]", "x [Source 1] [Source 2]", [1, 2], []),
    ("x [Source 1, Source 3]", "x [Source 1] [Source 3]", [1, 3], []),
    ("x 【Source 2】", "x [Source 2]", [2], []),
    ("x [Source 99]", "x [Source 99]", [], [99]),
    ("an array[3] and [note]", "an array[3] and [note]", [], []),
])
def test_normalise_citations(raw, text, cited, invalid):
    assert rag.normalise_citations(raw, 3) == (text, cited, invalid)


@pytest.mark.parametrize("reply, supported, notes", [
    ('{"supported": false, "notes": "x"}', False, "x"),
    ('{"supported": "partially", "notes": "x"}', None, None),
    ('{"supported": true, "notes": ["a", "b"]}', True, "a b"),
    ('{"supported": true, "notes": null}', True, ""),
    ('{"supported": tru', None, None),
])
def test_critic_replies_always_become_a_valid_verdict(reply, supported, notes):
    with patch("agent.call_llm", return_value=reply):
        result = agent.critique_answer("answer", [chunk("s")])
    assert result["supported"] is supported
    assert result["notes"] == notes if notes is not None else result["notes"]


def run_agent_with(answer, critic):
    with patch("agent.retrieve", return_value=[chunk("s")]), \
         patch("agent.call_llm", side_effect=['["q"]', answer, critic]):
        return agent.answer_question_agentic("q")


def test_answer_survives_a_failed_critic():
    result = run_agent_with("kept [Source 1]", LLMRateLimitedError("limit"))
    assert result["answer"] == "kept [Source 1]"
    assert result["verification"]["supported"] is None


def test_invented_citation_overrules_a_happy_critic():
    result = run_agent_with("x [Source 9]", '{"supported": true, "notes": ""}')
    assert result["invalid_citations"] == [9]
    assert result["verification"]["supported"] is False
