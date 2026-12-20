"""Agentic RAG pipeline: query decomposition + multi-retrieval + critique.

Wraps the simple pipeline in rag.py with two extra LLM-powered steps:
  1. DECOMPOSE  — break a complex question into focused sub-questions
  2. RETRIEVE   — gather chunks for each sub-question
  3. GENERATE   — write a cited answer from the combined evidence
  4. CRITIQUE   — check the answer against the sources for unsupported claims
"""

import json
import re
from itertools import zip_longest

from llm import CRITIC_MODEL, LLMError, call_llm
from rag import (TOP_K, build_prompt, describe_sources, final_result, fit_to_budget,
                 format_sources, normalise_citations, nothing_found, retrieve)

MAX_SUB_QUESTIONS = 3


# ---------- stage 1: decompose ----------

def decompose_question(question):
    """Ask the LLM to break a question into 1-3 focused sub-questions.
    Falls back to [question] if the question is simple or parsing fails."""
    prompt = f"""Break the following question into 1 to {MAX_SUB_QUESTIONS} focused sub-questions that,
answered together, would fully address it. If the question is already simple and
atomic, return it unchanged as a single item.

Return ONLY a JSON array of strings, nothing else. Example: ["sub q 1", "sub q 2"]

QUESTION: {question}

JSON:"""
    raw = call_llm(prompt, max_tokens=600)      # provider errors bubble up
    # pull the JSON array out of the response (LLMs sometimes add prose)
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    try:
        items = json.loads(match.group(0)) if match else []
    except ValueError:
        items = []
    # the prompt asks for at most 3, but only this code enforces it
    unique = {}
    for item in items:
        if isinstance(item, str) and item.strip():
            unique.setdefault(item.strip().casefold(), item.strip())
    return list(unique.values())[:MAX_SUB_QUESTIONS] or [question]


# ---------- stage 2: retrieve for each sub-question ----------

def multi_retrieve(sub_questions, k=TOP_K):
    """Retrieve chunks for each sub-question, dedup by chunk text.

    Results are interleaved (best hit of each sub-question first), so trimming
    to the context budget never drops a whole sub-question. Each chunk records
    the indexes of the sub-questions that found it."""
    combined = {}
    for rank in zip_longest(*(retrieve(sq, k=k) for sq in sub_questions)):
        for index, chunk in enumerate(rank):
            if chunk is None:
                continue
            entry = combined.setdefault(chunk["text"], {**chunk, "sub_questions": []})
            entry["sub_questions"].append(index)
    return list(combined.values())


# ---------- stage 4: critique ----------

def _unverified(notes):
    return {"supported": None, "notes": notes}


def critique_answer(answer, chunks):
    """Second LLM pass: check the answer's claims against the sources.
    Returns {'supported': True/False/None, 'notes': str}. None means the check
    did not produce a usable verdict. Never raises: a failed check must not
    throw away an answer that has already been written."""
    prompt = f"""You are a fact-checker. Below is an ANSWER and the SOURCES it was
based on. Check whether every claim in the answer is actually supported by the
sources.

Return ONLY a JSON object like:
{{"supported": true/false, "notes": "brief explanation of any unsupported claims, or 'All claims supported.'"}}

SOURCES:
{format_sources(chunks)}

ANSWER:
{answer}

JSON:"""
    try:
        raw = call_llm(prompt, model=CRITIC_MODEL, max_tokens=700)
    except LLMError:
        return _unverified("The checking step could not run.")
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else {}
    except ValueError:
        verdict = {}
    supported = verdict.get("supported")
    if not isinstance(supported, bool):
        return _unverified("The checking step gave no clear verdict.")
    notes = verdict.get("notes")
    if isinstance(notes, list):
        notes = " ".join(str(n) for n in notes)
    return {"supported": supported, "notes": notes if isinstance(notes, str) else ""}


# ---------- the full agentic pipeline ----------

def run_agent(question, k=TOP_K):
    """Full agentic flow as a stream of events:
    decompose -> multi-retrieve -> generate -> critique."""
    yield {"type": "stage", "stage": "decompose"}
    sub_questions = decompose_question(question)
    yield {"type": "sub_questions", "sub_questions": sub_questions}

    yield {"type": "stage", "stage": "retrieve"}
    chunks = fit_to_budget(multi_retrieve(sub_questions, k=k))
    sources = describe_sources(chunks)
    yield {"type": "sources", "sources": sources}
    if not chunks:
        yield {"type": "result", **nothing_found(question), "sub_questions": sub_questions,
               "verification": _unverified("There was no answer to check.")}
        return

    yield {"type": "stage", "stage": "generate"}
    answer, cited, invalid = normalise_citations(
        call_llm(build_prompt(question, chunks)), len(chunks))
    result = {"query": question, "sub_questions": sub_questions, "answer": answer,
              "sources": sources, "cited": cited, "invalid_citations": invalid}
    yield {"type": "answer", **result}

    yield {"type": "stage", "stage": "critique"}
    verification = critique_answer(answer, chunks)
    if invalid and verification["supported"]:
        # the model cited a source that was never retrieved
        verification = {"supported": False,
                        "notes": "The answer cites a source that does not exist."}
    yield {"type": "result", **result, "verification": verification}


def answer_question_agentic(question, k=TOP_K):
    return final_result(run_agent(question, k))


# quick terminal test: python src/agent.py your question here
if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Compare fixed and semantic chunking for retrieval quality."
    result = answer_question_agentic(q)
    print(f"\nQ: {result['query']}\n")
    print("Sub-questions:")
    for sq in result["sub_questions"]:
        print(f"  - {sq}")
    print(f"\nAnswer:\n{result['answer']}\n")
    print(f"Verification: supported={result['verification']['supported']}")
    print(f"  {result['verification']['notes']}")
    print(f"\nSources: {len(result['sources'])}")
