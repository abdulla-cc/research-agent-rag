"""Chunking rules: passage size, overlap, PDF clean-up and the junk filter.
Pure functions. Word counts stand in for the tokenizer, so no model is loaded."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from chunk_papers import (build_passages, clean_text, count_words, looks_like_junk,
                          split_passages, strip_front_matter)


def count(text):
    return len(text.split())


def sentences(n, words=10):
    return " ".join(f"S{i} " + "word " * (words - 2) + "end." for i in range(n))


def test_no_passage_exceeds_the_limit_and_no_sentence_is_lost():
    text = sentences(40)
    passages = split_passages(text, max_tokens=50, overlap_tokens=10, count=count)
    assert max(map(count, passages)) <= 50
    assert all(any(f"S{i} " in p for p in passages) for i in range(40))


def test_the_last_sentence_is_repeated_in_the_next_passage():
    first, second = split_passages(sentences(8), max_tokens=50, overlap_tokens=10, count=count)
    assert first.split(" S")[-1] == second.split(" S")[0].removeprefix("S")


def test_a_sentence_longer_than_a_passage_is_cut_up():
    passages = split_passages("word " * 500, max_tokens=50, overlap_tokens=10, count=count)
    assert max(map(count, passages)) <= 50
    assert sum(map(count, passages)) >= 500


def test_empty_text_gives_no_passages():
    assert split_passages("", count=count) == []


@pytest.mark.parametrize("raw, clean", [
    ("retrieval is aug-\nmented here", "retrieval is augmented here"),
    ("we use fine-\ntuning here", "we use fine-tuning here"),
    ("an unseen hyphen-\nated word", "an unseen hyphenated word"),
    ("the ﬁnal\nanswer", "the final answer"),
    ("arXiv:2506.06962v3  [cs.CV]  14 Jun 2025 Title", "Title"),
])
def test_clean_text_repairs_pdf_text(raw, clean):
    counts = count_words(["augmented fine-tuning fine-tuning finetuning"])
    assert clean_text(raw, counts) == clean


def test_front_matter_is_dropped_only_when_the_body_can_be_found():
    page = "Title Ann Lee ann@uni.edu Abstract We study X. 1 Introduction Body text."
    assert strip_front_matter(page) == "Body text."
    assert strip_front_matter("No headings at all") == "No headings at all"


REFERENCES = ("[12] Anna Smith and Ben Jones. Dense passage retrieval for open questions. In Proceedings of "
              "the Annual Meeting, pages 10-20, 2021. [13] Carla Lee. Learned sparse retrieval. arXiv preprint, 2019.")
CITING_PROSE = ("Several datasets (Petroni et al., 2021; Thakur et al., 2021; Oh et al., 2024; Su et al., 2024; "
                "Sun et al., 2024) evaluate how well retrieval models follow instructions, yet none of them "
                "covers multilingual search, and earlier systems [3, 4], [7] report the same gap.")
TABLE = "BM25 51.79 13.78 63.35 45.46 38.74 5.87 52.65 51.39 59.72 13.55 " * 3


@pytest.mark.parametrize("passage, reason", [
    (REFERENCES, "reference list"),
    (CITING_PROSE, ""),
    (TABLE, "table or figure"),
    ("Figure 3: Overview.", "too short"),
])
def test_junk_filter(passage, reason):
    assert looks_like_junk(passage) == reason


def test_the_clean_abstract_comes_first():
    paper = {"summary": "We present\n  a method.", "full_text": "Title ann@uni.edu 1 Introduction " + sentences(3)}
    kept, dropped = build_passages(paper, count_words([]), count=count)
    assert kept[0] == "We present a method."
    assert kept[1].startswith("S0") and not dropped
