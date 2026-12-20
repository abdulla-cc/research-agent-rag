"""Score retrieval against eval/questions.json: python eval/evaluate.py

Each question is tied to a phrase copied from the paper that answers it, so the
score does not depend on how the papers are chunked. No LLM is called.

- in prompt: the evidence phrase is inside the passages sent to the model, after
  the relevance cutoff and token budget. This is the number that matters.
- recall@5 / MRR: rank of the first passage that contains the phrase.
"""

import json
import os
import re
import sys
import unicodedata

_HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS_FILE = os.path.join(_HERE, "questions.json")


def normalise(text):
    """Compare letters and digits only: PDF text varies in spaces and hyphens."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


def load_questions():
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        return json.load(f)


def is_hit(chunk, item):
    return (chunk["paper_id"].endswith(item["paper"])
            and normalise(item["evidence"]) in normalise(chunk["text"]))


def score(items, ranked, selected):
    """`ranked` and `selected` hold one list of chunks per question: every
    candidate in order, and the ones that would reach the prompt."""
    ranks = [next((r for r, c in enumerate(chunks, 1) if is_hit(c, item)), None)
             for item, chunks in zip(items, ranked)]
    n = len(items)
    return {
        "n": n,
        "in_prompt": sum(any(is_hit(c, i) for c in cs) for i, cs in zip(items, selected)) / n,
        "right_paper": sum(any(c["paper_id"].endswith(i["paper"]) for c in cs)
                           for i, cs in zip(items, selected)) / n,
        "recall@5": sum(r is not None and r <= 5 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def main():
    sys.path.insert(0, os.path.join(_HERE, "..", "src"))
    import rag

    data = load_questions()
    print(f"{'split':<14} {'n':>3} {'in prompt':>10} {'right paper':>12} {'recall@5':>9} {'MRR':>6}")
    for split in ("tune", "test", "known_failure"):
        items = [q for q in data["questions"] if q["split"] == split]
        ranked = [rag.search(i["question"], 50) for i in items]
        selected = [rag.fit_to_budget(rag.retrieve(i["question"])) for i in items]
        s = score(items, ranked, selected)
        print(f"{split:<14} {s['n']:>3} {s['in_prompt']:>10.0%} {s['right_paper']:>12.0%} "
              f"{s['recall@5']:>9.0%} {s['mrr']:>6.2f}")
    rejected = [not rag.retrieve(q["question"]) for q in data["off_topic"]]
    print(f"off-topic questions that retrieve nothing: {sum(rejected)}/{len(rejected)}")


if __name__ == "__main__":
    main()
