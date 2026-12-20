"""Turn the full text in data/raw into passages small enough to embed.

The embedding model reads 256 tokens and silently ignores the rest, so every
passage is measured with the model's own tokenizer and kept below that.
"""

import glob
import json
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(_ROOT, "data", "raw")
OUT_DIR = os.path.join(_ROOT, "data", "processed")

# 200 leaves room for the paper title, which is embedded with each passage
MAX_TOKENS = 200
OVERLAP_TOKENS = 40


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")


def count_tokens(text):
    return len(_tokenizer().encode(text, add_special_tokens=False, verbose=False))


# ---------- cleaning ----------

_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_LINE_BREAK_HYPHEN = re.compile(r"([^\W\d_]+)-[ \t]*\n\s*([^\W\d_]+)")


def count_words(texts):
    """How often each word, hyphenated or not, occurs inside a line."""
    counts = Counter()
    for text in texts:
        counts.update(w.lower() for line in text.split("\n") for w in _WORD.findall(line))
    return counts


def clean_text(text, word_counts):
    """Undo PDF artefacts: ligatures, the arXiv stamp, and words split across
    lines. "aug-\\nmented" becomes "augmented", but "fine-\\ntuning" keeps its
    hyphen if that is how the papers usually write it."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"arXiv:\d{4}\.\d{4,5}(v\d+)?\s*\[[\w.-]+\]\s*\d{1,2} \w{3} \d{4}", " ", text)

    def join(match):
        left, right = match.groups()
        hyphenated = f"{left}-{right}"
        joined = left + right
        keep = word_counts[hyphenated.lower()] > word_counts[joined.lower()]
        return hyphenated if keep else joined

    return re.sub(r"\s+", " ", _LINE_BREAK_HYPHEN.sub(join, text)).strip()


_INTRODUCTION = re.compile(r"\b(?:1|I)\.?\s+I\s?NTRODUCTION\b", re.IGNORECASE)
_ABSTRACT = re.compile(r"\bAbstract\b", re.IGNORECASE)


def strip_front_matter(text):
    """Drop the title page. Its useful part, the abstract, is indexed from the
    arXiv record instead, where it has no author names or emails mixed in."""
    start = _INTRODUCTION.search(text[:10_000]) or _ABSTRACT.search(text[:10_000])
    return text[start.end():].strip() if start else text


# ---------- splitting ----------

def split_passages(text, max_tokens=MAX_TOKENS, overlap_tokens=OVERLAP_TOKENS, count=count_tokens):
    """Pack whole sentences into passages of at most max_tokens. The last
    sentences of a passage are repeated at the start of the next one, so a
    point made across a boundary stays readable in at least one of them."""
    pieces = []
    for sentence in re.split(r"(?<=[.!?]) +(?=[A-Z])", text):
        if not sentence.strip():
            continue
        size = count(sentence)
        if size <= max_tokens:
            pieces.append((sentence, size))
            continue
        # a "sentence" longer than a passage is usually a table or formula
        words = sentence.split()
        step = max(1, len(words) * max_tokens // size // 2)
        for i in range(0, len(words), step):
            piece = " ".join(words[i:i + step])
            pieces.append((piece, count(piece)))

    passages, current, total = [], [], 0
    for piece, size in pieces:
        if current and total + size > max_tokens:
            passages.append(" ".join(p for p, _ in current))
            while current and (total > overlap_tokens or total + size > max_tokens):
                total -= current.pop(0)[1]
        current.append((piece, size))
        total += size
    if current:
        passages.append(" ".join(p for p, _ in current))
    return passages


# ---------- filtering ----------

# Prose that cites papers is worth keeping, so in-text citations such as
# "(Lewis et al., 2020)" and "[3, 4]" are removed before counting.
_IN_TEXT_CITATION = re.compile(
    r"\bet al\.?,?\s*\(?(?:19|20)\d{2}[a-z]?|\((?:19|20)\d{2}[a-z]?\)(?!\.)"
    r"|(?:\[\d+(?:[,–-]\s*\d+)*\][,\s]*)+(?=[.,;)]|\s*[a-z])")
_REFERENCE_SIGNS = re.compile(
    r"\barXiv\b|\bdoi\b|\bpp\.|\bpages \d|\bIn:? Proc|\bProceedings\b|\bIn Advances\b|\bTransactions on\b"
    r"|\bJournal of\b|\bInternational Conference\b|\bCoRR\b|\bet al\."
    r"|[,.(]\s*(?:19|20)\d{2}[a-z]?\)?\.|\[\d+\]\s+[A-Z]"                          # "2021." and "[12] Smith"
    r"|\b[A-Z]\.,? (?:and|&) |\b[A-Z][a-z]+, [A-Z]\.|\b[A-Z][a-z]+ [A-Z]\.,")      # author initials


def looks_like_junk(passage):
    """Return why a passage is worthless for answering questions, or ''."""
    words = passage.split()
    if len(words) < 15:
        return "too short"
    letters = sum(c.isalpha() for c in passage)
    if letters / len(passage) < 0.6:
        return "table or figure"
    signs = len(_REFERENCE_SIGNS.findall(_IN_TEXT_CITATION.sub(" ", passage)))
    if signs >= 4 and signs / len(words) >= 0.045:
        return "reference list"
    return ""


def build_passages(paper, word_counts, **split_options):
    """All passages for one paper, abstract first. Returns (kept, dropped)."""
    body = strip_front_matter(clean_text(paper["full_text"] or "", word_counts))
    abstract = " ".join(paper["summary"].split())
    kept, dropped = split_passages(abstract, **split_options), []
    for passage in split_passages(body, **split_options):
        reason = looks_like_junk(passage)
        if reason:
            dropped.append((reason, passage))
        else:
            kept.append(passage)
    return kept, dropped


def load_raw_papers():
    papers = []
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*.json"))):
        with open(path, encoding="utf-8") as f:
            papers.append((os.path.basename(path), json.load(f)))
    return papers


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    papers = load_raw_papers()
    word_counts = count_words(p["full_text"] or "" for _, p in papers)
    total, reasons = 0, Counter()
    for filename, paper in papers:
        passages, dropped = build_passages(paper, word_counts)
        total += len(passages)
        reasons.update(reason for reason, _ in dropped)
        out = {"id": paper["id"], "title": " ".join(paper["title"].split()), "passages": passages}
        with open(os.path.join(OUT_DIR, filename), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"{len(papers)} papers, {total} passages kept, dropped: {dict(reasons)}")


if __name__ == "__main__":
    main()
