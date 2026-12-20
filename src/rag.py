"""Retrieval, prompting and the single-shot RAG pipeline.

Pipelines are generators of events so the API can stream real progress. The
last event is always {"type": "result", ...} holding the full response.
"""

import atexit
import json
import os
import re
import shutil
import tempfile
from functools import lru_cache

from llm import call_llm

# anchor paths to the project root (parent of this src/ folder) so
# the code works no matter which directory you launch it from
_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
DB_DIR = os.path.join(_PROJECT_ROOT, "data", "chroma")
PAPERS_FILE = os.path.join(_PROJECT_ROOT, "data", "papers.json")
COLLECTION_NAME = "papers"
EMBED_MODEL = "all-MiniLM-L6-v2"
# Both chosen with eval/evaluate.py, on its tuning questions only
TOP_K = 12
MAX_DISTANCE = 0.70     # cosine distance; unrelated questions mostly start at 0.75
# Prompt + answer must fit the provider's tokens-per-minute limit (8,000 on
# Groq's free tier), so the passages get a share of it rather than all of it.
MAX_CONTEXT_TOKENS = int(os.environ.get("MAX_CONTEXT_TOKENS", "5000"))


# Heavy resources load on first use and stay loaded. The API warms them at
# startup; importing this module stays cheap, which keeps the tests fast.
@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def get_collection():
    """Open a private copy of the index. Chroma writes to its files even when
    it only answers queries, which would change the copy tracked in git."""
    import chromadb
    if not os.path.isdir(DB_DIR):
        raise FileNotFoundError(f"No index in {DB_DIR}. Build it with src/embed_chunks.py.")
    folder = tempfile.mkdtemp(prefix="research-agent-index-")
    shutil.copytree(DB_DIR, folder, dirs_exist_ok=True)
    client = chromadb.PersistentClient(path=folder)

    def clean_up():
        client.close()      # Windows cannot delete files that are still open
        shutil.rmtree(folder, ignore_errors=True)

    atexit.register(clean_up)
    return client.get_collection(COLLECTION_NAME)


@lru_cache(maxsize=1)
def get_papers():
    """Paper details keyed by arXiv entry URL, built by build_paper_index.py."""
    with open(PAPERS_FILE, encoding="utf-8") as f:
        return {p["id"]: p for p in json.load(f)}


def search(query, k=TOP_K):
    """Embed the query and return the k nearest chunks, however far they are."""
    query_embedding = get_embedder().encode([query]).tolist()
    results = get_collection().query(query_embeddings=query_embedding, n_results=k)
    return [
        {"text": text, "title": meta["title"], "paper_id": meta["paper_id"], "distance": distance}
        for text, meta, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0])
    ]


def retrieve(query, k=TOP_K):
    """The k nearest chunks that are close enough to be about the question.
    Empty when the papers don't cover it."""
    return [c for c in search(query, k) if c["distance"] <= MAX_DISTANCE]


def fit_to_budget(chunks, max_tokens=None):
    """Keep chunks in order until the context budget is spent (always at least one).
    Four characters per token is a close enough estimate for English text."""
    budget = (max_tokens or MAX_CONTEXT_TOKENS) * 4
    kept = []
    for chunk in chunks:
        budget -= len(chunk["text"]) + len(chunk["title"])
        if kept and budget < 0:
            break
        kept.append(chunk)
    return kept


def format_sources(chunks):
    return "\n\n".join(
        f"[Source {i}] (from: {c['title']})\n{c['text']}" for i, c in enumerate(chunks, 1))


def build_prompt(query, chunks):
    """Assemble the retrieved chunks into a grounded prompt."""
    # The rules come after the sources: placed before thousands of tokens of
    # passages, the citation rule was sometimes forgotten entirely.
    return f"""You are a research assistant. Answer the question at the end using ONLY these sources.

SOURCES:
{format_sources(chunks)}

RULES:
- If the sources don't contain enough information to answer, say so honestly rather than guessing.
- End every sentence, list item and table row that states a fact with its source, like this: "Larger chunks add noise [Source 2]." To cite two sources write [Source 1] [Source 2]. An answer without [Source N] citations is wrong.
- Write Markdown, under 300 words, in short paragraphs or lists. Use one table only if the question asks for a comparison, with at most three columns.

QUESTION: {query}

ANSWER:"""


_CITATION = re.compile(r"[\[【]\s*Sources?\s*([^\]】]*\d)\s*[\]】]", re.IGNORECASE)


def normalise_citations(answer, source_count):
    """Rewrite citation variants ("[Sources 1, 2]") to "[Source 1] [Source 2]".
    Returns (answer, cited numbers, numbers that match no source)."""
    found = []

    def rewrite(match):
        numbers = [int(n) for n in re.findall(r"\d+", match.group(1))]
        found.extend(numbers)
        return " ".join(f"[Source {n}]" for n in numbers)

    answer = _CITATION.sub(rewrite, answer)
    unique = sorted(set(found))
    return (answer,
            [n for n in unique if 1 <= n <= source_count],
            [n for n in unique if not 1 <= n <= source_count])


def describe_sources(chunks):
    """Public view of the chunks, numbered to match [Source N] in the answer."""
    sources = []
    for n, chunk in enumerate(chunks, 1):
        paper = get_papers().get(chunk["paper_id"], {})
        arxiv_id = chunk["paper_id"].split("/abs/")[-1]
        sources.append({
            "number": n,
            "title": chunk["title"],
            "authors": paper.get("authors", []),
            "year": paper.get("year"),
            "arxiv_id": arxiv_id,
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "passage": chunk["text"],
            "distance": chunk["distance"],
            "sub_questions": chunk.get("sub_questions", []),
        })
    return sources


NOTHING_FOUND = ("None of the papers has a passage close enough to this question to answer from. "
                 "Try other words, or ask about retrieval-augmented generation.")


def nothing_found(query):
    """The result when no passage is relevant. The LLM is not asked, because
    without sources it could only make something up."""
    return {"query": query, "answer": NOTHING_FOUND, "sources": [],
            "cited": [], "invalid_citations": []}


def run_pipeline(query, k=TOP_K):
    """Single-shot RAG as a stream of events: retrieve -> generate."""
    yield {"type": "stage", "stage": "retrieve"}
    chunks = fit_to_budget(retrieve(query, k))
    sources = describe_sources(chunks)
    yield {"type": "sources", "sources": sources}
    if not chunks:
        yield {"type": "result", **nothing_found(query)}
        return

    yield {"type": "stage", "stage": "generate"}
    answer, cited, invalid = normalise_citations(
        call_llm(build_prompt(query, chunks)), len(chunks))
    yield {"type": "result", "query": query, "answer": answer, "sources": sources,
           "cited": cited, "invalid_citations": invalid}


def final_result(events):
    """Run a pipeline to the end and return only its result."""
    result = None
    for event in events:
        result = event
    return {key: value for key, value in result.items() if key != "type"}


def answer_question(query, k=TOP_K):
    return final_result(run_pipeline(query, k))


# lets you test it from the terminal: python src/rag.py your question
if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What are the main challenges in retrieval augmented generation?"
    result = answer_question(q)
    print(f"\nQ: {result['query']}\n\n{result['answer']}\n\n--- Sources used ---")
    for s in result["sources"]:
        print(f"  [{s['number']}] ({s['distance']:.3f}) {s['title'][:70]}")
