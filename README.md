# Research Agent — RAG over arXiv papers

A retrieval-augmented generation (RAG) system that answers questions about a corpus of arXiv papers on RAG itself, returning cited answers grounded in the source papers. Built end-to-end: data pipeline, retrieval, LLM generation, an *agentic* layer, a production API, a web frontend, unit tests, and cloud deployment.

**Live demo:** https://research-agent-rag-ko8d.onrender.com

## What it does

Ask a natural-language question → the system embeds it, retrieves the most relevant passages from a vector database of ~3,800 passages, and uses an LLM to generate an answer grounded *only* in those passages, with inline `[Source N]` citations.

It offers two pipelines:
- **`/ask`** — fast single-shot RAG (retrieve once, answer)
- **`/ask-agent`** — agentic RAG that decomposes the question, retrieves per sub-question, generates an answer, and runs a critic pass to check the answer against its sources

In the web frontend these are the **Quick** and **Deep** modes. The answer sits beside its evidence: clicking a citation opens the passage and highlights the sentence closest to the claim, with a link to the paper on arXiv. Deep mode also shows the sub-questions it searched for and the critic's verdict.

## What it can do

- Answer conceptual questions about retrieval-augmented generation, grounded in a curated corpus of 60 arXiv papers (~3,800 passages)
- Cite the specific sources each claim is drawn from, so answers are traceable
- Break complex, multi-part questions into sub-questions for better retrieval coverage (agentic mode)
- Flag when its own answer contains claims not supported by the retrieved sources (critic mode)
- Degrade gracefully under failure: retries transient errors, says what went wrong and when to retry, and keeps the answer if the checking step fails or returns malformed output

## What it can't do (current limitations)

- **Only knows its corpus.** It can only answer from its 60 papers, most of them on RAG. If no passage is close enough to the question, it says so without asking the LLM. It is not a general-purpose chatbot.
- **Answer quality is bounded by the LLM.** The demo runs on free-tier open-weight models (gpt-oss-20b to answer, gpt-oss-120b to check, via Groq).
- **PDF extraction is imperfect.** Some figure/table-heavy papers extract as noisy text; a filter removes most of it, but some words stay glued together and some noise remains.
- **No conversation memory.** Each question is answered independently — there is no multi-turn context or follow-up awareness.
- **Free-tier hosting constraints.** The service sleeps after ~15 minutes idle (first request after waking takes 30–60s), and the LLM free tier has daily request limits suitable for a demo, not production traffic.
- **The benchmark is small and covers retrieval only.** It has 54 questions, and answer quality is not scored automatically.
- **No page numbers.** The text was extracted without page boundaries, so a citation shows the passage but not its page.

## How the core pipeline works

1. **Ingest** — pulls papers from the arXiv API and extracts full text from the PDFs
2. **Chunk** — repairs PDF text, then packs whole sentences into passages of about 200 tokens with some overlap. The abstract comes from the arXiv record, and reference lists, number tables and title pages are dropped
3. **Embed & store** — embeds each passage together with its paper's title, using `all-MiniLM-L6-v2`, and stores it in Chroma
4. **Retrieve** — embeds the question, takes the 12 nearest passages by cosine distance, and drops any beyond a relevance cutoff
5. **Generate** — passes those passages to the LLM with a grounding prompt that forbids answering beyond the sources

## Agentic pipeline (`/ask-agent`)

Wraps the core pipeline with two extra LLM-powered stages:

- **Query decomposition** — a complex question is broken into focused sub-questions, each retrieved separately for better coverage than a single blurry query
- **Critic / verifier** — after the answer is drafted, a second, larger model checks each claim against the retrieved sources and reports whether the answer is fully supported

Both stages degrade gracefully. Malformed sub-questions fall back to the original question, and a missing or malformed verdict is reported as "not checked" without losing the answer.

## Retrieval quality

[`eval/questions.json`](eval/questions.json) holds 54 questions about 52 of the papers. Each is tied to a phrase copied from the paper that answers it, so a score does not depend on how the text is chunked. `python eval/evaluate.py` checks whether that phrase is in the passages sent to the LLM.

The first index used chunks of up to 500 words. The embedding model reads 256 tokens and silently ignores the rest, so two thirds of the text was stored but never searchable. The current index was tuned on one half of the questions and scored on the other:

| | Before | After |
|---|---|---|
| Answer reaches the LLM, tuning half (26) | 46% | 88% |
| **Answer reaches the LLM, held-back half (26)** | **50%** | **88%** |
| Right paper found, held-back half | 85% | 96% |
| Off-topic questions stopped before the LLM (12) | 0 | 9 |

What made the difference, and what didn't:

- **Passages that fit the model.** They are measured with the model's own tokenizer, and the index build fails if one is too long. 200 tokens scored better than 120.
- **Embedding the title with each passage** raised the tuning score from 73% to 88% at about the same prompt size.
- **A filter that knows prose from bibliographies.** Counting every citation also threw away related-work paragraphs, so in-text citations are ignored before a passage is judged to be a reference list.
- **Keyword search (BM25) was tried and left out.** Combined with the embeddings it ranked answers higher, but put at most one more tuning answer in front of the LLM.

Two of the 54 questions are answers the old index got wrong. One is fixed. "How does Ragas measure faithfulness?" still misses its passage, and the answer describes a baseline from the Ragas paper instead of its method. The three off-topic questions that get through are about computing, such as quicksort, where some passage is always loosely related.

## Production features

- **Input validation** (pydantic) — malformed requests rejected with 422 before hitting the pipeline
- **Structured logging** — every request logged with timing, to console and a rotating file
- **Retry with exponential backoff** — only failures that can clear up are retried (timeouts, 5xx, short rate limits), never a bad key or a retired model
- **Rate limiting** — a custom per-IP sliding-window limiter caps requests to control cost/abuse, and reads the visitor's address from Render's proxy
- **Graceful error handling** — every failure has a stable `code` and a message that never contains provider details
- **Streaming** — `/ask/stream` reports each pipeline stage as it runs
- **Read-only index** — the app opens a temporary copy, so running it never changes the index tracked in git
- **Safe rendering** — model output is turned into DOM nodes, never HTML, so text from a PDF cannot inject markup
- **Tests** — cover chunking, building and opening the index, the relevance cutoff, error mapping and retries, citation checks, critic verdicts, the API contract, the rate limiter, and Markdown rendering. None of them call a real LLM

## Stack

FastAPI · Chroma · sentence-transformers · Groq (gpt-oss) · Docker · Render

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web frontend |
| `/ask` | POST | Single-shot RAG: ask a question, get a cited answer |
| `/ask-agent` | POST | Agentic RAG: decomposition + multi-retrieval + critique |
| `/ask/stream` | POST | Either pipeline (`mode`: `quick` or `deep`), streamed as one JSON object per line |
| `/papers` | GET | Every paper in the corpus |
| `/health` | GET | Liveness: the process is up |
| `/ready` | GET | Readiness: 503 if the configured models can't be used |
| `/docs` | GET | Interactive API documentation |

## Running locally

```bash
pip install -r requirements.txt
# set GROQ_API_KEY in a .env file
cd src
uvicorn api:app --reload
```

Then open http://localhost:8000

Optional settings:

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_MODEL` | `openai/gpt-oss-20b` | Writes answers and sub-questions |
| `LLM_CRITIC_MODEL` | `openai/gpt-oss-120b` | Checks answers. Groq limits tokens per model, so using a second one doubles the room |
| `MAX_CONTEXT_TOKENS` | `5000` | Most passage text to send in one prompt |
| `CLIENT_IP_HEADER` | `cf-connecting-ip` on Render | Header holding the visitor's address. Only set one your proxy overwrites |

If you change the corpus, rebuild the index and check that the scores hold:

```bash
python src/chunk_papers.py         # data/raw -> data/processed
python src/embed_chunks.py         # data/processed -> data/chroma (several minutes on a CPU)
python src/build_paper_index.py    # paper details shown in the frontend
python eval/evaluate.py
```

## Running the tests

```bash
python -m pytest tests/ -v
node --test tests/test_markdown.mjs
```

## Running with Docker

```bash
docker build -t research-agent-rag .
docker run --rm -p 8000:7860 --env-file .env research-agent-rag
```
