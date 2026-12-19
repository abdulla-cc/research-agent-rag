# Research Agent — RAG over arXiv papers

A retrieval-augmented generation (RAG) system that answers questions about a corpus of arXiv papers on RAG itself, returning cited answers grounded in the source papers. Built end-to-end: data pipeline, retrieval, LLM generation, an *agentic* layer, a production API, a web frontend, unit tests, and cloud deployment.

**Live demo:** https://research-agent-rag-ko8d.onrender.com

## What it does

Ask a natural-language question → the system embeds it, retrieves the most relevant chunks from a vector database of ~900 paper chunks, and uses an LLM to generate an answer grounded *only* in those chunks, with inline `[Source N]` citations.

It offers two pipelines:
- **`/ask`** — fast single-shot RAG (retrieve once, answer)
- **`/ask-agent`** — agentic RAG that decomposes the question, retrieves per sub-question, generates an answer, and runs a critic pass to check the answer against its sources

In the web frontend these are the **Quick** and **Deep** modes. The answer sits beside its evidence: clicking a citation opens the passage and highlights the sentence closest to the claim, with a link to the paper on arXiv. Deep mode also shows the sub-questions it searched for and the critic's verdict.

## What it can do

- Answer conceptual questions about retrieval-augmented generation, grounded in a curated corpus of ~60 arXiv papers (~900 chunks)
- Cite the specific sources each claim is drawn from, so answers are traceable
- Break complex, multi-part questions into sub-questions for better retrieval coverage (agentic mode)
- Flag when its own answer contains claims not supported by the retrieved sources (critic mode)
- Degrade gracefully under failure: retries transient errors, says what went wrong and when to retry, and keeps the answer if the checking step fails or returns malformed output

## What it can't do (current limitations)

- **Only knows its corpus.** It can only answer from the ~60 ingested papers on RAG. Ask about an unrelated topic and it will correctly say the sources don't cover it — it is not a general-purpose chatbot.
- **Retrieval quality varies with question specificity.** Broad questions ("what is RAG?") tend to match paper titles rather than explanatory passages; specific questions retrieve much better content. This is inherent to semantic search, not a bug.
- **Answer quality is bounded by the LLM.** The demo runs on free-tier open-weight models (gpt-oss-20b to answer, gpt-oss-120b to check, via Groq).
- **Much of the corpus text is not searchable yet.** Chunks are up to 500 words, but the embedding model only reads the first 256 tokens, so text later in a chunk is stored and never indexed. The title-page filter also drops many abstracts. Answers can therefore miss the best passage and cite a weaker one. Re-chunking is the next planned change.
- **PDF extraction is imperfect.** Some figure/table-heavy papers extract as noisy text; a conservative filter removes most of it, but some noise remains.
- **No conversation memory.** Each question is answered independently — there is no multi-turn context or follow-up awareness.
- **Free-tier hosting constraints.** The service sleeps after ~15 minutes idle (first request after waking takes 30–60s), and the LLM free tier has daily request limits suitable for a demo, not production traffic.
- **Not evaluated with a formal benchmark.** Retrieval-quality claims (e.g. distance improvements after filtering) were measured on representative queries, not a large automated eval set.

## How the core pipeline works

1. **Ingest** — pulls papers from the arXiv API and extracts full text from the PDFs
2. **Chunk** — splits papers into semantic chunks (sentence-boundary aware), then filters out low-value content: reference lists, mangled tables/figures, and title-page headers
3. **Embed & store** — embeds chunks with `all-MiniLM-L6-v2` and stores them in a Chroma vector database
4. **Retrieve** — embeds the question and finds the nearest chunks by cosine distance
5. **Generate** — passes retrieved chunks to the LLM with a grounding prompt that forbids answering beyond the sources

## Agentic pipeline (`/ask-agent`)

Wraps the core pipeline with two extra LLM-powered stages:

- **Query decomposition** — a complex question is broken into focused sub-questions, each retrieved separately for better coverage than a single blurry query
- **Critic / verifier** — after the answer is drafted, a second, larger model checks each claim against the retrieved sources and reports whether the answer is fully supported

Both stages degrade gracefully. Malformed sub-questions fall back to the original question, and a missing or malformed verdict is reported as "not checked" without losing the answer.

## Retrieval-quality engineering

Naive RAG retrieved a lot of junk (author names, emails, bibliography entries) that matched topically but carried no explanatory value. I built a conservative junk filter distinguishing three failure modes (reference lists via citation *density*, tables/figures via low alphabetic ratio, title pages via email detection), tuned to avoid dropping real content. Measured result: on a benchmark query, the top-match distance dropped from 0.71 to 0.44 after filtering.

## Production features

- **Input validation** (pydantic) — malformed requests rejected with 422 before hitting the pipeline
- **Structured logging** — every request logged with timing, to console and a rotating file
- **Retry with exponential backoff** — only failures that can clear up are retried (timeouts, 5xx, short rate limits), never a bad key or a retired model
- **Rate limiting** — a custom per-IP sliding-window limiter caps requests to control cost/abuse, and reads the visitor's address from Render's proxy
- **Graceful error handling** — every failure has a stable `code` and a message that never contains provider details
- **Streaming** — `/ask/stream` reports each pipeline stage as it runs
- **Safe rendering** — model output is turned into DOM nodes, never HTML, so text from a PDF cannot inject markup
- **Tests** — cover chunking, error mapping and retries, citation checks, critic verdicts, the API contract, the rate limiter, and Markdown rendering. None of them call a real LLM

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

If you change the corpus, also run `python src/build_paper_index.py` to refresh the paper details shown in the frontend.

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
