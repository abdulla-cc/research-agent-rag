import json
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from agent import run_agent
from llm import LLMError, check_models
from logging_config import logger
from rag import final_result, get_collection, get_embedder, get_papers, run_pipeline


@asynccontextmanager
async def lifespan(app):
    """Load the model and index before taking traffic, and report a bad LLM
    setup in the logs right away instead of on the first question."""
    get_embedder()
    get_collection()
    get_papers()
    readiness()
    yield


app = FastAPI(
    title="Research Agent RAG API",
    description="Ask questions about a corpus of arXiv papers on RAG.",
    version="0.2.0",
    lifespan=lifespan,
)


# --- simple in-memory rate limiter (sliding window) ---
# for each client IP, we keep a queue of recent request timestamps.
# a request is allowed only if fewer than LIMIT requests happened in
# the last WINDOW seconds. State is per process.
RATE_LIMIT = 10          # max requests
RATE_WINDOW = 60         # per this many seconds
MAX_TRACKED_IPS = 1000   # sweep expired entries once we track more than this
_request_log = defaultdict(deque)  # ip -> deque of timestamps
_rate_lock = threading.Lock()      # sync endpoints run in a thread pool

# Behind a proxy every request comes from the proxy's address. Only trust a
# header the proxy itself overwrites: the left side of X-Forwarded-For is
# whatever the client sent. Render fronts services with Cloudflare, which sets
# CF-Connecting-IP. Elsewhere, set CLIENT_IP_HEADER or fall back to the socket.
CLIENT_IP_HEADER = os.environ.get(
    "CLIENT_IP_HEADER", "cf-connecting-ip" if os.environ.get("RENDER") else "")


def client_ip(request: Request):
    forwarded = request.headers.get(CLIENT_IP_HEADER) if CLIENT_IP_HEADER else None
    return forwarded or (request.client.host if request.client else "unknown")


def check_rate_limit(ip: str):
    """Return True if allowed, False if the client is over the limit."""
    now = time.time()
    cutoff = now - RATE_WINDOW
    with _rate_lock:
        if len(_request_log) > MAX_TRACKED_IPS:
            for key in [k for k, q in _request_log.items() if not q or q[-1] <= cutoff]:
                del _request_log[key]
        q = _request_log[ip]
        # drop timestamps older than the window
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            return False
        q.append(now)
        return True


# --- errors: every failure has a status, a stable code and a safe message ---

class TooManyRequestsError(Exception):
    status = 429
    code = "too_many_requests"
    user_message = f"You can ask {RATE_LIMIT} questions per minute. Wait a moment, then ask again."
    retry_after = None


def describe_error(exc):
    """Return (status, body). Unknown errors never expose their own text."""
    if isinstance(exc, (LLMError, TooManyRequestsError)):
        body = {"detail": exc.user_message, "code": exc.code}
        if exc.retry_after:
            body["retry_after"] = round(exc.retry_after)
        return exc.status, body
    return 500, {"detail": "Something failed on the server. The error has been logged.",
                 "code": "internal_error"}


@app.exception_handler(LLMError)
@app.exception_handler(TooManyRequestsError)
def handle_known_error(request: Request, exc: Exception):
    status, body = describe_error(exc)
    headers = {"Retry-After": str(body["retry_after"])} if "retry_after" in body else None
    return JSONResponse(body, status_code=status, headers=headers)


@app.exception_handler(Exception)
def handle_unknown_error(request: Request, exc: Exception):
    status, body = describe_error(exc)
    return JSONResponse(body, status_code=status)


# --- request and response models ---

class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(..., min_length=3, max_length=500,
                          description="The question to ask the research assistant.")


class StreamRequest(AskRequest):
    mode: Literal["quick", "deep"] = "quick"


class Source(BaseModel):
    number: int = Field(description="Matches [Source N] in the answer.")
    title: str
    authors: list[str]
    year: int | None
    arxiv_id: str
    url: str
    passage: str
    distance: float
    sub_questions: list[int] = Field(description="Indexes of the sub-questions that found it.")


class AskResponse(BaseModel):
    query: str
    answer: str
    sources: list[Source]
    cited: list[int] = Field(description="Source numbers the answer cites.")
    invalid_citations: list[int] = Field(description="Cited numbers that match no source.")


class Verification(BaseModel):
    supported: bool | None
    notes: str


class AgentResponse(AskResponse):
    sub_questions: list[str]
    verification: Verification


# --- pages and status ---

_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class RevalidatedStaticFiles(StaticFiles):
    """Make browsers check for a newer file, so a deploy never mixes versions."""
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", RevalidatedStaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def home():
    """Serve the web frontend."""
    return FileResponse(os.path.join(_STATIC_DIR, "index.html"),
                        headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health():
    """Liveness: the process is up. Does not say whether questions will work."""
    return {"status": "ok"}


READY_CACHE_SECONDS = 60
_ready_cache = {"at": 0.0, "problems": []}


def readiness():
    """Model problems, re-checked at most once a minute."""
    if time.time() - _ready_cache["at"] > READY_CACHE_SECONDS:
        _ready_cache["at"] = time.time()    # set first, so callers don't pile up
        _ready_cache["problems"] = check_models()
    return _ready_cache["problems"]


@app.get("/ready")
def ready():
    """Readiness: can this service answer questions right now?"""
    problems = readiness()
    return JSONResponse({"status": "unavailable" if problems else "ready", "problems": problems},
                        status_code=503 if problems else 200)


@app.get("/papers")
def papers():
    """Every paper in the corpus."""
    return [{"title": p["title"], "authors": p["authors"], "year": p["year"],
             "url": "https://arxiv.org/abs/" + p["id"].split("/abs/")[-1]}
            for p in get_papers().values()]


# --- questions ---

def logged(label, question, events):
    """Pass pipeline events through, logging the outcome and how long it took."""
    start = time.time()
    logger.info(f"{label} received: {question!r}")
    try:
        yield from events
        logger.info(f"{label} ok in {time.time() - start:.2f}s")
    except LLMError as e:
        logger.warning(f"{label} {e.code} in {time.time() - start:.2f}s")
        raise
    except Exception:
        logger.exception(f"{label} failed in {time.time() - start:.2f}s")
        raise


def enforce_rate_limit(request: Request):
    ip = client_ip(request)
    if not check_rate_limit(ip):
        logger.warning(f"RATE LIMITED: {ip}")
        raise TooManyRequestsError()


@app.post("/ask", response_model=AskResponse)
def ask(request: Request, body: AskRequest):
    """Take a question, run the full RAG pipeline, return a cited answer.
    Rate limited to RATE_LIMIT requests per RATE_WINDOW seconds per IP."""
    enforce_rate_limit(request)
    return final_result(logged("ASK", body.question, run_pipeline(body.question)))


@app.post("/ask-agent", response_model=AgentResponse)
def ask_agent(request: Request, body: AskRequest):
    """Agentic RAG: decomposes the question, retrieves per sub-question,
    generates a cited answer, and critiques it against the sources.
    Rate limited per IP (shares the app-wide limiter)."""
    enforce_rate_limit(request)
    return final_result(logged("ASK-AGENT", body.question, run_agent(body.question)))


@app.post("/ask/stream")
def ask_stream(request: Request, body: StreamRequest):
    """Same pipelines as /ask (quick) and /ask-agent (deep), streamed as one
    JSON object per line while each stage runs. The last line is a "result" or
    an "error": the HTTP status is already sent by the time a stage can fail."""
    enforce_rate_limit(request)
    pipeline = run_agent if body.mode == "deep" else run_pipeline

    def lines():
        try:
            for event in logged(f"STREAM {body.mode}", body.question, pipeline(body.question)):
                yield json.dumps(event) + "\n"
        except Exception as exc:
            status, error = describe_error(exc)
            yield json.dumps({"type": "error", "status": status, **error}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
