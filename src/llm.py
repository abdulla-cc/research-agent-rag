"""Groq client: one place for model choice, timeouts, retries and error types.

Every failure leaves here as an LLMError subclass that carries the HTTP status,
a stable machine-readable code, and a message that is safe to show to users.
Provider error text is only ever logged: it can contain the Groq organisation ID.
"""

import os
from functools import lru_cache

import groq
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception, stop_after_attempt

from logging_config import logger

load_dotenv()

# Groq retires models regularly, so these are settings rather than constants.
LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")
# The critic uses a different model on purpose. Groq limits tokens per minute
# per model, and generate + critique on one model would exceed the free tier.
CRITIC_MODEL = os.environ.get("LLM_CRITIC_MODEL", "openai/gpt-oss-120b")

REQUEST_TIMEOUT = 25        # seconds, per attempt
MAX_ATTEMPTS = 3
MAX_RETRY_WAIT = 10         # never hold a request open longer than this to retry


class LLMError(Exception):
    status = 503
    code = "llm_unavailable"
    user_message = "The language model is temporarily unavailable. Try again in a moment."

    def __init__(self, message="", retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


class LLMUnavailableError(LLMError):
    """Timeouts, connection failures and provider 5xx. Worth retrying."""


class LLMRateLimitedError(LLMError):
    """Per-minute limit. Clears by itself within a minute."""
    status = 429
    code = "llm_rate_limited"
    user_message = "The language model is at its per-minute limit. Try again in about a minute."


class QuotaExceededError(LLMError):
    """Daily limit. Retrying soon will not help."""
    status = 429
    code = "quota_exhausted"
    user_message = "Today's free language model quota is used up. It resets within 24 hours."


class LLMConfigError(LLMError):
    """Bad key, retired model or rejected request. Only the operator can fix it."""
    code = "llm_misconfigured"
    user_message = ("The language model is not set up correctly on this server. "
                    "Trying again will not help until the site owner fixes it.")


@lru_cache(maxsize=1)
def get_client():
    # tenacity owns retries; leaving the SDK's own on would multiply attempts
    return groq.Groq(api_key=os.environ.get("GROQ_API_KEY", ""),
                     timeout=REQUEST_TIMEOUT, max_retries=0)


def _retry_after(exc):
    try:
        return float(exc.response.headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def translate_error(exc):
    """Map a Groq SDK exception to one of ours."""
    msg = str(exc)
    if isinstance(exc, (groq.APIConnectionError, groq.InternalServerError)):
        return LLMUnavailableError(msg)
    if isinstance(exc, groq.RateLimitError):
        daily = "per day" in msg or "(TPD)" in msg or "(RPD)" in msg
        kind = QuotaExceededError if daily else LLMRateLimitedError
        return kind(msg, retry_after=_retry_after(exc))
    if isinstance(exc, groq.GroqError):     # other 4xx: key, model, request size
        return LLMConfigError(msg)
    return LLMUnavailableError(msg)


def _should_retry(exc):
    if isinstance(exc, LLMUnavailableError):
        return True
    return (isinstance(exc, LLMRateLimitedError)
            and exc.retry_after is not None and exc.retry_after <= MAX_RETRY_WAIT)


def _wait(state):
    exc = state.outcome.exception()
    if getattr(exc, "retry_after", None):
        return exc.retry_after
    return min(2 ** state.attempt_number, MAX_RETRY_WAIT)


@retry(retry=retry_if_exception(_should_retry), stop=stop_after_attempt(MAX_ATTEMPTS),
       wait=_wait, reraise=True)
def call_llm(prompt, model=None, max_tokens=1500):
    """Send one prompt and return the text. Raises only LLMError subclasses."""
    model = model or LLM_MODEL
    options = {"reasoning_effort": "low"} if "gpt-oss" in model else {}
    try:
        response = get_client().chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=max_tokens,
            **options,
        )
    except Exception as exc:
        error = translate_error(exc)
        logger.warning(f"LLM {error.code} from {model}: {str(exc)[:300]}")
        raise error from exc
    text = response.choices[0].message.content
    if not text or not text.strip():
        raise LLMUnavailableError("The model returned an empty response.")
    return text


def check_models():
    """Return the configured models that cannot be used right now (empty = good)."""
    wanted = list(dict.fromkeys([LLM_MODEL, CRITIC_MODEL]))
    # list, not retrieve: the SDK escapes the slash in "openai/..." and gets a 404
    try:
        available = {m.id for m in get_client().models.list(timeout=5).data}
        problems = [{"model": m, "code": LLMConfigError.code} for m in wanted if m not in available]
    except Exception as exc:
        error = translate_error(exc)
        logger.error(f"Model check failed ({error.code}): {str(exc)[:300]}")
        return [{"model": m, "code": error.code} for m in wanted]
    for problem in problems:
        logger.error(f"Model {problem['model']} is not available to this Groq key.")
    return problems
