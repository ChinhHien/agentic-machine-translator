"""Resilience primitives for LLM calls: rate limits, timeouts, fallback.

Classification rules
--------------------
* :class:`RateLimitError`   — HTTP 429 / ``rate_limit_exceeded``: retry with
  the provider-supplied wait when parseable (``try again in 47.4s``), else
  exponential backoff (base * 2^n capped at max).
* :class:`TransientError`   — timeouts, connection errors, HTTP 408/409/425 and
  the CDN 5xx codes (520-525, 527, 529): retry with exponential backoff, or with
  the provider's own ``retry_after`` hint when the body carries one.
* :class:`PermanentError`   — 400/401/403/404/422, bad replies, anything a
  different endpoint cannot fix: fail fast, no retry, no fallback.
* :class:`NoBackupError`    — raised once the attempts are spent and there was
  no backup endpoint to switch to: the pipeline's own state, not the
  provider's, and the signal for the chunk layer to stop instead of ask again.

Every retry logs provider/model, HTTP status, attempt, wait seconds and the
reason. Once retries are exhausted the caller may fall back to a backup
endpoint (see :meth:`LLMClient.chat`).
"""

from __future__ import annotations

import os
import random
import re
import threading
import time
from typing import Any

from loguru import logger

from polyglot_lc.config import RetryConfig

# Enable verbose resilience logging via env var
VERBOSE_RESILIENCE = os.getenv("LLM_VERBOSE_RESILIENCE", "0").lower() in {"1", "true", "yes", "on"}

#: HTTP status codes worth retrying (transient server/network trouble).
#: The CDN codes are here because Cloudflare reports a slow origin, not a
#: broken request: its 524 is a 120 s proxy read timeout, and the body says
#: ``"retryable": true, "retry_after": 120``. Classifying it as permanent ended
#: a whole 76-chunk run after a single chunk timed out.
RETRYABLE_STATUS = frozenset(
    {408, 409, 425, 500, 502, 503, 504, 520, 521, 522, 523, 524, 525, 527, 529}
)

#: Ceiling for a provider wait hint, in seconds. A CDN body may legitimately ask
#: for longer than ``max_delay`` (Cloudflare's 524 asks for 120 s, and retrying
#: earlier only gets the same timeout), so the hint is not capped by it — but a
#: nonsense value must not park the run for an hour either.
MAX_HINT_WAIT = 300.0

#: Gateway failures where another primary retry is unlikely to help quickly.
_EARLY_FALLBACK_STATUSES = frozenset({503, 524})
_EARLY_FALLBACK_AFTER = 2


class LLMError(RuntimeError):
    """Base for normalized provider failures (kept for backwards compat)."""


class RateLimitError(LLMError):
    """HTTP 429 / rate_limit_exceeded; ``retry_after`` is seconds when known."""

    def __init__(
        self, message: str, retry_after: float | None = None, status: int | None = None
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.status = status


class TransientError(LLMError):
    """Timeout / connection error / retryable HTTP status.

    ``retry_after`` is the wait the provider itself asked for, when the body
    carries one (a CDN's 5xx says how long its origin needs).
    """

    def __init__(
        self, message: str, status: int | None = None, retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class PermanentError(LLMError):
    """Auth, bad request, malformed reply — retrying cannot fix these."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class NoBackupError(LLMError):
    """The attempts are spent and there is no backup endpoint to switch to.

    The provider did not answer and there is nowhere else to go: asking the
    same endpoint again would be the same question with the same answer. The
    chunk layer reads this as *stop*, not as *wait* — a pipeline with no
    backup fails with the reason instead of spinning on a dead provider for as
    long as the reader keeps the page open.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


#: Starting output-token cap for the Verifier, and the floor its recovery ladder
#: doubles from. Sized for a plain model's answer, NOT for a reasoning one: a
#: reasoning model charges its thinking to the same budget, and a real run's
#: verdicts thought a median of ~4200 tokens — more than this entire cap. The
#: ladder is what recovers those calls. The
#: Translator sets no cap on its first ask and uses its own larger recovery
#: budget (see :mod:`polyglot_lc.agents.translator`).
RAISED_OUTPUT_CAP = 4096


class TruncatedError(LLMError):
    """The provider cut the reply short (``finish_reason == "length"``).

    The draft is real but incomplete: the model stopped at the output-token
    limit, so the tail of the chunk was never translated. This is the one
    failure a *different* endpoint or a bigger budget genuinely can fix — it is
    not a provider fault — so the chunk layer re-runs it with a raised cap
    rather than shipping an untranslated tail.

    ``completion_tokens`` is carried for diagnostics (how close the reply was
    to the limit that cut it), together with the endpoint that served the call
    and how that budget was spent: a reasoning model can burn the whole cap on
    thinking and leave the answer empty, and only the split says so. The partial
    text travels too, because a reply flagged ``length`` can still hold a
    complete answer (the cut happened after it) and only the caller knows
    whether what it holds is usable.
    """

    def __init__(
        self,
        message: str,
        completion_tokens: int | None = None,
        *,
        provider: str = "",
        model: str = "",
        partial_text: str = "",
        reasoning_tokens: int = 0,
        answer_tokens: int = 0,
    ) -> None:
        super().__init__(message)
        self.completion_tokens = completion_tokens
        self.provider = provider
        self.model = model
        self.partial_text = partial_text
        self.reasoning_tokens = reasoning_tokens
        self.answer_tokens = answer_tokens


_STATUS_RE = re.compile(r"\b(?:status[: ]|HTTP )?([1-5]\d{2})\b")
_TRY_AGAIN_RE = re.compile(
    r"try\s+again\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes)?",
    re.IGNORECASE,
)
_RETRY_AFTER_RE = re.compile(r"retry[-_ ]?after\D{0,10}([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_RATE_LIMIT_HINTS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "quota",
    "429",
    "otpm",
    "tpm",
    "tokens per minute",
    "requests per minute",
)

#: Phrases that mean "you already have a request in flight", which is a
#: different problem from "you are sending too many". Exponential backoff does
#: not fix it: a 2 s retry collides with the request that is still running, and
#: the run burns its whole retry budget on collisions.
_CONCURRENCY_HINTS = (
    "concurrency",
    "concurrent request",
    "simultaneous",
    "parallel request",
)


def is_concurrency_limit(err: LLMError | str) -> bool:
    """True when *err* says another request from this process is still in flight.

    Accepts the message text too: hooks that only carry the rendered error
    (``on_retry``) classify with the same hints."""
    text = str(err).lower()
    return any(hint in text for hint in _CONCURRENCY_HINTS)


def _extract_status(text: str) -> int | None:
    m = _STATUS_RE.search(text)
    return int(m.group(1)) if m else None


#: When the provider itself says it has no free slot, every worker waits on
#: this shared deadline. Without it a pool of chunk workers all retry at once
#: and collide again, spending their own retry budgets on one outage.
_PAUSE_LOCK = threading.Lock()
_PAUSE_UNTIL = 0.0


def note_provider_pause(seconds: float) -> None:
    """Hold every LLM call for *seconds* from now (concurrency outages only)."""
    global _PAUSE_UNTIL
    if seconds <= 0:
        return
    with _PAUSE_LOCK:
        _PAUSE_UNTIL = max(_PAUSE_UNTIL, time.monotonic() + seconds)


def reset_provider_pause() -> None:
    global _PAUSE_UNTIL
    with _PAUSE_LOCK:
        _PAUSE_UNTIL = 0.0


def _wait_for_provider() -> None:
    with _PAUSE_LOCK:
        remaining = _PAUSE_UNTIL - time.monotonic()
    if remaining > 0:
        time.sleep(min(remaining, 300.0))


def _provider_wide_outage(err: RateLimitError) -> bool:
    """A 429 about the account's own slots/deployments, not one request's quota."""
    text = str(err).lower()
    return is_concurrency_limit(err) or "no deployments available" in text


def parse_retry_seconds(text: str) -> float | None:
    """Best-effort parse of a provider wait hint, in seconds.

    Understands ``Please try again in 47.4s``, ``try again in 900ms`` and
    ``Retry-After: 12``; returns ``None`` when no hint is present.
    """
    m = _TRY_AGAIN_RE.search(text)
    if m:
        value = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        if unit.startswith("ms"):
            return value / 1000.0
        if unit.startswith("m"):  # min/mins/minute/minutes
            return value * 60.0
        return value
    m = _RETRY_AFTER_RE.search(text)
    if m:
        return float(m.group(1))
    return None


def _looks_like_rate_limit(text: str) -> bool:
    low = text.lower()
    return any(hint in low for hint in _RATE_LIMIT_HINTS)


def normalize_provider_error(exc: BaseException) -> LLMError:
    """Map any SDK/HTTP exception onto the three error classes above.

    The OpenAI SDK raises ``RateLimitError`` (distinct class) for 429 and
    ``APITimeoutError`` / ``APIConnectionError`` for network trouble; we use
    duck-typing on names so vendor SDK upgrades cannot break classification.
    """
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status is None:
        # httpx-style exceptions carry the status on `.response`.
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    text = f"{type(exc).__name__}: {exc}"

    name = type(exc).__name__.lower()
    if "ratelimit" in name or "rate_limit" in name:
        return RateLimitError(
            text, retry_after=parse_retry_seconds(text), status=int(status) if status else 429
        )
    if "timeout" in name:
        return TransientError(text, status=int(status) if status else None)
    if "connection" in name or isinstance(exc, ConnectionError):
        return TransientError(text, status=int(status) if status else None)

    # Non-SDK exceptions (httpx, plain strings...): classify from the message.
    if status is not None:
        status = int(status)
        if status == 429:
            return RateLimitError(text, retry_after=parse_retry_seconds(text), status=status)
        if status in RETRYABLE_STATUS:
            return TransientError(text, status=status, retry_after=parse_retry_seconds(text))
        return PermanentError(text, status=status)
    if _looks_like_rate_limit(text):
        return RateLimitError(
            text, retry_after=parse_retry_seconds(text), status=_extract_status(text)
        )
    if "timed out" in text.lower() or "timeout" in text.lower():
        return TransientError(text)
    if "connection" in text.lower() or "unreachable" in text.lower():
        return TransientError(text)
    return PermanentError(text)


def backoff_delay(retry_cfg: RetryConfig, attempt: int) -> float:
    """Exponential backoff for *attempt* (0-based): 2s, 4s, 8s ... capped."""
    return min(retry_cfg.max_delay, retry_cfg.base_delay * (2**attempt))


def jittered_delay(retry_cfg: RetryConfig, attempt: int) -> float:
    """Exponential backoff with bounded jitter (avoids thundering-herd retries).

    Uses *decorrelated* full-ish jitter: the wait is scaled by a random factor
    in ``[1 - jitter, 1]`` so it never exceeds the plain exponential value.
    ``jitter=0`` (the dataclass default) returns the exact backoff, which keeps
    unit tests deterministic; production uses ``LLM_RETRY_JITTER`` (default 0.2).
    """
    delay = backoff_delay(retry_cfg, attempt)
    if retry_cfg.jitter <= 0:
        return delay
    return max(0.0, delay * (1.0 - retry_cfg.jitter * random.random()))


def log_retry(
    err: LLMError,
    attempt: int,
    max_retries: int,
    wait: float,
    reason: str,
    *,
    provider: str,
    model: str,
) -> None:
    """One structured log line per retry: who, what status, how long, why."""
    logger.warning(
        "LLM retry | provider={} model={} status={} attempt={}/{} wait={:.1f}s reason={} ({})",
        provider,
        model,
        getattr(err, "status", None) or "?",
        attempt + 1,
        max_retries,
        wait,
        reason,
        type(err).__name__,
    )
    if VERBOSE_RESILIENCE:
        logger.debug(
            "LLM retry detail | provider={} model={} err_type={} err_msg={} "
            "retry_after={} buffer={} jitter={}",
            provider,
            model,
            type(err).__name__,
            str(err)[:200],
            getattr(err, "retry_after", None),
            RetryConfig().buffer_seconds,
            RetryConfig().jitter,
        )


class RetryStats:
    """Global counters for the final report (thread-safe: chunks run concurrently)."""

    _lock = threading.Lock()
    _rate_limit_retries = 0
    _transient_retries = 0
    _fallbacks = 0
    _chunk_retries = 0

    @classmethod
    def add_rate_limit_retry(cls) -> None:
        with cls._lock:
            cls._rate_limit_retries += 1

    @classmethod
    def add_transient_retry(cls) -> None:
        with cls._lock:
            cls._transient_retries += 1

    @classmethod
    def add_fallback(cls) -> None:
        with cls._lock:
            cls._fallbacks += 1

    @classmethod
    def add_chunk_retry(cls) -> None:
        """One chunk run again after provider errors, above this layer's own tries."""
        with cls._lock:
            cls._chunk_retries += 1

    @classmethod
    def snapshot(cls) -> dict[str, int]:
        with cls._lock:
            return {
                "rate_limit_retries": cls._rate_limit_retries,
                "transient_retries": cls._transient_retries,
                "fallbacks": cls._fallbacks,
                "chunk_retries": cls._chunk_retries,
            }

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._rate_limit_retries = 0
            cls._transient_retries = 0
            cls._fallbacks = 0
            cls._chunk_retries = 0
        reset_provider_pause()


def _sleep(seconds: float) -> None:
    time.sleep(max(0.0, seconds))


def call_with_resilience(
    primary: Any,
    backup: Any,
    args: tuple = (),
    kwargs: dict[str, Any] | None = None,
    retry_cfg: RetryConfig | None = None,
    *,
    provider: str = "",
    model: str = "",
    backup_provider: str = "",
    backup_model: str = "",
    on_retry: Any = None,
) -> Any:
    """Run ``primary(*args, **kwargs)`` with the full resilience flow.

    *primary* and *backup* are zero-arg-ready callables (the backup, when
    given, receives the same ``(*args, **kwargs)``).

    Flow: rate limit -> wait (provider hint + buffer, else exponential
    backoff) and retry; transient errors -> the body's ``retry_after`` when it
    gives one, else backoff, and retry; retries exhausted (or unrecoverable
    error) -> switch to *backup* when configured.
    Permanent errors never retry and never fall back.
    """
    cfg = retry_cfg or RetryConfig()
    kwargs = kwargs or {}

    def _call(fn: Any) -> Any:
        # A provider that just told the whole account to wait is obeyed by every
        # worker, not only by the request that happened to receive the 429.
        _wait_for_provider()
        return fn(*args, **kwargs)

    def _log(err: LLMError, attempt: int, wait: float, reason: str) -> None:
        log_retry(err, attempt, cfg.max_retries, wait, reason, provider=provider, model=model)

    try:
        return _call(primary)
    except RateLimitError as err:
        if cfg.max_retries == 0:
            return _fallback_or_raise(
                backup, args, kwargs, err, provider, model, backup_provider, backup_model
            )
        last: LLMError = err
        for attempt in range(cfg.max_retries):
            hinted = err.retry_after
            wait = (
                min(cfg.max_delay, hinted + cfg.buffer_seconds)
                if hinted is not None
                else jittered_delay(cfg, attempt)
            )
            reason = (
                "rate limit: provider hint"
                if hinted is not None
                else "rate limit: exponential backoff"
            )
            if is_concurrency_limit(err):
                # Our own earlier request may still be running server side (an
                # abandoned deadline leaves it going), so a short backoff only
                # collides again. Wait for the slot to clear, then retry.
                floor = min(cfg.max_delay, max(wait, cfg.concurrency_wait))
                # Callers that collided together would otherwise retry in the
                # same instant and collide again, so jitter is *added* above the
                # floor — subtracting would break the minimum this exists for.
                wait = min(cfg.max_delay, floor * (1.0 + cfg.jitter * random.random()))
                reason = "rate limit: another request still holds the slot"
            _log(err, attempt, wait, reason)
            RetryStats.add_rate_limit_retry()
            if _provider_wide_outage(err):
                note_provider_pause(wait)
            if on_retry is not None:
                on_retry(str(err))
            _sleep(wait)
            try:
                return _call(primary)
            except LLMError as retry_err:
                # May stay a rate limit or change class mid-retries; either
                # way the remaining flow (retry/fallback) handles it below.
                last = retry_err
                if not isinstance(retry_err, RateLimitError):
                    if not isinstance(retry_err, TransientError):
                        # Not the provider failing: a cut reply is the caller's
                        # business (it raises the output cap), and wrapping it
                        # as an outage would hide that from it.
                        raise retry_err from None
                    break
                err = retry_err  # refresh the retry-after hint for next wait
        return _fallback_or_raise(
            backup, args, kwargs, last, provider, model, backup_provider, backup_model
        )
    except TransientError as err:
        if cfg.max_retries == 0:
            return _fallback_or_raise(
                backup, args, kwargs, err, provider, model, backup_provider, backup_model
            )
        last = err
        gateway_streak = int(getattr(err, "status", None) in _EARLY_FALLBACK_STATUSES)
        for attempt in range(cfg.max_retries):
            if backup is not None and gateway_streak >= _EARLY_FALLBACK_AFTER:
                logger.warning(
                    "LLM early fallback | provider={} model={} status={} "
                    "consecutive={} -> backup={}/{}",
                    provider or "?",
                    model or "?",
                    getattr(err, "status", None) or "?",
                    gateway_streak,
                    backup_provider or "?",
                    backup_model or "?",
                )
                return _fallback_or_raise(
                    backup, args, kwargs, err, provider, model, backup_provider, backup_model
                )
            wait = jittered_delay(cfg, attempt)
            reason = "transient error: exponential backoff"
            hinted = getattr(err, "retry_after", None)
            if hinted is not None:
                # The provider said how long its side needs. For a CDN timeout
                # that is longer than max_delay, and ignoring it only re-asks
                # mid-timeout; backoff stays the floor, the hint the wait.
                wait = min(MAX_HINT_WAIT, max(wait, hinted + cfg.buffer_seconds))
                reason = "transient error: provider hint"
            _log(err, attempt, wait, reason)
            RetryStats.add_transient_retry()
            if on_retry is not None:
                on_retry(str(err))
            _sleep(wait)
            try:
                return _call(primary)
            except LLMError as retry_err:
                last = retry_err
                if not isinstance(retry_err, TransientError):
                    # A transient blip followed by a cut reply is not an outage:
                    # the truncation reaches the caller, which raises the cap
                    # and re-asks, instead of spending the backup endpoint.
                    raise retry_err from None
                if getattr(retry_err, "status", None) in _EARLY_FALLBACK_STATUSES:
                    gateway_streak += 1
                else:
                    gateway_streak = 0
                err = retry_err  # a fresh body may carry a fresh hint
        return _fallback_or_raise(
            backup, args, kwargs, last, provider, model, backup_provider, backup_model
        )
    except PermanentError as err:
        # Application/business-level failure: a different endpoint cannot fix
        # it, so fail fast (caller surfaces it on the Errors panel).
        raise err from None


def _fallback_or_raise(
    backup: Any,
    args: tuple,
    kwargs: dict[str, Any],
    cause: LLMError,
    provider: str,
    model: str,
    backup_provider: str,
    backup_model: str,
) -> Any:
    """Switch to the backup endpoint, or fail when there is none."""
    if backup is None:
        # The attempts are spent and there is no other endpoint to try. This is
        # not the provider's error any more: it is the pipeline's own state,
        # and the caller is told so it can stop rather than ask again.
        raise NoBackupError(
            f"{provider or '?'}/{model or '?'} failed after its attempts and no "
            f"backup endpoint is configured: {cause}",
            status=getattr(cause, "status", None),
        ) from cause
    logger.warning(
        "LLM fallback | primary={}/{} failed ({}) -> backup={}/{}",
        provider or "?",
        model or "?",
        type(cause).__name__,
        backup_provider or "?",
        backup_model or "?",
    )
    RetryStats.add_fallback()
    started = time.monotonic()
    try:
        return backup(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - log every backup failure before re-raising
        logger.error(
            "LLM backup failed | primary={}/{} backup={}/{} status={} "
            "error_type={} error={} elapsed={:.1f}s",
            provider or "?",
            model or "?",
            backup_provider or "?",
            backup_model or "?",
            getattr(exc, "status", None) or "?",
            type(exc).__name__,
            str(exc)[:200],
            time.monotonic() - started,
        )
        raise
