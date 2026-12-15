"""Structured logs for CloudWatch (see OBSERVABILITY.md for metric filters and queries).

Every line is one JSON object on stdout; the AgentCore runtime ships stdout to its CloudWatch log
group, so metric filters and Logs Insights read the fields directly:

    {"timestamp", "level", "crn", "session_id", "query_id", "correlation_id", "node", "event", ...event fields}

crn / session_id / query_id (the middleware's queryId: one per customer question) / correlation_id are set once per request (start_request) and carried into graph
nodes (LangGraph copies the context into each task) and into our own thread pools (carry_context).
Use as `from utils import observability as log`, then log.info / log.warning / log.error.

Never pass message text, API payloads, phone, card or account numbers as fields.
"""

import contextvars
import functools
import json
import logging
import sys
import threading
import time
import uuid
from datetime import datetime, timezone


# AWS error codes that mean "slow down" or "not available right now"
THROTTLING_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceQuotaExceededException",
    "ServiceUnavailableException",
    "ModelNotReadyException",
}

_request: contextvars.ContextVar[dict | None] = contextvars.ContextVar("request", default=None)
_node: contextvars.ContextVar[str] = contextvars.ContextVar("node", default="")

_active_lock = threading.Lock()
_active_requests = 0


class JsonFormatter(logging.Formatter):

    def format(self, record):

        request = _request.get() or {}

        line = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "crn": request.get("crn"),
            "session_id": request.get("session_id"),
            "query_id": request.get("query_id") or None,
            "correlation_id": request.get("correlation_id"),
            "node": _node.get() or None,
            "event": getattr(record, "event", None) or record.getMessage(),
            **getattr(record, "fields", {}),
        }

        if record.exc_info:
            line["error_type"] = record.exc_info[0].__name__
            line["traceback"] = self.formatException(record.exc_info)

        return json.dumps({k: v for k, v in line.items() if v is not None}, default=str)


logger = logging.getLogger("chatbot")

if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(JsonFormatter())
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    # one copy per line: not repeated by the root / OpenTelemetry handlers
    logger.propagate = False


# the fields of an event kept for this request's turn_insight record (utils/insights.py): labels only, never text
_NOTED_FIELDS = ("fallback", "reason", "guard", "pii_types", "api", "duration_ms", "messages")
_MAX_NOTED_EVENTS = 300


def _emit(level: int, event: str, exc_info, fields: dict) -> None:
    logger.log(level, event, exc_info=exc_info, extra={"event": event, "fields": fields})
    _note_event(level, event, fields)
    if level >= logging.WARNING:
        _span_event(level, event, exc_info, fields)


def _span_event(level: int, event: str, exc_info, fields: dict) -> None:
    """A warning or error also goes on the trace span it happened in (a node, an API call, a MemoRAG search), so
    the trace shows where a turn fell back, not only that it did. Label fields only (_NOTED_FIELDS), never text;
    a span with a fallback gets fallback.used = true. Tracing never breaks a turn."""

    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        if not span.is_recording():
            return
        attributes = {"level": logging.getLevelName(level)}
        for key in _NOTED_FIELDS:
            value = fields.get(key)
            if isinstance(value, (str, bool, int, float)):
                attributes[key] = value
            elif isinstance(value, (list, tuple)):
                attributes[key] = json.dumps(value, default=str)[:500]
        if exc_info:
            error = exc_info if isinstance(exc_info, BaseException) else None
            attributes["error_type"] = type(error).__name__ if error else "exception"
        span.add_event(event, attributes)
        if "fallback" in fields:
            span.set_attribute("fallback.used", True)
            span.set_attribute("fallback.last", str(fields["fallback"]))
    except Exception:
        pass


def _note_event(level: int, event: str, fields: dict) -> None:
    """Remember the event name (and a few label fields) on the request, so the end-of-turn insight record can
    say which fallbacks, failures and fixes happened without each node reporting them again."""

    request = _request.get()

    if not request or "events" not in request:
        return

    with request["lock"]:
        if len(request["events"]) < _MAX_NOTED_EVENTS:
            request["events"].append({"event": event, "level": logging.getLevelName(level),
                                      **{k: fields[k] for k in _NOTED_FIELDS if k in fields}})


def info(event: str, **fields) -> None:
    _emit(logging.INFO, event, None, fields)


def warning(event: str, **fields) -> None:
    _emit(logging.WARNING, event, None, fields)


def error(event: str, exc_info=None, **fields) -> None:
    _emit(logging.ERROR, event, exc_info, fields)


def aws_error_code(exc: Exception) -> str:
    """The AWS error code of a botocore ClientError, else the exception class name."""

    response = getattr(exc, "response", None)

    if isinstance(response, dict):
        return response.get("Error", {}).get("Code") or type(exc).__name__

    return type(exc).__name__


def is_throttling(exc: Exception) -> bool:
    return aws_error_code(exc) in THROTTLING_CODES


def aws_error(event: str, exc: Exception, **fields) -> None:
    """ERROR line for a failed AWS call; `throttled` marks throttling / service unavailable."""

    code = aws_error_code(exc)
    error(event, error_code=code, throttled=code in THROTTLING_CODES, error=str(exc)[:300], **fields)


# ============================================================
# Request context
# ============================================================

def start_request(crn: str, session_id: str, correlation_id: str = "", query_id: str = "") -> str:
    """Start the request context of this call; returns its correlation id. query_id is the middleware's queryId
    (the id of the customer's question), "" when it was not sent."""

    correlation_id = correlation_id or str(uuid.uuid4())

    _request.set({
        "crn": crn,
        "session_id": session_id,
        "query_id": query_id,
        "correlation_id": correlation_id,
        "started": time.perf_counter(),
        "marks": {},
        "usage": {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0},
        "lock": threading.Lock(),
        # values masked on trace spans wherever they appear (observability/tracing.py)
        "secrets": {str(crn)} if crn else set(),
        # every log event of this request (utils/insights.py builds turn_insight from it)
        "events": [],
        # values handed from one part of the request to another (utils/insights.py)
        "values": {},
    })

    return correlation_id


def add_secret(*values) -> None:
    """Remember CRN / account / mobile values of this request, so trace payloads mask them anywhere."""

    request = _request.get()

    if not request:
        return

    with request["lock"]:
        request["secrets"].update(str(v) for v in values if v not in (None, "") and len(str(v)) >= 4)


def secrets() -> set:
    request = _request.get()

    if not request:
        return set()

    with request["lock"]:
        return set(request["secrets"])


def request_crn() -> str:
    return (_request.get() or {}).get("crn") or ""


def request_session_id() -> str:
    return (_request.get() or {}).get("session_id") or ""


def request_query_id() -> str:
    return (_request.get() or {}).get("query_id") or ""


def request_correlation_id() -> str:
    """AgentCore's request id of this request (a uuid when there was none)."""
    return (_request.get() or {}).get("correlation_id") or ""


def request_events() -> list[dict]:
    """The log events of this request so far: [{"event", "level", ...label fields}]."""

    request = _request.get()

    if not request or "events" not in request:
        return []

    with request["lock"]:
        return list(request["events"])


def request_put(key: str, value) -> None:
    request = _request.get()

    if request and "values" in request:
        with request["lock"]:
            request["values"][key] = value


def request_get(key: str, default=None):
    request = _request.get()

    if not request or "values" not in request:
        return default

    with request["lock"]:
        return request["values"].get(key, default)


def request_store(key: str) -> dict | None:
    """A dict kept for this request only and shared by all its threads (created on first use; carry_context hands
    the same request to every thread), or None outside a request."""

    request = _request.get()

    if not request or "values" not in request:
        return None

    with request["lock"]:
        return request["values"].setdefault(key, {})


def ms(started: float) -> int:
    """Milliseconds since a time.perf_counter() value."""

    return round((time.perf_counter() - started) * 1000)


def mark(name: str) -> None:
    """Remember now under `name`, for elapsed_ms(name) later in the same request."""

    request = _request.get()

    if request:
        request["marks"][name] = time.perf_counter()


def elapsed_ms(since: str | None = None) -> int | None:
    """Milliseconds since the request started, or since mark(since); None outside a request."""

    request = _request.get()

    if not request:
        return None

    return ms(request["marks"].get(since, request["started"]) if since else request["started"])


def add_usage(**tokens: int) -> None:
    """Add one model call's tokens to this request's totals (summed across all stages)."""

    request = _request.get()

    if not request:
        return

    with request["lock"]:
        usage = request["usage"]
        usage["llm_calls"] += 1
        for key, value in tokens.items():
            usage[key] = usage.get(key, 0) + (value or 0)


def request_usage() -> dict:
    """This request's token totals so far."""

    request = _request.get()

    if not request:
        return {}

    with request["lock"]:
        return dict(request["usage"])


def set_node(name: str) -> contextvars.Token:
    return _node.set(name)


def reset_node(token: contextvars.Token) -> None:
    _node.reset(token)


def carry_context(fn):
    """fn bound to the caller's request context, for work handed to another thread."""

    context = contextvars.copy_context()

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        # a fresh copy per call: one Context cannot be entered by two threads at once
        return context.copy().run(fn, *args, **kwargs)

    return wrapper


def request_started() -> int:
    """Count one more request in flight; returns the number now in flight."""

    global _active_requests

    with _active_lock:
        _active_requests += 1
        return _active_requests


def request_finished() -> int:

    global _active_requests

    with _active_lock:
        _active_requests = max(0, _active_requests - 1)
        return _active_requests


def route_of(state: dict) -> str:
    """Route label of a turn: BLOCKED, REFUSED, GREETING, KB, API, KB+API or DIRECT."""

    if state.get("guard_block"):
        return "BLOCKED"

    if not state.get("valid", True):
        return "REFUSED"

    if state.get("greeting"):
        return "GREETING"

    parts = [name for name, on in (("KB", state.get("requires_kb")), ("API", state.get("requires_api"))) if on]

    return "+".join(parts) or "DIRECT"
