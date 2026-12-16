"""OpenTelemetry spans for AgentCore observability (CloudWatch → GenAI Observability → Traces).

The tracer comes from the global provider that ADOT (opentelemetry-instrument) sets up on AgentCore Runtime,
so our spans join the invocation's trace next to the Bedrock and HTTP spans. Without ADOT the tracer is a
no-op. The request context reaches the graph threads through utils/observability.carry_context and
LangGraph's own task context, so every span below is a child of the request.

One trace per chat turn:

    chatbot.turn                      the query, every widget streamed to the app (span events), full_response
      langgraph.node.<name>           one per graph node, with the state update the node returned
        llm.<stage>                   one per model stage: model, prompts, output, tokens
          agent_tool.<name>           a tool call of a report agent (arguments and result)
        memorag.kb / memorag.process  one per MemoRAG search: query, areas, clues, hits (ids, scores, sources)
          memorag.vector_search       the local search over the index (its query embedding: embedding.embed)
        banking_api.<tool>            one per gateway call: request arguments and response JSON

Payloads go on the spans only with config.TRACE_PAYLOADS = True, and always through redact(): CRN, account
numbers, mobile, email, card numbers, PAN / Aadhaar and names are masked before they reach a span; each value
is cut to config.TRACE_MAX_CHARS characters. The JSON logs (utils/observability.py) stay payload-free.
"""

import contextlib
import hashlib
import inspect
import json
import re
import threading
import time
from functools import wraps

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from config import TRACE_MAX_CHARS, TRACE_PAYLOADS, TRACE_SHOW_CRN
from utils import observability as log

tracer = trace.get_tracer("banking-chatbot")

# the wrappers record the exception and set the status themselves; without this the span records it twice
_MANUAL_ERRORS = {"record_exception": False, "set_status_on_exception": False}


# ============================================================
# Redaction
# ============================================================

def _norm(key) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


# values under these keys are replaced entirely
_HIDDEN_KEYS = {"crn", "xusercrn", "usercrn", "customercrn", "custcrn", "crnno", "crnnumber"}

# values under these keys keep only their last 4 characters
_MASKED_KEYS = {
    "accountid", "accountnumber", "accountno", "acctno", "acctnum", "acnumber", "acno", "accnumber", "accno",
    "xuseraccounts", "useraccounts", "linkedaccount", "beneficiaryaccount", "benefaccount",
    "mobile", "mobileno", "mobilenumber", "phone", "phoneno", "phonenumber", "registeredmobile",
    "email", "emailid", "emailaddress",
    "cardnumber", "cardno", "maskedcardnumber", "pan", "panno", "pannumber", "aadhaar", "aadhar", "aadhaarnumber",
    "dob", "dateofbirth", "customername", "custname", "firstname", "lastname", "fullname", "accountname",
    "partyname", "embossingname", "shortname",
    "nominee", "nomineename", "address", "addr", "street", "postalcode", "pincode",
}

# values remembered for masking inside free text too (names are not: a short name matches ordinary words)
_REMEMBERED_KEYS = _HIDDEN_KEYS | {
    "accountid", "accountnumber", "accountno", "acctno", "acctnum", "acnumber", "acno", "accnumber", "accno",
    "xuseraccounts", "useraccounts", "mobile", "mobileno", "mobilenumber", "phone", "phoneno", "phonenumber",
    "registeredmobile", "email", "emailid", "emailaddress", "cardnumber", "cardno", "pan", "panno", "pannumber",
    "aadhaar", "aadhar", "aadhaarnumber",
}

_CARD_RE = re.compile(r"(?<!\d)\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4}(?!\d)")
# 9+ digits (CRN, account, mobile with code, card, reference numbers); not the integer part of an amount
_LONG_NUMBER_RE = re.compile(r"(?<![\d.])\d{9,}(?!\d|\.\d)")
# e-mail addresses and UPI ids: the part before @ is the person
_HANDLE_RE = re.compile(r"[\w.+-]{2,}@(?=[A-Za-z][\w-]*)")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
# stands in for the CRN while a text is masked (redact_text)
_CRN_MARK = "\x00CRN\x00"


def last3(value) -> str | None:
    """An account id for a trace attribute: only its last 3 digits ("***789"); None when there is none."""

    text = str(value or "").strip()

    return "***" + text[-3:] if len(text) >= 3 else None


def _mask(value) -> str:
    text = str(value)
    return "****" + text[-4:] if len(text) >= 8 else "****"


def _secret_key(key) -> str | None:
    """'hide', 'mask' or None for a field name."""
    name = _norm(key)
    if name in _HIDDEN_KEYS:
        return "show" if TRACE_SHOW_CRN else "hide"
    if name in _MASKED_KEYS:
        return "mask"
    return None


def remember_secrets(obj) -> None:
    """Note the values under sensitive keys of obj (e.g. API arguments), so the same values are masked wherever
    they show up later in this request: inside responses, prompts or answer text."""

    def walk(value, key=None):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, k)
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v, key)
        elif key is not None and _norm(key) in _REMEMBERED_KEYS and value not in (None, ""):
            text = str(value)
            if text[:1] in "{[":
                with contextlib.suppress(ValueError):
                    parsed = json.loads(text)
                    for v in (parsed.values() if isinstance(parsed, dict) else parsed):
                        log.add_secret(v)
                    return
            log.add_secret(text)

    walk(obj)


def redact_text(text: str) -> str:
    """text with known CRN / account values and anything that looks like a number, card, mobile, PAN, e-mail
    or UPI id masked."""

    if not text:
        return text

    crn = log.request_crn()
    shown_crn = crn if TRACE_SHOW_CRN and len(crn) >= 4 else ""

    # the CRN stays readable: kept out of the masking below (it is 9+ digits, so the number pattern would mask it)
    if shown_crn:
        text = re.sub(rf"(?<![0-9A-Za-z]){re.escape(shown_crn)}(?![0-9A-Za-z])", _CRN_MARK, text)

    for secret in sorted(log.secrets(), key=len, reverse=True):
        if secret == shown_crn:
            continue
        if len(secret) >= 4 and secret in text:
            # whole values only: a CRN inside a longer number is left to the number pattern below
            mask = "****" if secret == crn else _mask(secret)
            text = re.sub(rf"(?<![0-9A-Za-z]){re.escape(secret)}(?![0-9A-Za-z])", mask, text)

    text = _CARD_RE.sub(lambda m: _mask(re.sub(r"\D", "", m.group())), text)
    text = _LONG_NUMBER_RE.sub(lambda m: _mask(m.group()), text)
    text = _PAN_RE.sub("**********", text)
    text = _HANDLE_RE.sub("****@", text)

    return text.replace(_CRN_MARK, shown_crn) if shown_crn else text


def identity() -> dict:
    """session.id, query.id (the middleware's queryId) and (config.TRACE_SHOW_CRN) customer.crn of this request, for the turn's span and every API
    call's span: a trace can be found by either, and a failed API call shows whose it was."""

    attributes = {"session.id": log.request_session_id() or None, "query.id": log.request_query_id() or None}

    if TRACE_SHOW_CRN:
        attributes["customer.crn"] = log.request_crn() or None

    return attributes


def _plain(obj):
    """A JSON-friendly copy of obj (LangChain messages and pydantic models become dicts)."""

    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "model_dump"):
        with contextlib.suppress(Exception):
            return _plain(obj.model_dump(exclude_none=True))
    return str(obj)


def redact(obj, key=None):
    """A copy of obj with every sensitive value masked (keys first, then the text patterns)."""

    kind = _secret_key(key) if key is not None else None

    if isinstance(obj, dict):
        return {k: redact(v, k) for k, v in obj.items()}

    if isinstance(obj, list):
        return [redact(v, key) for v in obj]

    if obj is None or isinstance(obj, bool):
        return obj

    if kind == "hide":
        return "****"

    # the CRN, left readable (config.TRACE_SHOW_CRN)
    if kind == "show":
        return str(obj)

    if kind == "mask":
        # {"123": "<account>"} sent as a JSON string (x-user-accounts): every value masked, the shape kept
        text = str(obj)
        if text[:1] in "{[":
            with contextlib.suppress(ValueError):
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return json.dumps({k: _mask(v) for k, v in parsed.items()})
                if isinstance(parsed, list):
                    return json.dumps([_mask(v) for v in parsed])
        return _mask(obj)

    if isinstance(obj, int):
        return _mask(obj) if len(str(abs(obj))) >= 9 else obj

    if isinstance(obj, float):
        return obj

    text = str(obj)

    # a JSON document inside a string (the gateway's content[].text): redacted field by field
    if text[:1] in "{[" and text[-1:] in "}]":
        with contextlib.suppress(ValueError):
            return json.dumps(redact(json.loads(text)), ensure_ascii=False)

    return redact_text(text)


def payload(obj) -> str:
    """obj redacted, as one span attribute string of at most TRACE_MAX_CHARS characters."""

    if isinstance(obj, str):
        text = redact(obj)
    else:
        text = json.dumps(redact(_plain(obj)), ensure_ascii=False, default=str)

    if len(text) > TRACE_MAX_CHARS:
        text = f"{text[:TRACE_MAX_CHARS]} …[truncated, {len(text)} chars in all]"

    return text


def set_payload(span, name: str, obj) -> None:
    """Put obj (redacted) on the span as `name`, when TRACE_PAYLOADS is on."""

    if not TRACE_PAYLOADS or obj is None or not span.is_recording():
        return

    try:
        span.set_attribute(name, payload(obj))
    except Exception as exc:  # tracing never breaks a turn
        span.set_attribute(f"{name}.error", type(exc).__name__)


def set_attributes(span, **attributes) -> None:
    """Plain (non-payload) attributes; None is skipped, lists of non-strings become JSON."""

    for name, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)) and not all(isinstance(v, str) for v in value):
            value = json.dumps(_plain(value), default=str)
        elif isinstance(value, dict):
            value = json.dumps(_plain(value), default=str)
        span.set_attribute(name, value)


def fail(span, exc: Exception) -> None:
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, str(exc)[:300]))


@contextlib.contextmanager
def span(name: str, **attributes):
    """A child span of the current one, with its time as duration_ms (searchable in Transaction Search, next to
    the span's own start / end); an exception is recorded on it and raised again."""

    started = time.perf_counter()

    with tracer.start_as_current_span(name, **_MANUAL_ERRORS) as current:
        set_attributes(current, **attributes)
        try:
            yield current
        except Exception as exc:
            fail(current, exc)
            raise
        finally:
            current.set_attribute("duration_ms", round((time.perf_counter() - started) * 1000))


def traced(name: str, output: bool = True, summary=None):
    """Decorator: one span per call of the function, named `name`, with its duration and (output=True) its
    return value, redacted. summary(result) -> dict adds plain attributes, such as a count."""

    def decorator(func):

        @wraps(func)
        def wrapper(*args, **kwargs):
            with span(name) as current:
                result = func(*args, **kwargs)
                try:
                    if summary is not None:
                        set_attributes(current, **summary(result))
                    if output:
                        set_payload(current, f"{name}.output", result)
                except Exception:  # tracing never breaks a turn
                    pass
                return result

        return wrapper

    return decorator


def current_span():
    return trace.get_current_span()


def trace_event(span_) -> dict:
    """The stream's "trace" event: every id needed to find this turn in CloudWatch, sent to the middleware before
    the graph runs (so before the first status message and the first answer token).

        {"type": "trace", "bot_session_id", "bot_query_id", "bot_request_id", "bot_trace_id", "bot_xray_trace_id", "bot_span_id"}

    session_id is AgentCore's runtime session, query_id the middleware's queryId, request_id AgentCore's request
    id (X-Amzn-Bedrock-AgentCore-Runtime-Request-Id; the correlation_id of every log line). trace_id is the
    invocation's trace, the one AgentCore shows in GenAI Observability (ADOT reads it from the request's
    X-Amzn-Trace-Id), as 32 hex; xray_trace_id the same trace in X-Ray form (1-xxxxxxxx-xxxxxxxxxxxxxxxxxxxxxxxx).
    span_id is the turn's own span (chatbot.turn / chatbot.init): every node, model, KB and API span is under it.
    Without ADOT (a local run) trace_id / xray_trace_id / span_id are "" ."""

    context = span_.get_span_context()
    trace_id = trace.format_trace_id(context.trace_id) if context.is_valid else ""
    return {
        "type": "trace",
        "bot_session_id": log.request_session_id(),
        "bot_query_id": log.request_query_id(),
        "bot_request_id": log.request_correlation_id(),
        "bot_trace_id": trace_id,
        "bot_xray_trace_id": f"1-{trace_id[:8]}-{trace_id[8:]}" if trace_id else "",
        "bot_span_id": trace.format_span_id(context.span_id) if context.is_valid else "",
    }


# ============================================================
# Every span of the turn, for the stream (app.py: the "trace_spans" event before "end")
# ============================================================

# send the turn's span tree to the middleware before the end event; False sends nothing
STREAM_SPANS = True
# most spans listed in that event (a long report-agent turn makes many model / tool spans)
MAX_STREAM_SPANS = 300

try:
    from opentelemetry.sdk.trace import SpanProcessor as _SpanProcessorBase
except Exception:  # no SDK (a local run without ADOT): nothing is collected
    _SpanProcessorBase = object

# trace id -> the spans started in it while a turn of that trace is collecting
_collected: dict[int, list] = {}
_collecting: dict[int, int] = {}   # trace id -> turns collecting it (a reused X-Amzn-Trace-Id)
_collect_lock = threading.Lock()
_collector_added = False


class _SpanCollector(_SpanProcessorBase):
    """Keeps a reference to every span started in a trace that a turn is collecting: ours (nodes, models, KB,
    APIs) and the ones ADOT makes itself (Bedrock / HTTP calls). Nothing else is done with them here."""

    def on_start(self, span_, parent_context=None):
        try:
            trace_id = span_.get_span_context().trace_id
            with _collect_lock:
                spans = _collected.get(trace_id)
                if spans is not None and len(spans) < MAX_STREAM_SPANS * 4:
                    spans.append(span_)
        except Exception:  # tracing never breaks a turn
            pass

    def on_end(self, span_):
        pass

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis: int = 30000):
        return True


def _add_collector() -> bool:
    global _collector_added

    if _collector_added:
        return True

    provider = trace.get_tracer_provider()
    # ADOT's SDK provider; the no-op / proxy one (no ADOT) cannot take a processor
    if _SpanProcessorBase is object or not hasattr(provider, "add_span_processor"):
        return False

    with _collect_lock:
        if not _collector_added:
            provider.add_span_processor(_SpanCollector())
            _collector_added = True

    return True


def start_collecting(span_) -> None:
    """From now on, keep every span started in span_'s trace (span_ = the turn's span; call right after it starts)."""

    try:
        context = span_.get_span_context()
        if not STREAM_SPANS or not context.is_valid or not _add_collector():
            return
        with _collect_lock:
            _collecting[context.trace_id] = _collecting.get(context.trace_id, 0) + 1
            _collected.setdefault(context.trace_id, [])
    except Exception:  # tracing never breaks a turn
        pass


def stop_collecting(span_) -> None:
    """Forget span_'s trace (the turn is over; call it in a finally)."""

    try:
        trace_id = span_.get_span_context().trace_id
        with _collect_lock:
            left = _collecting.get(trace_id, 0) - 1
            if left > 0:
                _collecting[trace_id] = left
            else:
                _collecting.pop(trace_id, None)
                _collected.pop(trace_id, None)
    except Exception:
        pass


def _span_entry(span_, turn_start: int) -> dict:
    context = span_.get_span_context()
    parent = getattr(span_, "parent", None)
    start, end = getattr(span_, "start_time", None), getattr(span_, "end_time", None)
    status = getattr(getattr(span_, "status", None), "status_code", None)
    return {
        "name": getattr(span_, "name", ""),
        "bot_span_id": trace.format_span_id(context.span_id),
        "bot_parent_span_id": trace.format_span_id(parent.span_id) if parent is not None else "",
        # from the turn span's start, and the span's own time (None: still open when the turn ended,
        # e.g. the turn span itself or a background job)
        "start_offset_ms": round((start - turn_start) / 1e6) if start and turn_start else None,
        "duration_ms": round((end - start) / 1e6) if start and end else None,
        "status": "error" if status == StatusCode.ERROR else "ok",
    }


def spans_event(span_) -> dict:
    """The stream's "trace_spans" event: every span of this turn so far, the turn span first, then its children
    in start order, each with its parent, so the middleware can store the whole tree under trace_id.

        {"type": "trace_spans", "bot_trace_id", "bot_root_span_id", "span_count", "truncated",
         "spans": [{"name", "bot_span_id", "bot_parent_span_id", "start_offset_ms", "duration_ms", "status"}, ...]}

    Only the turn span's descendants are listed (another turn sharing the trace id is left out). Work that
    starts after the reply (background summary / profile jobs) is not in it; CloudWatch has those spans."""

    context = span_.get_span_context()
    trace_id = trace.format_trace_id(context.trace_id) if context.is_valid else ""
    root_id = context.span_id if context.is_valid else 0
    event = {"type": "trace_spans", "bot_trace_id": trace_id, "bot_root_span_id": trace.format_span_id(root_id) if root_id else "",
             "span_count": 0, "truncated": False, "spans": []}

    if not root_id:
        return event

    with _collect_lock:
        started = list(_collected.get(context.trace_id) or [])

    # the turn span's descendants only, by walking parent links down from it
    children: dict[int, list] = {}
    for item in started:
        parent = getattr(item, "parent", None)
        if parent is not None:
            children.setdefault(parent.span_id, []).append(item)

    mine, todo = [], [root_id]
    while todo:
        for item in children.get(todo.pop(), []):
            mine.append(item)
            todo.append(item.get_span_context().span_id)

    mine.sort(key=lambda item: getattr(item, "start_time", 0) or 0)
    turn_start = getattr(span_, "start_time", None) or 0
    spans = [_span_entry(span_, turn_start)] + [_span_entry(item, turn_start) for item in mine[:MAX_STREAM_SPANS - 1]]

    event.update(span_count=len(mine) + 1, truncated=len(mine) + 1 > MAX_STREAM_SPANS, spans=spans)
    return event


# ============================================================
# Graph nodes
# ============================================================

def _record_output(span_, result) -> None:
    if isinstance(result, dict):
        span_.set_attribute("langgraph.node.output_keys", sorted(str(k) for k in result))
        set_payload(span_, "langgraph.node.output", result)


def trace_node(node_name):
    """One span per node run, named langgraph.node.<name>, with the state update it returned."""

    def decorator(func):

        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                with span(f"langgraph.node.{node_name}", **{"langgraph.node": node_name}) as current:
                    result = await func(*args, **kwargs)
                    _record_output(current, result)
                    return result

            return async_wrapper

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            with span(f"langgraph.node.{node_name}", **{"langgraph.node": node_name}) as current:
                result = func(*args, **kwargs)
                _record_output(current, result)
                return result

        return sync_wrapper

    return decorator


# ============================================================
# The streamed turn (app.py)
# ============================================================

class StreamRecorder:
    """Rebuilds each widget from the streamed events and puts it on the turn span as a `widget` span event,
    so the trace shows exactly what the app received."""

    def __init__(self, span_):
        self.span = span_
        self.widgets = {}      # widget_id -> {"type", "text", "data"}
        self.sent = []         # widget types in the order they were closed
        self.first_text_ms = None

    def feed(self, event: dict) -> None:
        try:
            self._feed(event)
        except Exception:  # tracing never breaks a turn
            pass

    def _feed(self, event: dict) -> None:
        kind = event.get("type")
        widget_id = event.get("widget_id")

        if kind == "widget_start":
            self.widgets[widget_id] = {"type": event.get("widget_type"), "text": [], "data": None}

        elif kind == "content_delta":
            widget = self.widgets.setdefault(widget_id, {"type": None, "text": [], "data": None})
            if "text" in event:
                widget["text"].append(event["text"])
                if self.first_text_ms is None and widget["type"] == "MD_TEXT":
                    self.first_text_ms = log.elapsed_ms()
                    self.span.set_attribute("chat.time_to_first_text_ms", self.first_text_ms or 0)
            if "data" in event:
                widget["data"] = event["data"]

        elif kind == "json_delta":
            self.widgets.setdefault(widget_id, {"type": None, "text": [], "data": None})["data"] = event.get("text")

        elif kind == "widget_end":
            widget = self.widgets.pop(widget_id, None) or {"type": event.get("widget_type"), "text": [], "data": None}
            widget_type = widget["type"] or event.get("widget_type") or ""
            self.sent.append(widget_type)
            attributes = {"widget.id": str(widget_id), "widget.type": widget_type, "widget.seq": event.get("seq", 0)}
            if TRACE_PAYLOADS:
                content = "".join(widget["text"]) if widget["text"] else widget["data"]
                if content is not None:
                    attributes["widget.content"] = payload(content)
            self.span.add_event("widget", attributes)

        elif kind == "end":
            self.span.set_attribute("chat.widgets", self.sent)
            set_payload(self.span, "chat.full_response", event.get("full_response") or "")

        elif kind == "error":
            self.span.set_status(Status(StatusCode.ERROR, str(event.get("error", ""))[:300]))
            self.span.add_event("stream_error", {"error": redact_text(str(event.get("error", "")))[:1000]})


# ============================================================
# Model calls (services/llm_router_service.py, services/llm_agent_service.py)
# ============================================================

# the CUSTOMER PROFILE block of a reply prompt, up to the next label in capitals ("USER MESSAGE:", "TODAY:", ...).
# It is plain text, so the key-based masking cannot see its name, age, gender, income, occupation or CIBIL score.
_CUSTOMER_PROFILE_RE = re.compile(r"(CUSTOMER PROFILE:\n).*?(?=\n[A-Z][A-Z ]*(?:\([^)\n]*\))?:|\Z)", re.S)


def hide_customer_profile(prompt: str) -> str:
    return _CUSTOMER_PROFILE_RE.sub(r"\1[hidden]", prompt or "")


def record_llm_input(span_, system_prompt: str, user_prompt: str) -> None:
    # The system prompt is not recorded: it is fixed text from prompts/, the same on every call, and the largest
    # part of the input. Its size and a short hash tell which version a call used.
    system_prompt = system_prompt or ""
    set_attributes(
        span_,
        **{
            "llm.input.system_prompt_chars": len(system_prompt),
            "llm.input.system_prompt_sha": hashlib.sha256(system_prompt.encode()).hexdigest()[:12],
        },
    )
    set_payload(span_, "llm.input.user_prompt", hide_customer_profile(user_prompt))


def first_token_timer(span_, on_text):
    """on_text that also records llm.time_to_first_token_ms on the model span (the first streamed text)."""

    if on_text is None:
        return None

    started = time.perf_counter()
    seen = []

    def wrapper(text, *args, **kwargs):
        if not seen and text:
            seen.append(True)
            try:
                span_.set_attribute("llm.time_to_first_token_ms", round((time.perf_counter() - started) * 1000))
            except Exception:
                pass
        return on_text(text, *args, **kwargs)

    return wrapper


def record_llm_result(span_, result: dict, tokens: dict) -> None:
    set_attributes(
        span_,
        **{
            "gen_ai.response.reasoning_effort": result.get("effort"),
            "gen_ai.usage.input_tokens": tokens.get("input_tokens"),
            "gen_ai.usage.output_tokens": tokens.get("output_tokens"),
            "gen_ai.usage.cache_read_tokens": tokens.get("cache_read_tokens"),
            "gen_ai.usage.cache_write_tokens": tokens.get("cache_write_tokens"),
            "llm.calls": len(result.get("usage") or []),
            "llm.tools_used": result.get("tools_used"),
        },
    )
    set_payload(span_, "llm.output.text", result.get("text"))
    set_payload(span_, "llm.output.data", result.get("data"))
