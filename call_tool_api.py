import copy
import json
import socket
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from urllib.parse import urlparse

import boto3
import requests
import requests.adapters
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from urllib3.connection import HTTPConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

from config import API_TIMEOUT_SECONDS, GATEWAY_TARGET, GATEWAY_URL, REGION

# Every banking API call that got no answer because the connection failed (reset, refused) or the gateway answered
# 5xx is retried up to API_RETRIES times, a retry starting only within API_RETRY_BUDGET_SECONDS of the first attempt.
# A connect timeout (no connection within API_CONNECT_TIMEOUT_SECONDS: the request was never sent) is retried too.
# A read timeout is not retried (it already took the whole timeout), nor an error the API itself answered, nor a tool
# in API_NO_RETRY_TOOLS: one that does something (a callback request), where a call that reached the API before the
# connection dropped would be done twice.
API_RETRIES = 3
API_RETRY_BUDGET_SECONDS = 10

# Opening the connection to the gateway (TCP connect + TLS handshake) may take at most this long; the read (the API's
# answer) keeps the call's own timeout (API_TIMEOUT_SECONDS, or the caller's). Without it a connection that hangs
# used the call's whole timeout and, being a timeout, was never retried; now it fails in 3 s and is retried at once.
API_CONNECT_TIMEOUT_SECONDS = 3
API_NO_RETRY_TOOLS = {"dialerLayerRequest"}

# A read-only API ("get...") asked twice with the same arguments in one request is called once: the second call (in
# the same node or another one, at the same time or later) gets a copy of the first one's answer. Only within the
# request (a chat turn), so no answer is ever older than the turn; an error answer is never reused (a later call
# tries again), nor any tool that does something (API_NO_RETRY_TOOLS).
_REUSE_STORE = "api_answers"
_reuse_lock = threading.Lock()
from observability import tracing
from utils import observability as log
from utils import status

SERVICE = "bedrock-agentcore"

# one slow call must not hold the others: a late answer is dropped, its thread ends on its own
_pool = ThreadPoolExecutor(max_workers=16, thread_name_prefix="gateway")

# Reused by every call: the TCP + TLS connection to the gateway stays open (keep-alive) instead of a new handshake per
# call, and the credentials are resolved once (they refresh themselves before they expire). One connection per worker.
#
# TCP keepalive ("ping-pong") on those pooled connections: after TCP_KEEPALIVE_IDLE_SECONDS without traffic the OS sends
# a probe every TCP_KEEPALIVE_INTERVAL_SECONDS. The answers keep firewalls / NAT / load balancers from silently
# dropping an idle connection (the next call on it then fails at once with "Connection reset by peer"), and a
# connection that is really gone is closed after TCP_KEEPALIVE_PROBES unanswered probes instead of being reused.
# The retry in _call_tool stays as the safety net for a reset that still happens.
TCP_KEEPALIVE_IDLE_SECONDS = 30
TCP_KEEPALIVE_INTERVAL_SECONDS = 10
TCP_KEEPALIVE_PROBES = 3

# A pooled connection unused for longer than this is closed and a fresh one opened for the next call. The gateway's
# front end closes idle connections on its own; a call sent on one at the moment it is closed fails within a few ms
# with "Connection reset by peer" and never reaches the gateway (nothing in its logs). Keepalive probes carry no data,
# so they do not keep an HTTP-idle connection open; not reusing old ones does. Cost: one TCP + TLS handshake for the
# first call after a quiet spell (tens of ms); the calls of one turn, close together, still share the connection.
POOL_MAX_IDLE_SECONDS = 10


def _keepalive_socket_options() -> list:
    """urllib3's default socket options (TCP_NODELAY) plus keepalive. The idle / interval / count options are set only
    where the OS has them (Linux, as on AgentCore Runtime: TCP_KEEPIDLE; macOS: TCP_KEEPALIVE)."""

    options = list(HTTPConnection.default_socket_options) + [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    idle = getattr(socket, "TCP_KEEPIDLE", None) or getattr(socket, "TCP_KEEPALIVE", None)

    if idle is not None:
        options.append((socket.IPPROTO_TCP, idle, TCP_KEEPALIVE_IDLE_SECONDS))
    if hasattr(socket, "TCP_KEEPINTVL"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, TCP_KEEPALIVE_INTERVAL_SECONDS))
    if hasattr(socket, "TCP_KEEPCNT"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, TCP_KEEPALIVE_PROBES))

    return options


class _RecyclingPoolMixin:
    """A connection pool that does not hand out a connection idle longer than POOL_MAX_IDLE_SECONDS: it is closed,
    and urllib3 opens a new one on the same object for the request (a closed connection reconnects)."""

    def _get_conn(self, timeout=None):
        conn = super()._get_conn(timeout)
        last_used = getattr(conn, "_gateway_last_used", None)

        if last_used is not None and not conn.is_closed and time.monotonic() - last_used > POOL_MAX_IDLE_SECONDS:
            conn.close()
            log.info("gateway_connection_recycled", idle_ms=int((time.monotonic() - last_used) * 1000))

        return conn

    def _put_conn(self, conn):
        if conn is not None:
            conn._gateway_last_used = time.monotonic()
        super()._put_conn(conn)


class _RecyclingHTTPSConnectionPool(_RecyclingPoolMixin, HTTPSConnectionPool):
    pass


class _RecyclingHTTPConnectionPool(_RecyclingPoolMixin, HTTPConnectionPool):
    pass


class _KeepAliveAdapter(requests.adapters.HTTPAdapter):
    """HTTPAdapter whose connections are opened with _keepalive_socket_options and never reused after
    POOL_MAX_IDLE_SECONDS idle."""

    def init_poolmanager(self, *args, **kwargs):
        kwargs["socket_options"] = _keepalive_socket_options()
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _RecyclingHTTPConnectionPool, "https": _RecyclingHTTPSConnectionPool,
        }


_http = requests.Session()
_http.mount("https://", _KeepAliveAdapter(pool_connections=1, pool_maxsize=16))
_credentials_lock = threading.Lock()
_credentials = None


def _signing_credentials():
    """The runtime role's credentials, frozen for one signature."""

    global _credentials

    with _credentials_lock:
        if _credentials is None:
            _credentials = boto3.Session(region_name=REGION).get_credentials()

    return _credentials.get_frozen_credentials()

# what every API function returns when the gateway call fails or times out
SERVICE_DOWN = {"status": "error", "message": "We're currently unable to process your request. Please try again in a little while."}


def _service_down(tool: str, reason: str, started: float, retry: bool = False) -> dict:
    """Tool-error envelope for a failed call; serviceDown marks a transport failure. retry: the call may be tried
    again (a connection failure or a 5xx, not a timeout) - read and removed by call_tool."""
    log.error("tool_call_error", tool=tool, service_down=True, reason=reason, duration_ms=log.ms(started))
    tracing.current_span().set_attribute("banking_api.error_reason", reason)
    return {"result": {"isError": True, "serviceDown": True, "content": [{"text": SERVICE_DOWN["message"]}]},
            "_retry": retry}


# arguments put on the API span by name (never an account or card account number)
TRACED_ARGS = ("from_date", "to_date", "card_last_four", "page_number", "limit")


def error_reason(raw: dict) -> str:
    """Why a call failed, from its envelope: the API's own error text (at most 300 characters)."""

    try:
        text = str(raw["result"]["content"][0]["text"])
    except (KeyError, IndexError, TypeError):
        text = "no error text"

    kind = "service down / no answer" if (raw.get("result") or {}).get("serviceDown") else "API returned an error"

    return f"{kind}: {text}"[:300]


def _reusable(tool: str) -> bool:
    return tool.startswith("get") and tool not in API_NO_RETRY_TOOLS


# a read-only API's answer that says success but whose body is not JSON (every wrapper json-loads it): an error
# answer instead, so the wrapper returns its service-down result and the rest of the turn goes on, rather than the
# json.loads in the wrapper raising and failing the whole answer
UNREADABLE_TEXT = "the API answered, but its response could not be read"


def _readable(tool: str, data) -> dict:
    result = data.get("result") if isinstance(data, dict) else None

    if not isinstance(result, dict) or result.get("isError"):
        return data

    try:
        json.loads(str((result.get("content") or [{}])[0].get("text")))
        return data
    except (TypeError, ValueError, AttributeError, IndexError):
        log.warning("tool_call_unreadable", tool=tool)
        return {"result": {"isError": True, "serviceDown": False, "content": [{"text": UNREADABLE_TEXT}]}}


def call_tool(tool_name: str, tool_args: dict, timeout: float | None = None) -> dict:
    """_call_tool, once per request for a read-only API and its arguments (see _REUSE_STORE)."""

    tool = tool_name.split("___")[-1]
    status.api_called(gateway_tool=tool)
    store = log.request_store(_REUSE_STORE) if _reusable(tool) else None

    if store is None:
        data = _call_tool(tool_name, tool_args, timeout)
        return _readable(tool, data) if _reusable(tool) else data

    key = tool + "|" + json.dumps(tool_args, sort_keys=True, default=str)

    with _reuse_lock:
        answer = store.get(key)
        first = answer is None
        if first:
            answer = store[key] = Future()

    if not first:
        # the same call is in flight or done this request: its answer, as a copy (the caller may change it)
        data = answer.result()
        log.info("tool_call_reused", tool=tool)
        return copy.deepcopy(data)

    try:
        data = _readable(tool, _call_tool(tool_name, tool_args, timeout))
    except BaseException as exc:
        with _reuse_lock:
            store.pop(key, None)
        answer.set_exception(exc)
        raise

    # an error is not kept: a later call in the request tries the API again (one waiting now gets this answer)
    if not isinstance(data, dict) or (data.get("result") or {}).get("isError"):
        with _reuse_lock:
            store.pop(key, None)

    answer.set_result(copy.deepcopy(data))

    return data


def _call_tool(tool_name: str, tool_args: dict, timeout: float | None = None) -> dict:
    """SigV4-signed MCP call; no answer within timeout (default API_TIMEOUT_SECONDS) counts as service down.

    tool_name is the API name ("getAccountDetails"). The gateway target always comes from config.GATEWAY_TARGET;
    a target written in the name is replaced, so every call goes to that target.

    Returns the gateway envelope. Timeouts, connection errors, 5xx answers, bad JSON
    and missing credentials come back as an isError envelope instead of raising.
    """
    # "getAccountDetails" (or "<any target>___getAccountDetails") -> "getAccountDetails"; the arguments
    # (crn, account id) are not logged
    tool = tool_name.split("___")[-1]

    # one trace span per call: the arguments and the response, masked (observability/tracing.py)
    with tracing.span(f"banking_api.{tool}", **{"banking_api.tool": tool}) as span:
        # whose call it is, and the arguments that decide what it reads (dates, card, page) as plain searchable
        # attributes; the whole request and response are the payloads below
        tracing.set_attributes(span, **tracing.identity(), **{
            f"banking_api.arg.{name}": str(tool_args[name]) for name in TRACED_ARGS if tool_args.get(name) not in (None, "")
        })
        tracing.remember_secrets(tool_args)
        tracing.set_payload(span, "banking_api.request", tool_args)

        # a connection failure, a connect timeout or a 5xx is retried (API_RETRIES); a read timeout, an error the
        # API answered and a tool that does something (API_NO_RETRY_TOOLS) are not
        first_attempt = time.monotonic()
        data = _call(tool, tool_args, timeout, span)
        attempt = 0

        while (isinstance(data, dict) and data.pop("_retry", False) and tool not in API_NO_RETRY_TOOLS and attempt < API_RETRIES
               and time.monotonic() - first_attempt < API_RETRY_BUDGET_SECONDS):
            attempt += 1
            # a short pause; the failed connection is dropped from the pool, so the retry opens a fresh one
            time.sleep(0.2 * attempt)
            log.warning("tool_call_retry", tool=tool, attempt=attempt)
            data = _call(tool, tool_args, timeout, span)

        if isinstance(data, dict):
            data.pop("_retry", None)

        if attempt:
            ok = not ((data.get("result") or {}).get("serviceDown"))
            tracing.set_attributes(span, **{"banking_api.retries": attempt, "banking_api.recovered": ok})
            if ok:
                log.info("tool_call_recovered", tool=tool, attempts=attempt + 1)

        result = data.get("result") if isinstance(data, dict) else None
        is_error = isinstance(result, dict) and bool(result.get("isError"))
        tracing.set_attributes(
            span,
            **{
                "banking_api.is_error": is_error,
                "banking_api.service_down": isinstance(result, dict) and bool(result.get("serviceDown")),
                "banking_api.response_chars": len(json.dumps(data, default=str)),
            },
        )
        tracing.set_payload(span, "banking_api.response", data)

        if is_error:
            # the API's own error text, next to the transport reason (banking_api.error_reason) when there is one
            tracing.set_attributes(span, **{"banking_api.error_text": tracing.redact_text(error_reason(data))})
            span.set_status(tracing.Status(tracing.StatusCode.ERROR, "tool returned an error"))

        return data


def _call(tool: str, tool_args: dict, timeout: float | None, span) -> dict:

    payload = {
        "jsonrpc": "2.0",
        "id": "tool-call",
        "method": "tools/call",
        "params": {"name": f"{GATEWAY_TARGET}___{tool}", "arguments": tool_args},
    }
    body = json.dumps(payload)

    timeout = timeout or API_TIMEOUT_SECONDS
    started = time.perf_counter()
    log.info("tool_call_started", tool=tool)

    def send():

        creds = _signing_credentials()

        aws_request = AWSRequest(
            method="POST",
            url=GATEWAY_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Host": urlparse(GATEWAY_URL).netloc,
            },
        )
        SigV4Auth(creds, SERVICE, REGION).add_auth(aws_request)

        # (connect, read): a short limit for opening the connection, the call's timeout for the answer
        response = _http.post(
            GATEWAY_URL, headers=dict(aws_request.headers), data=body,
            timeout=(min(API_CONNECT_TIMEOUT_SECONDS, timeout), timeout),
        )

        return response.status_code, response.json() if response.status_code < 500 else None

    try:
        # carry_context: the HTTP span of requests.post stays inside this trace
        status_code, data = _pool.submit(log.carry_context(send)).result(timeout=timeout)
        span.set_attribute("http.status_code", status_code)

        if status_code >= 500:
            return _service_down(tool, f"HTTP {status_code}", started, retry=True)

    except FutureTimeout:
        return _service_down(tool, f"no answer within {timeout} seconds", started)

    except Exception as exc:        # timeout, connection error, credentials, bad JSON
        # a connection that failed (reset, refused) or could not be opened in time (ConnectTimeout: nothing was sent)
        # is retried; a read timeout is not
        retry = (isinstance(exc, requests.exceptions.ConnectionError)
                 and (isinstance(exc, requests.exceptions.ConnectTimeout)
                      or not isinstance(exc, requests.exceptions.Timeout)))
        return _service_down(tool, f"{type(exc).__name__}: {exc}"[:300], started, retry=retry)

    # a json-rpc error (e.g. unknown tool name) has no "result" - shape it like a tool error
    if "result" not in data:
        log.error("tool_call_error", tool=tool, service_down=False, reason="json-rpc error", http_status=status_code, duration_ms=log.ms(started))
        return {"result": {"isError": True, "content": [{"text": json.dumps(data.get("error", data))}]}}

    if isinstance(data["result"], dict) and data["result"].get("isError"):
        log.error("tool_call_error", tool=tool, service_down=False, reason="tool returned an error", http_status=status_code, duration_ms=log.ms(started))
    else:
        log.info("tool_call_completed", tool=tool, status="ok", http_status=status_code, duration_ms=log.ms(started))

    return data
