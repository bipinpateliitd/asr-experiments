import asyncio
import contextlib
import json
import queue
import re
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from langchain_core.messages import HumanMessage

from config import CROSS_SELL_ENABLED
from graph.banking_graph import graph
from banking_apis.functions.get_account_details import note_session, select_account
from nodes.initialization_node import start_session_load
from nodes.memory_node import memory_service
from observability import tracing
from services import c360_db
from services.cross_sell_recommendation_service import build_cross_sell_recommendation
from services.memorag_service import kb_use
from services.warmup import warm_up
from utils import observability as log
from utils import insights
from utils import status
from utils.background import fire_and_forget, run_in_background

app = BedrockAgentCoreApp()

# at instance start, so the first customer's session load does not pay the Secrets Manager read and the DB connect
fire_and_forget(c360_db.warm_up_connection)

INIT_SIGNAL = "YXJjaMOtem8="
WIDGETS = {
    widget["widget_name"]: widget
    for widget in json.loads((Path(__file__).parent / "widget.json").read_text(encoding="utf-8"))
}
CAROUSEL = WIDGETS["multi_card"]
SINGLE_CARD_TYPE = "PRODUCT_CARD_SINGLE_PRICE"
# widgets that are not the answer: text in them doesn't count as a reply already sent (_produce)
NOT_ANSWER_WIDGETS = {"TITLE", "THINKING_STATUS"}
# at least this long between two status lines (THINKING_STATUS) reaching the middleware, so each one can be read;
# the wait is in invoke's send loop, so the graph keeps running meanwhile
STATUS_MIN_GAP_SECONDS = 0.7
CAROUSEL_TYPE = "PRODUCT_CARD_CAROUSEL"
# keeps every character so "".join(chunks) == text
CHUNK_RE = re.compile(r"\S+\s*")
_SENTINEL = object()

# emojis (pictographs, symbols, dingbats, flags, keycaps, joined sequences) and the spaces after them: never shown
EMOJI_RE = re.compile(
    "(?:[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌚⌛⏩-⏺️⃣]‍?)+[ \t]*"
)


def _clean(text: str) -> str:
    """The text without emojis."""

    return EMOJI_RE.sub("", text)


def _layout(text: str) -> str:
    """At most one blank line between paragraphs (blank lines with only spaces count). The blank line itself
    is sent as "&nbsp;" (see _BlankLines)."""

    text = re.sub(r"\n[ \t]+(?=\n)", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text)


# a list item: "- ", "* ", "+ ", "• ", "1. " or "1) ", indented or not; a whole line of only the marker is an
# empty one
BULLET_LINE = re.compile(r"[ \t]*(?:[-*+•]|\d{1,3}[.)])[ \t]")
BULLET_MARKER = re.compile(r"[ \t]*(?:[-*+•]|\d{1,3}[.)])")
# "# Title" and "## Heading" (or deeper)
HEADING1_LINE = re.compile(r"#[ \t]")
HEADING2_LINE = re.compile(r"#{2,6}[ \t]")
# the start of a line that may still turn out to be a list item or a heading once more of it arrives
OPEN_START = re.compile(r"[ \t]*(?:[-*+•]|\d{1,3}[.)]?)?|#{1,6}")


class _LineSpacing:
    """Spaces lists and headings the way the app's markdown styles need (answer.txt), also when the lines
    arrive in different chunks:

    - a blank line between a list and the text or heading after it: markdown reads a line written straight
      under a bullet as more of that bullet (a lazy continuation), so the app showed the closing sentence
      inside the last bullet. An indented line under a bullet (a nested bullet) stays in the list.
    - a blank line after "# Title" (heading1 has no margin of its own)
    - no blank line after "## Heading" (heading2 has its own margin): its text starts on the next line

    The start of each line is held back until it shows what the line is (at most a few characters);
    everything else passes straight through.
    """

    def __init__(self):
        self.last = ""          # what the last line sent was: "blank", "bullet", "indented", "text", "h1", "h2"
        self.in_list = False    # the last line sent was a bullet, or indented under one
        self.line = ""          # the start of the current line, not sent yet
        self.held = True        # the current line is not classified yet

    def _kind(self, done: bool) -> str | None:
        """What the current line is; None while its start can still become a bullet or a heading."""

        complete = done or self.line.endswith("\n")
        body = self.line.rstrip("\n")

        if not body.strip():
            return "blank" if complete else None
        if BULLET_LINE.match(body) or (complete and BULLET_MARKER.fullmatch(body)):
            return "bullet"
        if HEADING2_LINE.match(body):
            return "h2"
        if HEADING1_LINE.match(body):
            return "h1"
        if not complete and OPEN_START.fullmatch(body):
            return None

        return "indented" if body[0] in " \t" else "text"

    def _release(self, kind: str) -> str:

        out, ended = self.line, self.line.endswith("\n")
        self.line, self.held = "", ended

        if kind == "blank":
            # the text of a "## Heading" starts on the next line
            if self.last == "h2":
                return ""
            self.in_list = False
            self.last = kind
            return out

        if self.last == "h1" or (self.in_list and kind in ("text", "h1", "h2")):
            out = "\n" + out

        if kind != "indented":
            self.in_list = kind == "bullet"

        self.last = kind

        return out

    def feed(self, text: str) -> str:
        out = []

        for ch in text:

            if not self.held:
                out.append(ch)
                self.held = ch == "\n"
                continue

            self.line += ch
            kind = self._kind(done=False)

            if kind:
                out.append(self._release(kind))

        return "".join(out)

    def flush(self) -> str:
        """The held start of the last line, at the end of the reply."""

        if not self.line:
            return ""

        return self._release(self._kind(done=True))


class _BlankLines:
    """Each blank line sent as a line of "&nbsp;": the app's renderer does not show "\n\n" as a gap
    (obs/observations.txt), so "para\n\npara" goes out as "para\n&nbsp;\npara". Works across chunks."""

    def __init__(self):
        self.after_newline = False

    def feed(self, text: str) -> str:
        out = []

        for ch in text:
            out.append("&nbsp;\n" if ch == "\n" and self.after_newline else ch)
            self.after_newline = ch == "\n"

        return "".join(out)


class _NoBold:
    """Bold only in headings: "**" is dropped from every line that is not a "#" heading ("**Rate:** 6.25%" ->
    "Rate: 6.25%"); a single "*" (a bullet marker, a multiplication) stays. A "*" at the end of a chunk is held
    until the next one shows whether it starts a "**"."""

    def __init__(self):
        self.line_start = True
        self.heading = False
        self.star = False

    def feed(self, text: str) -> str:
        out = []

        for ch in text:

            if self.line_start:
                self.heading = ch == "#"

            self.line_start = ch == "\n"

            if ch == "*" and not self.heading:
                if self.star:
                    self.star = False
                else:
                    self.star = True
                continue

            if self.star:
                out.append("*")
                self.star = False

            out.append(ch)

        return "".join(out)

    def flush(self) -> str:
        star, self.star = self.star, False
        return "*" if star else ""


class _LeadBold:
    """The paragraph right under the reply's "# Title" sent in bold, one "**...**" per line ("# Title\n\nTop
    fact." -> "# Title\n\n**Top fact.**"). Only when "# Title" is the reply's first line, and only that one
    paragraph: it ends at a blank line, a heading or a bullet, and a "## Heading" or bullet straight under
    the title gets nothing. A reply without a title is left as it is. Runs after _NoBold (which would drop
    these "**"); works across chunks."""

    def __init__(self):
        self.state = "wait"    # wait: before the paragraph; title: in the "# Title" line; start: at the start
        #                        of a further line of the paragraph; lead: in the paragraph; done: nothing
        #                        more to do
        self.top = True        # nothing sent yet: a "# Title" here is the reply's title
        self.held = ""         # the start of a line not classified yet, or trailing spaces of a bold line

    def _open(self, done: bool) -> str | None:
        """The held start of a line before or in the paragraph: sent bold, sent as is, or None while it is
        unclear."""

        body = self.held
        if not done and OPEN_START.fullmatch(body):
            return None
        self.held = ""
        top, self.top = self.top, False
        if top:
            # the reply's first line: only a "# Title" gets a bold paragraph under it
            self.state = "title" if HEADING1_LINE.match(body) else "done"
            return body
        if BULLET_LINE.match(body) or body.startswith("#") or (done and BULLET_MARKER.fullmatch(body)):
            self.state = "done"
            return body
        self.state = "lead"
        return "**" + body + ("**" if done else "")

    def feed(self, text: str) -> str:
        out = []

        for ch in text:

            if self.state == "done":
                out.append(ch)

            elif self.state == "title":
                out.append(ch)
                if ch == "\n":
                    self.state = "wait"

            elif self.state in ("wait", "start"):
                if ch == "\n" and not self.held:
                    # a blank line: still waiting under the title, or the end of the paragraph
                    if self.state == "start":
                        self.state = "done"
                    out.append(ch)
                    continue
                self.held += ch
                if ch == "\n":
                    line = self.held.rstrip("\n")
                    self.held = line
                    sent = self._open(done=True)
                    out.append(sent + "\n")
                    if self.state == "lead":
                        self.state = "start"
                    elif self.state == "title":
                        self.state = "wait"
                    continue
                sent = self._open(done=False)
                if sent is not None:
                    out.append(sent)

            else:  # lead
                if ch == " " or ch == "\t":
                    self.held += ch          # "**" may not follow a space: held until more text comes
                elif ch == "\n":
                    self.held = ""
                    out.append("**\n")
                    self.state = "start"
                else:
                    out.append(self.held + ch)
                    self.held = ""

        return "".join(out)

    def flush(self) -> str:
        """The end of the reply: closes the bold paragraph, or sends a held line start."""

        held, self.held = self.held, ""

        if self.state == "lead":
            self.state = "done"
            return "**"

        if self.state in ("wait", "start") and held:
            self.held = held
            return self._open(done=True)

        return held


def _line_spacing(text: str) -> str:
    """_LineSpacing, _NoBold, _LeadBold and _BlankLines on a whole text."""

    spacing, no_bold, lead = _LineSpacing(), _NoBold(), _LeadBold()

    return _BlankLines().feed(
        lead.feed(no_bold.feed(spacing.feed(text) + spacing.flush()) + no_bold.flush()) + lead.flush()
    )

# the reply of a chat turn that failed before any text was sent (see _producer)
FALLBACK_REPLY = (
    "Sorry, something went wrong while I was putting that together. Please ask again in a moment, "
    "or call customer care on 1800 4100 if it's urgent."
)


def _fallback_end() -> dict:
    return {"type": "end", "relevant_questions": [], "full_response": FALLBACK_REPLY, "metadata": {"fallback": True}}


def _start(widget_id: str, widget_type: str) -> dict:
    return {"type": "widget_start", "widget_id": widget_id, "widget_type": widget_type}


def _end(widget_id: str, widget_type: str | None = None) -> dict:
    return {"type": "widget_end", "widget_id": widget_id, **({"widget_type": widget_type} if widget_type else {})}


def _widget_groups(events: list[dict]) -> list[list[dict]]:
    """A flat event list cut into its top-level widgets, start to end (a carousel with its cards is one)."""

    groups, current, depth = [], [], 0
    for event in events:
        current.append(event)
        if event.get("type") == "widget_start":
            depth += 1
        elif event.get("type") == "widget_end":
            depth -= 1
            if depth <= 0:
                groups.append(current)
                current, depth = [], 0
    if current:
        groups.append(current)
    return groups


def _widget_key(group: list[dict]) -> tuple:
    """What a widget shows: its type, its fixed ids (product cards; the per-response "w_..." ids are left out) and
    its content, so the same widget built twice has the same key however its text was chunked."""

    def piece(value):
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)

    ids = tuple(e.get("widget_id") for e in group
                if e.get("type") == "widget_start" and not str(e.get("widget_id", "")).startswith("w_"))
    content = "".join(piece(e.get("text") if "text" in e else e.get("data")) for e in group
                      if e.get("type") not in ("widget_start", "widget_end"))
    return group[0].get("widget_type") or "", ids, content.strip()


def _once(events: list[dict], sent: set) -> list[dict]:
    """The widgets not already sent in this response (sent: their keys, updated). A repeat is dropped, logged and
    put on the turn's trace span."""

    kept = []
    for group in _widget_groups(events):
        key = _widget_key(group)
        # the product cards in it (a carousel's own id left out): a card already sent is not sent again
        cards = {("card", i) for i in (key[1][1:] if len(key[1]) > 1 else key[1])}
        if key in sent or (cards and cards <= sent):
            log.warning("widget_duplicate_dropped", widget_type=key[0], fallback="dropped")
            tracing.current_span().add_event("widget_duplicate_dropped", {"widget_type": key[0]})
            continue
        sent.add(key)
        sent |= cards
        kept += group
    return kept


def _text_events(text: str) -> list[dict]:
    widget_id = f"w_{uuid.uuid4()}"
    return [
        _start(widget_id, "MD_TEXT"),
        *({"type": "content_delta", "widget_id": widget_id, "text": chunk} for chunk in CHUNK_RE.findall(text)),
        _end(widget_id),
    ]


def _debit_cards(widget_names: list[str]) -> list[dict]:
    """The debit card widgets of the turn, as product cards with no values."""

    names = [name for name in dict.fromkeys(widget_names) if name in WIDGETS and name != "multi_card"]
    return [{"widget_id": WIDGETS[name]["widget_id"], "widget_type": SINGLE_CARD_TYPE} for name in names]


def _card_events(cards: list[dict]) -> list[dict]:
    """Product cards ({"widget_id", "widget_type", "widget_data"?}): one card alone, more than one inside the
    carousel. A card with values (an offer's amount and rate, a credit limit) sends them as a json_delta."""

    events = []
    for card in cards:
        if card.get("widget_data"):
            events += _json_widget(card["widget_id"], card["widget_type"], card["widget_data"])
        else:
            events += [_start(card["widget_id"], card["widget_type"]), _end(card["widget_id"], card["widget_type"])]

    if len(cards) < 2:
        return events
    carousel_id = CAROUSEL["widget_id"]
    return [_start(carousel_id, CAROUSEL_TYPE), *events, _end(carousel_id)]


def _product_cards(result: dict) -> list[dict]:
    """Every product card of the turn, in one list: the debit cards, then the offers' cards (loans, then credit
    cards). Each card once."""

    cards = _debit_cards(result.get("widget_name") or []) + list(result.get("offer_widgets") or [])

    cards = list({card["widget_id"]: card for card in cards}.values())
    tracing.set_attributes(tracing.current_span(), **{
        "cards.count": len(cards),
        "cards.carousel": len(cards) > 1,
    })

    return cards


def _json_widget(widget_id: str, widget_type: str, data) -> list[dict]:
    return [
        _start(widget_id, widget_type),
        {"type": "json_delta", "widget_id": widget_id, "text": data},
        _end(widget_id, widget_type),
    ]


def _flag_events(result: dict) -> list[dict]:
    events = []

    transaction_widget = result.get("transaction_widget")
    if transaction_widget:
        events += _json_widget(
            transaction_widget["widget_id"], transaction_widget["widget_type"], transaction_widget["widget_data"]
        )
        # the widget's intro is plain text in the app (a markdown link shows raw there), so the capped-list
        # note with the Account activity deeplink is a separate MD_TEXT widget below the list
        if transaction_widget.get("note"):
            events += _text_events(transaction_widget["note"])

    # the widget shows the "requested" message on success, the error message on failure
    callback = result.get("callback_context") or {}
    text = callback.get("message") or callback.get("error_message")
    if result.get("callback_widget") and text:
        events += _json_widget(f"w_{uuid.uuid4()}", "CALLBACK", text)

    return events


def _init_events(crn: str, account_id: str, first_name: str, session_id: str) -> list[dict]:
    # the init call is the only one that carries account_id / first_name: save them on the session and ack at once
    try:
        state = {"crn": crn, "account_id": account_id, "middleware_account_id": account_id, "first_name": first_name,
                 "session_id": session_id}
        # session state is keyed by CRN and session id, so the same session id with another CRN is a separate session.
        # Only these ids are saved before the ack (in memory, fast); no API is called on this path.
        graph.update_state(
            {"configurable": {"thread_id": f"{crn}/{session_id}"}},
            {**{k: v for k, v in state.items() if v}, "session_started": True},
        )
        warmup_ok = True

        # background, so the init reply is not delayed:
        # - the profile, CIBIL score and account type (getCustomerDetails, Customer 360, getAccountDetails, at the
        #   same time); a chat turn collects the result in `classified`, before the answer, waiting while it runs
        # - the cross-sell recommendation (applied by the first turn that finds it ready)
        # - a warm-up of the deeplink index and embeddings
        # the account APIs read the account the app sent from now on (also the background cross-sell below)
        select_account(crn, account_id)
        start_session_load(state)
        # its last 3 digits in AgentCore Memory: the session finds the account again after a runtime restart
        if account_id:
            fire_and_forget(memory_service.save_session_account, crn, session_id, account_id)
        if CROSS_SELL_ENABLED:
            run_in_background(f"{crn}/{session_id}", "cross_sell_recommendation", build_cross_sell_recommendation, crn, account_id)
        fire_and_forget(warm_up)
    except Exception as exc:
        log.error("init_failed", exc_info=exc)
        warmup_ok = False

    tracing.current_span().set_attribute("init.warmup_ok", warmup_ok)

    widget_id = f"w_{uuid.uuid4()}"
    return [
        _start(widget_id, "INIT_ACK"),
        {"type": "content_delta", "widget_id": widget_id, "data": {"status": "received"}},
        _end(widget_id, "INIT_ACK"),
        {
            "type": "end",
            "relevant_questions": [],
            "full_response": "",
            "metadata": {"route": "INIT", "warmup_ok": warmup_ok},
        },
    ]


def _status_to_send(message_id: str, sent: set, answer_started: bool) -> str | None:
    """The status line to send for a status event, or None: never after the answer text started, each message once
    per turn, at most status.MAX_PER_TURN; a second calculation shows "Double-checking the calculation…"."""

    if answer_started or message_id not in status.MESSAGES or len(sent) >= status.MAX_PER_TURN:
        return None

    if message_id == status.CALCULATION and message_id in sent:
        message_id = status.SECOND_CALCULATION

    return None if message_id in sent else message_id


def _answer_events(query: str, crn: str, account_id: str, first_name: str, session_id: str):
    """Events of one chat turn. The answer text is sent while it is being written; cards, table and
    callback follow once the turn is complete."""

    turn = {"messages": [HumanMessage(query)], "crn": crn, "session_id": session_id, "user_query": query}
    # an API that has only the CRN can find the session's saved account after a runtime restart
    note_session(crn, session_id)
    # the account the app sent is the session's account: a chat call that carries one (only the init call does
    # today) moves the session to it
    if account_id:
        turn["middleware_account_id"] = account_id
        turn["account_id"] = account_id
    if first_name:
        turn["first_name"] = first_name

    text_widget_id = f"w_{uuid.uuid4()}"
    opened = False
    raw = ""          # the answer text exactly as the model wrote it
    shown = []        # what was sent to the client (after the paragraph rewrite)
    pending = ""      # trailing newlines held back: they may join the next chunk's newlines into one gap
    spacing = _LineSpacing()   # lists and headings spaced for the app, across chunks
    no_bold = _NoBold()           # bold only in headings, across chunks
    lead_bold = _LeadBold()       # the paragraph under the first "# Title" in bold, across chunks
    blank_lines = _BlankLines()   # blank lines sent as "&nbsp;", across chunks
    result = {}
    statuses = set()  # the status lines sent this turn (each once, at most status.MAX_PER_TURN)

    for mode, chunk in graph.stream(
        turn,
        {"configurable": {"thread_id": f"{crn}/{session_id}"}},
        stream_mode=["custom", "values"],
    ):

        if mode == "values":
            result = chunk
            # the latest state, for the turn_insight record even when the turn fails later (utils/insights.py)
            log.request_put("turn_state", chunk)
            continue

        # the session title (first two queries only): its own widget, sent as soon as it is made
        if chunk.get("type") == "session_title":
            title_widget_id = f"w_{uuid.uuid4()}"
            yield _start(title_widget_id, "TITLE")
            yield {"type": "content_delta", "widget_id": title_widget_id, "text": chunk["title"]}
            yield _end(title_widget_id)
            continue

        # what the bot is doing before the answer (utils/status.py): one THINKING_STATUS widget per line, the app
        # shows the newest in place of the last and clears it when the answer text starts. None once it has.
        if chunk.get("type") == "status":
            message_id = _status_to_send(chunk.get("id", ""), statuses, opened)

            if message_id:
                statuses.add(message_id)
                status_widget_id = f"w_{uuid.uuid4()}"
                yield _start(status_widget_id, "THINKING_STATUS")
                yield {"type": "content_delta", "widget_id": status_widget_id, "text": status.MESSAGES[message_id]}
                yield _end(status_widget_id)
            continue

        if chunk.get("type") != "text_delta":
            continue

        raw += chunk["text"]
        text = _clean(pending + chunk["text"])
        body = text.rstrip("\n")
        pending = text[len(body):]

        # no blank lines before the first words
        send = blank_lines.feed(lead_bold.feed(no_bold.feed(spacing.feed(_layout(body if opened else body.lstrip("\n"))))))

        if not send:
            continue

        if not opened:
            # time to first token, from the request arriving
            log.info("respond_streaming_started", node="answer", duration_ms=log.elapsed_ms())
            yield _start(text_widget_id, "MD_TEXT")
            opened = True

        shown.append(send)
        yield {"type": "content_delta", "widget_id": text_widget_id, "text": send}

    final = result.get("response") or ""

    if opened:

        # whatever the stream did not cover (normally only the held-back newline)
        rest = final[len(raw):] if final.startswith(raw) else ""

        if rest == "" and final != raw:
            log.warning("streamed_answer_mismatch")

        # trailing newlines at the very end are dropped
        tail = blank_lines.feed(lead_bold.feed(
            no_bold.feed(spacing.feed(_layout(_clean(pending + rest).rstrip("\n"))) + spacing.flush()) + no_bold.flush()
        ) + lead_bold.flush())

        if tail:
            shown.append(tail)
            yield {"type": "content_delta", "widget_id": text_widget_id, "text": tail}

        yield _end(text_widget_id)
        text = "".join(shown)

    else:

        # nothing was streamed (a tool call, or streaming not available): send the whole text
        text = _line_spacing(_layout(_clean(final).strip("\n")))

        # a transactions list shows its intro as its own header (widget_data.intro): the same line as a text
        # bubble above it showed twice in the app, so the widget alone is sent (full_response keeps the text). An
        # insights answer with the list of its transactions under it (with_text) sends both: the text is the answer
        # (an empty text, a callback turn whose message is in the CALLBACK widget, sends no text bubble)
        if text and (not result.get("transaction_widget") or result["transaction_widget"].get("with_text")):
            yield from _text_events(text)

    log.request_put("turn_reply", text)

    # every widget after the answer is sent once per response: the answer text is already out, so a note or a
    # card that repeats it, or any widget built twice, is dropped (_once)
    answer_sent = opened or not result.get("transaction_widget") or result["transaction_widget"].get("with_text")
    sent = {_widget_key(_text_events(text))} if text and answer_sent else set()
    tail = _card_events(_product_cards(result)) + _flag_events(result)

    # three follow-up suggestions as clickable chips: the text is the JSON array of the questions
    if result.get("follow_up_questions"):
        questions_widget_id = f"w_{uuid.uuid4()}"
        tail += [
            _start(questions_widget_id, "RELEVANT_QUESTIONS"),
            {
                "type": "content_delta",
                "widget_id": questions_widget_id,
                "text": json.dumps(result["follow_up_questions"], ensure_ascii=False),
            },
            _end(questions_widget_id),
        ]

    yield from _once(tail, sent)

    kb = kb_use()

    # the turn's outcome on its trace span too (the widgets themselves are span events, see _producer)
    tracing.set_attributes(
        tracing.current_span(),
        **{
            "chat.route": log.route_of(result),
            "chat.streamed": opened,
            "chat.apis": [str(api) for api in result.get("apis") or []],
            # the turn's MemoRAG searches (any node; services/memorag_service.kb_use): kb_context is not used here
            "chat.kb_documents": kb["records"],
            "chat.kb_searches": kb["searches"],
            "chat.kb_empty_searches": kb["empty_searches"],
            "chat.kb_indexes": kb["indexes"],
            "chat.kb_files": kb["files"],
            **{f"chat.{key}": value for key, value in log.request_usage().items()},
        },
    )

    # end-to-end time and the tokens of every model call of this turn (guardrail, HyDE, widgets, answer);
    # kept as a log line: the CloudWatch metric filters (latency, tokens) read it
    log.info(
        "response_complete",
        route=log.route_of(result),
        streamed=opened,
        response_chars=len(text),
        apis=result.get("apis") or [],
        kb_documents=kb["records"],
        kb_searches=kb["searches"],
        kb_empty_searches=kb["empty_searches"],
        duration_ms=log.elapsed_ms(),
        **log.request_usage(),
    )

    yield {"type": "end", "relevant_questions": [], "full_response": text, "metadata": {}}


# one turn at a time per session: a message sent while the previous turn is still running (a chip tapped twice
# during a 30-second card fetch) waits for it, so it reads that turn's saved state (card choice, transaction
# thread) instead of a half-written one. AgentCore keeps a session on one instance, so a process lock is enough.
_SESSION_LOCKS: "OrderedDict[str, threading.Lock]" = OrderedDict()
_SESSION_LOCKS_GUARD = threading.Lock()
_SESSION_LOCKS_MAX = 5000
# longer than the slowest turn; after it the turn goes ahead rather than leave the customer with no reply
SESSION_TURN_WAIT_SECONDS = 120


def _session_lock(key: str) -> threading.Lock:
    with _SESSION_LOCKS_GUARD:
        lock = _SESSION_LOCKS.get(key)

        if lock is None:
            lock = _SESSION_LOCKS[key] = threading.Lock()
            # drop the oldest idle sessions' locks
            while len(_SESSION_LOCKS) > _SESSION_LOCKS_MAX:
                oldest, old_lock = next(iter(_SESSION_LOCKS.items()))
                if old_lock.locked():
                    break
                _SESSION_LOCKS.pop(oldest)
        else:
            _SESSION_LOCKS.move_to_end(key)

        return lock


def _producer(q: queue.Queue, query: str, crn: str, account_id: str, first_name: str, session_id: str) -> None:
    """Runs the turn inside one trace span (chatbot.turn / chatbot.init): every graph node, model call and API
    call of the turn is a child span, and every widget sent to the app is a span event on it."""

    is_init = query == INIT_SIGNAL
    log.add_secret(account_id)

    with tracing.span(
        "chatbot.init" if is_init else "chatbot.turn",
        **{"chat.request_type": "INIT" if is_init else "CHAT", **tracing.identity(), "session.id": session_id},
    ) as span:
        if not is_init:
            tracing.set_payload(span, "chat.query", query)

        # the account id the middleware sent (the init call only), last 3 digits: compare with account.details_id
        # on the session.load span to see which account the account type was read from
        tracing.set_attributes(span, **{
            "session.account_id": tracing.last3(account_id),
            "session.account_id_sent": bool(account_id),
        })

        lock = _session_lock(f"{crn}/{session_id}")
        waited = log.elapsed_ms()
        acquired = lock.acquire(timeout=SESSION_TURN_WAIT_SECONDS)
        waited = (log.elapsed_ms() or 0) - (waited or 0)

        if waited > 50 or not acquired:
            log.warning("session_turn_waited", waited_ms=waited, acquired=acquired)
            tracing.set_attributes(span, **{"session.turn_waited_ms": waited, "session.turn_lock_acquired": acquired})

        try:
            _produce(q, query, crn, account_id, first_name, session_id, tracing.StreamRecorder(span))
        finally:
            if acquired:
                lock.release()


def _produce(q: queue.Queue, query: str, crn: str, account_id: str, first_name: str, session_id: str,
             recorder: "tracing.StreamRecorder") -> None:
    failed = False
    text_sent = False
    # the session title and the status lines are not an answer: a failure after them still gets the fallback reply
    title_widgets = set()

    # the stream's order: THINKING_STATUS lines as they come, then the TITLE (first two queries), then the TRACE
    # widget (the ids, tracing.trace_event), then the answer (MD_TEXT and the rest), then TRACE_SPANS, then end. The title and the trace event are held
    # back until the first answer event; a title made only after the answer started goes out when it is ready.
    try:
        trace_ids = tracing.trace_event(recorder.span)
    except Exception:  # tracing never breaks a turn
        trace_ids = {"type": "trace", "bot_session_id": session_id}

    # every span started in this turn's trace from here on is kept, for the trace_spans event before "end"
    tracing.start_collecting(recorder.span)

    seq = 0
    spans_sent = False
    widget_types = {}     # widget_id -> widget_type (widget_end / content_delta carry only the id)
    held = []             # the title's events, until the answer starts
    trace_pending = True  # the trace event not sent yet

    def send(event: dict, feed: bool = True) -> None:
        nonlocal seq
        seq += 1
        q.put({"seq": seq, **event})
        if feed:
            recorder.feed({"seq": seq, **event})

    def send_widget(widget_type: str, data: dict) -> None:
        """An id event as its own widget (TRACE / TRACE_SPANS), like THINKING_STATUS and TITLE: widget_start,
        one content_delta whose text is the JSON of the ids, widget_end. Not on the turn span's widget list."""

        widget_id = f"w_{uuid.uuid4()}"
        data = {k: v for k, v in data.items() if k != "type"}
        send(_start(widget_id, widget_type), feed=False)
        send({"type": "content_delta", "widget_id": widget_id, "text": json.dumps(data, ensure_ascii=False)}, feed=False)
        send(_end(widget_id), feed=False)

    def release() -> None:
        """The held title, then the trace ids: once, just before the first answer event."""

        nonlocal trace_pending
        for event in held:
            send(event)
        held.clear()
        if trace_pending:
            trace_pending = False
            send_widget("TRACE", trace_ids)

    def put(event: dict) -> None:
        """One event to the client (with its seq), in the order above; the turn's span tree (trace_spans) goes
        just before its last event (end, or error), once."""

        nonlocal spans_sent

        if event.get("type") == "widget_start":
            widget_types[event.get("widget_id")] = event.get("widget_type")
        kind = widget_types.get(event.get("widget_id")) if event.get("widget_id") else None

        if kind == "THINKING_STATUS":
            send(event)
            return

        if kind == "TITLE" and trace_pending:
            held.append(event)
            return

        release()

        if event.get("type") in ("end", "error") and not spans_sent and tracing.STREAM_SPANS:
            spans_sent = True
            try:
                send_widget("TRACE_SPANS", tracing.spans_event(recorder.span))
            except Exception:  # tracing never breaks a turn
                pass

        send(event)

    try:
        build = _init_events if query == INIT_SIGNAL else _answer_events
        args = (crn, account_id, first_name, session_id)
        events = build(*args) if query == INIT_SIGNAL else build(query, *args)
        for event in events:
            if event.get("widget_type") in NOT_ANSWER_WIDGETS:
                title_widgets.add(event["widget_id"])
            text_sent = text_sent or (event.get("type") == "content_delta" and event.get("widget_id") not in title_widgets)
            put(event)
    except Exception as exc:
        failed = True
        if log.is_throttling(exc):
            log.aws_error("bedrock_throttled", exc)
        log.error("unhandled_exception", exc_info=exc, duration_ms=log.elapsed_ms())
        tracing.fail(recorder.span, exc)

        # a chat turn that failed before any text reached the customer still gets a friendly reply, never
        # an empty one; once text was streamed it cannot be replaced, so only the error event follows
        if query != INIT_SIGNAL and not text_sent:
            for event in [*_text_events(FALLBACK_REPLY), _fallback_end()]:
                put(event)
        else:
            put({"type": "error", "error": str(exc)})
    finally:
        # nothing held back is lost, even on a turn that ended without an answer event
        with contextlib.suppress(Exception):
            release()
        tracing.stop_collecting(recorder.span)
        # one customer insight record per question (CUSTOMER_INSIGHTS_CAPTURE.md); never for the init call
        if query != INIT_SIGNAL:
            insights.emit_turn(recorder.sent, recorder.first_text_ms, failed)
        q.put(_SENTINEL)


def _request_id() -> str:
    """AgentCore's request id, so log lines match the runtime's own; "" when not available."""

    try:
        from bedrock_agentcore.runtime.context import BedrockAgentCoreContext

        return BedrockAgentCoreContext.get_request_id() or ""
    except Exception:
        return ""


@app.entrypoint
async def invoke(payload: dict, context):
    payload = payload or {}
    query = (payload.get("prompt") or "").strip()
    crn = str(payload.get("crn", ""))
    # init call sends accountId + firstName; later calls only send session id, crn and prompt
    account_id = str(payload.get("accountId") or "")
    first_name = str(payload.get("firstName") or "")
    session_id = str(payload.get("session_id") or getattr(context, "session_id", "") or "")
    # the middleware's id of this question: on every log line (query_id) and trace span (query.id)
    query_id = str(payload.get("queryId") or payload.get("query_id") or "")

    log.start_request(crn, session_id, _request_id(), query_id=query_id)

    if not crn or not session_id:
        log.warning("request_rejected", reason="crn and session_id are required")
        raise ValueError("crn and session_id are required")

    # active_requests: requests in flight on this instance (concurrency)
    log.info(
        "request_received",
        request_type="INIT" if query == INIT_SIGNAL else "CHAT",
        query_chars=len(query),
        active_requests=log.request_started(),
    )

    try:
        yield {"seq": 0, "type": "start", "session_id": session_id}

        q: queue.Queue = queue.Queue()
        # the producer thread keeps this request's crn / session / correlation id on its log lines
        threading.Thread(
            target=log.carry_context(_producer), args=(q, query, crn, account_id, first_name, session_id), daemon=True
        ).start()

        last_status = None  # time.monotonic() when the last status line was sent
        while True:
            event = await asyncio.to_thread(q.get)
            if event is _SENTINEL:
                break

            if event.get("type") == "widget_start" and event.get("widget_type") == "THINKING_STATUS":
                if last_status is not None:
                    wait = STATUS_MIN_GAP_SECONDS - (time.monotonic() - last_status)
                    if wait > 0:
                        await asyncio.sleep(wait)
                last_status = time.monotonic()

            yield event

    finally:
        log.request_finished()


if __name__ == "__main__":
    app.run()
