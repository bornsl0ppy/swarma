from contextlib import ExitStack
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import socket
import threading

import pytest

from operator_bot import messages
from operator_bot.bot import OperatorBot
from operator_bot.bot_api import BotApi, BotApiError, Failure
from tests.checkouts import ROOT
from tests.test_operator_bot_messages import (DECLARED, ENDED, FAILURE_PAUSE, JOURNAL, MODEL_TEXT, NOTHING_WAITS,
                                              RESEED, REVIEWS, RUNNER_STOPPED, STATUS, STOPPED, USAGE_WAIT,
                                              telegram_length, visible_text)

TOKEN = "123456:test-token"
WINDOW = "window-1"
OPERATOR, JOURNAL_CHAT, STRANGER = 1001, -1002, 1003
POLL_SECONDS = 10


class Crash(BaseException):
    pass


class FakeTelegram:
    """Telegram's Bot API on a loopback port. getUpdates serves the updates nobody confirmed and confirms every update
    below the offset it is given, as Telegram does. sendMessage refuses every message to a chat in `unreachable`,
    checks the HTML parse mode when one is given and Telegram's length limit, and records each message it accepts."""

    def __init__(self):
        self.pending, self.sent, self.calls, self.refusals, self.rejected = [], [], [], [], []
        self.unreachable = {}
        telegram = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *arguments):
                pass

            def do_POST(self):
                parameters = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, body = telegram.answer(self.path, self.headers, parameters)
                encoded = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def message(self, update_id, text, chat=OPERATOR):
        self.pending.append({"update_id": update_id, "message": {"message_id": update_id, "chat": {"id": chat},
                                                                 "text": text}})

    def refuse(self, method, status, body, chat=None):
        """Refuse the next call of `method`, or with a chat the next message to that chat."""
        self.refusals.append((method, chat, status, body))

    def replies(self, chat=OPERATOR):
        return [message["text"] for message in self.sent if message["chat_id"] == chat]

    def polls(self):
        return [(parameters.get("offset"), parameters["timeout"]) for method, _, parameters in self.calls
                if method == "getUpdates"]

    def answer(self, path, headers, parameters):
        token, method = path.removeprefix("/bot").split("/")
        self.calls.append((method, headers["User-Agent"], parameters))
        if token != TOKEN:
            return 401, {"ok": False, "error_code": 401, "description": "Unauthorized"}
        refused = next((refused for refused in self.refusals
                        if refused[0] == method and refused[1] in (None, parameters.get("chat_id"))), None)
        if refused is not None:
            self.refusals.remove(refused)
            return refused[2:]
        if method == "getUpdates":
            if "offset" in parameters:
                self.pending = [update for update in self.pending if update["update_id"] >= parameters["offset"]]
            return 200, {"ok": True, "result": list(self.pending)}
        assert method == "sendMessage" and parameters.get("parse_mode", "HTML") == "HTML"
        if parameters["chat_id"] in self.unreachable:
            return self.unreachable[parameters["chat_id"]]
        try:
            shown = visible_text(parameters["text"]) if "parse_mode" in parameters else parameters["text"]
        except AssertionError as error:
            self.rejected.append(str(error))
            return 400, {"ok": False, "error_code": 400, "description": "Bad Request: can't parse entities"}
        if telegram_length(shown) > 4096:
            self.rejected.append("too long")
            return 400, {"ok": False, "error_code": 400, "description": "Bad Request: message is too long"}
        self.sent.append({"chat_id": parameters["chat_id"], "text": parameters["text"],
                          "parse_mode": parameters.get("parse_mode")})
        return 200, {"ok": True, "result": {"message_id": len(self.sent)}}


def html(chat, text):
    return {"chat_id": chat, "text": text, "parse_mode": "HTML"}


def refusal(status, description, **parameters):
    return status, {"ok": False, "error_code": status, "description": description} | (
        {"parameters": parameters} if parameters else {})


@dataclass(frozen=True)
class OutboxMessage:
    id: int
    window_id: str
    kind: str
    payload: dict
    created_at: datetime
    source: str = "operator"


class FakeLedger:
    """The ledger side of 5.7's seam: the runner's outbox and confirmation's, each numbered on its own, with a
    delivery unique per message and source, append-only pause and resume events per kind, and the status and review
    reads. `deliveries` holds the runner's outbox's delivered ids, `confirmation_deliveries` confirmation's."""

    def __init__(self):
        self.messages, self.deliveries, self.confirmation_deliveries, self.pause_events = [], [], [], []
        self.waiting_proposals, self.reviews = [], list(REVIEWS)

    def queue(self, kind, payload, window_id=WINDOW, created_at=datetime(2026, 10, 20, tzinfo=timezone.utc),
              source="operator"):
        number = 1 + sum(message.source == source for message in self.messages)
        self.messages.append(OutboxMessage(number, window_id, kind, payload, created_at, source))
        return number

    def operator_messages(self, window_id=None, *, undelivered=False):
        return self._outbox("operator", self.deliveries, window_id, undelivered)

    def confirmation_messages(self, window_id=None, *, undelivered=False):
        return self._outbox("confirmation", self.confirmation_deliveries, window_id, undelivered)

    def _outbox(self, source, delivered, window_id, undelivered):
        return [message for message in self.messages if message.source == source
                and window_id in (None, message.window_id) and not (undelivered and message.id in delivered)]

    def record_delivery(self, source, message_id):
        delivered = self.deliveries if source == "operator" else self.confirmation_deliveries
        if message_id in delivered:
            raise ValueError(f"The store rejected the write: {source} message {message_id} has a delivery already")
        delivered.append(message_id)

    def pause_window(self, window_id, kind):
        if kind not in self.active_pauses(window_id):
            self.pause_events.append((window_id, kind, "pause"))

    def resume_window(self, window_id):
        active = self.active_pauses(window_id)
        cleared = [kind for kind in active if kind != "review" or not self.waiting_proposals]
        self.pause_events.extend((window_id, kind, "resume") for kind in cleared)
        return {"cleared": cleared, "waiting_proposals": list(self.waiting_proposals) if "review" in active else []}

    def active_pauses(self, window_id):
        active = []
        for window, kind, event in self.pause_events:
            if window == window_id:
                active = [*active, kind] if event == "pause" else [other for other in active if other != kind]
        return active

    def window_status(self, window_id):
        return STATUS | {"pauses": self.active_pauses(window_id)}

    def latest_reviews(self, window_id, limit):
        return self.reviews[:limit]


class Clock:
    def __init__(self, now=datetime(2026, 10, 20, 12, tzinfo=timezone.utc)):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, **elapsed):
        self.now += timedelta(**elapsed)


@pytest.fixture
def telegram():
    fake = FakeTelegram()
    yield fake
    fake.server.shutdown()
    assert fake.rejected == []


@pytest.fixture
def ledger():
    return FakeLedger()


@pytest.fixture
def start(telegram, ledger, tmp_path):
    """Start the bot, or restart it, on the same ledger, Telegram and state file."""
    clock = Clock()

    def started(**changes):
        settings = dict(window_id=WINDOW, operator_chat=OPERATOR, journal_chat=JOURNAL_CHAT,
                        state_path=tmp_path / "state.json", token_expiry_path=tmp_path / "claude-token.expires",
                        clock=clock, poll_seconds=POLL_SECONDS)
        return OperatorBot(BotApi(TOKEN, telegram.url), ledger, **settings | changes)

    started.clock = clock
    return started


def test_each_chat_gets_its_outbox_in_id_order_with_journal_lines_in_the_journal_chat_and_each_delivery_after_its_send(
        telegram, ledger, start):
    queued = [("campaign_declared", DECLARED), ("journal", JOURNAL), ("journal", JOURNAL | {"batch": 8}),
              ("campaign_ended", ENDED)]
    for kind, payload in queued:
        ledger.queue(kind, payload)
    sends_when_recorded = []
    record_delivery = ledger.record_delivery

    def count_sends_then_record(source, message_id):
        sends_when_recorded.append(len(telegram.sent))
        record_delivery(source, message_id)

    ledger.record_delivery = count_sends_then_record
    bot = start()
    for _ in range(3):
        bot.step()
    for chat in (OPERATOR, JOURNAL_CHAT):
        assert telegram.replies(chat) == [messages.outbox_text(kind, WINDOW, payload) for kind, payload in queued
                                          if (kind == "journal") == (chat == JOURNAL_CHAT)]
    assert all(sent["parse_mode"] == "HTML" for sent in telegram.sent)
    assert ledger.deliveries == [1, 2, 4, 3] and sends_when_recorded == [1, 2, 3, 4]
    assert [timeout for _, timeout in telegram.polls()] == [0, POLL_SECONDS, POLL_SECONDS]


def test_both_outboxes_reach_their_chats_each_in_its_own_id_order_and_the_same_id_in_each_is_two_messages(
        telegram, ledger, start):
    from tests.test_operator_bot_messages import READ, READ_LINE

    created = datetime(2026, 10, 20, tzinfo=timezone.utc)
    queued = [("operator", "journal", JOURNAL), ("confirmation", "journal", READ_LINE),
              ("confirmation", "read", READ), ("operator", "reseed", RESEED)]
    for minutes, (source, kind, payload) in enumerate(queued):
        ledger.queue(kind, payload, created_at=created + timedelta(minutes=minutes), source=source)
    assert [(message.source, message.id) for message in ledger.messages] == [
        ("operator", 1), ("confirmation", 1), ("confirmation", 2), ("operator", 2)]
    bot = start()
    for _ in range(3):
        bot.step()

    def shown(source, kind, payload):
        render = messages.outbox_text if source == "operator" else messages.confirmation_text
        return render(kind, WINDOW, payload)

    for chat in (OPERATOR, JOURNAL_CHAT):
        assert telegram.replies(chat) == [shown(*message) for message in queued
                                          if (message[1] == "journal") == (chat == JOURNAL_CHAT)]
    assert sorted(ledger.deliveries) == sorted(ledger.confirmation_deliveries) == [1, 2]
    assert ledger.operator_messages(undelivered=True) == ledger.confirmation_messages(undelivered=True) == []


def test_a_journal_chat_that_refuses_holds_up_only_its_own_lines_and_each_chat_keeps_its_order(telegram, ledger,
                                                                                                 start):
    telegram.unreachable[JOURNAL_CHAT] = refusal(403, "Forbidden: bot is not a member of the channel chat")
    queued = [("journal", JOURNAL), ("paused", FAILURE_PAUSE), ("journal", JOURNAL | {"batch": 8}), ("reseed", RESEED)]
    for kind, payload in queued:
        ledger.queue(kind, payload)
    bot = start()
    for _ in range(3):
        bot.step()
    assert telegram.replies() == [messages.outbox_text(kind, WINDOW, payload) for kind, payload in queued[1::2]]
    assert telegram.replies(JOURNAL_CHAT) == [] and ledger.deliveries == [2, 4]
    del telegram.unreachable[JOURNAL_CHAT]
    start.clock.advance(seconds=OperatorBot.REFUSED_RETRY_SECONDS)
    for _ in range(2):
        bot.step()
    assert telegram.replies(JOURNAL_CHAT) == [messages.outbox_text(kind, WINDOW, payload)
                                              for kind, payload in queued[::2]]
    assert ledger.deliveries == [2, 4, 1, 3]


@pytest.mark.parametrize(("stuck", "name", "kind", "payload", "other"), [
    (JOURNAL_CHAT, "the journal chat", "journal", JOURNAL, OPERATOR),
    (OPERATOR, "the operator's chat", "reseed", RESEED, JOURNAL_CHAT)])
def test_a_chat_that_stays_unreachable_raises_one_alert_in_the_other_chat_per_outage(telegram, ledger, start, stuck,
                                                                                     name, kind, payload, other):
    refused = refusal(403, "Forbidden: bot was kicked from the group chat")
    telegram.unreachable[stuck] = refused
    created = datetime(2026, 10, 20, 11, 58, tzinfo=timezone.utc)
    ledger.queue(kind, payload, created_at=created)
    ledger.queue(kind, payload, created_at=created + timedelta(minutes=1))
    bot = start()
    failing_since = start.clock()
    bot.step()
    start.clock.advance(seconds=OperatorBot.UNREACHABLE_ALERT.total_seconds() - 1)
    bot.step()
    assert telegram.replies(other) == []
    start.clock.advance(seconds=1)
    bot.step()
    alert = messages.stuck_chat_text(name, 2, created, failing_since,
                                     "Telegram sendMessage failed: Forbidden: bot was kicked from the group chat")
    assert telegram.replies(other) == [alert]
    start.clock.advance(hours=5)
    bot.step()
    assert telegram.replies(other) == [alert] and ledger.deliveries == []
    del telegram.unreachable[stuck]
    start.clock.advance(seconds=OperatorBot.REFUSED_RETRY_SECONDS)
    for _ in range(2):
        bot.step()
    assert ledger.deliveries == [1, 2]
    telegram.unreachable[stuck] = refused
    ledger.queue(kind, payload)
    bot.step()
    start.clock.advance(seconds=OperatorBot.UNREACHABLE_ALERT.total_seconds())
    bot.step()
    assert len(telegram.replies(other)) == 2 and ledger.deliveries == [1, 2]


def test_a_message_telegram_refuses_for_its_content_goes_out_once_more_as_plain_text_before_it_counts_as_stuck(
        telegram, ledger, start):
    hostile = ENDED | {"narrative": MODEL_TEXT}
    ledger.queue("campaign_ended", hostile)
    ledger.queue("reseed", RESEED)
    entities = refusal(400, "Bad Request: can't parse entities: Unsupported start tag \"a\" at byte offset 0")
    telegram.refuse("sendMessage", *entities)
    bot = start()
    bot.step()
    shown = messages.outbox_text("campaign_ended", WINDOW, hostile)
    assert telegram.sent == [{"chat_id": OPERATOR, "text": messages.plain_text(shown), "parse_mode": None}]
    assert MODEL_TEXT in telegram.sent[0]["text"] and ledger.deliveries == [1]
    telegram.refuse("sendMessage", *entities)
    telegram.refuse("sendMessage", *entities)
    bot.step()
    start.clock.advance(seconds=OperatorBot.REFUSED_RETRY_SECONDS - 1)
    bot.step()
    assert ledger.deliveries == [1]
    start.clock.advance(seconds=1)
    bot.step()
    assert ledger.deliveries == [1, 2] and telegram.sent[-1] == html(OPERATOR, messages.outbox_text("reseed", WINDOW,
                                                                                                   RESEED))
    assert ["parse_mode" in parameters for method, _, parameters in telegram.calls if method == "sendMessage"] == [
        True, False, True, False, True]


def test_a_crash_between_sending_and_recording_repeats_that_one_message_and_no_other(telegram, ledger, start):
    first, second, third = (ledger.queue("journal", JOURNAL | {"batch": batch}) for batch in (1, 2, 3))
    bot = start()
    bot.step()
    record_delivery = ledger.record_delivery

    def crash_once(source, message_id):
        ledger.record_delivery = record_delivery
        raise Crash

    ledger.record_delivery = crash_once
    with pytest.raises(Crash):
        bot.step()
    restarted = start()
    for _ in range(3):
        restarted.step()
    batches = [int(message["text"].split("batch=")[1].split()[0]) for message in telegram.sent]
    assert batches == [1, 2, 2, 3] and ledger.deliveries == [first, second, third]


def test_flood_control_and_transient_failures_hold_up_only_their_chat_for_their_wait_while_commands_are_answered(
        telegram, ledger, start):
    ledger.queue("journal", JOURNAL)
    ledger.queue("reseed", RESEED)
    telegram.refuse("sendMessage", *refusal(429, "Too Many Requests: retry after 30", retry_after=30),
                    chat=JOURNAL_CHAT)
    bot = start()
    bot.step()
    assert ledger.deliveries == [2] and telegram.polls()[-1] == (None, POLL_SECONDS)
    start.clock.advance(seconds=25)
    telegram.message(1, "/status")
    bot.step()
    assert telegram.replies()[1:] == [messages.status_text(WINDOW, ledger.window_status(WINDOW), [
        ("the operator's chat", 0, None), ("the journal chat", 1, timedelta(hours=12, seconds=25))])]
    assert ledger.deliveries == [2] and telegram.polls()[-1] == (None, 5)
    start.clock.advance(seconds=5)
    bot.step()
    assert ledger.deliveries == [2, 1] and telegram.polls()[-1] == (2, POLL_SECONDS)
    telegram.refuse("sendMessage", 502, b"<html>Bad Gateway</html>", chat=JOURNAL_CHAT)
    ledger.queue("journal", JOURNAL | {"batch": 8})
    ledger.queue("usage_wait", USAGE_WAIT)
    bot.step()
    assert ledger.deliveries == [2, 1, 4]
    start.clock.advance(seconds=OperatorBot.RETRY_SECONDS - 1)
    bot.step()
    assert ledger.deliveries == [2, 1, 4] and telegram.polls()[-1] == (None, 1)
    start.clock.advance(seconds=1)
    bot.step()
    assert ledger.deliveries == [2, 1, 4, 3]


@pytest.mark.parametrize("method", ["sendMessage", "getUpdates"])
@pytest.mark.parametrize("token_error", [refusal(401, "Unauthorized"), refusal(404, "Not Found")])
def test_a_refused_token_stops_the_bot_with_a_failure_status_wherever_telegram_refuses_it(telegram, ledger, start,
                                                                                          method, token_error):
    ledger.queue("reseed", RESEED)
    telegram.refuse(method, *token_error)
    bot = start(sleep=lambda seconds: None)
    step = bot.step

    def at_most_three_passes():
        if len(telegram.polls()) >= 3:
            raise Crash
        step()

    bot.step = at_most_three_passes
    with pytest.raises(SystemExit) as exited:
        bot.run()
    assert exited.value.code not in (None, 0) and "refused the bot's token" in str(exited.value.code)
    assert TOKEN not in str(exited.value.code)


def test_a_reply_refused_for_its_content_goes_out_as_plain_text_and_one_refused_again_or_by_its_chat_is_dropped(
        telegram, ledger, start):
    entities = refusal(400, "Bad Request: can't parse entities: Can't find end tag corresponding to start tag \"b\"")
    telegram.refuse("sendMessage", *entities, chat=OPERATOR)
    telegram.message(1, "/batches")
    bot = start()
    bot.step()
    reviews = messages.batches_text(WINDOW, REVIEWS[:3])
    assert telegram.sent == [{"chat_id": OPERATOR, "text": messages.plain_text(reviews), "parse_mode": None}]
    for refused in (entities, entities, refusal(403, "Forbidden: bot was blocked by the user")):
        telegram.refuse("sendMessage", *refused, chat=OPERATOR)
    telegram.message(2, "/batches")
    telegram.message(3, "/pause")
    bot.step()
    bot.step()
    assert len(telegram.sent) == 1 and ledger.pause_events == [(WINDOW, "operator", "pause")]
    assert telegram.polls()[-1] == (4, POLL_SECONDS) and telegram.pending == []


def test_a_reply_that_fails_for_now_is_answered_again_on_the_next_pass(telegram, ledger, start):
    telegram.refuse("sendMessage", 502, b"<html>Bad Gateway</html>", chat=OPERATOR)
    telegram.message(1, "/pause")
    bot = start()
    with pytest.raises(BotApiError):
        bot.step()
    bot.step()
    assert telegram.replies() == [messages.PAUSE_STORED] and ledger.pause_events == [(WINDOW, "operator", "pause")]


def test_status_shows_how_long_the_oldest_undelivered_message_of_each_chat_has_waited(telegram, ledger, start):
    telegram.unreachable[JOURNAL_CHAT] = refusal(403, "Forbidden: bot was kicked from the group chat")
    now = start.clock()
    ledger.queue("journal", JOURNAL, created_at=now - timedelta(hours=2, minutes=5))
    ledger.queue("journal", JOURNAL | {"batch": 8}, created_at=now - timedelta(minutes=1))
    bot = start()
    bot.step()
    telegram.message(1, "/status")
    bot.step()
    assert telegram.replies() == [messages.status_text(WINDOW, ledger.window_status(WINDOW), [
        ("the operator's chat", 0, None), ("the journal chat", 2, timedelta(hours=2, minutes=5))])]


def test_only_the_operators_chat_is_obeyed(telegram, ledger, start):
    telegram.message(1, "/pause", chat=STRANGER)
    telegram.message(2, "/pause", chat=JOURNAL_CHAT)
    telegram.message(3, "/status")
    bot = start()
    bot.step()
    assert ledger.pause_events == []
    assert [message["chat_id"] for message in telegram.sent] == [OPERATOR]
    bot.step()
    assert telegram.polls()[-1][0] == 4 and telegram.pending == []


def test_each_command_goes_through_the_seam_and_anything_else_gets_the_one_line_help(telegram, ledger, start):
    for update_id, text in enumerate(["/status", "/batches", "/pause", "/pause", "/resume", "/resume", "/start",
                                      "pause please", "", "/status@schwarma_bot now"], 1):
        telegram.message(update_id, text)
    start().step()
    status = messages.status_text(WINDOW, STATUS | {"pauses": []}, NOTHING_WAITS)
    assert telegram.replies() == [
        status, messages.batches_text(WINDOW, REVIEWS[:3]), messages.PAUSE_STORED, messages.PAUSE_STORED,
        "Cleared: operator (pending until campaign 3 ends).", "No pause to clear.", messages.HELP, messages.HELP,
        messages.HELP, status]
    assert ledger.pause_events == [(WINDOW, "operator", "pause"), (WINDOW, "operator", "resume")]


def test_status_and_resume_say_whether_the_operator_pause_is_pending_until_the_campaign_ends_or_in_effect(
        telegram, ledger, start):
    running = {"campaign_running": True}
    ledger.window_status = lambda window_id: STATUS | {"pauses": ledger.active_pauses(window_id)} | running
    telegram.message(1, "/pause")
    telegram.message(2, "/status")
    bot = start()
    bot.step()
    running["campaign_running"] = False
    telegram.message(3, "/status")
    telegram.message(4, "/resume")
    bot.step()
    pending, in_effect = (reply.splitlines()[6] for reply in telegram.replies()[1:3])
    assert (pending, in_effect) == ("Pauses: operator (pending until campaign 3 ends)", "Pauses: operator (in effect)")
    assert telegram.replies()[3] == "Cleared: operator (in effect)."


def test_resume_leaves_a_review_pause_until_every_proposal_has_a_disposition_and_names_the_windows_stop(
        telegram, ledger, start):
    ledger.pause_window(WINDOW, "review")
    ledger.pause_window(WINDOW, "operator")
    ledger.waiting_proposals = ["funding_skew"]
    ledger.window_status = lambda window_id: STATUS | {"pauses": ledger.active_pauses(window_id), "stop": "trial_cap"}
    telegram.message(1, "/resume")
    start().step()
    assert telegram.replies() == [messages.resume_text({"cleared": ["operator"], "waiting_proposals": ["funding_skew"]},
                                                       ledger.window_status(WINDOW))]
    assert ledger.active_pauses(WINDOW) == ["review"]


def test_a_duplicate_update_is_handled_once_in_one_poll_or_when_served_again_to_a_poll_without_an_offset(
        telegram, ledger, start):
    telegram.message(5, "/pause")
    telegram.message(5, "/pause")
    bot = start()
    bot.step()
    bot.step()
    telegram.message(5, "/pause")
    bot.step()
    assert telegram.polls() == [(None, POLL_SECONDS), (6, POLL_SECONDS), (None, POLL_SECONDS)]
    assert telegram.replies() == [messages.PAUSE_STORED]
    assert ledger.pause_events == [(WINDOW, "operator", "pause")]


def test_a_restart_mid_pause_applies_the_pause_once_answers_once_and_the_pause_survives_later_restarts(
        telegram, ledger, start):
    pause_window = ledger.pause_window

    def apply_then_crash(window_id, kind):
        pause_window(window_id, kind)
        ledger.pause_window = pause_window
        raise Crash

    ledger.pause_window = apply_then_crash
    telegram.message(7, "/pause")
    with pytest.raises(Crash):
        start().step()
    restarted = start()
    restarted.step()
    restarted.step()
    assert telegram.replies() == [messages.PAUSE_STORED]
    again = start()
    again.step()
    telegram.message(8, "/status")
    again.step()
    paused = messages.status_text(WINDOW, STATUS | {"pauses": ["operator"]}, NOTHING_WAITS)
    assert telegram.replies() == [messages.PAUSE_STORED, paused]
    assert ledger.pause_events == [(WINDOW, "operator", "pause")]


def test_a_crash_after_a_reply_but_before_the_state_is_written_repeats_only_that_reply(telegram, ledger, start,
                                                                                         monkeypatch):
    telegram.message(1, "/pause")
    telegram.message(2, "/status")
    bot = start()
    original_replace = Path.replace
    calls = []

    def crash_on_second_write(path, target):
        calls.append(target)
        if len(calls) == 2:
            raise Crash
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", crash_on_second_write)
    with pytest.raises(Crash):
        bot.step()
    monkeypatch.setattr(Path, "replace", original_replace)
    start().step()
    status = messages.status_text(WINDOW, STATUS | {"pauses": ["operator"]}, NOTHING_WAITS)
    assert telegram.replies() == [messages.PAUSE_STORED, status, status]
    assert ledger.pause_events == [(WINDOW, "operator", "pause")]


def test_the_offset_confirms_handled_updates_and_is_dropped_after_a_quiet_poll_so_a_lower_id_still_arrives(
        telegram, ledger, start, tmp_path):
    telegram.message(1000, "/status")
    bot = start()
    bot.step()
    assert json.loads((tmp_path / "state.json").read_text()) == {
        "offset": 1001, "handled_update_ids": [1000], "claude_token_expiry_warned": None}
    bot.step()
    assert json.loads((tmp_path / "state.json").read_text())["offset"] is None
    telegram.message(5, "/pause")
    start().step()
    assert ledger.pause_events == [(WINDOW, "operator", "pause")]
    assert telegram.polls() == [(None, POLL_SECONDS), (1001, POLL_SECONDS), (None, POLL_SECONDS)]
    assert json.loads((tmp_path / "state.json").read_text())["handled_update_ids"] == [1000, 5]


def test_the_state_keeps_the_newest_hundred_handled_update_ids(telegram, ledger, start, tmp_path):
    for update_id in range(1, 151):
        telegram.message(update_id, "/start")
    start().step()
    handled = json.loads((tmp_path / "state.json").read_text())["handled_update_ids"]
    assert handled == list(range(51, 151)) and len(telegram.replies()) == 150


def test_a_failed_poll_waits_before_the_next_one(telegram, ledger, start):
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 2:
            raise Crash

    telegram.refuse("getUpdates", 502, {"ok": False, "error_code": 502, "description": "Bad Gateway"})
    telegram.refuse("getUpdates", 429, {"ok": False, "error_code": 429, "description": "Too Many Requests",
                                        "parameters": {"retry_after": 7}})
    with pytest.raises(Crash):
        start(sleep=sleep).run()
    assert slept == [OperatorBot.RETRY_SECONDS, 7]


def test_the_claude_token_warning_goes_out_once_a_month_ahead_and_again_for_a_new_token(telegram, ledger, start,
                                                                                       tmp_path):
    expiry = tmp_path / "claude-token.expires"
    start().step()
    expiry.write_text("2027-10-20\n")
    start.clock.now = datetime(2027, 9, 19, 23, 59, tzinfo=timezone.utc)
    bot = start()
    bot.step()
    assert telegram.replies() == []
    start.clock.advance(minutes=1)
    bot.step()
    bot.step()
    start().step()
    warning = messages.claude_token_text(date(2027, 10, 20), today=date(2027, 9, 20))
    assert telegram.replies() == [warning]
    expiry.write_text("2028-10-19\n")
    start.clock.now = datetime(2028, 9, 19, 8, tzinfo=timezone.utc)
    start().step()
    assert telegram.replies() == [warning, messages.claude_token_text(date(2028, 10, 19), today=date(2028, 9, 19))]


@pytest.mark.parametrize("problem", ["missing", "a timestamp", "empty", "binary", "a directory"])
def test_a_missing_unreadable_or_malformed_token_expiry_file_is_logged_once_and_never_stops_the_bot(
        telegram, ledger, start, tmp_path, caplog, problem):
    expiry = tmp_path / "claude-token.expires"
    if problem == "a timestamp":
        expiry.write_text("2027-10-20T00:00:00Z\n")
    elif problem == "empty":
        expiry.write_text("")
    elif problem == "binary":
        expiry.write_bytes(b"\xff\xfe\x00")
    elif problem == "a directory":
        expiry.mkdir()
    ledger.queue("reseed", RESEED)
    bot = start()
    with caplog.at_level(logging.WARNING, logger="operator_bot.bot"):
        for _ in range(3):
            bot.step()
    assert ledger.deliveries == [1] and telegram.replies() == [messages.outbox_text("reseed", WINDOW, RESEED)]
    assert len([record for record in caplog.records if "expiry" in record.getMessage()]) == 1


@pytest.mark.parametrize("backend", ["local", "postgres"])
def test_the_bot_sends_the_outbox_and_answers_commands_through_the_real_store_on_postgres_as_its_own_role(
        backend, telegram, tmp_path):
    from swarms.trading.store import Caller, CallStep, OperatorMessage, RunDeclaration, Store, trials_sha256
    from tests.postgres_ledgers import postgres_ledger, server_url

    with ExitStack() as stack:
        if backend == "local":
            store = bot_store = Store.local(tmp_path / "ledger.sqlite3")
        else:
            ledger = stack.enter_context(postgres_ledger(server_url()))
            store, bot_store = Store.postgres(ledger.runner), Store.postgres(ledger.bot)
            stack.callback(bot_store.close)
        stack.callback(store.close)
        campaign_id = store.declare_loop_campaign(
            window_id=WINDOW, number=1, search_start=datetime(2022, 10, 1, tzinfo=timezone.utc),
            search_end=datetime(2025, 10, 1, tzinfo=timezone.utc), declaration={"provider": "anthropic"},
            campaign_limit=10,
            announcement=OperatorMessage(kind="campaign_declared", payload=DECLARED | {"campaign": 1}))
        batch = store.declare_batch(campaign_id, sequence=1, hypothesis={"id": "h1", "mechanism": "drift"},
                                    runs=[RunDeclaration(spec={"variation": number}) for number in range(5)])
        step = CallStep(window_id=WINDOW, campaign_number=1, batch_sequence=1, name="review")
        caller = Caller(role="anthropic.reporter", model="claude-sonnet-5-5", knowledge_cutoff=date(2026, 6, 30),
                        code_version="c" * 64, roles_sha256="b" * 64)
        asked = dict(prompt_sha256="a" * 64, schema_sha256="d" * 64, prompt_bytes=100, output_bound=65_536)
        failed = store.begin_call(step, caller, **asked)
        store.end_call(failed.id, outcome="call_failure", error="schwarma-ask exited 1: <timeout> & no answer",
                       alert=OperatorMessage(kind="call_failures", payload={
                           "provider": "anthropic", "role": "anthropic.reporter",
                           "step": {"campaign": 1, "batch": 1, "name": "review"}, "failures": 1,
                           "last_error": "schwarma-ask exited 1: <timeout> & no answer"}))
        attempt = store.begin_call(step, caller, **asked)
        store.end_call(attempt.id, outcome="answered", response='{"text": "Flat after costs."}',
                       answer={"text": "Flat after costs."})
        for trial in batch.pending:
            store.record_summary(trial.id, {"dsr": 0.1})
        store.record_review(batch.id, attempt_id=attempt.id, review={"text": "Flat after costs."})
        store.record_stop(WINDOW, STOPPED)
        store.pause_window(WINDOW, "failures", detail={"failures": FAILURE_PAUSE["failures"]})
        store.queue_message(WINDOW, OperatorMessage(kind="stopped", payload=RUNNER_STOPPED))
        outbox = store.operator_messages()
        bot = OperatorBot(BotApi(TOKEN, telegram.url), bot_store, window_id=WINDOW, operator_chat=OPERATOR,
                          journal_chat=JOURNAL_CHAT, state_path=tmp_path / "state.json",
                          token_expiry_path=tmp_path / "claude-token.expires", clock=Clock())
        for _ in outbox:
            bot.step()
        assert [message.kind for message in outbox] == [
            "campaign_declared", "journal", "call_failures", "window_stopped", "paused", "stopped"]
        for chat in (OPERATOR, JOURNAL_CHAT):
            assert telegram.replies(chat) == [messages.outbox_text(message.kind, message.window_id, message.payload)
                                              for message in outbox
                                              if (message.kind == "journal") == (chat == JOURNAL_CHAT)]
        assert store.operator_messages(undelivered=True) == []
        assert not any("<pre>{" in sent["text"] for sent in telegram.sent)
        [journal_line] = telegram.replies(JOURNAL_CHAT)
        assert f"trials_sha256={trials_sha256(trial.id for trial in batch.pending)}" in journal_line
        assert "Last error: schwarma-ask exited 1: &lt;timeout&gt; &amp; no answer" in telegram.replies()[1]
        status = messages.status_text(WINDOW, store.window_status(WINDOW), NOTHING_WAITS)
        reviews = messages.batches_text(WINDOW, store.latest_reviews(WINDOW, OperatorBot.REVIEWS_SHOWN))
        for update_id, text in enumerate(["/status", "/batches", "/pause", "/resume"], 1):
            telegram.message(update_id, text)
        bot.step()
        assert telegram.replies()[-4:] == [
            status, reviews, messages.PAUSE_STORED,
            "Cleared: operator, failures (pending until campaign 1 ends).\nThe window stays stopped (trial cap "
            "reached); only a protocol change or the next window lifts that."]
        assert status.startswith("<b>Status of window-1</b>\nCampaign 1, batch 1\n")
        assert "Pauses: failures (pending until campaign 1 ends)" in status.splitlines()
        assert "<b>Campaign 1, batch 1</b>, hypothesis h1" in reviews and "Flat after costs." in reviews
        assert [(event.kind, event.event) for event in store.pause_events(WINDOW)] == [
            ("failures", "pause"), ("operator", "pause"), ("operator", "resume"), ("failures", "resume")]


def test_the_alert_entry_point_sends_the_failed_units_name_straight_to_the_operator_without_the_ledger(
        telegram, monkeypatch):
    from operator_bot import __main__ as entry

    monkeypatch.setattr(entry, "BotApi", lambda token: BotApi(token, telegram.url))
    monkeypatch.setattr(entry, "Store", None)
    entry.main(["alert", "schwarma-runner.service"],
               {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OPERATOR_CHAT_ID": str(OPERATOR)})
    assert telegram.sent == [html(OPERATOR, messages.unit_failed_text("schwarma-runner.service"))]
    with pytest.raises(SystemExit, match="TELEGRAM_OPERATOR_CHAT_ID is not set; on the host it lives in "
                                         "/etc/schwarma/bot.env"):
        entry.main(["alert", "schwarma-runner.service"], {"TELEGRAM_BOT_TOKEN": TOKEN})


def test_the_bot_refuses_to_start_on_a_restored_ledger_until_the_journal_reconciles_it_while_alerts_still_go(
        telegram, monkeypatch, tmp_path, capsys):
    from operator_bot import __main__ as entry
    from scripts.restore_ledger import mark

    marker = tmp_path / "ledger-restored"
    mark("schwarma", marker=marker)

    def unreachable(*arguments, **keywords):
        raise AssertionError("the bot reached Telegram or the ledger")

    monkeypatch.setattr(entry, "BotApi", unreachable)
    monkeypatch.setattr(entry, "Store", None)
    environment = {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_OPERATOR_CHAT_ID": str(OPERATOR),
                   "TELEGRAM_JOURNAL_CHAT_ID": str(JOURNAL_CHAT)}
    assert entry.main(["--window", WINDOW], environment, restore_marker=marker) == entry.RESTORING == 78
    assert "python -m scripts.restore_ledger reconcile" in capsys.readouterr().err
    monkeypatch.setattr(entry, "BotApi", lambda token: BotApi(token, telegram.url))
    entry.main(["alert", "schwarma-confirm.service"], environment, restore_marker=marker)
    assert telegram.sent == [html(OPERATOR, messages.unit_failed_text("schwarma-confirm.service", restored=True))]
    assert "The ledger was restored and waits for its journal reconciliation" in telegram.sent[0]["text"]


def test_the_bot_api_sends_html_without_link_previews_and_no_personal_identifier(telegram):
    BotApi(TOKEN, telegram.url).send_message(OPERATOR, "<b>hi</b>")
    [(method, user_agent, parameters)] = telegram.calls
    assert (method, user_agent) == ("sendMessage", "schwarma-operator-bot/1")
    assert parameters == {"chat_id": OPERATOR, "text": "<b>hi</b>", "parse_mode": "HTML",
                          "link_preview_options": {"is_disabled": True}}


@pytest.mark.parametrize(("status", "body", "failure"), [
    (*refusal(429, "Too Many Requests: retry after 30", retry_after=30), Failure.FLOOD_CONTROL),
    (502, b"<html>Bad Gateway</html>", Failure.TRANSIENT),
    (*refusal(500, "Internal Server Error"), Failure.TRANSIENT),
    (*refusal(409, "Conflict: terminated by other getUpdates request"), Failure.TRANSIENT),
    (*refusal(400, "Bad Request: can't parse entities: Unsupported start tag \"a\" at byte offset 0"), Failure.MESSAGE),
    (*refusal(400, "Bad Request: message is too long"), Failure.MESSAGE),
    (*refusal(400, "Bad Request: chat not found"), Failure.CHAT),
    (*refusal(400, "Bad Request: group chat was upgraded to a supergroup chat", migrate_to_chat_id=-1001234),
     Failure.CHAT),
    (*refusal(400, "Bad Request: not enough rights to send text messages to the chat"), Failure.CHAT),
    (*refusal(403, "Forbidden: bot was blocked by the user"), Failure.CHAT),
    (*refusal(403, "Forbidden: bot was kicked from the group chat"), Failure.CHAT),
    (*refusal(403, "Forbidden: bot is not a member of the channel chat"), Failure.CHAT),
    (*refusal(401, "Unauthorized"), Failure.TOKEN),
    (*refusal(404, "Not Found"), Failure.TOKEN),
])
def test_bot_api_errors_keep_telegrams_error_code_and_classify_the_failure(telegram, status, body, failure):
    telegram.refuse("sendMessage", status, body)
    with pytest.raises(BotApiError) as raised:
        BotApi(TOKEN, telegram.url).send_message(OPERATOR, "hi")
    assert (raised.value.error_code, raised.value.failure) == (status, failure)


def test_a_network_failure_is_transient_and_a_group_upgrade_names_the_supergroups_id(telegram):
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{unused.getsockname()[1]}"
    with pytest.raises(BotApiError) as unreachable:
        BotApi(TOKEN, closed).send_message(OPERATOR, "hi")
    assert (unreachable.value.error_code, unreachable.value.failure) == (None, Failure.TRANSIENT)
    telegram.refuse("sendMessage", *refusal(400, "Bad Request: group chat was upgraded to a supergroup chat",
                                            migrate_to_chat_id=-1001234))
    with pytest.raises(BotApiError, match="its new chat id is -1001234"):
        BotApi(TOKEN, telegram.url).send_message(JOURNAL_CHAT, "hi")


def test_bot_api_errors_carry_telegrams_retry_after_and_never_the_token(telegram):
    api = BotApi(TOKEN, telegram.url)
    telegram.refuse("sendMessage", 429, {"ok": False, "error_code": 429, "description": "Too Many Requests",
                                         "parameters": {"retry_after": 30}})
    telegram.refuse("sendMessage", 502, b"<html>Bad Gateway</html>")
    errors = []
    for _ in range(2):
        with pytest.raises(BotApiError) as raised:
            api.send_message(OPERATOR, "hi")
        errors.append(raised.value)
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{unused.getsockname()[1]}"
    with pytest.raises(BotApiError) as unreachable:
        BotApi(TOKEN, closed).get_updates(offset=None, timeout=0)
    with pytest.raises(BotApiError, match="Unauthorized"):
        BotApi("654321:wrong", telegram.url).send_message(OPERATOR, "hi")
    assert [error.retry_after for error in errors] == [30, None]
    assert "Too Many Requests" in str(errors[0]) and "HTTP 502" in str(errors[1])
    assert not any(TOKEN in str(error) or "test-token" in str(error) for error in [*errors, unreachable.value])


def test_the_units_run_the_bot_and_its_alert_as_its_own_user_with_its_own_env_file_ledger_role_and_state_directory():
    from operator_bot.__main__ import BOT_LEDGER, ENVIRONMENT_FILE, RESTORING, STATE, serve_arguments
    from swarms.trading.store import LEDGER_SOCKET

    bot = (ROOT / "host" / "schwarma-bot.service").read_text().splitlines()
    alert = (ROOT / "host" / "schwarma-alert@.service").read_text().splitlines()
    for unit in (bot, alert):
        assert {"User=schwarma-bot", "WorkingDirectory=/opt/schwarma", f"EnvironmentFile={ENVIRONMENT_FILE}",
                "Slice=schwarma.slice"} <= set(unit)
        assert not any("explore" in line for line in unit)
    assert ENVIRONMENT_FILE == Path("/etc/schwarma/bot.env")
    [command] = [line.removeprefix("ExecStart=") for line in bot if line.startswith("ExecStart=")]
    assert command.startswith("/opt/schwarma/.venv/bin/python -m operator_bot ")
    options = serve_arguments(command.split()[3:])
    assert options.window == "window-1" and options.ledger == BOT_LEDGER == f"{LEDGER_SOCKET} user=schwarma_bot"
    assert {"Restart=on-failure", f"RestartPreventExitStatus={RESTORING}", "OnFailure=schwarma-alert@%n.service",
            f"StateDirectory={STATE.parent.name}"} <= set(bot)
    assert STATE.parent == Path("/var/lib") / STATE.parent.name
    assert {"Type=oneshot", "ExecStart=/opt/schwarma/.venv/bin/python -m operator_bot alert %i"} <= set(alert)
    assert not any(line.startswith("OnFailure=") for line in alert)


def test_the_bot_sits_outside_the_hashed_trees_so_a_template_fix_needs_no_code_version():
    from swarms.trading.code_versions import Checkout, classify, import_closure, in_code_trees

    inventory = classify(Checkout(ROOT))
    bot_files = [path.relative_to(ROOT).as_posix() for path in (ROOT / "operator_bot").glob("*.py")]
    assert bot_files and not any(in_code_trees(path) or path in inventory.files() for path in bot_files)
    runtime = import_closure(Checkout(ROOT), [path for path in inventory.runtime if path.endswith(".py")])
    assert not any(path.startswith("operator_bot/") for path in runtime)
