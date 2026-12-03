"""The operator bot (5.7): one process that sends the ledger's two outboxes and answers the operator's commands.

The runner's outbox and confirmation's are numbered apart, so a message is known by its source and id, and the bot alone
records each one's delivery. Each pass sends each chat the oldest message waiting for it, if the chat may take one now,
then answers the commands Telegram holds. Each chat takes each outbox in id order, with no order across the two, and
keeps its own wait, so a journal chat that refuses never holds up the operator's alerts. A failed send waits as
Telegram's answer says: out its flood control, briefly after a network or server error, and a minute when Telegram
refuses the chat or the message, which first goes once more as plain text. A chat that stays unreachable while messages
wait for it raises one alert in the other chat, and a token Telegram refuses ends the process. The bot long-polls only
while no message may go, so commands are answered within seconds whatever the runner or the outboxes are doing. It reads
and formats the ledger and appends only deliveries and operator pauses: it never touches a model or a trial.
"""
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta, timezone
from heapq import merge
import json
import logging
import math
import os
from pathlib import Path
import time

from operator_bot import messages
from operator_bot.bot_api import BotApiError, Failure

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BotState:
    """What the bot keeps across restarts in a file of its own: the offset that confirms the updates it received, None
    once Telegram confirmed them; the ids of the updates it handled; and the Claude token expiry it warned of."""
    offset: int | None = None
    handled_update_ids: tuple[int, ...] = ()
    claude_token_expiry_warned: str | None = None

    @classmethod
    def load(cls, path):
        try:
            recorded = json.loads(path.read_text())
        except FileNotFoundError:
            return cls()
        return cls(recorded["offset"], tuple(recorded["handled_update_ids"]), recorded["claude_token_expiry_warned"])

    def save(self, path):
        """Replace the file in one step, so a crash leaves the old state or the new one."""
        partial = path.with_name(f"{path.name}.partial")
        with partial.open("w") as file:
            json.dump(asdict(self), file)
            file.flush()
            os.fsync(file.fileno())
        partial.replace(path)


@dataclass(eq=False)
class Chat:
    """A chat the outbox goes to: when it may take the next message and, during an outage, since when every send to it
    failed, the last error and whether the other chat heard of it."""
    name: str
    chat_id: int
    send_after: datetime
    failing_since: datetime | None = None
    last_error: BotApiError | None = None
    alerted: bool = False

    def end_outage(self):
        self.failing_since, self.last_error, self.alerted = None, None, False


class OperatorBot:
    RETRY_SECONDS = 15
    REFUSED_RETRY_SECONDS = 60
    UNREACHABLE_ALERT = timedelta(minutes=10)
    REVIEWS_SHOWN = 3
    HANDLED_KEPT = 100
    TOKEN_NOTICE = timedelta(days=30)

    def __init__(self, api, store, *, window_id, operator_chat, journal_chat, state_path, token_expiry_path,
                 clock=lambda: datetime.now(timezone.utc), sleep=time.sleep, poll_seconds=10):
        self.api, self.store, self.window_id = api, store, window_id
        self.operator = Chat("the operator's chat", operator_chat, clock())
        self.journal = Chat("the journal chat", journal_chat, clock())
        self.state_path, self.token_expiry_path = Path(state_path), Path(token_expiry_path)
        self.clock, self.sleep, self.poll_seconds = clock, sleep, poll_seconds
        self.state = BotState.load(self.state_path)
        self.token_expiry_problem = None

    def run(self):
        """Pass after pass until Telegram refuses the token, which no retry fixes: then exit with a failure status, so
        systemd shows the unit failed."""
        while True:
            try:
                self.step()
            except BotApiError as error:
                if error.failure is Failure.TOKEN:
                    raise SystemExit(f"Telegram refused the bot's token: {error}") from None
                logger.warning("%s", error)
                self.sleep(error.retry_after or self.RETRY_SECONDS)

    def step(self):
        """One pass: send each chat that may take one now the oldest message waiting for it, tell the other chat of one
        that stays unreachable, answer the operator's commands, and warn of the Claude token's expiry."""
        undelivered = self._undelivered()
        for chat, waiting in undelivered.items():
            if not waiting:
                chat.end_outage()
            elif self._may_send(chat) and self._send(chat, _text(waiting[0])):
                self.store.record_delivery(waiting[0].source, waiting[0].id)
        self._alert_of_stuck_chats(undelivered)
        updates = self.api.get_updates(offset=self.state.offset, timeout=self._poll_timeout())
        for update in updates:
            self._handle(update)
        # Telegram numbers the first update after a week without any at random, so an offset kept through a quiet
        # poll could confirm, and so drop, a command it never served.
        self._remember(offset=max(update["update_id"] for update in updates) + 1 if updates else None)
        self._warn_of_token_expiry()

    def _undelivered(self):
        """Each chat's undelivered messages, each outbox's in its own id order, the two merged by creation time."""
        waiting = {self.operator: [], self.journal: []}
        for message in merge(self.store.operator_messages(undelivered=True),
                             self.store.confirmation_messages(undelivered=True),
                             key=lambda message: message.created_at):
            waiting[self.journal if message.kind == "journal" else self.operator].append(message)
        return waiting

    def _backlog(self):
        """Per chat: how many messages wait for it and how long the oldest has."""
        now = self.clock()
        return [(chat.name, len(waiting), now - waiting[0].created_at if waiting else None)
                for chat, waiting in self._undelivered().items()]

    def _send(self, chat, text):
        """Send `text` to `chat`, once more as plain text when Telegram refuses the message itself; False when Telegram
        took neither, and the chat then waits as the failure says."""
        try:
            self._send_as_html_or_plain_text(chat, text)
        except BotApiError as error:
            if error.failure is Failure.TOKEN:
                raise
            now = self.clock()
            if chat.failing_since is None or str(error) != str(chat.last_error):
                logger.warning("%s waits: %s", chat.name, error)
            chat.failing_since, chat.last_error = chat.failing_since or now, error
            chat.send_after = now + timedelta(seconds=self._retry_seconds(error))
            return False
        chat.end_outage()
        return True

    def _send_as_html_or_plain_text(self, chat, text):
        try:
            self.api.send_message(chat.chat_id, text)
        except BotApiError as error:
            if error.failure is not Failure.MESSAGE:
                raise
            logger.warning("%s refused a message's HTML, so it goes as plain text: %s", chat.name, error)
            self.api.send_message(chat.chat_id, messages.plain_text(text), html=False)

    def _alert_of_stuck_chats(self, undelivered):
        """Tell the other chat, once per outage, of a chat whose messages wait while every send to it failed for
        UNREACHABLE_ALERT."""
        for chat, other in ((self.journal, self.operator), (self.operator, self.journal)):
            waiting = undelivered[chat]
            if (waiting and chat.failing_since is not None and not chat.alerted and self._may_send(other)
                    and self.clock() - chat.failing_since >= self.UNREACHABLE_ALERT):
                chat.alerted = self._send(other, messages.stuck_chat_text(
                    chat.name, len(waiting), waiting[0].created_at, chat.failing_since, str(chat.last_error)))

    def _retry_seconds(self, error):
        if error.failure is Failure.FLOOD_CONTROL:
            return error.retry_after or self.RETRY_SECONDS
        if error.failure is Failure.TRANSIENT:
            return self.RETRY_SECONDS
        return self.REFUSED_RETRY_SECONDS

    def _may_send(self, chat):
        return self.clock() >= chat.send_after

    def _poll_timeout(self):
        """Seconds until a chat with undelivered messages may take the next one, at most the poll's own wait."""
        waits = [math.ceil((chat.send_after - self.clock()).total_seconds())
                 for chat, waiting in self._undelivered().items() if waiting]
        return min([self.poll_seconds, *(max(0, wait) for wait in waits)])

    def _handle(self, update):
        """Answer an update once: apply, reply, then record it, so a crash in between repeats only idempotent work."""
        update_id = update["update_id"]
        if update_id in self.state.handled_update_ids:
            return
        message = update.get("message") or {}
        if message.get("chat", {}).get("id") == self.operator.chat_id:
            self._reply(self._answer(message.get("text", "")))
        else:
            logger.info("Ignored update %s from a chat other than the operator's", update_id)
        self._remember(handled_update_ids=(*self.state.handled_update_ids, update_id)[-self.HANDLED_KEPT:])

    def _reply(self, text):
        """Answer the operator. Telegram's flood control or a transient failure raises, so the command is served and
        answered again; a reply it refuses for its content or its chat is logged and dropped, never retried forever."""
        try:
            self._send_as_html_or_plain_text(self.operator, text)
        except BotApiError as error:
            if error.failure not in (Failure.MESSAGE, Failure.CHAT):
                raise
            logger.warning("A reply to the operator was dropped: %s", error)

    def _answer(self, text):
        words = text.split()
        command = words[0].split("@")[0] if words else ""
        if command == "/status":
            return messages.status_text(self.window_id, self.store.window_status(self.window_id), self._backlog())
        if command == "/batches":
            return messages.batches_text(self.window_id, self.store.latest_reviews(self.window_id, self.REVIEWS_SHOWN))
        if command == "/pause":
            self.store.pause_window(self.window_id, "operator")
            return messages.PAUSE_STORED
        if command == "/resume":
            resumed = self.store.resume_window(self.window_id)
            return messages.resume_text(resumed, self.store.window_status(self.window_id))
        return messages.HELP

    def _warn_of_token_expiry(self):
        expires = self._claude_token_expiry()
        if expires is None:
            return
        today = self.clock().date()
        if (today >= expires - self.TOKEN_NOTICE and self.state.claude_token_expiry_warned != expires.isoformat()
                and self._may_send(self.operator)
                and self._send(self.operator, messages.claude_token_text(expires, today))):
            self._remember(claude_token_expiry_warned=expires.isoformat())

    def _claude_token_expiry(self):
        """The date in the Claude token's expiry file, or None while the file is missing, unreadable or malformed,
        which is logged once until the problem changes."""
        try:
            expires = date.fromisoformat(self.token_expiry_path.read_text().strip())
        except (OSError, ValueError) as error:
            problem = f"{type(error).__name__}: {error}"
            if problem != self.token_expiry_problem:
                logger.warning("No Claude token expiry warning while %s can't be read: %s", self.token_expiry_path,
                               problem)
            self.token_expiry_problem = problem
            return None
        self.token_expiry_problem = None
        return expires

    def _remember(self, **changes):
        state = replace(self.state, **changes)
        if state != self.state:
            state.save(self.state_path)
            self.state = state


def _text(message):
    render = messages.outbox_text if message.source == "operator" else messages.confirmation_text
    return render(message.kind, message.window_id, message.payload)
