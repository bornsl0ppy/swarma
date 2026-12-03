"""Telegram's Bot API over HTTPS with the standard library: the two methods the operator bot calls."""
from enum import Enum
import http.client
import json
import urllib.error
import urllib.request

API_URL = "https://api.telegram.org"
USER_AGENT = "schwarma-operator-bot/1"
SEND_TIMEOUT_SECONDS = 30
CHAT_REFUSALS = ("chat not found", "upgraded to a supergroup", "rights", "chat_write_forbidden", "chat_restricted",
                 "peer_id_invalid")


class Failure(Enum):
    """Why a call failed, which says when the next try can succeed: after Telegram's flood-control wait, shortly after
    a network or server error, and only once something changes when Telegram refuses the message, the chat or the
    token."""
    FLOOD_CONTROL = "flood control"
    TRANSIENT = "transient"
    MESSAGE = "message"
    CHAT = "chat"
    TOKEN = "token"


class BotApiError(RuntimeError):
    """A call Telegram refused or that never reached it, with Telegram's error code (None when no answer came), its
    flood-control wait and the id a group moved to when it gave them. The message never holds the token, which is part
    of every request's URL."""

    def __init__(self, method, description, *, error_code=None, retry_after=None, migrate_to_chat_id=None):
        moved = "" if migrate_to_chat_id is None else f"; its new chat id is {migrate_to_chat_id}"
        super().__init__(f"Telegram {method} failed: {description}{moved}")
        self.error_code, self.retry_after = error_code, retry_after
        self.description = str(description)

    @property
    def failure(self) -> Failure:
        if self.error_code == 429:
            return Failure.FLOOD_CONTROL
        # Telegram answers 404 to a malformed token, since every method this module calls exists.
        if self.error_code in (401, 404):
            return Failure.TOKEN
        if self.error_code == 403 or (self.error_code == 400 and any(
                refusal in self.description.lower() for refusal in CHAT_REFUSALS)):
            return Failure.CHAT
        if self.error_code == 400:
            return Failure.MESSAGE
        return Failure.TRANSIENT


class BotApi:
    def __init__(self, token, url=API_URL):
        self._url = f"{url}/bot{token}"

    def get_updates(self, *, offset, timeout) -> list[dict]:
        """Wait up to `timeout` seconds for messages. An offset confirms every update below it, which Telegram then
        never serves again."""
        parameters = {"timeout": timeout, "allowed_updates": ["message"]}
        if offset is not None:
            parameters["offset"] = offset
        return self._call("getUpdates", parameters, timeout + SEND_TIMEOUT_SECONDS)

    def send_message(self, chat_id, text, *, html=True):
        """Send `text` as Telegram's HTML, or as plain text without a parse mode."""
        parameters = {"chat_id": chat_id, "text": text, "link_preview_options": {"is_disabled": True}}
        self._call("sendMessage", parameters | ({"parse_mode": "HTML"} if html else {}), SEND_TIMEOUT_SECONDS)

    def _call(self, method, parameters, timeout):
        request = urllib.request.Request(f"{self._url}/{method}", data=json.dumps(parameters).encode(),
                                         headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                answer = json.load(response)
        except urllib.error.HTTPError as error:
            answer = _refusal(error)
        except (OSError, http.client.HTTPException, ValueError) as error:
            raise BotApiError(method, str(error)) from None
        if not isinstance(answer, dict):
            raise BotApiError(method, "an answer that is not a JSON object")
        if not answer.get("ok"):
            refused = answer.get("parameters") or {}
            raise BotApiError(method, answer.get("description", "no description"), error_code=answer.get("error_code"),
                              retry_after=refused.get("retry_after"),
                              migrate_to_chat_id=refused.get("migrate_to_chat_id"))
        return answer["result"]


def _refusal(error):
    with error:
        try:
            answer = json.load(error)
        except ValueError:
            answer = None
    if not isinstance(answer, dict):
        answer = {"ok": False, "description": f"HTTP {error.code}"}
    return {"error_code": error.code} | answer
