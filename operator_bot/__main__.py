"""Run the operator bot, or send the alert of a failed unit.

    python -m operator_bot --window <window id>   the bot service, as schwarma-bot
    python -m operator_bot alert <unit>           the OnFailure= alert, sent straight to Telegram

Both read TELEGRAM_BOT_TOKEN and TELEGRAM_OPERATOR_CHAT_ID from the environment, which the host loads from
/etc/schwarma/bot.env; the service also reads TELEGRAM_JOURNAL_CHAT_ID. A token Telegram refuses ends the service with
a failure status. While a restored ledger waits for its journal reconciliation the service refuses to start with exit
78, which systemd doesn't restart: it would deliver the restored outboxes and take /resume before the ledger is known
to hold every declared batch and read. The alert needs no ledger and always goes; while the restore marker stands, it
says so, since the marker is what stops the runner, the bot and confirmation then.
"""
import argparse
import logging
import os
from pathlib import Path
import sys

from operator_bot import messages
from operator_bot.bot import OperatorBot
from operator_bot.bot_api import BotApi
from swarms.trading.store import LEDGER_SOCKET, RESTORE_MARKER, Store, awaiting_reconciliation

BOT_LEDGER = f"{LEDGER_SOCKET} user=schwarma_bot"
ENVIRONMENT_FILE = Path("/etc/schwarma/bot.env")
STATE = Path("/var/lib/schwarma-bot/state.json")
CLAUDE_TOKEN_EXPIRY = Path("/etc/schwarma/claude-token.expires")
RESTORING = 78


def serve_arguments(arguments):
    parser = argparse.ArgumentParser(prog="python -m operator_bot",
                                     description="Send the ledger's outbox to Telegram and answer the operator.")
    parser.add_argument("--window", required=True, help="the data window the commands report on and pause")
    parser.add_argument("--ledger", default=BOT_LEDGER, help="the ledger's conninfo, by default the bot role's")
    parser.add_argument("--state", type=Path, default=STATE, help="the bot's own state file")
    parser.add_argument("--claude-token-expiry", type=Path, default=CLAUDE_TOKEN_EXPIRY,
                        help="the date file written beside the Claude token")
    return parser.parse_args(arguments)


def main(argv=None, environ=os.environ, restore_marker=RESTORE_MARKER):
    arguments = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if arguments[:1] == ["alert"]:
        parser = argparse.ArgumentParser(prog="python -m operator_bot alert",
                                         description="Tell the operator that a unit failed, without the ledger.")
        parser.add_argument("unit")
        unit = parser.parse_args(arguments[1:]).unit
        restored = awaiting_reconciliation(restore_marker) is not None
        BotApi(_setting(environ, "TELEGRAM_BOT_TOKEN")).send_message(_chat(environ, "TELEGRAM_OPERATOR_CHAT_ID"),
                                                                     messages.unit_failed_text(unit, restored))
        return
    options = serve_arguments(arguments)
    refusal = awaiting_reconciliation(restore_marker)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return RESTORING
    OperatorBot(BotApi(_setting(environ, "TELEGRAM_BOT_TOKEN")), Store.postgres(options.ledger),
                window_id=options.window, operator_chat=_chat(environ, "TELEGRAM_OPERATOR_CHAT_ID"),
                journal_chat=_chat(environ, "TELEGRAM_JOURNAL_CHAT_ID"), state_path=options.state,
                token_expiry_path=options.claude_token_expiry).run()


def _setting(environ, name):
    value = environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"{name} is not set; on the host it lives in {ENVIRONMENT_FILE}")
    return value


def _chat(environ, name):
    return int(_setting(environ, name))


if __name__ == "__main__":
    sys.exit(main())
