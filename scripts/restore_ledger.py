"""Restore the trial ledger, and reconcile it against the journal before anything acts on it again (D16, 5.5).

Run as root from /opt/schwarma; the ledger's ident map logs root in as the owner.

    python -m scripts.restore_ledger restore <dump> --database <name>
    python -m scripts.restore_ledger mark --database <name>
    python -m scripts.restore_ledger seal
    python -m scripts.restore_ledger reconcile --export <result.json>
    python -m scripts.restore_ledger compare <database> <database>

restore leaves the root-owned marker /etc/schwarma/ledger-restored first, naming the database, and only then creates
that database and restores the dump into it, so a restore that stops midway still leaves the marker; mark leaves it
alone, before a restore by other means such as a ZFS rollback. While the marker exists the runner, the bot and
confirmation refuse to start.

seal proves the export complete: it sends the journal chat a message holding a fresh random nonce through the bot's
token and records the nonce in the marker. The operator then exports the journal chat's whole history as Telegram
Desktop does in JSON, since the Bot API can't read a bot's own messages. reconcile checks that export: it holds the seal
after every journal line, and every message id from the chat's first message to the seal, since Telegram numbers a
channel's messages consecutively and a missing id is a missing or deleted message. Each producer's lines of a window the
marked database serves, the runner's batch lines and confirmation's read lines, must then run without a gap from 1 to
the highest, and every line the restored ledger recorded as delivered must be among them. Each batch line must match
the restored ledger: its campaign and batch exist, the batch's trial ids hash to the line's trials_sha256, and the
campaign's trial count is at least the line's; a batch the ledger lacks can't be restored and its window retires.
Each read line must match the restored ledger's declaration of that number. Only a full match goes on: every declared
read without a terminal result, and every read the journal declared beyond the restored ledger, then gets the terminal
lost_in_restore without running, consuming the window's next forward slot position while one is left, and the marker
goes. Otherwise it lists what is missing and the marker stays. compare checks two databases of our cluster table by
table, rows and the SHA-256 of their COPY text, as the restore drill compares the restored copy with the stopped ledger.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tomllib

from psycopg import sql

from operator_bot.bot_api import BotApi
from scripts.migrate_ledger import TableState, connect
from swarms.trading.confirmation_records import ConfirmationRecords, Declaration, ExecutionIdentity
from swarms.trading.store import LEDGER_PORT, RESTORE_MARKER, Store, _aware, trials_sha256
from swarms.trading.window_manifest import WindowDefinition

ROOT = Path(__file__).resolve().parents[1]
CLUSTER = "18/schwarma"
BOT_ENVIRONMENT = Path("/etc/schwarma/bot.env")
DEFINITIONS = Path("/srv/schwarma/data/historical/binance/confirmation")
DATABASE = re.compile(r"[a-z_][a-z0-9_]{0,62}")
SEAL = "seal nonce={nonce}"
SEAL_LINE = re.compile(r"seal nonce=(?P<nonce>[0-9a-f]{32})")
NAMED_WINDOW = re.compile(r"journal window=(?P<window>\S+) ")
BATCH_LINE = re.compile(r"journal window=(?P<window>\S+) sequence=(?P<sequence>\d+) campaign=(?P<campaign>\S+) "
                        r"batch=(?P<batch>\S+) trials_sha256=(?P<trials_sha256>[0-9a-f]{64}) "
                        r"trial_count=(?P<trial_count>\d+)")
READ_LINE = re.compile(r"journal window=(?P<window>\S+) read=(?P<sequence>\d+) trial=(?P<trial>\S+) "
                       r"venue=(?P<venue>\S+) declared_at=(?P<declared_at>\S+) "
                       r"definition_sha256=(?P<definition_sha256>[0-9a-f]{64}) "
                       r"confirmation_manifest_sha256=(?P<confirmation_manifest_sha256>[0-9a-f]{64}) "
                       r"code_version=(?P<code_version>[0-9a-f]{64})")
ABSENT = TableState(0, "absent")


def owner_ledger(database):
    return f"host=/var/run/postgresql port={LEDGER_PORT} dbname={database} user=schwarma_owner"


def database_name(value):
    if not DATABASE.fullmatch(value):
        raise argparse.ArgumentTypeError("expected a lowercase database name")
    return value


def mark(database, *, marker=RESTORE_MARKER, source=None, now=None, nonce=None, restored_at=None):
    """Leave the marker naming the restored database, replaced in one step, readable by the services it stops."""
    restored_at = restored_at or (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat()
    lines = [f"database = {json.dumps(database)}", f"restored_at = {restored_at}"]
    if source is not None:
        lines.append(f"source = {json.dumps(str(source))}")
    if nonce is not None:
        lines.append(f"seal_nonce = {json.dumps(nonce)}")
    partial = marker.with_name(f".{marker.name}.partial")
    partial.write_text("\n".join(lines) + "\n")
    partial.chmod(0o644)
    partial.replace(marker)


def marked(marker=RESTORE_MARKER) -> dict | None:
    try:
        return tomllib.loads(Path(marker).read_text())
    except FileNotFoundError:
        return None


def marked_database(marker=RESTORE_MARKER) -> str | None:
    found = marked(marker)
    return None if found is None else found["database"]


def restore(dump, database, *, marker=RESTORE_MARKER, run=subprocess.run):
    """Mark the restore, then create the database and restore the dump into it as postgres, which reads the dump from
    root's stdin; a database of that name must not exist yet."""
    exists = run(["runuser", "-u", "postgres", "--", "psql", "--cluster", CLUSTER, "-d", "postgres", "-tAc",
                  f"select 1 from pg_database where datname = '{database}'"],
                 check=True, capture_output=True, text=True).stdout.strip()
    if exists:
        raise SystemExit(f"{database} exists already; restore into a new database, or rename or drop that one first")
    with open(dump, "rb") as dumped:
        mark(database, marker=marker, source=dump)
        run(["runuser", "-u", "postgres", "--", "createdb", "--cluster", CLUSTER, "--owner", "schwarma_owner",
             "--template", "template0", database], check=True)
        run(["runuser", "-u", "postgres", "--", "pg_restore", "--cluster", CLUSTER, "--exit-on-error", "--dbname",
             database], check=True, stdin=dumped)


def seal(*, marker=RESTORE_MARKER, environment=BOT_ENVIRONMENT, bot_api=BotApi) -> str:
    """Record a fresh random nonce in the marker, then send it to the journal chat with the bot's token: an export
    that holds it was made after every journal line the chat had before it."""
    found = marked(marker)
    if found is None:
        raise SystemExit(f"No restore waits for reconciliation: {marker} doesn't exist")
    settings = bot_environment(environment)
    nonce = secrets.token_hex(16)
    mark(found["database"], marker=marker, source=found.get("source"), restored_at=found["restored_at"].isoformat(),
         nonce=nonce)
    bot_api(settings["TELEGRAM_BOT_TOKEN"]).send_message(int(settings["TELEGRAM_JOURNAL_CHAT_ID"]),
                                                         SEAL.format(nonce=nonce), html=False)
    return nonce


def bot_environment(path) -> dict[str, str]:
    """The bot's KEY=value settings, as systemd reads its EnvironmentFile."""
    settings = {}
    for line in Path(path).read_text().splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and not key.startswith("#"):
            settings[key.strip()] = value.strip().strip("\"'")
    given = {key for key, value in settings.items() if value}
    missing = sorted({"TELEGRAM_BOT_TOKEN", "TELEGRAM_JOURNAL_CHAT_ID"} - given)
    if missing:
        raise SystemExit(f"{path} lacks {', '.join(missing)}")
    return settings


@dataclass(frozen=True)
class ExportedMessage:
    id: int
    text: str


@dataclass(frozen=True)
class BatchLine:
    window: str
    sequence: int
    campaign: str
    batch: str
    trials_sha256: str
    trial_count: int

    def __str__(self):
        return f"{self.window} campaign {self.campaign} batch {self.batch}"


@dataclass(frozen=True)
class Journal:
    """What the export's journal lines of every window say: the batch lines and the read lines, each with its message
    id, the messages that start like a line but don't read as one, each with the window it names if any, and the
    seals."""
    batches: tuple[tuple[int, BatchLine], ...]
    reads: tuple[tuple[int, Declaration], ...]
    unreadable: tuple[tuple[str | None, str], ...]
    seals: tuple[tuple[int, str], ...]


def exported_messages(export) -> list[ExportedMessage]:
    """Every message of a Telegram Desktop chat export with its id, service messages included, and the text the chat
    shows of each."""
    messages = export.get("messages") if isinstance(export, dict) else None
    if not isinstance(messages, list):
        raise ValueError("This is no Telegram Desktop chat export: it has no list of messages")
    found = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("id"), int):
            raise ValueError("This is no Telegram Desktop chat export: a message has no id")
        text = message.get("text", "") if message.get("type") == "message" else ""
        if isinstance(text, list):
            text = "".join(part if isinstance(part, str) else str(part.get("text", "")) for part in text)
        found.append(ExportedMessage(message["id"], str(text).strip()))
    return found


def journal(messages) -> Journal:
    batches, reads, unreadable, seals = [], [], [], []
    for message in messages:
        if (found := SEAL_LINE.fullmatch(message.text)) is not None:
            seals.append((message.id, found["nonce"]))
        elif not message.text.startswith("journal"):
            continue
        elif (found := BATCH_LINE.fullmatch(message.text)) is not None:
            batches.append((message.id, BatchLine(found["window"], int(found["sequence"]), found["campaign"],
                                                  found["batch"], found["trials_sha256"], int(found["trial_count"]))))
        elif (found := READ_LINE.fullmatch(message.text)) is not None:
            reads.append((message.id, Declaration(
                found["trial"], found["window"], found["venue"], _aware(found["declared_at"]), int(found["sequence"]),
                ExecutionIdentity(found["definition_sha256"], found["confirmation_manifest_sha256"],
                                  found["code_version"]))))
        else:
            named = NAMED_WINDOW.match(message.text)
            unreadable.append((named and named["window"], message.text))
    return Journal(tuple(batches), tuple(reads), tuple(unreadable), tuple(seals))


@dataclass(frozen=True)
class Reconciliation:
    windows: tuple[str, ...]
    checked: int
    skipped: dict[str, int]
    problems: tuple[str, ...]
    lost: dict[str, tuple[Declaration, ...]]

    @property
    def matches(self):
        return not self.problems


def reconcile(store, reads, messages, nonce) -> Reconciliation:
    """Check the export against the seal, every journal line of the windows the restored ledger serves against it, and
    every journal line it recorded as delivered against the export; and name the reads the journal declared beyond
    it."""
    served = store.served_windows()
    found = journal(messages)
    problems = [f"a message reads like a journal line but isn't one: {text[:300]!r}"
                for window, text in found.unreadable if window is None or window in served]
    if not served:
        problems.append("the database serves no window, so no journal line can be checked against it")
    sealed = next((message_id for message_id, sealed_nonce in found.seals if sealed_nonce == nonce), None)
    if sealed is None:
        problems.append(f"the export doesn't hold the seal nonce={nonce}; export the journal chat's whole history "
                        "after sealing it")
        sealed = max((message.id for message in messages), default=0)
    problems += _id_problems(messages, sealed)
    batches = [line for message_id, line in found.batches if line.window in served]
    declared = [line for message_id, line in found.reads if line.window_id in served]
    late = [message_id for message_id, line in (*found.batches, *found.reads)
            if (line.window if isinstance(line, BatchLine) else line.window_id) in served and message_id > sealed]
    if late:
        problems.append(f"journal lines follow the seal, as messages {_ranges(late)}; stop every bot before sealing")
    lost = {}
    for window in sorted(served):
        ours = list(dict.fromkeys(line for line in batches if line.window == window))
        problems += _sequence_problems(window, "batch", [(line.sequence, line) for line in ours])
        campaigns = {campaign.id: campaign for campaign in store.campaigns(window)}
        for line in ours:
            problems += _line_problems(store, campaigns, line)
        read_lines = list(dict.fromkeys(line for line in declared if line.window_id == window))
        problems += _sequence_problems(window, "read", [(line.journal_sequence, line) for line in read_lines])
        recorded = {declaration.journal_sequence: declaration for declaration in reads.declarations(window)}
        lost[window] = []
        for line in sorted(set(read_lines), key=lambda line: line.journal_sequence):
            known = recorded.get(line.journal_sequence)
            if known is None:
                try:
                    reads.candidate_trial(line.trial_id)
                except ValueError:
                    problems.append(f"{window} read {line.journal_sequence}: its trial {line.trial_id} is missing")
                    continue
                lost[window].append(line)
            elif (known.trial_id, known.venue, known.declared_at, known.identity) != (
                    line.trial_id, line.venue, line.declared_at, line.identity):
                problems.append(f"{window} read {line.journal_sequence}: the ledger declared it as "
                                f"{known.trial_id}, unlike the journal")
    exported_batches = {(line.window, line.sequence, line.batch, line.trials_sha256, line.trial_count)
                        for line in batches}
    for message in store.operator_messages():
        if message.kind != "journal" or message.window_id not in served or not store.delivered("operator", message.id):
            continue
        payload = message.payload
        if (message.window_id, payload["sequence"], payload["batch"], payload["trials_sha256"],
                payload["trial_count"]) not in exported_batches:
            problems.append(f"{message.window_id} campaign {payload['campaign']} batch {payload['batch']}: the ledger "
                            "recorded its journal line as delivered, but the export doesn't hold it; export the "
                            "journal chat's whole history")
    exported_reads = {(line.window_id, line.journal_sequence, line.trial_id) for line in declared}
    for message in store.confirmation_messages():
        if (message.kind != "journal" or message.window_id not in served
                or not store.delivered("confirmation", message.id)):
            continue
        payload = message.payload
        if (message.window_id, payload["read"], payload["trial"]) not in exported_reads:
            problems.append(f"{message.window_id} read {payload['read']} of {payload['trial']}: the ledger recorded "
                            "its journal line as delivered, but the export doesn't hold it; export the journal "
                            "chat's whole history")
    skipped = Counter(line.window for _, line in found.batches if line.window not in served)
    skipped.update(line.window_id for _, line in found.reads if line.window_id not in served)
    return Reconciliation(tuple(sorted(served)), len(set(batches)) + len(set(declared)), dict(sorted(skipped.items())),
                          tuple(problems), {window: tuple(lines) for window, lines in lost.items()})


def _id_problems(messages, sealed):
    ids = Counter(message.id for message in messages if message.id <= sealed)
    problems = []
    missing = sorted(set(range(1, sealed + 1)) - set(ids))
    if missing:
        problems.append(f"the export lacks messages {_ranges(missing)} of the journal chat, which runs without a gap "
                        "from its first message to the seal: a message is missing or was deleted")
    repeated = sorted(message_id for message_id, count in ids.items() if count > 1)
    if repeated:
        problems.append(f"the export holds messages {_ranges(repeated)} more than once")
    return problems


def _sequence_problems(window, producer, numbered):
    """A producer's lines of a window run without a gap from 1, each number with one line, sent again unchanged."""
    lines = defaultdict(set)
    for sequence, line in numbered:
        lines[sequence].add(line)
    problems = [f"{window} {producer} line {sequence} appears with different contents"
                for sequence, found in sorted(lines.items()) if len(found) > 1]
    missing = sorted(set(range(1, max(lines, default=0) + 1)) - set(lines))
    if missing:
        problems.append(f"{window} {producer} lines {_ranges(missing)} are missing from the export")
    return problems


def _line_problems(store, campaigns, line):
    campaign = campaigns.get(line.campaign)
    if campaign is None:
        return [f"{line}: the campaign is missing"]
    batches = {}
    for trial in store.campaign_trials(campaign.id):
        batches.setdefault(trial.batch_id, []).append(trial.id)
    if line.batch not in batches:
        return [f"{line}: the batch is missing"]
    problems = []
    if trials_sha256(batches[line.batch]) != line.trials_sha256:
        problems.append(f"{line}: its trials differ from the journal's")
    count = store.trial_count(campaign.id)
    if count < line.trial_count:
        problems.append(f"{line}: the trial count is {count}, below the {line.trial_count} the journal recorded")
    return problems


def _ranges(numbers):
    numbers, spans = sorted(numbers), []
    for number in numbers:
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in spans)


def window_definition(window_id, definition_sha256, *, definitions=DEFINITIONS) -> WindowDefinition:
    """A window's frozen definition at the hash the restored ledger serves it with."""
    return WindowDefinition.load(Path(definitions) / f"{window_id}.json", expected_sha256=definition_sha256,
                                 source_root=ROOT)


def database_state(connection) -> dict[str, TableState]:
    """Every table of the ledger's schema: its row count and the SHA-256 of its rows as COPY text, in a fixed order."""
    state = {}
    for table, in connection.execute("select tablename from pg_tables where schemaname = current_schema() "
                                     "order by tablename").fetchall():
        name = sql.Identifier(table)
        digest = sha256()
        with connection.cursor().copy(sql.SQL('copy (select * from {} order by {}::text collate "C") to stdout')
                                      .format(name, name)) as copy:
            for block in copy:
                digest.update(block)
        rows = connection.execute(sql.SQL("select count(*) from {}").format(name)).fetchone()[0]
        state[table] = TableState(rows, digest.hexdigest())
    return state


def compare(first, second) -> list[tuple[str, TableState, TableState]]:
    """Each table of either ledger with its state on both sides, a table one side lacks being absent there."""
    with connect(first) as one, connect(second) as other:
        states = database_state(one), database_state(other)
    return [(table, states[0].get(table, ABSENT), states[1].get(table, ABSENT))
            for table in sorted(set(states[0]) | set(states[1]))]


def comparison_report(first, second, checks) -> str:
    lines = [f"{'table':<32}{first:>22}{second:>22}  check"]
    lines += [f"{table:<32}{_shown(one):>22}{_shown(other):>22}  {'ok' if one == other else 'MISMATCH'}"
              for table, one, other in checks]
    return "\n".join(lines)


def _shown(state):
    return "absent" if state == ABSENT else f"{state.rows} {state.digest[:12]}"


def reconciliation_report(database, export, result) -> str:
    lines = [f"Reconciling {database} against {export}: {result.checked} journal lines of "
             f"{', '.join(result.windows) or 'no window'} checked"]
    lines += [f"Skipped {count} journal lines of {window}, which {database} doesn't serve"
              for window, count in result.skipped.items()]
    lines += [f"MISSING {problem}" for problem in result.problems]
    return "\n".join(lines)


def main(argv=None, *, open_store=Store.postgres, open_reads=ConfirmationRecords.postgres,
         load_definition=window_definition, marker=RESTORE_MARKER, run=subprocess.run, environment=BOT_ENVIRONMENT,
         bot_api=BotApi, out=None) -> int:
    out = out or sys.stdout
    parser = argparse.ArgumentParser(prog="python -m scripts.restore_ledger",
                                     description="Restore the ledger behind a marker, and remove the marker only once "
                                                 "the journal's every line matches the restored ledger.")
    commands = parser.add_subparsers(dest="command", required=True)
    restoring = commands.add_parser("restore", help="mark the restore, then restore a dump into a new database")
    restoring.add_argument("dump", type=Path)
    restoring.add_argument("--database", type=database_name, required=True)
    marking = commands.add_parser("mark", help="mark a restore made by other means, such as a ZFS rollback")
    marking.add_argument("--database", type=database_name, required=True)
    commands.add_parser("seal", help="send the journal chat a fresh nonce, which its export must then hold")
    reconciling = commands.add_parser("reconcile", help="check the marked database against the journal chat's export")
    reconciling.add_argument("--export", type=Path, required=True, help="the journal chat's result.json")
    comparing = commands.add_parser("compare", help="compare two databases of our cluster table by table")
    comparing.add_argument("databases", type=database_name, nargs=2)
    arguments = parser.parse_args(argv)
    if arguments.command == "restore":
        try:
            restore(arguments.dump, arguments.database, marker=marker, run=run)
        except subprocess.CalledProcessError as failed:
            raise SystemExit(f"{failed.cmd[4]} failed with exit {failed.returncode}; {marker} stays") from failed
        print(f"{arguments.dump} restored into {arguments.database}; {marker} keeps the runner, the bot and "
              "confirmation stopped until reconcile matches every journal line", file=out)
        return 0
    if arguments.command == "mark":
        mark(arguments.database, marker=marker)
        print(f"{marker} names {arguments.database}; restore it now, then seal and reconcile", file=out)
        return 0
    if arguments.command == "seal":
        nonce = seal(marker=marker, environment=environment, bot_api=bot_api)
        print(f"The journal chat got the seal nonce={nonce}; export its whole history now, then reconcile", file=out)
        return 0
    if arguments.command == "compare":
        checks = compare(*(owner_ledger(database) for database in arguments.databases))
        print(comparison_report(*arguments.databases, checks), file=out)
        return 0 if all(one == other for _, one, other in checks) else 1
    found = marked(marker)
    if found is None:
        raise SystemExit(f"No restore waits for reconciliation: {marker} doesn't exist")
    if "seal_nonce" not in found:
        raise SystemExit(f"{marker} holds no seal: seal the journal chat first (python -m scripts.restore_ledger "
                         "seal), then export its whole history")
    try:
        messages = exported_messages(json.loads(arguments.export.read_text()))
    except ValueError as error:
        raise SystemExit(f"{arguments.export}: {error}") from error
    database = found["database"]
    store, reads = open_store(owner_ledger(database)), open_reads(owner_ledger(database))
    try:
        result = reconcile(store, reads, messages, found["seal_nonce"])
        print(reconciliation_report(database, arguments.export, result), file=out)
        if not result.matches:
            print(f"{marker} stays: restore the missing declarations from a newer copy, or retire the window (D16)",
                  file=out)
            return 1
        served = store.served_windows()
        for window, journaled in result.lost.items():
            if journaled or reads.pending(window) is not None:
                slots = load_definition(window, served[window]).settings.forward_slots
                for lost in reads.record_lost_reads(window, list(journaled), forward_slots=slots):
                    print(f"The read of {lost.trial_id} in {window} is lost in the restore and never runs again; "
                          + (f"it consumed forward slot position {lost.slot_position}" if lost.slot_position
                             else "no forward slot position was left for it"), file=out)
    finally:
        store.close()
        reads.close()
    Path(marker).unlink()
    print(f"Every journal line matches {database}; {marker} removed", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
