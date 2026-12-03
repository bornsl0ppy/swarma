"""Restoring the ledger behind a marker, sealing the journal chat, and reconciling the restored ledger against the
chat's export before anything acts on it again (D16, 5.5): batch lines, read lines and the reads a restore lost."""
from datetime import datetime, timezone
import io
import json
import shutil
import stat
import subprocess

import pytest

from operator_bot import messages
from scripts import restore_ledger
from scripts.restore_ledger import exported_messages, main, mark, marked, marked_database
from swarms.trading.confirmation import DECLARED, IDLE, READ, WAITING
from swarms.trading.confirmation_records import ConfirmationRecords
from swarms.trading.store import RunDeclaration, Store
from tests.confirmation_harness import Ledgers, fixture_definition
from tests.test_confirmation import Confirmation, Crash, pick

WINDOW = "fixture-2026"
DEFINITION_SHA256 = "7" * 64
NONCE = "0123456789abcdef0123456789abcdef"
START, END = datetime(2024, 2, 1, tzinfo=timezone.utc), datetime(2024, 3, 1, tzinfo=timezone.utc)
OTHER_WINDOW_LINE = (f"journal window=window-1 sequence=1 campaign=c batch=b trials_sha256={'0' * 64} "
                     "trial_count=1054")
UNNUMBERED_LINE = f"journal window=window-1 campaign=c batch=b trials_sha256={'0' * 64} trial_count=1"
STUCK_ALERT = [{"type": "bold", "text": "Messages for the operator's chat are stuck"},
               "\nWaiting: 2, the oldest since 2026-10-23 09:00 UTC."]


class Ledger:
    """A local ledger serving the fixture window, written through the store as the runner writes it."""

    def __init__(self, path, bound=True):
        self.path = path
        self.store = Store.local(path)
        if bound:
            self.store.bind_window(WINDOW, DEFINITION_SHA256)

    def campaign(self):
        return self.store.declare_campaign(window_id=WINDOW, kind="exploration", search_start=START, search_end=END,
                                           declaration={"input_sets": ["P"]})

    def batch(self, campaign, sequence, variations=3):
        return self.store.declare_batch(campaign, sequence=sequence, hypothesis={"id": "h1"}, runs=[
            RunDeclaration(spec={"variation": number}) for number in range(variations)])

    def journal(self):
        return [message for message in self.store.operator_messages(WINDOW) if message.kind == "journal"]

    def deliver_all(self):
        for message in self.journal():
            self.store.record_delivery("operator", message.id)

    def copy(self, path):
        shutil.copyfile(self.path, path)
        return path


@pytest.fixture
def ledger(tmp_path):
    opened = Ledger(tmp_path / "ledger.sqlite3")
    yield opened
    opened.store.close()


def line(message):
    """A journal line as the bot sends it and Telegram shows it."""
    render = messages.outbox_text if message.source == "operator" else messages.confirmation_text
    return messages.plain_text(render(message.kind, message.window_id, message.payload))


def export(path, *texts, seal=NONCE, chat_type="private_channel", ids=None):
    """A Telegram Desktop JSON export of the journal channel: its creation, these messages, then the seal."""
    chat = [{"id": 1, "type": "service", "date": "2026-10-23T08:00:00", "actor": "operator",
             "action": "create_channel", "title": "schwarma journal", "text": "", "text_entities": []}]
    texts = [*texts, *([f"seal nonce={seal}"] if seal else [])]
    for number, text in zip(ids or range(2, len(texts) + 2), texts):
        entities = [{"type": "plain", "text": text}] if isinstance(text, str) else text
        chat.append({"id": number, "type": "message", "date": "2026-10-23T09:00:00", "date_unixtime": "1792746000",
                     "from": "schwarma bot", "from_id": "channel4242", "text": text, "text_entities": entities})
    path.write_text(json.dumps({"name": "schwarma journal", "type": chat_type, "id": 4242, "messages": chat}))
    return path


def reconcile(tmp_path, ledger_path, exported, database="schwarma_fixture", nonce=NONCE, definition=None):
    marker = tmp_path / "ledger-restored"
    if not marker.exists():
        mark(database, marker=marker, nonce=nonce)
    opened, out = [], io.StringIO()

    def open_store(conninfo):
        opened.append(conninfo)
        return Store.local(ledger_path)

    def load_definition(window_id, definition_sha256):
        assert definition is not None and definition.sha256 == definition_sha256
        return definition

    code = main(["reconcile", "--export", str(exported)], open_store=open_store,
                open_reads=lambda conninfo: ConfirmationRecords.local(ledger_path), load_definition=load_definition,
                marker=marker, out=out)
    return code, out.getvalue(), opened, marker


def missing(out):
    return [row for row in out.splitlines() if row.startswith("MISSING")]


def test_a_restored_ledger_that_holds_every_journal_line_removes_the_marker(ledger, tmp_path):
    campaign = ledger.campaign()
    ledger.batch(campaign, 1)
    ledger.batch(campaign, 2)
    ledger.deliver_all()
    first, second = (line(message) for message in ledger.journal())
    exported = export(tmp_path / "result.json", first, STUCK_ALERT, second, second, OTHER_WINDOW_LINE,
                      UNNUMBERED_LINE)
    code, out, opened, marker = reconcile(tmp_path, ledger.path, exported)
    assert code == 0 and not marker.exists()
    assert opened == ["host=/var/run/postgresql port=5433 dbname=schwarma_fixture user=schwarma_owner"]
    assert out.splitlines() == [
        f"Reconciling schwarma_fixture against {exported}: 2 journal lines of {WINDOW} checked",
        "Skipped 1 journal lines of window-1, which schwarma_fixture doesn't serve",
        f"Every journal line matches schwarma_fixture; {marker} removed"]


def test_a_restored_ledger_behind_the_journal_keeps_the_marker_and_names_every_missing_declaration(ledger, tmp_path):
    campaign = ledger.campaign()
    ledger.batch(campaign, 1)
    older = ledger.copy(tmp_path / "older.sqlite3")
    late = ledger.batch(campaign, 2)
    later_campaign = ledger.campaign()
    later = ledger.batch(later_campaign, 1)
    exported = export(tmp_path / "result.json", *(line(message) for message in ledger.journal()))
    code, out, _, marker = reconcile(tmp_path, older, exported)
    assert code == 1 and marker.exists()
    assert missing(out) == [
        f"MISSING {WINDOW} campaign {campaign} batch {late.id}: the batch is missing",
        f"MISSING {WINDOW} campaign {later_campaign} batch {later.id}: the campaign is missing"]
    assert out.splitlines()[-1] == (f"{marker} stays: restore the missing declarations from a newer copy, or retire "
                                    "the window (D16)")


def test_a_line_whose_trials_or_count_differ_or_that_reads_like_a_line_but_is_not_one_is_refused(ledger, tmp_path):
    campaign = ledger.campaign()
    ledger.batch(campaign, 1)
    ledger.batch(campaign, 2)
    first, second = ledger.journal()
    tampered = line(first).replace(first.payload["trials_sha256"], "f" * 64)
    counted = line(second).replace(f"trial_count={second.payload['trial_count']}",
                                   f"trial_count={second.payload['trial_count'] + 1}")
    broken = f"journal window={WINDOW} campaign={campaign}"
    code, out, _, marker = reconcile(tmp_path, ledger.path, export(tmp_path / "result.json", tampered, counted, broken))
    assert code == 1 and marker.exists()
    assert missing(out) == [
        f"MISSING a message reads like a journal line but isn't one: {broken!r}",
        f"MISSING {WINDOW} campaign {campaign} batch {first.payload['batch']}: its trials differ from the journal's",
        f"MISSING {WINDOW} campaign {campaign} batch {second.payload['batch']}: the trial count is "
        f"{second.payload['trial_count']}, below the {second.payload['trial_count'] + 1} the journal recorded"]


def test_an_export_without_a_line_the_ledger_recorded_as_delivered_is_another_chat_or_part_of_the_history(
        ledger, tmp_path):
    campaign = ledger.campaign()
    ledger.batch(campaign, 1)
    ledger.batch(campaign, 2)
    first, second = ledger.journal()
    ledger.store.record_delivery("operator", second.id)
    code, out, _, marker = reconcile(tmp_path, ledger.path, export(tmp_path / "result.json", line(first)))
    assert code == 1 and marker.exists()
    assert missing(out) == [
        f"MISSING {WINDOW} campaign {campaign} batch {second.payload['batch']}: the ledger recorded its journal line "
        "as delivered, but the export doesn't hold it; export the journal chat's whole history"]
    code, _, _, marker = reconcile(tmp_path, ledger.path, export(tmp_path / "result.json", line(first), line(second)))
    assert code == 0 and not marker.exists()


def test_each_producers_lines_run_without_a_gap_and_a_number_carries_one_line(ledger, tmp_path):
    campaign = ledger.campaign()
    first, second, third = (ledger.batch(campaign, sequence) for sequence in (1, 2, 3))
    lines = [line(message) for message in ledger.journal()]
    code, out, _, marker = reconcile(tmp_path, ledger.path, export(tmp_path / "result.json", lines[0], lines[2]))
    assert code == 1 and missing(out) == [f"MISSING {WINDOW} batch lines 2 are missing from the export"]
    other = lines[1].replace(f"batch={second.id}", f"batch={third.id}")
    code, out, _, _ = reconcile(tmp_path, ledger.path, export(tmp_path / "result.json", *lines, other))
    assert code == 1 and f"MISSING {WINDOW} batch line 2 appears with different contents" in missing(out)


def test_the_export_must_hold_the_seal_after_every_journal_line_and_every_message_id_up_to_it(ledger, tmp_path):
    campaign = ledger.campaign()
    ledger.batch(campaign, 1)
    (first,) = (line(message) for message in ledger.journal())
    code, out, _, marker = reconcile(tmp_path, ledger.path, export(tmp_path / "result.json", first, seal=None))
    assert code == 1 and missing(out) == [
        f"MISSING the export doesn't hold the seal nonce={NONCE}; export the journal chat's whole history after "
        "sealing it"]
    stale = export(tmp_path / "result.json", first, seal="f" * 32)
    assert reconcile(tmp_path, ledger.path, stale)[0] == 1
    gap = export(tmp_path / "result.json", "an operator's note", first, ids=[2, 4, 5])
    code, out, _, _ = reconcile(tmp_path, ledger.path, gap)
    assert code == 1 and missing(out) == [
        "MISSING the export lacks messages 3 of the journal chat, which runs without a gap from its first message to "
        "the seal: a message is missing or was deleted"]
    late = export(tmp_path / "result.json", f"seal nonce={NONCE}", first, seal=None)
    code, out, _, _ = reconcile(tmp_path, ledger.path, late)
    assert code == 1 and missing(out) == [
        "MISSING journal lines follow the seal, as messages 3; stop every bot before sealing"]
    code, _, _, marker = reconcile(tmp_path, ledger.path, export(tmp_path / "result.json", first))
    assert code == 0 and not marker.exists()


def test_a_ledger_that_serves_no_window_can_not_be_reconciled(tmp_path):
    unbound = Ledger(tmp_path / "unbound.sqlite3", bound=False)
    try:
        code, out, _, marker = reconcile(tmp_path, unbound.path, export(tmp_path / "result.json", OTHER_WINDOW_LINE))
    finally:
        unbound.store.close()
    assert code == 1 and marker.exists()
    assert "MISSING the database serves no window, so no journal line can be checked against it" in out.splitlines()


def test_reconcile_needs_a_marker_with_a_seal_and_a_chat_export_before_it_opens_the_ledger(tmp_path):
    exported = export(tmp_path / "result.json", OTHER_WINDOW_LINE)
    marker = tmp_path / "ledger-restored"

    def open_store(conninfo):
        raise AssertionError("the ledger was opened")

    with pytest.raises(SystemExit, match="No restore waits for reconciliation: .*ledger-restored doesn't exist"):
        main(["reconcile", "--export", str(exported)], open_store=open_store, open_reads=open_store, marker=marker)
    mark("schwarma_fixture", marker=marker)
    with pytest.raises(SystemExit, match="holds no seal: seal the journal chat first"):
        main(["reconcile", "--export", str(exported)], open_store=open_store, open_reads=open_store, marker=marker)
    mark("schwarma_fixture", marker=marker, nonce=NONCE)
    (tmp_path / "account.json").write_text(json.dumps({"about": "", "chats": {"list": []}}))
    with pytest.raises(SystemExit, match="no list of messages"):
        main(["reconcile", "--export", str(tmp_path / "account.json")], open_store=open_store, open_reads=open_store,
             marker=marker)


def test_seal_records_a_fresh_nonce_in_the_marker_and_sends_it_to_the_journal_chat_with_the_bots_token(tmp_path):
    marker, environment = tmp_path / "ledger-restored", tmp_path / "bot.env"
    environment.write_text("TELEGRAM_BOT_TOKEN=123:token\nTELEGRAM_OPERATOR_CHAT_ID=1001\n"
                           "TELEGRAM_JOURNAL_CHAT_ID=-1004242\n")
    sent = []

    class Api:
        def __init__(self, token):
            self.token = token

        def send_message(self, chat_id, text, *, html=True):
            sent.append((self.token, chat_id, text, html, marked(marker).get("seal_nonce")))

    with pytest.raises(SystemExit, match="No restore waits for reconciliation"):
        main(["seal"], marker=marker, environment=environment, bot_api=Api)
    mark("schwarma_restored", marker=marker, source="/srv/schwarma/backups/drill.dump")
    restored_at = marked(marker)["restored_at"]
    out = io.StringIO()
    assert main(["seal"], marker=marker, environment=environment, bot_api=Api, out=out) == 0
    first = marked(marker)
    assert sent == [("123:token", -1004242, f"seal nonce={first['seal_nonce']}", False, first["seal_nonce"])]
    assert (first["database"], first["source"], first["restored_at"]) == (
        "schwarma_restored", "/srv/schwarma/backups/drill.dump", restored_at)
    assert out.getvalue() == (f"The journal chat got the seal nonce={first['seal_nonce']}; export its whole history "
                              "now, then reconcile\n")
    main(["seal"], marker=marker, environment=environment, bot_api=Api, out=io.StringIO())
    assert marked(marker)["seal_nonce"] not in (None, first["seal_nonce"])
    assert stat.S_IMODE(marker.stat().st_mode) == 0o644
    environment.write_text("TELEGRAM_BOT_TOKEN=123:token\n")
    with pytest.raises(SystemExit, match="lacks TELEGRAM_JOURNAL_CHAT_ID"):
        main(["seal"], marker=marker, environment=environment, bot_api=Api)


def test_the_export_reader_keeps_each_messages_id_and_shown_text_and_service_messages_as_empty():
    assert exported_messages({"messages": [
        {"id": 1, "type": "service", "action": "pin_message", "text": "journal window=x"},
        {"id": 2, "type": "message", "text": "  journal window=a  \n"},
        {"id": 3, "type": "message", "text": [{"type": "bold", "text": "journal"}, " window=b ",
                                               {"type": "code", "text": "c"}]},
        {"id": 4, "type": "message", "text": ""}]}) == [
        restore_ledger.ExportedMessage(1, ""), restore_ledger.ExportedMessage(2, "journal window=a"),
        restore_ledger.ExportedMessage(3, "journal window=b c"), restore_ledger.ExportedMessage(4, "")]
    with pytest.raises(ValueError, match="has no id"):
        exported_messages({"messages": [{"type": "message", "text": "journal"}]})


@pytest.fixture
def reads(tmp_path):
    """A confirmation on a local ledger, its definition and every journal line the bot delivers, in order."""
    path = str(tmp_path / "ledger.sqlite3")
    window = Confirmation(Ledgers(path, path, path, path, True), fixture_definition())
    yield window
    window.close()


def delivered_lines(window):
    """Every journal line the ledger recorded as delivered, of both producers, as the journal chat holds them."""
    sent = [message for message in (*window.bot.operator_messages(), *window.bot.confirmation_messages())
            if message.kind == "journal" and window.bot.delivered(message.source, message.id)]
    return [line(message) for message in sorted(sent, key=lambda message: message.created_at)]


def restore_point(window, tmp_path, point):
    """Hands off two candidates, copies the ledger at `point` of the first one's read, then lets the read finish and
    the bot deliver everything; returns the copy and the journal chat's export."""
    first, second = window.hand_off(pick(1), pick(2))
    for message in window.bot.operator_messages(undelivered=True):
        window.bot.record_delivery("operator", message.id)
    backup = tmp_path / "backup.sqlite3"
    service = window.service()
    if point == "before its declaration":
        shutil.copyfile(window.ledgers.runner, backup)
    assert service.step() == DECLARED and window.deliver() == 1
    if point == "after its delivery":
        shutil.copyfile(window.ledgers.runner, backup)
    if point == "during its execution":
        window.read.failures.append(Crash())
        with pytest.raises(Crash):
            service.step()
        shutil.copyfile(window.ledgers.runner, backup)
        service = window.service()
    assert service.step() == READ
    for message in window.bot.confirmation_messages(undelivered=True):
        window.bot.record_delivery("confirmation", message.id)
    if point == "after its notification":
        shutil.copyfile(window.ledgers.runner, backup)
    exported = export(tmp_path / "result.json", *delivered_lines(window))
    return first, second, backup, exported


@pytest.mark.parametrize("point", ["before its declaration", "after its delivery", "during its execution"])
def test_a_read_the_restore_lost_is_never_read_again_and_consumes_the_next_slot_position(reads, tmp_path, point):
    first, second, backup, exported = restore_point(reads, tmp_path, point)
    code, out, _, marker = reconcile(tmp_path, backup, exported, definition=reads.definition)
    assert code == 0 and not marker.exists(), out
    assert (f"The read of {first} in {reads.window_id} is lost in the restore and never runs again; it consumed "
            "forward slot position 1") in out.splitlines()
    restored = Confirmation(Ledgers(*[str(backup)] * 4, True), reads.definition, bind=False)
    try:
        result = restored.results()[first]
        assert (result.outcome, result.routing, result.slot_position, result.payload_sha256) == (
            "lost_in_restore", "slot", 1, None)
        (declared,) = restored.owner_reads.declarations(reads.window_id)
        assert (declared.trial_id, declared.journal_sequence) == (first, 1)
        assert restored.messages("read")[-1].payload["outcome"] == "lost_in_restore"
        assert restored.runner.forward_slots_used(reads.window_id) == 1
        restored.read = reads.read
        before = len(reads.read.reads)
        assert restored.drain(restored.service()) == [DECLARED, WAITING, READ, IDLE]
        assert [spec["variation"] for spec, _ in reads.read.reads[before:]] == [2]
        assert restored.owner_reads.declarations(reads.window_id)[-1].journal_sequence == 2
        assert restored.results()[second].slot_position == 2
    finally:
        restored.close()


def test_a_read_whose_result_the_restored_ledger_holds_stays_as_it_was(reads, tmp_path):
    first, second, backup, exported = restore_point(reads, tmp_path, "after its notification")
    code, out, _, marker = reconcile(tmp_path, backup, exported, definition=reads.definition)
    assert code == 0 and not marker.exists() and "lost in the restore" not in out
    restored = ConfirmationRecords.local(backup)
    try:
        assert {result.trial_id: result.outcome for result in restored.results(reads.window_id)} == {first: "passed"}
    finally:
        restored.close()


def test_a_read_line_the_restored_ledger_contradicts_or_whose_trial_it_lacks_keeps_the_marker(reads, tmp_path):
    first, second, backup, exported = restore_point(reads, tmp_path, "after its notification")
    lines = delivered_lines(reads)
    read_line = next(text for text in lines if " read=1 " in text)
    contradicting = export(tmp_path / "result.json", *[text.replace(first, second) if text == read_line else text
                                                       for text in lines])
    code, out, _, marker = reconcile(tmp_path, backup, contradicting, definition=reads.definition)
    assert code == 1 and missing(out) == [
        f"MISSING {reads.window_id} read 1: the ledger declared it as {first}, unlike the journal",
        f"MISSING {reads.window_id} read 1 of {first}: the ledger recorded its journal line as delivered, but the "
        "export doesn't hold it; export the journal chat's whole history"]
    unknown = read_line.replace(" read=1 ", " read=2 ").replace(first, "never-declared")
    code, out, _, _ = reconcile(tmp_path, backup, export(tmp_path / "result.json", *lines, unknown),
                                definition=reads.definition)
    assert code == 1 and missing(out) == [f"MISSING {reads.window_id} read 2: its trial never-declared is missing"]


def test_restore_marks_the_restore_before_it_creates_the_database_and_restores_the_dump_from_roots_stdin(tmp_path):
    marker, dump = tmp_path / "ledger-restored", tmp_path / "drill.dump"
    dump.write_bytes(b"PGDMP custom archive")
    calls = []

    def run(command, check, capture_output=False, text=False, stdin=None):
        calls.append((command[4], marker.exists(), stdin.read() if stdin else None))
        return subprocess.CompletedProcess(command, 0, stdout="" if text else b"")

    out = io.StringIO()
    assert main(["restore", str(dump), "--database", "schwarma_fixture_drill"], marker=marker, run=run, out=out) == 0
    assert calls == [("psql", False, None), ("createdb", True, None), ("pg_restore", True, b"PGDMP custom archive")]
    assert marked_database(marker) == "schwarma_fixture_drill"
    assert stat.S_IMODE(marker.stat().st_mode) == 0o644
    assert f'source = "{dump}"' in marker.read_text().splitlines()


def test_restore_refuses_an_existing_database_unmarked_and_a_failed_restore_leaves_the_marker(tmp_path):
    marker, dump = tmp_path / "ledger-restored", tmp_path / "drill.dump"
    dump.write_bytes(b"PGDMP")

    def existing(command, check, capture_output=False, text=False, stdin=None):
        return subprocess.CompletedProcess(command, 0, stdout="1\n")

    with pytest.raises(SystemExit, match="schwarma exists already"):
        main(["restore", str(dump), "--database", "schwarma"], marker=marker, run=existing)
    assert not marker.exists()

    def failing(command, check, capture_output=False, text=False, stdin=None):
        if command[4] == "pg_restore":
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, stdout="")

    with pytest.raises(SystemExit, match="pg_restore failed with exit 1; .*ledger-restored stays"):
        main(["restore", str(dump), "--database", "schwarma"], marker=marker, run=failing)
    assert marked_database(marker) == "schwarma"
    with pytest.raises(SystemExit):
        main(["restore", str(dump), "--database", "Schwarma; drop"], marker=marker, run=failing)


def test_mark_alone_leaves_the_marker_for_a_restore_by_other_means(tmp_path):
    marker = tmp_path / "ledger-restored"
    assert main(["mark", "--database", "schwarma"], marker=marker, out=io.StringIO()) == 0
    assert marked_database(marker) == "schwarma" and marked_database(tmp_path / "absent") is None


def test_compare_finds_every_table_equal_in_a_copy_and_names_a_changed_row_or_a_missing_table():
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo
    from tests.postgres_ledgers import postgres_ledger, seed_ledger, server_url

    server = server_url()
    with postgres_ledger(server) as ledger:
        seed_ledger(ledger.runner, ledger.owner)
        source = psycopg.conninfo.conninfo_to_dict(ledger.superuser)["dbname"]
        name = f"{source}_copy"
        with psycopg.connect(server, autocommit=True) as connection:
            connection.execute(sql.SQL("create database {} template {}").format(sql.Identifier(name),
                                                                                sql.Identifier(source)))
        try:
            copied = make_conninfo(ledger.owner, dbname=name)
            checks = restore_ledger.compare(ledger.owner, copied)
            assert len(checks) == 27 and all(one == other for _, one, other in checks)
            with psycopg.connect(make_conninfo(ledger.superuser, dbname=name), autocommit=True) as connection:
                connection.execute("update campaigns set declaration = declaration || '{\"edited\": true}' "
                                   "where kind = 'literature'")
                connection.execute("drop table forward_slots cascade")
            report = restore_ledger.comparison_report("schwarma", "copy", restore_ledger.compare(ledger.owner, copied))
            rows = {row.split()[0]: row for row in report.splitlines()[1:]}
            assert rows["campaigns"].endswith("MISMATCH") and rows["trials"].endswith("ok")
            assert rows["forward_slots"].split()[-2:] == ["absent", "MISMATCH"]
        finally:
            with psycopg.connect(server, autocommit=True) as connection:
                connection.execute(sql.SQL("drop database {} with (force)").format(sql.Identifier(name)))
