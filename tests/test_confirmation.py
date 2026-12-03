"""The confirmation service's read lifecycle (5.1, 5.4, 5.5 of the phase 9 brief), on a local ledger and on Postgres
with each role's own connection: the runner hands off candidates, the bot records deliveries, the service reads as the
confirmation role and the owner acts. Reads are synthetic here; test_confirmation_read covers the read itself and the
last test runs the service on the fixture window's snapshots."""
import inspect
import io
from pathlib import Path
import threading

import pytest

from swarms.trading import confirmation_owner
from swarms.trading.confirmation import (ATTEMPT_FAILED, CLOSED, DECLARED, IDLE, READ, WAITING, ConfirmationService,
                                         Stopped)
from swarms.trading.confirmation_records import (AnotherConfirmation, CandidateTrial, ConfirmationMessage,
                                                 ConfirmationRecords)
from tests.confirmation_harness import (CODE_VERSION, REPAIR, Host, SyntheticRead, alpha, approvals_of, ended,
                                        fixture_definition, hand_off, ledgers, near_copy_of, release, session,
                                        snapshot_stand_ins)


class Crash(BaseException):
    pass


@pytest.fixture(scope="module")
def definition():
    return fixture_definition()


@pytest.fixture(params=["local", "postgres"])
def backend(request, tmp_path):
    with ledgers(request.param, tmp_path) as found:
        yield found


@pytest.fixture
def window(backend, definition):
    opened = Confirmation(backend, definition)
    yield opened
    opened.close()


class Confirmation:
    """A window's confirmation on one ledger: the runner hands candidates off, the bot delivers journal lines, the
    service reads with a synthetic read on a host the test sets, and the owner runs its commands."""

    def __init__(self, ledgers, definition, bind=True):
        self.ledgers, self.definition, self.window_id = ledgers, definition, definition.window_id
        self.runner, self.bot, self.owner_reads = ledgers.store("runner"), ledgers.store("bot"), ledgers.reads("owner")
        self.opened = [self.runner, self.bot, self.owner_reads]
        if bind:
            owner = ledgers.store("owner")
            owner.bind_window(self.window_id, definition.sha256)
            owner.close()
        self.exploration, self.confirmation = snapshot_stand_ins(definition)
        self.host = Host(approvals_of(definition, self.exploration.manifest.definition))
        self.read = SyntheticRead()
        self.campaigns = 0

    def hand_off(self, *picks, **options):
        self.campaigns += 1
        return hand_off(self.runner, self.window_id, self.campaigns, picks, **options)

    def service(self, ledger=None):
        ledger = ledger or self.ledgers.reads()
        self.opened.append(ledger)
        return ConfirmationService(ledger, window_id=self.window_id, exploration=self.exploration,
                                   confirmation=self.confirmation, installation=self.host, read=self.read,
                                   sleep=lambda seconds: None)

    def deliver(self):
        """The bot sends every journal line waiting and records each delivery, as only it may."""
        lines = [message for message in self.bot.confirmation_messages(undelivered=True) if message.kind == "journal"]
        for message in lines:
            self.bot.record_delivery("confirmation", message.id)
        return len(lines)

    def drain(self, service, limit=60):
        """Steps until the service idles, delivering each journal line it waits for."""
        done = self.steps(service, limit, until=(IDLE, CLOSED))
        if done[-1] not in (IDLE, CLOSED):
            raise AssertionError(f"the service never idled: {done}")
        return done

    def steps(self, service, count, until=()):
        """At most `count` steps, delivering each journal line the service waits for."""
        done = []
        while len(done) < count and not (done and done[-1] in until):
            done.append(service.step())
            if done[-1] == WAITING:
                self.deliver()
        return done

    def owner(self, *arguments):
        """An owner command, returning once its connection's lock is free again for the next command."""
        out, sessions = io.StringIO(), []

        def opened(conninfo):
            ledger = self.ledgers.reads("owner")
            sessions.append(session(self.ledgers, ledger))
            return ledger

        try:
            code = confirmation_owner.main(["--window", self.window_id, *arguments], open_ledger=opened,
                                           load_approvals=lambda: self.host.approved, out=out)
        finally:
            ended(self.ledgers, sessions)
        return code, out.getvalue()

    def results(self):
        return {result.trial_id: result for result in self.owner_reads.results(self.window_id)}

    def starts(self, trial_id):
        return self.owner_reads._database.execute("select attempt, code_version from holdout_read_starts where "
                                                  "trial_id = ? order by attempt", (trial_id,))

    def messages(self, kind=None):
        return [message for message in self.bot.confirmation_messages(self.window_id)
                if kind in (None, message.kind)]

    def close(self):
        for opened in self.opened:
            opened.close()


def pick(seed, holdout="pass", **extra):
    return {"spec": {"variation": seed, "holdout": holdout}, "alpha": alpha(seed)} | extra


def test_candidates_are_read_once_each_in_queue_order_and_routed_through_the_shared_admission(window):
    first = window.hand_off(pick(1), pick(2, "fail"), pick(3))
    copied = near_copy_of(alpha(1), 99)
    second = window.hand_off(pick(4), pick(5) | {"alpha": copied}, pick(6))
    third = window.hand_off(pick(7), pick(8), pick(9))
    service = window.service()
    done = window.drain(service)
    assert done == [DECLARED, WAITING, READ] * 9 + [IDLE]
    order = [*first, *second, *third]
    assert [spec["variation"] for spec, _ in window.read.reads] == list(range(1, 10))
    results = window.results()
    assert [(results[trial].outcome, results[trial].routing, results[trial].slot_position, results[trial].near_copy_of)
            for trial in order] == [
        ("passed", "slot", 1, None), ("failed", None, None, None), ("passed", "slot", 2, None),
        ("passed", "slot", 3, None), ("passed", "near_copy", None, first[0]), ("passed", "slot", 4, None),
        ("passed", "slot", 5, None), ("passed", "overflow", None, None), ("passed", "overflow", None, None)]
    assert window.owner_reads.forward_slots(window.window_id) == [
        (1, first[0]), (2, first[2]), (3, second[0]), (4, second[2]), (5, third[0])]
    assert window.runner.forward_slots_used(window.window_id) == 5
    assert [declaration.journal_sequence for declaration in window.owner_reads.declarations(window.window_id)] == list(
        range(1, 10))
    assert [message.kind for message in window.messages()] == ["journal", "read"] * 9
    assert [message.payload["read"] for message in window.messages("journal")] == list(range(1, 10))
    declared = window.owner_reads.declarations(window.window_id)[0]
    with pytest.raises(ValueError, match="rejected"):
        window.owner_reads.declare(window.owner_reads.candidate(first[0]), venue="binance", identity=declared.identity)
    with pytest.raises(ValueError, match="terminal result already"):
        window.owner_reads.finalize(declared, window.read(CandidateTrial(first[0], {"variation": 1}, None), None, None),
                                    settings=window.definition.settings)
    database = window.owner_reads._database
    with pytest.raises(database.integrity_error):
        database.execute("insert into holdout_read_results (trial_id, outcome, checks, recorded_at) "
                         "values (?, 'failed', '{}', '2026-10-23T00:00:00+00:00')", (first[0],))


def test_a_read_is_declared_and_journaled_before_it_runs_and_runs_only_once_its_line_is_delivered(window):
    (trial,) = window.hand_off(pick(1))
    service = window.service()
    assert service.step() == DECLARED
    (line,) = window.messages()
    assert (line.kind, line.payload["read"], line.payload["trial"]) == ("journal", 1, trial)
    assert line.payload["definition_sha256"] == window.definition.sha256
    assert line.payload["code_version"] == CODE_VERSION and line.payload["venue"] == "binance"
    for _ in range(3):
        assert service.step() == WAITING
    assert window.read.reads == [] and window.starts(trial) == []
    assert window.deliver() == 1
    assert service.step() == READ and window.starts(trial) == [(1, CODE_VERSION)]
    assert window.results()[trial].outcome == "passed"


def test_the_records_call_the_services_read_on_the_trial_they_load_so_the_service_passes_it_nothing(window):
    """Between the ledger's candidate and its stored result only the read function is confirmation code, the function
    the sealed verifier replays on the same record: the records load the trial, call the read and finalize."""
    from swarms.trading.code_versions import CONFIRMATION_CODE
    from swarms.trading.confirmation import ConfirmationService
    from swarms.trading.confirmation_read import read_of

    (trial,) = window.hand_off(pick(1, symbol="SYN001USDT"))
    calls, synthetic = [], window.read

    def read(candidate, exploration, confirmation):
        caller = Path(inspect.currentframe().f_back.f_code.co_filename).name
        calls.append((caller, candidate, exploration, confirmation))
        return synthetic(candidate, exploration, confirmation)

    window.read = read
    assert window.drain(window.service()) == [DECLARED, WAITING, READ, IDLE]
    ((caller, candidate, exploration, confirmation),) = calls
    assert caller == "confirmation_records.py" and f"swarms/trading/{caller}" not in CONFIRMATION_CODE
    assert candidate == window.owner_reads.candidate_trial(trial) == CandidateTrial(trial, pick(1)["spec"],
                                                                                     "SYN001USDT")
    assert (exploration, confirmation) == (window.exploration, window.confirmation)
    assert inspect.signature(ConfirmationService).parameters["read"].default is read_of


def test_the_records_read_only_on_the_snapshots_the_read_was_declared_on(window):
    (trial,) = window.hand_off(pick(1))
    assert window.service().step() == DECLARED and window.deliver() == 1
    (declared,) = window.owner_reads.declarations(window.window_id)
    ledger = window.ledgers.reads()
    window.opened.append(ledger)
    for snapshot in (window.exploration, window.confirmation):
        recorded, snapshot.manifest.sha256 = snapshot.manifest.sha256, "8" * 64
        with pytest.raises(ValueError, match=f"not the snapshots the read of {trial} was declared on"):
            ledger.record_read(declared, window.read, exploration=window.exploration,
                               confirmation=window.confirmation)
        snapshot.manifest.sha256 = recorded
    assert window.read.reads == [] and window.results() == {}
    assert ledger.record_read(declared, window.read, exploration=window.exploration,
                              confirmation=window.confirmation).outcome == "passed"


def test_a_crash_before_the_declaration_commits_leaves_nothing(window, monkeypatch):
    (trial,) = window.hand_off(pick(1))
    send = ConfirmationRecords._send

    def crash_on_the_journal_line(ledger, execute, window_id, message):
        if message.kind == "journal":
            raise Crash
        send(ledger, execute, window_id, message)

    monkeypatch.setattr(ConfirmationRecords, "_send", crash_on_the_journal_line)
    with pytest.raises(Crash):
        window.service().step()
    assert window.owner_reads.declarations(window.window_id) == [] and window.messages() == []
    monkeypatch.setattr(ConfirmationRecords, "_send", send)
    assert window.drain(window.service()) == [DECLARED, WAITING, READ, IDLE]
    assert window.owner_reads.declarations(window.window_id)[0].journal_sequence == 1


def test_a_crash_after_the_declaration_resumes_waiting_for_its_journal_line(window, monkeypatch):
    (trial,) = window.hand_off(pick(1), pick(2))[:1]
    declare = ConfirmationRecords.declare

    def declare_then_crash(ledger, *arguments, **keywords):
        declare(ledger, *arguments, **keywords)
        raise Crash

    monkeypatch.setattr(ConfirmationRecords, "declare", declare_then_crash)
    with pytest.raises(Crash):
        window.service().step()
    monkeypatch.setattr(ConfirmationRecords, "declare", declare)
    restarted = window.service()
    assert [restarted.step() for _ in range(2)] == [WAITING, WAITING]
    assert [declaration.trial_id for declaration in window.owner_reads.declarations(window.window_id)] == [trial]
    assert window.drain(restarted) == [WAITING, READ, DECLARED, WAITING, READ, IDLE]


def test_a_crash_while_verifying_the_identity_resumes_there_without_counting_an_attempt(window):
    (trial,) = window.hand_off(pick(1))
    service = window.service()
    assert service.step() == DECLARED and window.deliver() == 1
    window.host.mismatches = lambda definition: (_ for _ in ()).throw(Crash())
    with pytest.raises(Crash):
        service.step()
    assert window.starts(trial) == [] and window.owner_reads.attempts(trial) == 0
    window.host = Host(window.host.approved)
    assert window.drain(window.service()) == [READ, IDLE]
    assert window.starts(trial) == [(1, CODE_VERSION)]


def test_a_crash_during_the_read_counts_its_attempt_and_resumes_at_the_identity_check(window):
    (trial,) = window.hand_off(pick(1))
    service = window.service()
    assert service.step() == DECLARED and window.deliver() == 1
    window.read.failures.append(Crash())
    with pytest.raises(Crash):
        service.step()
    assert window.starts(trial) == [(1, CODE_VERSION)] and window.results() == {}
    window.host.problems.append("the paper server differs")
    with pytest.raises(Stopped):
        window.service().step()
    assert window.owner_reads.attempts(trial) == 1 and len(window.read.reads) == 1
    window.host.problems.clear()
    assert window.drain(window.service()) == [READ, IDLE]
    assert window.starts(trial) == [(1, CODE_VERSION), (2, CODE_VERSION)]
    assert window.results()[trial].outcome == "passed"


def test_a_crash_before_the_result_commits_keeps_the_attempt_and_reads_again(window, monkeypatch):
    (trial,) = window.hand_off(pick(1))
    service = window.service()
    assert service.step() == DECLARED and window.deliver() == 1
    send = ConfirmationRecords._send

    def crash_on_the_result(ledger, execute, window_id, message):
        if message.kind == "read":
            raise Crash
        send(ledger, execute, window_id, message)

    monkeypatch.setattr(ConfirmationRecords, "_send", crash_on_the_result)
    with pytest.raises(Crash):
        service.step()
    monkeypatch.setattr(ConfirmationRecords, "_send", send)
    assert window.results() == {} and window.owner_reads.forward_slots(window.window_id) == []
    assert window.owner_reads.attempts(trial) == 1
    assert window.drain(window.service()) == [READ, IDLE]
    assert window.results()[trial].slot_position == 1 and len(window.read.reads) == 2


def test_a_crash_after_the_result_commits_leaves_nothing_to_do(window, monkeypatch):
    (trial,) = window.hand_off(pick(1))
    service = window.service()
    assert service.step() == DECLARED and window.deliver() == 1
    finalize = ConfirmationRecords.finalize

    def finalize_then_crash(ledger, *arguments, **keywords):
        finalize(ledger, *arguments, **keywords)
        raise Crash

    monkeypatch.setattr(ConfirmationRecords, "finalize", finalize_then_crash)
    with pytest.raises(Crash):
        service.step()
    monkeypatch.setattr(ConfirmationRecords, "finalize", finalize)
    assert window.drain(window.service()) == [IDLE]
    assert len(window.read.reads) == 1 and window.starts(trial) == [(1, CODE_VERSION)]
    assert [message.kind for message in window.messages()] == ["journal", "read"]


def test_the_breaker_stops_the_read_after_three_attempts_until_the_owner_fails_it_on_its_data(window):
    trial, after = window.hand_off(pick(1), pick(2))
    service = window.service()
    window.read.failures += [ValueError("Missing delisting settlement and fallback mark: SYN040USDT")] * 3
    assert service.step() == DECLARED and window.deliver() == 1
    assert [service.step() for _ in range(3)] == [ATTEMPT_FAILED] * 3
    with pytest.raises(Stopped, match="breaker"):
        service.step()
    (alert,) = window.messages("read_failures")
    assert alert.payload == {"trial": trial, "campaign": 1, "rank": 1, "attempts": 3,
                             "last_error": "ValueError: Missing delisting settlement and fallback mark: SYN040USDT"}
    with pytest.raises(Stopped, match="breaker"):
        window.service().step()
    assert window.messages("read_failures")[-1].payload["last_error"] == (
        "none recorded: the service stopped during the attempt")
    held = window.ledgers.reads()
    window.opened.append(held)
    held.claim()
    with pytest.raises(SystemExit, match="confirmation lock is held"):
        window.owner("fail-read", trial)
    release(window.ledgers, held)
    with pytest.raises(SystemExit, match="is not .* blocked pending read"):
        window.owner("fail-read", after)
    assert window.owner("fail-read", trial) == (
        0, f"The read of {trial} failed on its own data after 3 attempts; the service reads the next candidate when "
           "it starts\n")
    result = window.results()[trial]
    assert (result.outcome, result.checks, result.routing) == ("failed_data", {"attempts": 3}, None)
    assert window.messages("read")[-1].payload["outcome"] == "failed_data"
    with pytest.raises(SystemExit, match="has no pending read"):
        window.owner("fail-read", trial)
    assert window.drain(window.service()) == [DECLARED, WAITING, READ, IDLE]
    assert window.results()[after].slot_position == 1


def test_an_approved_repair_version_resumes_the_blocked_read_with_its_attempts_counted_from_zero(window):
    trial, waiting = window.hand_off(pick(1), pick(2))
    service = window.service()
    window.read.failures += [RuntimeError("the confirmation code crashed")] * 3
    assert service.step() == DECLARED and window.deliver() == 1
    assert [service.step() for _ in range(3)] == [ATTEMPT_FAILED] * 3
    with pytest.raises(SystemExit, match=f"{REPAIR} is no repair of {CODE_VERSION} approved for"):
        window.owner("resume-reads", "--repair", REPAIR)
    window.host.approved = approvals_of(window.definition, window.exploration.manifest.definition,
                                        versions=(CODE_VERSION, REPAIR))
    with pytest.raises(SystemExit, match=f"{REPAIR} is no repair of {CODE_VERSION} approved for"):
        window.owner("resume-reads", "--repair", REPAIR)
    window.host.approved = approvals_of(window.definition, window.exploration.manifest.definition,
                                        versions=(CODE_VERSION, REPAIR), repairs=(REPAIR,))
    window.host.code_version = REPAIR
    with pytest.raises(Stopped, match="breaker"):
        window.service().step()
    assert window.owner("resume-reads", "--repair", REPAIR) == (
        0, f"The read of {trial} resumes under {REPAIR}; start the service on that version\n")
    assert window.owner_reads.attempts(trial) == 0
    assert window.drain(window.service()) == [READ, DECLARED, WAITING, READ, IDLE]
    assert window.starts(trial) == [(1, CODE_VERSION), (2, CODE_VERSION), (3, CODE_VERSION), (4, REPAIR)]
    assert window.starts(waiting) == [(1, REPAIR)]
    assert {result.outcome for result in window.results().values()} == {"passed"}
    with pytest.raises(SystemExit, match="has no pending read"):
        window.owner("resume-reads", "--repair", REPAIR)


def test_a_read_runs_only_under_its_recorded_execution_identity_and_a_mismatch_stops_before_any_attempt(
        window, definition):
    (trial,) = window.hand_off(pick(1))
    service = window.service()
    assert service.step() == DECLARED and window.deliver() == 1
    exploration, confirmation, host = window.exploration, window.confirmation, window.host
    other = fixture_definition(currency_per_capital_unit=50000.)
    mismatches = {
        "the paper cutoff": lambda: host.problems.append("the paper cutoff of fixture-confirmation differs"),
        "a later version": lambda: (setattr(host, "approved", approvals_of(definition, exploration.manifest.definition,
                                                                           versions=(CODE_VERSION, "d" * 64))),
                                    setattr(host, "code_version", "d" * 64)),
        "another freeze": lambda: setattr(host, "approved", approvals_of(other, exploration.manifest.definition)),
        "another confirmation snapshot": lambda: setattr(confirmation.manifest, "sha256", "8" * 64),
        "another exploration snapshot": lambda: setattr(exploration.manifest, "sha256", "8" * 64),
        "another definition": lambda: setattr(confirmation.manifest, "definition", other),
    }
    for name, mismatch in mismatches.items():
        saved = (host.approved, host.code_version, list(host.problems), confirmation.manifest.sha256,
                 exploration.manifest.sha256, confirmation.manifest.definition)
        mismatch()
        with pytest.raises(Stopped, match="execution_identity"):
            window.service().step()
        (host.approved, host.code_version, host.problems, confirmation.manifest.sha256, exploration.manifest.sha256,
         confirmation.manifest.definition) = saved
        alert = window.messages("stopped")[-1]
        assert (alert.payload["reason"], alert.payload["trial"]) == ("execution_identity", trial), name
    assert window.read.reads == [] and window.starts(trial) == []
    assert window.drain(window.service()) == [READ, IDLE]


def test_a_database_that_serves_another_definition_stops_the_service_before_it_declares(backend, definition):
    window = Confirmation(backend, definition, bind=False)
    try:
        owner = backend.store("owner")
        owner.bind_window(definition.window_id, "0" * 64)
        owner.close()
        window.hand_off(pick(1))
        with pytest.raises(Stopped, match=f"serves {definition.window_id} with definition 0+, not"):
            window.service().step()
        assert window.owner_reads.declarations(definition.window_id) == []
    finally:
        window.close()


def test_a_candidate_is_read_under_its_own_version_or_a_chain_of_its_repairs_and_no_other(window):
    """A repair of a repair reads the candidates of the version first repaired and of the repair between; a later
    version doesn't, nor does a repair of that later version."""
    (first,) = window.hand_off(pick(1))
    (second,) = window.hand_off(pick(2), code_version=REPAIR)
    later, repair_of_later, repair_of_repair = "d" * 64, "7" * 64, "9" * 64
    public = window.exploration.manifest.definition
    window.host.approved = approvals_of(window.definition, public, versions=(CODE_VERSION, REPAIR, repair_of_repair),
                                        repairs=(REPAIR, repair_of_repair))
    window.host.code_version = repair_of_repair
    assert window.drain(window.service()) == [DECLARED, WAITING, READ] * 2 + [IDLE]
    assert window.starts(first) == window.starts(second) == [(1, repair_of_repair)]
    (third,) = window.hand_off(pick(3))
    for versions, repairs in (((CODE_VERSION, later), ()),
                              ((CODE_VERSION, later, repair_of_later), (repair_of_later,))):
        window.host.approved = approvals_of(window.definition, public, versions=versions, repairs=repairs)
        window.host.code_version = versions[-1]
        with pytest.raises(Stopped, match=f"neither the candidate's recorded {CODE_VERSION} nor an approved repair"):
            window.service().step()
    assert third not in {declaration.trial_id for declaration in window.owner_reads.declarations(window.window_id)}


def test_a_closed_window_admits_nothing_and_its_pending_read_expires_unread(window):
    first, pending, later = window.hand_off(pick(1), pick(2), pick(3))
    service = window.service()
    assert window.steps(service, 4)[-1] == DECLARED
    assert window.deliver() == 1
    lock = window.ledgers.reads()
    window.opened.append(lock)
    lock.claim()
    with pytest.raises(SystemExit, match="confirmation lock is held"):
        window.owner("close-window")
    release(window.ledgers, lock)
    assert window.owner("close-window") == (0, f"{window.window_id} is closed; the read of {pending} expired unread\n")
    with pytest.raises(SystemExit, match="closed already"):
        window.owner("close-window")
    assert window.drain(window.service()) == [CLOSED]
    results = window.results()
    assert (results[first].outcome, results[pending].outcome, later in results) == ("passed", "expired_at_roll", False)
    assert [declaration.trial_id for declaration in window.owner_reads.declarations(window.window_id)] == [first,
                                                                                                         pending]
    assert window.messages("read")[-1].payload["outcome"] == "expired_at_roll"
    with pytest.raises(ValueError, match="is closed"):
        window.owner_reads.declare(window.owner_reads.candidate(later), venue="binance",
                                   identity=window.owner_reads.declarations(window.window_id)[0].identity)


def test_an_old_candidate_never_takes_a_later_windows_slot(backend, definition):
    old = Confirmation(backend, definition)
    later = Confirmation(backend, fixture_definition(window_id="fixture-later"))
    try:
        held = old.hand_off(*(pick(seed) for seed in (1, 2, 3))) + old.hand_off(*(pick(seed) for seed in (4, 5, 6)))
        assert old.drain(old.service())[-1] == IDLE
        overflow, unread = old.hand_off(pick(7), pick(8))
        assert old.steps(old.service(), 4)[-1] == DECLARED
        assert old.owner("close-window")[0] == 0
        assert old.drain(old.service()) == [CLOSED]
        old_results = old.results()
        assert [old_results[trial].routing for trial in (held[5], overflow)] == ["overflow", "overflow"]
        assert old_results[unread].outcome == "expired_at_roll"
        fresh = later.hand_off(*(pick(seed) for seed in (11, 12, 13)))
        fresh += later.hand_off(*(pick(seed) for seed in (14, 15, 16)))
        assert later.drain(later.service())[-1] == IDLE
        assert old.owner_reads.forward_slots(old.window_id) == list(enumerate(held[:5], 1))
        assert later.owner_reads.forward_slots("fixture-later") == list(enumerate(fresh[:5], 1))
        assert later.results()[fresh[5]].routing == "overflow"
        assert not set(later.results()) & {*held, overflow, unread}
        assert old.runner.forward_slots_used(old.window_id) == later.runner.forward_slots_used("fixture-later") == 5
    finally:
        old.close()
        later.close()


def test_the_confirmation_lock_lets_one_service_or_owner_command_run_at_a_time(backend):
    first, second = backend.reads(), backend.reads()
    try:
        first.claim()
        with pytest.raises(AnotherConfirmation):
            second.claim()
        release(backend, first)
        second.claim()
    finally:
        second.close()


def test_each_outbox_numbers_its_own_messages_so_the_same_id_in_both_is_two_messages(window):
    window.runner.queue_message(window.window_id, _stopped_runner())
    window.service().ledger.queue_message(window.window_id, ConfirmationMessage(kind="stopped", payload={
        "reason": "execution_identity", "trial": None, "detail": "the paper cutoff differs"}))
    (operator,), (confirmation,) = window.bot.operator_messages(), window.bot.confirmation_messages()
    assert (operator.id, operator.source, confirmation.id, confirmation.source) == (1, "operator", 1, "confirmation")
    window.bot.record_delivery("confirmation", 1)
    assert window.bot.delivered("confirmation", 1) and not window.bot.delivered("operator", 1)
    assert window.bot.operator_messages(undelivered=True) == [operator]
    window.bot.record_delivery("operator", 1)
    with pytest.raises(ValueError):
        window.bot.record_delivery("confirmation", 1)


def test_both_producers_writing_at_once_keep_each_outbox_gapless_in_commit_order(window):
    from swarms.trading.store import RunDeclaration

    trials = window.hand_off(*(pick(seed) for seed in range(1, 4)))
    trials += window.hand_off(*(pick(seed) for seed in range(4, 7)))
    batches_before = len(window.bot.operator_messages())
    campaign = window.runner.declare_loop_campaign(
        window_id=window.window_id, number=3, search_start=window.definition.search_start,
        search_end=window.definition.holdout_start, declaration={"input_sets": ["P"]}, campaign_limit=10)
    failures = []

    def declares_batches():
        store = window.ledgers.store("runner")
        try:
            for sequence in range(1, 7):
                store.declare_batch(campaign, sequence=sequence, hypothesis={"id": "h1"},
                                    runs=[RunDeclaration(spec={"variation": sequence})])
        except BaseException as error:
            failures.append(error)
        finally:
            store.close()

    runner = threading.Thread(target=declares_batches)
    runner.start()
    service = window.service()
    window.drain(service)
    runner.join()
    assert failures == []
    operator, confirmation = window.bot.operator_messages(), window.bot.confirmation_messages()
    assert [message.id for message in operator] == list(range(1, len(operator) + 1))
    assert [message.id for message in confirmation] == list(range(1, 13))
    assert [message.payload["sequence"] for message in operator if message.kind == "journal"] == list(range(1, 9))
    assert len(operator) == batches_before + 6
    assert [message.payload["read"] for message in confirmation if message.kind == "journal"] == list(range(1, 7))


def _stopped_runner():
    from swarms.trading.store import OperatorMessage

    return OperatorMessage(kind="stopped", payload={"reason": "artifact_mismatch", "detail": "the wrapper changed"})


def test_a_crash_between_the_bots_send_and_its_acknowledgement_keeps_the_read_waiting_until_the_bot_resends(
        window, tmp_path):
    from operator_bot import messages
    from operator_bot.bot import OperatorBot
    from operator_bot.bot_api import BotApi
    from tests.test_operator_bot import JOURNAL_CHAT, OPERATOR, TOKEN, Clock, FakeTelegram

    telegram = FakeTelegram()
    try:
        (trial,) = window.hand_off(pick(1))
        for message in window.bot.operator_messages(undelivered=True):
            window.bot.record_delivery("operator", message.id)
        service = window.service()
        assert service.step() == DECLARED

        def started():
            return OperatorBot(BotApi(TOKEN, telegram.url), window.bot, window_id=window.window_id,
                               operator_chat=OPERATOR, journal_chat=JOURNAL_CHAT, state_path=tmp_path / "state.json",
                               token_expiry_path=tmp_path / "expires", clock=Clock())

        record_delivery = window.bot.record_delivery

        def crash_once(source, message_id):
            window.bot.record_delivery = record_delivery
            raise Crash

        window.bot.record_delivery = crash_once
        with pytest.raises(Crash):
            started().step()
        (line,) = window.messages("journal")
        assert telegram.replies(JOURNAL_CHAT) == [messages.confirmation_text("journal", window.window_id, line.payload)]
        assert [service.step() for _ in range(2)] == [WAITING, WAITING] and window.read.reads == []
        started().step()
        assert len(telegram.replies(JOURNAL_CHAT)) == 2 and window.bot.delivered("confirmation", line.id)
        assert service.step() == READ
        started().step()
        (read,) = window.messages("read")
        assert telegram.replies(OPERATOR) == [messages.confirmation_text("read", window.window_id, read.payload)]
        assert window.bot.confirmation_messages(undelivered=True) == []
    finally:
        telegram.server.shutdown()


def test_the_service_reads_the_fixture_windows_candidates_on_its_snapshots_and_exits_78_or_0_as_it_must(
        tmp_path, monkeypatch):
    from operator_bot import messages
    from scripts.restore_ledger import mark
    from swarms.trading.confirmation import PAUSES, main
    from swarms.trading.confirmation_read import read_candidate
    from tests.confirmation_harness import Ledgers, momentum, write_snapshots

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    exploration, confirmation = write_snapshots(tmp_path / "data")
    definition = confirmation.manifest.definition
    path = str(tmp_path / "ledger.sqlite3")
    window = Confirmation(Ledgers(path, path, path, path, True), definition)
    window.host = Host(approvals_of(definition, exploration.manifest.definition))
    try:
        specs = [(momentum(), None), (momentum(lookback=24, horizon=24), "SYN003USDT"), (momentum(240, 480), None)]
        trials = window.hand_off(*({"spec": spec, "symbol": symbol, "alpha": alpha(seed)}
                                   for seed, (spec, symbol) in enumerate(specs, 1)),
                                 manifest_sha256=exploration.manifest.sha256)
        arguments = ["--window", definition.window_id, "--exploration", str(exploration.root), "--exploration-sha256",
                     exploration.manifest.sha256, "--confirmation", str(confirmation.root), "--confirmation-sha256",
                     confirmation.manifest.sha256, "--ledger", path]
        marker = tmp_path / "ledger-restored"
        mark("schwarma", marker=marker)

        def never(conninfo):
            raise AssertionError("the ledger was opened")

        assert main(arguments, open_ledger=never, restore_marker=marker) == 78
        marker.unlink()

        def opened(conninfo):
            assert conninfo == path
            return ConfirmationRecords.local(conninfo)

        wrong = [*arguments[:5], "0" * 64, *arguments[6:]]
        assert main(wrong, open_ledger=opened, installation=window.host, restore_marker=marker) == 78
        (alert,) = window.messages("stopped")
        assert alert.payload["trial"] is None and "the snapshots don't open" in alert.payload["detail"]

        class Idle(BaseException):
            pass

        def pause(seconds):
            if seconds == PAUSES[WAITING]:
                window.deliver()
            elif seconds == PAUSES[IDLE]:
                raise Idle

        with pytest.raises(Idle):
            main(arguments, open_ledger=opened, installation=window.host, sleep=pause, restore_marker=marker)
        results = window.results()
        assert set(results) == set(trials)
        for trial, (spec, symbol) in zip(trials, specs):
            read = read_candidate(exploration, confirmation, spec, symbol)
            assert results[trial].outcome == ("passed" if read.passed else "failed")
            assert results[trial].checks == {"gates": read.gates, "numbers": read.numbers,
                                             "preflight": read.preflight, "delisting_fallbacks": []}
            assert results[trial].payload_sha256 == read.payload_sha256
        first = window.messages("read")[0]
        shown = messages.plain_text(messages.confirmation_text("read", definition.window_id, first.payload))
        stressed = first.payload["numbers"]["G2"]["stressed_return"]
        assert f"G2 return after stressed costs  {stressed:+.2%}" in shown
        assert "A holdout result can only kill a candidate; money comes only from the forward record." in shown
        assert window.owner("close-window")[0] == 0
        assert main(arguments, open_ledger=opened, installation=window.host, restore_marker=marker) == 0
    finally:
        window.close()
