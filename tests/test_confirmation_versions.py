"""Code versions on confirmation's side (5.1 "Versions and the queue", 5.7 of the phase 9 brief): a new version takes
effect only at a campaign boundary while both locks are held, and a repair only once every recorded read the read itself
decided reproduces its terminal record, sealed payload digest included, in the sealed verifier."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import traceback

import pytest

from swarms.trading.confirmation import ATTEMPT_FAILED, DECLARED, Stopped
from swarms.trading.confirmation_records import AnotherConfirmation
from swarms.trading.confirmation_versions import NotAtBoundary, campaign_boundary, replay_problems, sealed_verifier
from swarms.trading.store import AnotherRunner, WindowNotServed
from tests.checkouts import ROOT, copy_checkout
from tests.confirmation_harness import (Host, Ledgers, WINDOW_ID, alpha, approvals_of, ended, fixture_definition,
                                        ledgers, momentum, release, session, write_snapshots)
from tests.test_confirmation import Confirmation, pick

REPLAY = [sys.executable, "-m", "swarms.trading.confirmation_replay"]
DOUBLED_RETURNS = '''

_holdout_summary = holdout_summary


def holdout_summary(exploration, confirmation, spec, symbol):
    summary = _holdout_summary(exploration, confirmation, spec, symbol)
    return summary | {"daily_returns": [value * 2 for value in summary["daily_returns"]]}
'''
POOLED_READ = '''


def read_of(candidate, exploration, confirmation):
    return read_candidate(exploration, confirmation, candidate.spec, None)
'''
FLIPPED_OUTCOME = '''

_read_candidate = read_candidate


def read_candidate(exploration, confirmation, spec, symbol):
    read = _read_candidate(exploration, confirmation, spec, symbol)
    return replace(read, passed=not read.passed)
'''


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


@contextmanager
def boundary(window, *, repair=False, definition_sha256=None):
    """The window's campaign boundary on the owner's connections, which it closes itself; leaving it returns once their
    locks are free again."""
    sessions = []

    def opened(role):
        def open_ledger():
            ledger = getattr(window.ledgers, role)("owner")
            sessions.append(session(window.ledgers, ledger))
            return ledger
        return open_ledger

    try:
        with campaign_boundary(opened("store"), opened("reads"), window_id=window.window_id, repair=repair,
                               definition_sha256=definition_sha256 or window.definition.sha256) as held:
            yield held
    finally:
        ended(window.ledgers, sessions)


def refusal(window, **options):
    with pytest.raises(NotAtBoundary) as refused:
        with boundary(window, **options):
            raise AssertionError("the boundary let a version take effect")
    return str(refused.value)


def claimed(window):
    """Whether a runner and the confirmation service could start now; each that could is let go again."""
    runner, reads = window.ledgers.store("runner"), window.ledgers.reads()
    try:
        try:
            runner.claim_runner(window_id=window.window_id, definition_sha256=window.definition.sha256)
        except AnotherRunner:
            runner_started = False
        else:
            runner_started = True
        try:
            reads.claim()
        except AnotherConfirmation:
            confirmation_started = False
        else:
            confirmation_started = True
        return runner_started, confirmation_started
    finally:
        release(window.ledgers, runner)
        release(window.ledgers, reads)


def test_a_new_version_takes_effect_only_with_an_operator_pause_in_effect_and_every_candidate_read(window):
    trials = window.hand_off(pick(1), pick(2, "fail"))
    assert "no operator pause is in effect: send /pause and wait for the running campaign to end" in refusal(window)
    window.runner.pause_window(window.window_id, "operator")
    assert refusal(window) == (f"{window.window_id} is not at a campaign boundary: candidates wait for their holdout "
                               f"read: {', '.join(trials)}")
    window.drain(window.service())
    running = window.runner.declare_loop_campaign(
        window_id=window.window_id, number=2, search_start=window.definition.search_start,
        search_end=window.definition.holdout_start, declaration={"input_sets": ["P"]}, campaign_limit=10)
    assert "campaign 2 has not ended" in refusal(window)
    window.runner.end_campaign(running, reason="workflow_failure", judge=None)
    with boundary(window) as (store, reads):
        assert claimed(window) == (False, False)
        assert store.active_pauses(window.window_id) == ["operator"] and reads.unread(window.window_id) == []
    assert claimed(window) == (True, True)


def test_a_running_runner_or_confirmation_service_or_a_database_serving_another_definition_refuses_the_boundary(
        window):
    window.runner.pause_window(window.window_id, "operator")
    runner = window.ledgers.store("runner")
    window.opened.append(runner)
    runner.claim_runner(window_id=window.window_id, definition_sha256=window.definition.sha256)
    with pytest.raises(AnotherRunner):
        with boundary(window):
            pass
    release(window.ledgers, runner)
    service = window.ledgers.reads()
    window.opened.append(service)
    service.claim()
    with pytest.raises(AnotherConfirmation):
        with boundary(window):
            pass
    release(window.ledgers, service)
    with pytest.raises(WindowNotServed):
        with boundary(window, definition_sha256="0" * 64):
            pass
    assert claimed(window) == (True, True)


def test_a_repair_takes_effect_at_a_campaign_boundary_while_its_blocked_read_and_the_queue_wait(window):
    window.hand_off(pick(1), pick(2))
    window.runner.pause_window(window.window_id, "operator")
    assert refusal(window, repair=True).endswith(f"{window.window_id} has no pending read")
    service = window.service()
    window.read.failures += [RuntimeError("the confirmation code crashed")] * 3
    assert service.step() == DECLARED and window.deliver() == 1
    assert service.step() == ATTEMPT_FAILED
    assert "is not blocked: 1 of its 3 attempts failed since its last recovery" in refusal(window, repair=True)
    assert [service.step() for _ in range(2)] == [ATTEMPT_FAILED] * 2
    assert "candidates wait for their holdout read" in refusal(window)
    with boundary(window, repair=True):
        assert claimed(window) == (False, False)


@dataclass(frozen=True)
class Recorded:
    """The fixture window's snapshots and a ledger whose reads ran for real: two with a numerical result and, between
    them, one failed on its own data."""
    exploration: object
    confirmation: object
    ledgers: Ledgers
    trials: list


@pytest.fixture(scope="module", params=["local", "postgres"])
def recorded(request, tmp_path_factory):
    """On Postgres too, since the approval digests the results as the ledger's JSON gives them back."""
    from swarms.trading.confirmation_read import read_of

    directory = tmp_path_factory.mktemp("recorded")
    exploration, confirmation = write_snapshots(directory / "data")
    definition = confirmation.manifest.definition
    with ledgers(request.param, directory) as found:
        window = Confirmation(found, definition)
        window.exploration, window.confirmation = exploration, confirmation
        window.host = Host(approvals_of(definition, exploration.manifest.definition))
        try:
            specs = [(momentum(), None), (momentum(lookback=24, horizon=24), "SYN003USDT"),
                     (momentum(240, 480), "SYN001USDT")]
            trials = window.hand_off(*({"spec": spec, "symbol": symbol, "alpha": alpha(seed)}
                                       for seed, (spec, symbol) in enumerate(specs, 1)),
                                     manifest_sha256=exploration.manifest.sha256)

            def read(candidate, exploration, confirmation):
                if candidate.symbol == "SYN003USDT":
                    raise ValueError("Missing delisting settlement and fallback mark: SYN003USDT")
                return read_of(candidate, exploration, confirmation)

            window.read = read
            with pytest.raises(Stopped, match="breaker"):
                window.drain(window.service())
            assert window.owner("fail-read", trials[1])[0] == 0
            window.drain(window.service())
        finally:
            window.close()
        yield Recorded(exploration, confirmation, found, trials)


def replayed(recorded, launch):
    reads = recorded.ledgers.reads("owner")
    try:
        return replay_problems(reads, WINDOW_ID, exploration=recorded.exploration.root,
                               confirmation=recorded.confirmation.root, launch=launch)
    finally:
        reads.close()


def test_the_sealed_verifier_reproduces_every_read_with_a_numerical_result_and_replays_no_other(recorded):
    requests, launch = [], sealed_verifier(REPLAY, cwd=ROOT)

    def recording(request):
        requests.append(request)
        return launch(request)

    assert replayed(recorded, recording) == []
    (request,) = requests
    assert set(request) == {"exploration", "exploration_sha256", "confirmation", "confirmation_sha256", "reads"}
    assert [read["trial"] for read in request["reads"]] == [recorded.trials[0], recorded.trials[2]]
    reads = recorded.ledgers.reads("owner")
    try:
        assert request["reads"] == [reads.candidate_trial(trial).payload()
                                    for trial in (recorded.trials[0], recorded.trials[2])]
        assert reads.candidate_trial(recorded.trials[2]).symbol == "SYN001USDT"
        assert [reads.result(trial).outcome for trial in recorded.trials][1] == "failed_data"
        assert all(reads.result(trial).payload_sha256 for trial in (recorded.trials[0], recorded.trials[2]))
    finally:
        reads.close()


def test_a_repair_that_changes_a_recorded_read_fails_the_sealed_replay_naming_only_its_trials(recorded, tmp_path):
    repaired = copy_checkout(tmp_path / "repaired")
    read = repaired / "swarms/trading/confirmation_read.py"
    read.write_text(read.read_text() + DOUBLED_RETURNS)
    returned, launch = [], sealed_verifier(REPLAY, cwd=repaired)

    def recording(request):
        returned.append(launch(request))
        return returned[-1]

    assert replayed(recorded, recording) == [f"the replay of {trial} did not reproduce its recorded result"
                                             for trial in (recorded.trials[0], recorded.trials[2])]
    assert all(digest is not None for digest in returned[0].values())


def test_a_repair_that_changes_only_what_the_live_read_decides_fails_the_sealed_replay(recorded, tmp_path):
    """The run and its payload stay as they were; only the outcome the read decides changes."""
    repaired = copy_checkout(tmp_path / "repaired")
    read = repaired / "swarms/trading/confirmation_read.py"
    read.write_text(read.read_text() + FLIPPED_OUTCOME)
    assert replayed(recorded, sealed_verifier(REPLAY, cwd=repaired)) == [
        f"the replay of {trial} did not reproduce its recorded result"
        for trial in (recorded.trials[0], recorded.trials[2])]


def test_a_repair_whose_read_runs_a_single_coin_candidate_pooled_fails_the_sealed_replay(recorded, tmp_path):
    """The replay runs the read function the service hands the records, on the trial the records load, so dropping the
    coin there changes the single-coin read's record and nothing else."""
    repaired = copy_checkout(tmp_path / "repaired")
    read = repaired / "swarms/trading/confirmation_read.py"
    read.write_text(read.read_text() + POOLED_READ)
    assert replayed(recorded, sealed_verifier(REPLAY, cwd=repaired)) == [
        f"the replay of {recorded.trials[2]} did not reproduce its recorded result"]


def test_a_read_the_preflight_refused_before_a_refusal_stopped_the_attempt_is_never_replayed(window):
    """Before 2026-11-07 a refused preflight ended a read as failed without running it; replaying one under a fixed
    preflight would run its strategy on the holdout for the first time."""
    from swarms.trading.confirmation_read import HoldoutRead
    from swarms.trading.confirmation_records import record_sha256

    first, refused, last = window.hand_off(pick(1), pick(2), pick(3))
    synthetic = window.read

    def read(candidate, exploration, confirmation):
        if candidate.trial_id == refused:
            return HoldoutRead(False, {}, {}, {"requested_venue": "binance", "admitted": False,
                                               "reasons": ["SYN005USDT: incomplete funding coverage"]}, (), None)
        return synthetic(candidate, exploration, confirmation)

    window.read = read
    window.drain(window.service())
    reads = window.ledgers.reads("owner")
    window.opened.append(reads)
    assert reads.result(refused).outcome == "failed"
    requested = []

    def launch(request):
        requested.extend(item["trial"] for item in request["reads"])
        return {trial: record_sha256(found.outcome, found.checks, found.payload_sha256)
                for trial in requested for found in [reads.result(trial)]}

    assert replay_problems(reads, WINDOW_ID, exploration="exploration", confirmation="confirmation",
                           launch=launch) == []
    assert requested == [first, last]


def test_a_terminal_record_digests_alike_after_the_ledgers_json_gave_its_numbers_back():
    from swarms.trading.confirmation_records import record_sha256

    checks = {"gates": {"G2": True}, "numbers": {"G2": {"stressed_return": -0.0, "trades": 12}},
              "preflight": {"coverage": 1e16, "admitted": True}, "delisting_fallbacks": ("SYN003USDT",)}
    stored = {"gates": {"G2": True}, "numbers": {"G2": {"trades": 12.0, "stressed_return": 0.0}},
              "preflight": {"admitted": True, "coverage": 10000000000000000}, "delisting_fallbacks": ["SYN003USDT"]}
    assert record_sha256("passed", checks, "a" * 64) == record_sha256("passed", stored, "a" * 64)
    assert record_sha256("passed", checks, "a" * 64) != record_sha256("failed", checks, "a" * 64)
    assert record_sha256("passed", checks, "a" * 64) != record_sha256("passed", checks, "b" * 64)
    assert record_sha256("passed", checks, "a" * 64) != record_sha256(
        "passed", checks | {"numbers": {"G2": {"stressed_return": 0.01, "trades": 12}}}, "a" * 64)


def test_the_sealed_verifier_writes_digests_only_and_a_read_that_raises_or_a_snapshot_that_differs_tells_nothing(
        recorded):
    request = {"exploration": str(recorded.exploration.root),
               "exploration_sha256": recorded.exploration.manifest.sha256,
               "confirmation": str(recorded.confirmation.root),
               "confirmation_sha256": recorded.confirmation.manifest.sha256,
               "reads": [{"trial": "crashes", "spec": {"timeframe_hours": 4, "nodes": "not a strategy"},
                          "symbol": None},
                         {"trial": "reads", "spec": momentum(), "symbol": None}]}

    def run(payload):
        return subprocess.run(REPLAY, cwd=ROOT, input=json.dumps(payload), capture_output=True, text=True)

    completed = run(request)
    assert (completed.returncode, completed.stderr) == (0, "")
    digests = json.loads(completed.stdout)["digests"]
    assert set(json.loads(completed.stdout)) == {"digests"}
    assert digests["crashes"] is None and len(digests["reads"]) == 64
    completed = run(request | {"confirmation_sha256": "0" * 64})
    assert (completed.returncode, completed.stdout, completed.stderr) == (1, "", "")


@pytest.mark.parametrize("output", [
    b"the holdout Sharpe was 0.42",
    b"\xff the holdout Sharpe was 0.42",
    json.dumps({"digests": {"t1": "a" * 64, "t2": None}, "holdout Sharpe": 0.42}).encode(),
    json.dumps({"digests": {"t1": "a" * 64, "t2": None, "holdout Sharpe 0.42": None}}).encode(),
    json.dumps({"digests": {"t1": "a" * 64}}).encode(),
    json.dumps({"digests": {"t1": "holdout Sharpe 0.42", "t2": None}}).encode(),
    json.dumps({"digests": {"t1": "A" * 64, "t2": None}}).encode(),
    json.dumps({"digests": {"t1": 0.42, "t2": None}}).encode(),
    json.dumps(["holdout Sharpe", 0.42]).encode(),
], ids=["junk", "not_utf8", "extra_key", "extra_trial", "missing_trial", "not_hex", "upper_case", "number", "list"])
def test_the_sealed_verifier_refuses_anything_but_a_digest_or_null_per_requested_read_and_repeats_none_of_it(
        output, tmp_path):
    """What the replayed confirmation code writes to the verifier's report can't reach the operator."""
    writer = tmp_path / "writer.py"
    writer.write_text(f"import sys\nsys.stdin.read()\nsys.stdout.buffer.write({output!r})\n")
    with pytest.raises(ValueError) as refused:
        sealed_verifier([sys.executable, str(writer)])({"reads": [{"trial": "t1"}, {"trial": "t2"}]})
    printed = "".join(traceback.format_exception(refused.value))
    assert str(refused.value) == "the sealed verifier wrote something other than a digest or null per requested read"
    assert "0.42" not in printed and "Sharpe" not in printed and "\\xff" not in printed


def test_the_sealed_verifier_runs_as_confirmation_without_network_ledger_socket_or_writable_snapshots():
    from swarms.trading.confirmation_versions import sealed_verifier_command

    command = sealed_verifier_command(Path("/opt/schwarma"), Path("/srv/schwarma/data/historical/binance"))
    assert command[0] == "/usr/bin/systemd-run" and command[-3:] == [
        "/opt/schwarma/.venv/bin/python", "-m", "swarms.trading.confirmation_replay"]
    properties = [command[index + 1] for index, part in enumerate(command) if part == "-p"]
    assert {"User=schwarma-confirm", "WorkingDirectory=/opt/schwarma", "PrivateNetwork=yes", "IPAddressDeny=any",
            "RestrictAddressFamilies=AF_UNIX", "TemporaryFileSystem=/run", "ProtectSystem=strict", "ProtectHome=yes",
            "PrivateTmp=yes", "PrivateIPC=yes", "NoNewPrivileges=yes",
            "ReadOnlyPaths=/srv/schwarma/data/historical/binance"} <= set(properties)
    assert not any(part.startswith(("BindPaths", "BindReadOnlyPaths", "ReadWritePaths", "EnvironmentFile"))
                   for part in properties)
    assert {"--wait", "--pipe", "--collect", "--quiet", "--slice=schwarma.slice"} <= set(command)
    environment = {command[index + 1] for index, part in enumerate(command) if part == "-E"}
    assert environment == {"PYTHONDONTWRITEBYTECODE=1", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1"}


@dataclass
class Maintenance:
    """A window's completed exploration trials and the maintenance campaigns that re-score them for repairs."""
    store: object
    span: dict
    trials: dict
    commit: str = "c" * 40

    def declared(self, code_version, *, sample=None, commit=None, seed=None):
        return self.store.declare_campaign(window_id=WINDOW_ID, kind="maintenance", **self.span, declaration={
            "candidate_code_version": code_version, "candidate_commit": commit or self.commit,
            "seed": int(code_version[:16], 16) if seed is None else seed,
            "sample": sorted(self.trials) if sample is None else sample})

    def rescored(self, campaign, trial_ids, *, sequence=1, commit=None, summary=None, spec=None, record=True):
        from swarms.trading.store import RunDeclaration

        batch = self.store.declare_batch(campaign, sequence=sequence, hypothesis={"id": "verification"}, runs=[
            RunDeclaration(spec=spec or self.trials[trial_id][0], symbol=self.trials[trial_id][1], rescore_of=trial_id)
            for trial_id in trial_ids])
        for rescore, trial_id in zip(batch.pending, trial_ids) if record else ():
            recorded = summary or self.trials[trial_id][2]
            self.store.record_summary(rescore.id, recorded | {"commit": commit or self.commit})

    def problems(self, code_version):
        from swarms.trading.confirmation_versions import rescore_problems

        return rescore_problems(self.store, WINDOW_ID, code_version, self.commit)


@pytest.fixture
def maintenance(tmp_path, definition):
    from swarms.trading.store import RunDeclaration, Store

    store = Store.local(tmp_path / "ledger.sqlite3")
    try:
        store.bind_window(WINDOW_ID, definition.sha256)
        span = {"search_start": definition.search_start, "search_end": definition.holdout_start}
        explored = store.declare_campaign(window_id=WINDOW_ID, kind="exploration", **span,
                                          declaration={"code_version": "c" * 64, "input_sets": ["P"]})
        runs = [({"variation": 1}, None), ({"variation": 2}, "SYN003USDT"), ({"variation": 3}, None)]
        batch = store.declare_batch(explored, sequence=1, hypothesis={"id": "h1"},
                                    runs=[RunDeclaration(spec=spec, symbol=symbol) for spec, symbol in runs])
        trials = {}
        for seed, (trial, (spec, symbol)) in enumerate(zip(batch.pending, runs), 1):
            summary = {"daily_returns": [0.001 * seed], "flags": [], "wall_seconds": 1.0, "commit": "a" * 40}
            store.record_summary(trial.id, summary)
            trials[trial.id] = (spec, symbol, {"daily_returns": [0.001 * seed], "flags": []})
        yield Maintenance(store, span, trials)
    finally:
        store.close()


def test_a_repair_needs_its_maintenance_campaign_to_have_rescored_exactly_its_sample_under_the_candidates_code(
        maintenance):
    first, second, third = sorted(maintenance.trials)
    passing = maintenance.declared("1" * 64)
    maintenance.rescored(passing, [first, second, third])
    assert maintenance.problems("1" * 64) == []
    assert maintenance.problems("9" * 64) == [
        f"no maintenance campaign of {WINDOW_ID} re-scored a sample under {'9' * 64}: run scripts/code_version.py "
        "check on the repair first"]
    omitted = maintenance.declared("2" * 64)
    maintenance.rescored(omitted, [first, third])
    assert maintenance.problems("2" * 64) == [f"no re-score of {second}"]
    duplicated = maintenance.declared("3" * 64)
    maintenance.rescored(duplicated, [first, second, third])
    maintenance.rescored(duplicated, [second], sequence=2)
    assert maintenance.problems("3" * 64) == [f"2 re-scores of {second}"]
    beyond = maintenance.declared("4" * 64, sample=[first, second])
    maintenance.rescored(beyond, [first, second, third])
    assert maintenance.problems("4" * 64) == [f"the re-score of {third} re-scores no sampled trial"]


@pytest.mark.parametrize("misattributed,reason", [
    (lambda maintenance, code_version, trials: maintenance.rescored(
        maintenance.declared(code_version), trials, commit="d" * 40),
     "the re-score of {trial} ran at commit " + "d" * 40 + ", not the candidate's " + "c" * 40),
    (lambda maintenance, code_version, trials: maintenance.rescored(
        maintenance.declared(code_version), trials, spec={"variation": 99}),
     "the re-score of {trial} replays another spec or coin than its trial"),
    (lambda maintenance, code_version, trials: maintenance.rescored(
        maintenance.declared(code_version), trials, summary={"daily_returns": [0.5], "flags": []}),
     "the re-score of {trial} differs from its recorded research payload"),
    (lambda maintenance, code_version, trials: maintenance.rescored(
        maintenance.declared(code_version), trials, record=False),
     "the re-score of {trial} is pending"),
], ids=["another_commit", "another_spec", "another_payload", "pending"])
def test_a_maintenance_campaign_whose_rescores_ran_other_code_or_other_trials_or_differ_proves_no_repair(
        maintenance, misattributed, reason):
    trials = sorted(maintenance.trials)
    misattributed(maintenance, "5" * 64, trials)
    assert maintenance.problems("5" * 64) == [reason.format(trial=trial) for trial in trials]


@pytest.mark.parametrize("declared,reason", [
    ({"commit": "d" * 40}, "re-scored commit " + "d" * 40 + ", not the candidate's " + "c" * 40),
    ({"seed": 7}, "its seed is not the one the candidate's code version gives"),
    ({"sample": []}, "it declares no sample"),
], ids=["another_candidate", "another_seed", "no_sample"])
def test_a_maintenance_campaign_declared_for_another_candidate_proves_no_repair(maintenance, declared, reason):
    campaign = maintenance.declared("6" * 64, **declared)
    maintenance.rescored(campaign, sorted(maintenance.trials))
    assert any(reason in problem for problem in maintenance.problems("6" * 64))


def test_two_maintenance_campaigns_for_one_candidate_prove_no_repair(maintenance):
    for _ in range(2):
        maintenance.rescored(maintenance.declared("8" * 64), sorted(maintenance.trials))
    assert maintenance.problems("8" * 64) == [
        f"2 maintenance campaigns of {WINDOW_ID} re-scored a sample under {'8' * 64}"]


def test_the_sealed_verifier_keeps_every_isolation_setting_of_the_confirmation_unit_but_its_ledger_socket():
    """So the two can't drift: what the unit gives the service that reads the holdout, a private empty /dev/shm
    included, the verifier that replays it gets too, except the ledger's socket."""
    from swarms.trading.confirmation_versions import sealed_verifier_command
    from tests.test_confirmation_isolation import unit

    storage = Path("/srv/schwarma/data/historical/binance")
    command = sealed_verifier_command(Path("/opt/schwarma"), storage)
    properties = {}
    for index, part in enumerate(command[:-3]):
        if part == "-p":
            key, _, value = command[index + 1].partition("=")
            properties.setdefault(key, []).append(value)
    environment = {command[index + 1] for index, part in enumerate(command) if part == "-E"}
    service = unit("schwarma-confirm.service")["Service"]
    lifecycle = {"Type", "ExecStart", "Restart", "RestartSec", "RestartPreventExitStatus", "OOMScoreAdjust", "Slice"}
    for key, values in service.items():
        if key not in lifecycle | {"BindReadOnlyPaths", "ReadOnlyPaths", "Environment", "WorkingDirectory"}:
            assert set(values) <= set(properties.get(key, ())), key
    assert "/dev/shm:mode=1777" in properties["TemporaryFileSystem"]
    assert "BindReadOnlyPaths" not in properties and "--slice=schwarma.slice" in command
    assert all(any(Path(path).is_relative_to(root) for root in properties["ReadOnlyPaths"])
               for path in " ".join(service["ReadOnlyPaths"]).split())
    assert set(" ".join(service["Environment"]).split()) <= environment
    assert properties["WorkingDirectory"] == service["WorkingDirectory"]
