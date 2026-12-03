from datetime import date, datetime, timezone
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from swarms.trading.store import (JOURNAL_POLL_SECONDS, MESSAGE_KEYS, AnotherRunner, Caller, CallStep,
                                  CampaignLimitReached, CandidateRecord, Handoff, OperatorMessage, RunDeclaration,
                                  Store, TrialCapReached, Verdict, WindowNotServed, trials_sha256)
from tests.journal_bot import journal_bot
from tests.postgres_ledgers import postgres_ledger, server_url, supabase_ledger
from tests.test_ledger_roles import CONFIRMATION_OUTBOX, LOOP_TABLES, READ_TABLES, SEAM_TABLES, START_TABLES

ROOT = Path(__file__).resolve().parents[1]
SEARCH_START = datetime(2020, 1, 1, tzinfo=timezone.utc)
HOLDOUT_START = datetime(2025, 10, 1, tzinfo=timezone.utc)
HYPOTHESIS = {"mechanism": "funding extremes revert", "expected": "fade crowded funding",
              "disproof": "no reversal after extremes"}
DEFINITION = "7" * 64
LEGACY_RUNS = [
    {"id": "9b9e8368-4929-461f-87a5-7a40a623a83d", "timestamp": "2026-03-20T10:50:59.680717+00:00",
     "symbol": "ETH/USDT", "timeframe": "1h", "error": None,
     "strategy_spec": {"strategy_type": "momentum", "lookback": 20, "threshold": 0.02},
     "params": {"lookback": 20, "threshold": 0.02}},
    {"id": "4c1f0b5e-0a4f-4a53-9d4b-2f8c39a1d7e2", "timestamp": "2026-06-13T11:22:29.400334+00:00",
     "symbol": "TIA/USDT", "timeframe": "4h", "error": "Unknown strategy_type: volatility_breakout",
     "strategy_spec": {"strategy_type": "volatility_breakout", "lookback": 14, "threshold": 1.5},
     "params": {"lookback": 14, "threshold": 1.5}},
    {"id": "e2d5a3c4-7b1e-4f0a-8c6d-5a9b3e2f1d40", "timestamp": "2026-10-06T15:10:36.201643+00:00",
     "symbol": "JUP/USDT", "timeframe": "15m", "error": None,
     "strategy_spec": {"strategy_type": "breakout", "lookback": 48, "threshold": 0.01, "horizon": 12,
                       "campaign_id": "binance-20261006-seed42", "data_cutoff": "2026-10-06T00:00:00+00:00",
                       "dataset_sha256": "0" * 64},
     "params": {"lookback": 48, "threshold": 0.01, "horizon": 12}},
]
CRASHING_RUNNER = """
import os, sys
from swarms.trading.store import RunDeclaration, Store
kind, location, campaign_id = sys.argv[1:]
store = Store.local(location) if kind == "local" else Store.postgres(location)
batch = store.declare_batch(campaign_id, sequence=1, hypothesis={"mechanism": "crash"},
                            runs=[RunDeclaration(spec={"variation": number}) for number in range(5)])
store.record_summary(batch.pending[0].id, {"dsr": 0.2})
store.record_failure(batch.pending[1].id, "workflow failure")
os._exit(9)
"""


@pytest.fixture(params=["local", "postgres"])
def backend(request, tmp_path):
    if request.param == "local":
        yield "local", str(tmp_path / "ledger.sqlite3")
        return
    with postgres_ledger(server_url()) as ledger:
        yield "postgres", ledger.runner


@pytest.fixture
def open_bot(backend):
    """Opens the bot's connection: on Postgres the bot role, which alone records deliveries."""
    kind, location = backend
    if kind == "local":
        return lambda: Store.local(location)
    from psycopg.conninfo import make_conninfo

    return lambda: Store.postgres(make_conninfo(location, user="schwarma_bot"))


@pytest.fixture
def open_store(backend, open_bot):
    """Opens the runner's connection, whose journal waits a bot that delivers every waiting line answers, unless the
    test gives it a sleep of its own."""
    opened = []

    def connect(sleep=None):
        kind, location = backend
        sleep = sleep or journal_bot(open_bot)
        store = Store.local(location, sleep=sleep) if kind == "local" else Store.postgres(location, sleep=sleep)
        opened.append(store)
        return store

    yield connect
    for store in opened:
        store.close()


@pytest.fixture
def operator_store(backend):
    """The operator's connection: on Postgres the owner role, which alone records proposal dispositions."""
    kind, location = backend
    if kind == "local":
        store = Store.local(location)
    else:
        from psycopg.conninfo import make_conninfo

        store = Store.postgres(make_conninfo(location, user="schwarma_owner"))
    yield store
    store.close()


@pytest.fixture
def bot_store(open_bot):
    store = open_bot()
    yield store
    store.close()


def campaign(store, kind="exploration", window_id="window-1", start=SEARCH_START, end=HOLDOUT_START):
    return store.declare_campaign(window_id=window_id, kind=kind, search_start=start, search_end=end,
                                  declaration={"input_set": "prices", "timeframes": [1, 4, 24]})


def runs(count, **fields):
    return [RunDeclaration(spec={"variation": number}, **fields) for number in range(count)]


def test_declared_batch_counts_every_variation_before_any_result(open_store):
    store = open_store()
    exploration = campaign(store)
    batch = store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(6))
    assert [trial.spec for trial in batch.pending] == [{"variation": number} for number in range(6)]
    assert store.trial_count(exploration) == 6


def test_ordinary_count_adds_legacy_runs_other_campaigns_and_literature_trials(open_store):
    store = open_store()
    assert store.backfill_legacy(LEGACY_RUNS) == 3
    first, second, literature = campaign(store), campaign(store), campaign(store, kind="literature")
    store.declare_batch(first, sequence=1, hypothesis=HYPOTHESIS, runs=runs(6))
    store.declare_batch(second, sequence=1, hypothesis=HYPOTHESIS, runs=runs(3, symbol="BTCUSDT") + runs(2))
    store.declare_batch(literature, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))
    assert store.trial_count(first) == store.trial_count(second) == 3 + 6 + 5 + 5


def test_ordinary_count_skips_trials_whose_data_ends_before_the_search_period(open_store):
    store = open_store()
    store.backfill_legacy(LEGACY_RUNS)
    store.declare_batch(campaign(store), sequence=1, hypothesis=HYPOTHESIS, runs=runs(6))
    recent = campaign(store, start=datetime(2026, 7, 1, tzinfo=timezone.utc),
                      end=datetime(2027, 7, 1, tzinfo=timezone.utc))
    after_cutoff = campaign(store, start=datetime(2026, 10, 6, 6, tzinfo=timezone.utc),
                            end=datetime(2027, 10, 1, tzinfo=timezone.utc))
    assert store.trial_count(recent) == 1
    assert store.trial_count(after_cutoff) == 0


def test_ordinary_count_needs_a_strict_overlap_at_both_ends_of_the_search_period(open_store):
    store = open_store()
    earlier = campaign(store)
    adjacent = campaign(store, start=HOLDOUT_START, end=datetime(2026, 10, 1, tzinfo=timezone.utc))
    later = campaign(store, start=datetime(2026, 7, 1, tzinfo=timezone.utc), end=datetime(2027, 7, 1, tzinfo=timezone.utc))
    store.declare_batch(earlier, sequence=1, hypothesis=HYPOTHESIS, runs=runs(6))
    store.declare_batch(adjacent, sequence=1, hypothesis=HYPOTHESIS, runs=runs(3))
    store.declare_batch(later, sequence=1, hypothesis=HYPOTHESIS, runs=runs(2))
    assert store.trial_count(earlier) == 6
    assert store.trial_count(adjacent) == 3 + 2
    assert store.trial_count(later) == 2 + 3


def test_overlap_compares_instants_even_when_declared_with_another_utc_offset(open_store):
    from datetime import timedelta

    store = open_store()
    earlier = campaign(store)
    store.declare_batch(earlier, sequence=1, hypothesis=HYPOTHESIS, runs=runs(4))
    prague = timezone(timedelta(hours=1))
    overlapping = campaign(store, start=datetime(2025, 10, 1, 0, 30, tzinfo=prague),
                           end=datetime(2026, 10, 1, tzinfo=timezone.utc))
    assert store.trial_count(overlapping) == 4


def test_literature_family_counts_its_window_declarations_and_grows_with_failures_and_repeats(open_store):
    store = open_store()
    store.backfill_legacy(LEGACY_RUNS)
    exploration = campaign(store)
    store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(6))
    papers, later_papers = campaign(store, kind="literature"), campaign(store, kind="literature")
    first = store.declare_batch(papers, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))
    store.declare_batch(later_papers, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))
    next_window = campaign(store, kind="literature", window_id="window-2",
                           end=datetime(2026, 10, 1, tzinfo=timezone.utc))
    store.declare_batch(next_window, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))
    assert store.trial_count(papers) == store.trial_count(later_papers) == 2 * 5
    store.record_failure(first.pending[0].id, "archive download failed")
    store.declare_batch(papers, sequence=2, hypothesis=HYPOTHESIS, runs=runs(1))
    assert store.trial_count(papers) == 2 * 5 + 1
    assert store.trial_count(next_window) == 5
    assert store.trial_count(exploration) == 3 + 6 + (2 * 5 + 1) + 5


def test_failed_and_repeated_runs_stay_counted_and_resume_skips_finished_batches(open_store):
    store = open_store()
    exploration = campaign(store)
    failed = store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))
    for trial in failed.pending:
        store.record_failure(trial.id, "data accessor failed")
    repeated = store.declare_batch(exploration, sequence=2, hypothesis=HYPOTHESIS, runs=runs(5))
    assert store.trial_count(exploration) == 10
    assert store.pending_batch(exploration) == repeated
    for trial in repeated.pending:
        store.record_summary(trial.id, {"dsr": 0.41, "annual_sharpe": 0.9})
    assert store.pending_batch(exploration) is None
    assert store.trial_count(exploration) == 10


def test_resume_reads_the_earliest_batch_with_unfinished_trials(open_store):
    store = open_store()
    exploration = campaign(store)
    first = store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(2))
    second = store.declare_batch(exploration, sequence=2, hypothesis=HYPOTHESIS, runs=runs(2))
    assert store.pending_batch(exploration) == first
    store.record_summary(first.pending[1].id, {"dsr": 0.2})
    assert store.pending_batch(exploration).pending == first.pending[:1]
    store.record_failure(first.pending[0].id, "engine raised")
    assert store.pending_batch(exploration) == second


def test_code_fix_rescores_count_in_the_family_of_the_trial_they_rescore(open_store):
    store = open_store()
    store.backfill_legacy(LEGACY_RUNS)
    exploration, papers = campaign(store), campaign(store, kind="literature")
    next_window = campaign(store, kind="literature", window_id="window-2",
                           end=datetime(2026, 10, 1, tzinfo=timezone.utc))
    explored = store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(2))
    published = store.declare_batch(papers, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))
    store.declare_batch(exploration, sequence=2, hypothesis=HYPOTHESIS, runs=[
        RunDeclaration(spec={"variation": 0}, rescore_of=explored.pending[0].id),
        RunDeclaration(spec=LEGACY_RUNS[2]["strategy_spec"], symbol="JUPUSDT", rescore_of=LEGACY_RUNS[2]["id"])])
    store.declare_batch(papers, sequence=2, hypothesis=HYPOTHESIS, runs=[
        RunDeclaration(spec={"variation": 0}, rescore_of=published.pending[0].id)])
    assert store.trial_count(exploration) == 3 + 2 + 2 + (5 + 1)
    assert store.trial_count(papers) == 5 + 1
    for target, original in ((papers, explored.pending[1].id), (papers, LEGACY_RUNS[0]["id"]),
                             (exploration, published.pending[1].id), (next_window, published.pending[1].id)):
        with pytest.raises(ValueError, match="family"):
            store.declare_batch(target, sequence=3, hypothesis=HYPOTHESIS,
                                runs=[RunDeclaration(spec={"variation": 1}, rescore_of=original)])
    assert (store.trial_count(exploration), store.trial_count(papers), store.trial_count(next_window)) == (13, 6, 0)


def test_declared_batch_survives_a_crash_and_resumes_without_duplicate_trials(backend, open_store):
    store = open_store()
    exploration = campaign(store)
    crashed = subprocess.run([sys.executable, "-c", CRASHING_RUNNER, *backend, exploration],
                             cwd=ROOT, capture_output=True, text=True)
    assert crashed.returncode == 9, crashed.stderr
    resumed = open_store()
    batch = resumed.pending_batch(exploration)
    assert batch.sequence == 1
    assert [trial.spec for trial in batch.pending] == [{"variation": number} for number in (2, 3, 4)]
    assert resumed.trial_count(exploration) == 5
    with pytest.raises(ValueError):
        resumed.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))
    for trial in batch.pending:
        resumed.record_summary(trial.id, {"dsr": 0.3})
    assert resumed.pending_batch(exploration) is None
    assert resumed.trial_count(exploration) == 5


def test_a_declaration_that_fails_partway_leaves_no_batch_or_trials(open_store):
    store = open_store()
    exploration = campaign(store)
    with pytest.raises(ValueError, match="Unknown trial"):
        store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS,
                            runs=runs(4) + [RunDeclaration(spec={"variation": 4}, rescore_of="never-declared")])
    assert store.pending_batch(exploration) is None
    assert store.trial_count(exploration) == 0
    assert len(store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5)).pending) == 5
    assert store.trial_count(exploration) == 5


def test_outcomes_need_a_declared_trial_and_are_recorded_once(open_store):
    store = open_store()
    exploration = campaign(store)
    trial = store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(1)).pending[0]
    with pytest.raises(ValueError):
        store.record_summary("never-declared", {"dsr": 0.9})
    with pytest.raises(ValueError):
        store.record_summary(trial.id, {"dsr": float("nan")})
    assert store.pending_batch(exploration).pending == (trial,)
    store.record_failure(trial.id, "engine raised")
    with pytest.raises(ValueError):
        store.record_summary(trial.id, {"dsr": 0.9})
    with pytest.raises(ValueError):
        store.record_failure(trial.id, "engine raised again")
    assert store.pending_batch(exploration) is None
    assert store.trial_count(exploration) == 1


def completed_exploration(store, window_id="window-1", count=3, declaration=None):
    exploration = store.declare_campaign(window_id=window_id, kind="exploration", search_start=SEARCH_START,
                                         search_end=HOLDOUT_START, declaration=declaration or {"input_sets": ["P"]})
    batch = store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(count))
    for trial in batch.pending:
        store.record_summary(trial.id, {"daily_returns": [0.01, -0.02]})
    return exploration, batch


def rescores(trials):
    return [RunDeclaration(spec=trial.spec, symbol=trial.symbol, rescore_of=trial.id) for trial in trials]


def test_maintenance_rescores_count_toward_the_trial_count_but_not_the_trial_cap(open_store):
    store = open_store()
    store.backfill_legacy(LEGACY_RUNS)
    exploration, batch = completed_exploration(store)
    dry_run, _ = completed_exploration(store, count=2, declaration={"purpose": "phase 7 dry run"})
    completed_exploration(store, window_id="window-2", count=4)
    maintenance = campaign(store, kind="maintenance")
    store.declare_batch(maintenance, sequence=1, hypothesis=HYPOTHESIS, runs=rescores(batch.pending))
    assert store.trial_count(exploration) == store.trial_count(maintenance) == 3 + 3 + 2 + 4 + 3
    assert store.cap_trial_count("window-1") == 3
    assert store.cap_trial_count("window-2") == 4
    assert store.cap_trial_count("window-3") == 0


def test_a_maintenance_campaign_only_rescores_completed_exploration_trials_of_its_window(open_store):
    store = open_store()
    store.backfill_legacy(LEGACY_RUNS)
    exploration, batch = completed_exploration(store)
    unfinished = store.declare_batch(exploration, sequence=2, hypothesis=HYPOTHESIS, runs=runs(2)).pending
    store.record_failure(unfinished[0].id, "engine raised")
    _, elsewhere = completed_exploration(store, window_id="window-2", count=1)
    maintenance = campaign(store, kind="maintenance")
    earlier = campaign(store, kind="maintenance")
    rescored = store.declare_batch(earlier, sequence=1, hypothesis=HYPOTHESIS, runs=rescores(batch.pending[:1])).pending
    store.record_summary(rescored[0].id, {"daily_returns": [0.01, -0.02]})
    for refused in ([RunDeclaration(spec={"variation": 0})], rescores(unfinished[:1]), rescores(unfinished[1:]),
                    rescores(elsewhere.pending), rescores(rescored),
                    [RunDeclaration(spec=LEGACY_RUNS[0]["strategy_spec"], rescore_of=LEGACY_RUNS[0]["id"])]):
        with pytest.raises(ValueError, match="maintenance campaign only re-scores"):
            store.declare_batch(maintenance, sequence=1, hypothesis=HYPOTHESIS, runs=rescores(batch.pending) + refused)
    assert store.campaign_trials(maintenance) == []
    assert len(store.declare_batch(maintenance, sequence=1, hypothesis=HYPOTHESIS, runs=rescores(batch.pending)).pending) == 3


def test_the_ledger_reads_back_a_windows_campaigns_and_its_trials_with_their_outcomes(open_store):
    store = open_store()
    exploration, batch = completed_exploration(store)
    unfinished = store.declare_batch(exploration, sequence=2, hypothesis=HYPOTHESIS, runs=runs(2, symbol="BTCUSDT")).pending
    store.record_failure(unfinished[0].id, "engine raised")
    completed_exploration(store, window_id="window-2")
    campaigns = store.campaigns("window-1")
    assert [(found.id, found.kind, found.search_start, found.search_end, found.declaration) for found in campaigns] == [
        (exploration, "exploration", SEARCH_START, HOLDOUT_START, {"input_sets": ["P"]})]
    assert campaigns[0].search_start.utcoffset().total_seconds() == 0
    assert store.completed_trial_ids([exploration]) == sorted(trial.id for trial in batch.pending)
    trials = store.campaign_trials(exploration)
    assert [(trial.id, trial.campaign_id, trial.spec, trial.symbol, trial.status) for trial in trials] == [
        (trial.id, exploration, trial.spec, trial.symbol, status)
        for trial, status in zip(batch.pending + unfinished, ["completed"] * 3 + ["failed", None])]
    assert trials[0].summary == {"daily_returns": [0.01, -0.02]} and trials[3].summary == {"error": "engine raised"}
    assert store.trial_records([unfinished[1].id, batch.pending[0].id]) == [trials[4], trials[0]]
    with pytest.raises(ValueError, match="Unknown trials"):
        store.trial_records(["never-declared"])
    with pytest.raises(ValueError, match="Unknown campaign"):
        store.campaign_trials("never-declared")


def test_the_local_store_counts_a_windows_used_forward_slots(tmp_path):
    import sqlite3

    store = Store.local(tmp_path / "ledger.sqlite3")
    try:
        _, batch = completed_exploration(store)
        with sqlite3.connect(tmp_path / "ledger.sqlite3") as connection:
            for position, (trial, window_id) in enumerate(zip(batch.pending, ["window-1", "window-1", "window-2"]), 1):
                connection.execute("insert into forward_slots (trial_id, window_id, position, admitted_at) values (?, ?, ?, ?)",
                                   (trial.id, window_id, position, "2026-10-21T00:00:00.000000+00:00"))
        assert [store.forward_slots_used(window_id) for window_id in ("window-1", "window-2", "window-3")] == [2, 1, 0]
    finally:
        store.close()


def test_a_repeated_legacy_backfill_is_rejected_whole(open_store):
    store = open_store()
    exploration = campaign(store)
    assert store.backfill_legacy(LEGACY_RUNS[:1]) == 1
    with pytest.raises(ValueError):
        store.backfill_legacy(LEGACY_RUNS[1:] + LEGACY_RUNS[:1])
    assert store.trial_count(exploration) == 1
    assert store.backfill_legacy(LEGACY_RUNS[1:]) == 2
    assert store.trial_count(exploration) == 3


@pytest.mark.parametrize("invalid_request", [
    lambda store, exploration: campaign(store, start=datetime(2020, 1, 1)),
    lambda store, exploration: campaign(store, start=HOLDOUT_START, end=SEARCH_START),
    lambda store, exploration: campaign(store, kind="holdout"),
    lambda store, exploration: store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=[]),
    lambda store, exploration: store.declare_batch(exploration, sequence=0, hypothesis=HYPOTHESIS, runs=runs(5)),
    lambda store, exploration: store.declare_batch(exploration, sequence=True, hypothesis=HYPOTHESIS, runs=runs(5)),
    lambda store, exploration: store.declare_batch(exploration, sequence=1, hypothesis="fade funding", runs=runs(5)),
    lambda store, exploration: store.declare_batch("never-declared", sequence=1, hypothesis=HYPOTHESIS, runs=runs(5)),
    lambda store, exploration: store.backfill_legacy([LEGACY_RUNS[0] | {"timestamp": "2026-03-20T10:50:59"}]),
    lambda store, exploration: store.trial_count("never-declared"),
    lambda store, exploration: store.pending_batch("never-declared"),
], ids=["naive-time", "reversed-period", "unknown-kind", "no-runs", "zero-sequence", "boolean-sequence",
        "text-hypothesis", "unknown-campaign", "naive-legacy-time", "count-unknown-campaign",
        "resume-unknown-campaign"])
def test_invalid_requests_are_refused_without_writing(open_store, invalid_request):
    store = open_store()
    exploration = campaign(store)
    with pytest.raises(ValueError):
        invalid_request(store, exploration)
    assert store.pending_batch(exploration) is None
    assert store.trial_count(exploration) == 0


@pytest.fixture
def supabase_url():
    with supabase_ledger(server_url(), LEGACY_RUNS) as database:
        yield database


def test_supabase_backfill_copies_every_legacy_run_once_and_the_runs_table_stays_frozen(supabase_url):
    import psycopg
    from scripts.backfill_legacy_trials import backfill

    assert backfill(supabase_url) == len(LEGACY_RUNS)
    with pytest.raises(ValueError):
        backfill(supabase_url)
    store = Store.postgres(supabase_url)
    try:
        assert store.trial_count(campaign(store)) == len(LEGACY_RUNS)
    finally:
        store.close()
    with psycopg.connect(supabase_url, autocommit=True) as connection:
        for statement in ('insert into runs (id, "timestamp") values (gen_random_uuid(), now())',
                          "update runs set symbol = 'BTC/USDT'", "delete from runs", "truncate runs"):
            with pytest.raises(psycopg.errors.RaiseException):
                connection.execute(statement)
        assert connection.execute("select count(*) from runs").fetchone()[0] == len(LEGACY_RUNS)
        protected = {name for name, secured in connection.execute(
            "select relname, relrowsecurity from pg_class where relnamespace = current_schema()::regnamespace "
            "and relkind = 'r'") if secured}
    assert protected == {"campaigns", "batches", "trials", "run_summaries", "holdout_reads", "forward_slots",
                         *LOOP_TABLES, *SEAM_TABLES, *START_TABLES, "database_windows", *READ_TABLES,
                         *CONFIRMATION_OUTBOX, "outside_results"}


CODE_VERSION, MANIFEST, ROLES_DIGEST = "c" * 64, "a" * 64, "b" * 64
ALPHA = {"2025-09-28": 0.0012, "2025-09-29": -0.0004, "2025-09-30": 0.00031}


def loop_campaign(store, number=1, window_id="window-1", campaign_limit=10):
    return store.declare_loop_campaign(window_id=window_id, number=number, search_start=SEARCH_START,
                                       search_end=HOLDOUT_START, declaration={"input_sets": ["P"]},
                                       campaign_limit=campaign_limit)


def executed_batch(store, campaign_id, sequence=1, count=5, failed=0):
    batch = store.declare_batch(campaign_id, sequence=sequence, hypothesis={"id": "h1"} | HYPOTHESIS, runs=runs(count))
    for number, trial in enumerate(batch.pending):
        if number < failed:
            store.record_failure(trial.id, "engine raised")
        else:
            store.record_summary(trial.id, {"daily_returns": [0.01 * number, -0.02]})
    return batch


def handoff(trial_id, hypothesis_id="h1", dsr=0.93, alpha=ALPHA):
    return Handoff(trial_id=trial_id, hypothesis_id=hypothesis_id, code_version=CODE_VERSION, manifest_sha256=MANIFEST,
                   roles_sha256=ROLES_DIGEST, exposures={"B": 0.25, "M_LS": -0.5}, alpha=alpha, dsr=dsr, pbo=0.1)


def no_verdict(count):
    raise AssertionError("a campaign without trials has no verdict")


def call_step(name="drafting", batch_sequence=0, campaign_number=1, window_id="window-1"):
    return CallStep(window_id=window_id, campaign_number=campaign_number, batch_sequence=batch_sequence, name=name)


def caller(role="openai.drafter"):
    return Caller(role=role, model="gpt-6-astra", knowledge_cutoff=date(2026, 4, 30), code_version=CODE_VERSION,
                  roles_sha256=ROLES_DIGEST)


def begin(store, step=None, role="openai.drafter", prompt_bytes=1200):
    return store.begin_call(step or call_step(), caller(role), prompt_sha256="1" * 64, schema_sha256="2" * 64,
                            prompt_bytes=prompt_bytes, output_bound=65536)


def answered_review(store, batch_sequence=1):
    attempt = begin(store, call_step("review", batch_sequence), role="openai.reporter")
    store.end_call(attempt.id, outcome="answered", response='{"review": "flat"}', answer={"review": "flat"}, tokens=40)
    return attempt


def test_one_runner_holds_a_ledger_at_a_time_and_a_second_cannot_start_until_it_is_gone(open_store, operator_store):
    first, second = open_store(), open_store()
    operator_store.bind_window("window-1", DEFINITION)
    first.claim_runner(window_id="window-1", definition_sha256=DEFINITION)
    with pytest.raises(AnotherRunner):
        second.claim_runner(window_id="window-1", definition_sha256=DEFINITION)
    first.close()
    deadline = time.monotonic() + 10
    while True:
        try:
            second.claim_runner(window_id="window-1", definition_sha256=DEFINITION)
            break
        except AnotherRunner:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def test_loop_campaigns_are_numbered_after_the_windows_earlier_cap_campaigns_and_only_those_with_a_batch_count(
        open_store):
    store = open_store()
    completed_exploration(store, declaration={"purpose": "phase 7 dry run"})
    completed_exploration(store, window_id="window-2")
    campaign(store, kind="maintenance")
    plain = campaign(store)
    for number in (1, 3):
        with pytest.raises(ValueError, match="number"):
            loop_campaign(store, number, campaign_limit=2)
    second = loop_campaign(store, 2, campaign_limit=2)
    third = loop_campaign(store, 3, campaign_limit=2)
    assert store.counted_campaigns("window-1") == 0
    executed_batch(store, second)
    executed_batch(store, third)
    assert store.counted_campaigns("window-1") == 2
    with pytest.raises(CampaignLimitReached):
        loop_campaign(store, 4, campaign_limit=2)
    assert [(found.id, found.declaration.get("number")) for found in store.cap_campaigns("window-1")] == [
        (plain, None), (second, 2), (third, 3)]
    assert loop_campaign(store, 1, window_id="window-3") in [found.id for found in store.cap_campaigns("window-3")]


def test_a_batch_reserves_its_trials_against_the_window_cap_and_one_that_does_not_fit_writes_nothing(open_store):
    store = open_store()
    completed_exploration(store, count=4, declaration={"purpose": "phase 7 dry run"})
    first = loop_campaign(store)
    store.declare_batch(first, sequence=1, hypothesis=HYPOTHESIS, runs=runs(8), trial_cap=12)
    with pytest.raises(TrialCapReached):
        store.declare_batch(first, sequence=2, hypothesis=HYPOTHESIS, runs=runs(5), trial_cap=12)
    assert (store.cap_trial_count("window-1"), len(store.batches(first))) == (8, 1)
    store.declare_batch(first, sequence=2, hypothesis=HYPOTHESIS, runs=runs(4), trial_cap=12)
    assert store.cap_trial_count("window-1") == 12
    dry_run = store.campaigns("window-1")[0].id
    with pytest.raises(ValueError, match="trial cap"):
        store.declare_batch(dry_run, sequence=2, hypothesis=HYPOTHESIS, runs=runs(1), trial_cap=12)


def test_concurrent_batch_declarations_reserve_the_last_cap_trials_only_once(backend, open_store):
    store = open_store()
    first, second = loop_campaign(store, 1), loop_campaign(store, 2)
    store.declare_batch(first, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5), trial_cap=12)
    outcomes, blocked = {}, []

    def declare(campaign_id, name, opened=None):
        kind, location = backend
        racing = opened or (Store.local(location) if kind == "local" else Store.postgres(location))
        try:
            racing.declare_batch(campaign_id, sequence=2 if campaign_id == first else 1, hypothesis=HYPOTHESIS,
                                 runs=runs(5), trial_cap=12)
            outcomes[name] = "declared"
        except TrialCapReached:
            outcomes[name] = "refused"
        finally:
            if opened is None:
                racing.close()

    leader = open_store()
    counting = leader._database.execute

    def paused_after_counting(sql, parameters=()):
        found = counting(sql, parameters)
        if sql.startswith("select count(*) from trials") and not blocked:
            follower = threading.Thread(target=declare, args=(second, "follower"))
            follower.start()
            time.sleep(0.5)
            blocked.append(follower.is_alive())
            leader.follower = follower
        return found

    leader._database.execute = paused_after_counting
    declare(first, "leader", opened=leader)
    leader.follower.join(timeout=30)
    assert blocked == [True]
    assert outcomes == {"leader": "declared", "follower": "refused"}
    assert store.cap_trial_count("window-1") == 10


def test_ending_a_campaign_freezes_its_trial_count_and_the_store_rejects_later_declarations_for_it(open_store):
    store = open_store()
    store.backfill_legacy(LEGACY_RUNS)
    first = loop_campaign(store, 1)
    executed_batch(store, first, failed=5)
    ended = store.end_campaign(first, reason="workflow_failure",
                               judge=lambda count: Verdict(record={"trial_count": count}))
    assert (ended.reason, ended.trials, ended.trial_count, ended.verdict) == (
        "workflow_failure", 5, 3 + 5, {"trial_count": 8})
    second = loop_campaign(store, 2)
    store.declare_batch(second, sequence=1, hypothesis=HYPOTHESIS, runs=runs(6))
    assert (store.trial_count(first), store.trial_count(second)) == (8, 3 + 5 + 6)
    with pytest.raises(ValueError, match="ended"):
        store.declare_batch(first, sequence=2, hypothesis=HYPOTHESIS, runs=runs(5))
    with pytest.raises(ValueError, match="ended"):
        store.end_campaign(first, reason="budget", judge=lambda count: Verdict(record={}))
    assert store.campaign_ends("window-1") == {first: ended}
    assert store.trial_count(first) == 8 and len(store.campaign_trials(first)) == 5


def test_a_campaign_ends_only_once_every_declared_trial_has_an_outcome(open_store):
    store = open_store()
    first = loop_campaign(store)
    batch = store.declare_batch(first, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))
    for trial in batch.pending[:4]:
        store.record_failure(trial.id, "engine raised")
    with pytest.raises(ValueError, match="outcome"):
        store.end_campaign(first, reason="budget", judge=lambda count: Verdict(record={}))
    assert store.campaign_ends("window-1") == {}


def test_a_campaign_that_ends_before_its_first_batch_has_zero_trials_no_verdict_and_no_candidates(open_store):
    store = open_store()
    store.backfill_legacy(LEGACY_RUNS)
    first = loop_campaign(store)
    ended = store.end_campaign(first, reason="trial_cap", judge=no_verdict)
    assert (ended.trials, ended.trial_count, ended.verdict) == (0, 3, None)
    assert store.candidates(first) == []


def test_the_end_transaction_hands_off_its_ranked_candidates_with_their_provenance_exactly_once(open_store):
    store = open_store()
    first = loop_campaign(store)
    batch = executed_batch(store, first, count=6, failed=1)
    other = executed_batch(store, loop_campaign(store, 1, window_id="window-2"))
    for refused in ((handoff(batch.pending[0].id),), (handoff(other.pending[0].id),),
                    (handoff(batch.pending[2].id), handoff(batch.pending[3].id))):
        with pytest.raises(ValueError):
            store.end_campaign(first, reason="batch_limit", judge=lambda count: Verdict(record={}, candidates=refused))
        assert store.campaign_ends("window-1") == {} and store.candidates(first) == []

    def crashing(count):
        raise RuntimeError("the verdict crashed")

    with pytest.raises(RuntimeError):
        store.end_campaign(first, reason="batch_limit", judge=crashing)
    selected = (handoff(batch.pending[4].id, dsr=0.97), handoff(batch.pending[2].id, hypothesis_id="h2"))
    ended = store.end_campaign(first, reason="batch_limit",
                               judge=lambda count: Verdict(record={"pbo": 0.1}, candidates=selected))
    assert store.candidates(first) == [
        CandidateRecord(trial_id=chosen.trial_id, window_id="window-1", campaign_id=first, campaign_number=1,
                        hypothesis_id=chosen.hypothesis_id, rank=rank, frozen_at=ended.ended_at,
                        code_version=CODE_VERSION, manifest_sha256=MANIFEST,
                        roles_sha256=ROLES_DIGEST, exposures={"B": 0.25, "M_LS": -0.5}, alpha=ALPHA, dsr=chosen.dsr,
                        pbo=0.1, trial_count=ended.trial_count)
        for rank, chosen in enumerate(selected, 1)]
    with pytest.raises(ValueError, match="ended"):
        store.end_campaign(first, reason="batch_limit",
                           judge=lambda count: Verdict(record={"pbo": 0.1}, candidates=selected))
    assert len(store.candidates(first)) == 2


@pytest.mark.parametrize("declaration", [{"purpose": "phase 7 dry run"}, {"input_sets": ["P"]}])
def test_only_a_windows_numbered_exploration_campaigns_hand_off_candidates(open_store, declaration):
    store = open_store()
    exploration, batch = completed_exploration(store, declaration=declaration)
    with pytest.raises(ValueError, match="numbered exploration campaigns hand off a candidate"):
        store.end_campaign(exploration, reason="batch_limit",
                           judge=lambda count: Verdict(record={}, candidates=(handoff(batch.pending[0].id),)))
    store.end_campaign(exploration, reason="batch_limit", judge=lambda count: Verdict(record={}))
    assert store.candidates(exploration) == []


def test_a_candidate_row_copies_its_campaign_number_and_keeps_its_dated_alpha_exactly(open_store):
    store = open_store()
    loop_campaign(store, 1)
    second = loop_campaign(store, 2)
    batch = executed_batch(store, second)
    alpha = {"2025-09-30": 5e-324, "2025-09-28": 0.1 + 0.2, "2025-09-29": -123456789.123456789}
    store.end_campaign(second, reason="batch_limit", judge=lambda count: Verdict(
        record={}, candidates=(handoff(batch.pending[0].id, alpha=alpha),)))
    (row,) = store.candidates(second)
    assert (row.campaign_number, row.alpha) == (2, alpha)
    assert list(row.alpha) == ["2025-09-28", "2025-09-29", "2025-09-30"]


@pytest.mark.parametrize("alpha", [{}, {"2025-9-30": 0.1}, {"20250930": 0.1}, {"yesterday": 0.1},
                                   {"2025-09-30": float("nan")}, {"2025-09-30": float("inf")}])
def test_a_handoff_keys_its_alpha_by_iso_dates_and_holds_only_finite_values(alpha):
    with pytest.raises(ValueError):
        handoff("trial", alpha=alpha)


def test_calls_are_recorded_before_and_completed_after_each_attempt_and_read_back_in_order(open_store):
    store = open_store()
    first = begin(store)
    assert first.attempt == 1
    store.end_call(first.id, outcome="invalid", response="not json", error="Invalid JSON")
    second = begin(store)
    planning = begin(store, call_step("planning", 1), role="openai.planner", prompt_bytes=900)
    store.end_call(second.id, outcome="answered", response='{"theme": "carry"}', answer={"theme": "carry"},
                   usage={"input_tokens": 10, "output_tokens": 5}, tokens=15)
    begin(store, call_step(campaign_number=2))
    records = store.calls("window-1", 1)
    assert [(record.step, record.attempt, record.caller, record.outcome) for record in records] == [
        (call_step(), 1, caller(), "invalid"), (call_step(), 2, caller(), "answered"),
        (call_step("planning", 1), 1, caller("openai.planner"), None)]
    assert (records[0].error, records[1].answer, records[1].tokens, records[2].prompt_bytes) == (
        "Invalid JSON", {"theme": "carry"}, 15, 900)
    for refused in (lambda: store.end_call(first.id, outcome="lost"), lambda: store.end_call("never", outcome="lost"),
                    lambda: store.end_call(planning.id, outcome="answered", response="{}"),
                    lambda: store.end_call(planning.id, outcome="usage_limit"),
                    lambda: store.end_call(planning.id, outcome="invalid", error="no response")):
        with pytest.raises(ValueError):
            refused()
    reset = datetime(2026, 10, 21, 3, tzinfo=timezone.utc)
    store.end_call(planning.id, outcome="usage_limit", reset_at=reset)
    assert store.calls("window-1", 1)[2].reset_at == reset
    assert store.calls("window-2", 1) == [] and len(store.calls("window-1", 2)) == 1


def test_a_batch_review_records_an_answered_call_once_the_batchs_trials_have_outcomes(open_store):
    store = open_store()
    first = loop_campaign(store)
    batch = store.declare_batch(first, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))
    review = answered_review(store)
    with pytest.raises(ValueError, match="outcome"):
        store.record_review(batch.id, attempt_id=review.id, review={"review": "flat"})
    for trial in batch.pending:
        store.record_failure(trial.id, "engine raised")
    invalid = begin(store, call_step("review", 1), role="openai.reporter")
    store.end_call(invalid.id, outcome="invalid", response="{}", error="review is missing")
    with pytest.raises(ValueError, match="answered"):
        store.record_review(batch.id, attempt_id=invalid.id, review={"review": "flat"})
    store.record_review(batch.id, attempt_id=review.id, review={"review": "flat"})
    assert [(found.sequence, found.review) for found in store.batches(first)] == [(1, {"review": "flat"})]
    with pytest.raises(ValueError):
        store.record_review(batch.id, attempt_id=answered_review(store).id, review={"review": "again"})


def declared_message(number=1):
    return OperatorMessage(kind="campaign_declared", payload={
        "campaign": number, "provider": "openai", "provider_note": None, "models": {"openai.drafter": "gpt-6-astra"},
        "holdout_overlap_months": 7, "theme": "carry", "hypotheses": 2, "input_sets": ["P"], "timeframes": [24],
        "cap_trials_left": 2000, "campaigns_left": 10, "drafting_failure": None})


def ended_numbers(number=1):
    return {"campaign": number, "reason": "batch_limit", "batches": 1, "trials_completed": 5, "trials_failed": 0,
            "trial_count": 5, "bar": 2.1, "best_dsr": 0.4, "pbo": None, "candidates": 0}


def messages(store, window_id="window-1"):
    return [(message.kind, message.payload) for message in store.operator_messages(window_id)]


def test_a_message_carries_exactly_the_keys_of_its_kind():
    with pytest.raises(ValueError, match="exactly"):
        OperatorMessage(kind="reseed", payload={"provider": "openai"})
    with pytest.raises(ValueError):
        OperatorMessage(kind="hello", payload={})
    assert set(MESSAGE_KEYS) == {"campaign_declared", "campaign_ended", "candidate_queued", "window_stopped", "paused",
                                 "reseed", "usage_wait", "journal", "call_failures", "stopped"}
    with pytest.raises(ValueError, match="stops for one of"):
        OperatorMessage(kind="stopped", payload={"reason": "tired", "detail": "it ran long enough"})


def test_a_loop_campaign_is_announced_in_the_transaction_that_declares_it(open_store):
    store = open_store()
    with pytest.raises(ValueError, match="number"):
        store.declare_loop_campaign(window_id="window-1", number=2, search_start=SEARCH_START,
                                    search_end=HOLDOUT_START, declaration={"input_sets": ["P"]}, campaign_limit=10,
                                    announcement=declared_message(2))
    assert messages(store) == []
    store.declare_loop_campaign(window_id="window-1", number=1, search_start=SEARCH_START, search_end=HOLDOUT_START,
                                declaration={"input_sets": ["P"]}, campaign_limit=10, announcement=declared_message())
    assert messages(store) == [("campaign_declared", declared_message().payload)]


def test_a_batch_declaration_writes_its_journal_line_and_its_proposal_or_nothing_at_all(open_store):
    store = open_store()
    store.backfill_legacy(LEGACY_RUNS)
    first = loop_campaign(store)
    proposal = {"name": "funding_skew", "measure": "skew", "mechanism": "unwinds", "inputs": ["funding_rate"],
                "code_sketch": "skew(funding)"}
    with pytest.raises(TrialCapReached):
        store.declare_batch(first, sequence=1, hypothesis=HYPOTHESIS, runs=runs(6), trial_cap=5, proposal=proposal)
    assert (messages(store), store.block_proposals("window-1")) == ([], [])
    batch = store.declare_batch(first, sequence=1, hypothesis={"id": "h1"} | HYPOTHESIS, runs=runs(5),
                                proposal=proposal)
    store.declare_batch(first, sequence=2, hypothesis={"id": "h1"} | HYPOTHESIS, runs=runs(5))
    other = store.declare_batch(loop_campaign(store, window_id="window-2"), sequence=1, hypothesis=HYPOTHESIS,
                                runs=runs(5))
    journal = [payload for kind, payload in messages(store) if kind == "journal"]
    assert journal[0] == {"sequence": 1, "campaign": first, "batch": batch.id, "trial_count": 3 + 5,
                          "trials_sha256": trials_sha256(trial.id for trial in batch.pending)}
    assert (journal[1]["sequence"], journal[1]["trial_count"]) == (2, 3 + 10)
    assert [(payload["sequence"], payload["batch"]) for kind, payload in messages(store, "window-2")
            if kind == "journal"] == [(1, other.id)]
    (proposed,) = store.block_proposals("window-1")
    assert (proposed.batch_id, proposed.campaign_number, proposed.batch_sequence, proposed.proposal,
            proposed.decision) == (batch.id, 1, 1, proposal, None)
    assert store.waiting_proposals("window-1") == ["funding_skew"]
    with pytest.raises(ValueError, match="record"):
        store.declare_batch(first, sequence=3, hypothesis=HYPOTHESIS, runs=runs(5), proposal="a block")


def test_a_maintenance_batch_is_journaled_too_and_every_batch_finds_its_own_journal_line(open_store):
    store = open_store()
    exploration, batch = completed_exploration(store)
    maintenance = campaign(store, kind="maintenance")
    declared = store.declare_batch(maintenance, sequence=1, hypothesis={"mechanism": "verification"},
                                   runs=[RunDeclaration(spec={"variation": 0}, rescore_of=batch.pending[0].id)])
    lines = {message.payload["batch"]: message.id for message in store.operator_messages("window-1")
             if message.kind == "journal"}
    assert list(lines) == [batch.id, declared.id]
    assert [store.journal_line(batch_id) for batch_id in lines] == list(lines.values())
    with pytest.raises(ValueError, match="Batch never-declared has no journal line in this ledger"):
        store.journal_line("never-declared")
    assert store.pending_batch(maintenance) == declared and declared.pending[0].rescore_of == batch.pending[0].id


def test_the_end_transaction_queues_each_candidates_message_and_a_failed_end_queues_none(open_store):
    store = open_store()
    first = loop_campaign(store)
    batch = executed_batch(store, first, count=6)
    selected = (handoff(batch.pending[4].id, dsr=0.97), handoff(batch.pending[2].id, hypothesis_id="h2"))

    def crashing(count):
        raise RuntimeError("the verdict crashed")

    with pytest.raises(RuntimeError):
        store.end_campaign(first, reason="batch_limit", judge=crashing)
    assert [kind for kind, _ in messages(store)] == ["journal"]
    store.end_campaign(first, reason="batch_limit", judge=lambda count: Verdict(record={"pbo": 0.1},
                                                                               candidates=selected))
    assert [payload for kind, payload in messages(store) if kind == "candidate_queued"] == [
        {"campaign": 1, "trial": chosen.trial_id, "hypothesis": chosen.hypothesis_id, "rank": rank, "dsr": chosen.dsr,
         "pbo": 0.1} for rank, chosen in enumerate(selected, 1)]


def test_a_call_outcome_keeps_its_papers_and_writes_its_alert_in_the_same_transaction(open_store):
    store = open_store()
    papers = [{"id": "2212.06888", "version": 6, "submitted": "2024-08-21"}]
    attempt = begin(store)
    reseed = OperatorMessage(kind="reseed", payload={"provider": "openai", "detail": "login expired"})
    with pytest.raises(ValueError):
        store.end_call(attempt.id, outcome="broken_credentials", error="login expired", response="{}", alert=reseed)
    assert messages(store) == []
    store.end_call(attempt.id, outcome="broken_credentials", error="login expired", papers=papers, alert=reseed)
    (record,) = store.calls("window-1", 1)
    assert (record.outcome, record.papers) == ("broken_credentials", papers)
    assert messages(store) == [("reseed", {"provider": "openai", "detail": "login expired"})]


def test_an_ended_campaign_records_its_narrative_once_with_the_message_that_reports_its_end(open_store):
    store = open_store()
    first = loop_campaign(store)
    executed_batch(store, first)
    narrative = begin(store, call_step("narrative"), role="openai.reporter")
    store.end_call(narrative.id, outcome="answered", response='{"text": "flat"}', answer={"text": "flat"})
    with pytest.raises(ValueError):
        store.record_narrative(first, attempt_id=narrative.id, narrative="flat", ended=ended_numbers())
    store.end_campaign(first, reason="batch_limit", judge=lambda count: Verdict(record={}))
    for refused in (dict(attempt_id=narrative.id), dict(narrative="flat"),
                    dict(attempt_id=begin(store, call_step("narrative", campaign_number=2)).id, narrative="flat")):
        with pytest.raises(ValueError):
            store.record_narrative(first, ended=ended_numbers(), **refused)
    store.record_narrative(first, attempt_id=narrative.id, narrative="flat", ended=ended_numbers())
    with pytest.raises(ValueError):
        store.record_narrative(first, ended=ended_numbers())
    assert store.narratives("window-1") == {first: "flat"}
    assert [(kind, payload) for kind, payload in messages(store) if kind == "campaign_ended"] == [
        ("campaign_ended", ended_numbers() | {"narrative": "flat"})]


def test_a_window_reports_its_stop_once(open_store):
    store = open_store()
    stop = {"stop": "trial_cap", "cap_trials": 1998, "campaigns": 9, "forward_slots_used": 0}
    assert store.recorded_stop("window-1") is None
    assert store.record_stop("window-1", stop) is True
    assert store.record_stop("window-1", stop | {"stop": "forward_slots"}) is False
    assert store.recorded_stop("window-1") == "trial_cap" and messages(store) == [("window_stopped", stop)]
    with pytest.raises(ValueError):
        store.record_stop("window-2", {"stop": "trial_cap"})


def test_pauses_are_idempotent_events_and_a_resume_holds_the_review_pause_until_every_proposal_has_a_disposition(
        open_store, operator_store):
    store = open_store()
    first = loop_campaign(store)
    proposals = []
    for sequence, name in ((1, "funding_skew"), (2, "basis_drift")):
        proposals.append(store.declare_batch(
            first, sequence=sequence, hypothesis=HYPOTHESIS, runs=runs(5),
            proposal={"name": name, "measure": "m", "mechanism": "m", "inputs": [], "code_sketch": "c"}).id)
    assert store.resume_window("window-1") == {"cleared": [], "waiting_proposals": []}
    assert store.pause_window("window-1", "operator") is True
    assert store.pause_window("window-1", "operator") is False
    assert store.pause_window("window-1", "review", detail={"after_campaign": 1}) is True
    assert store.pause_window("window-1", "review", detail={"after_campaign": 1}) is False
    for refused in (lambda: store.pause_window("window-1", "holiday"),
                    lambda: store.pause_window("window-1", "operator", detail={"note": "lunch"}),
                    lambda: store.pause_window("window-1", "failures")):
        with pytest.raises(ValueError):
            refused()
    assert store.active_pauses("window-1") == ["operator", "review"] and store.active_pauses("window-2") == []
    assert store.resume_window("window-1") == {"cleared": ["operator"],
                                               "waiting_proposals": ["funding_skew", "basis_drift"]}
    operator_store.record_disposition(proposals[0], decision="declined")
    assert store.resume_window("window-1") == {"cleared": [], "waiting_proposals": ["basis_drift"]}
    operator_store.record_disposition(proposals[1], decision="approved", code_version="d" * 64)
    assert store.resume_window("window-1") == {"cleared": ["review"], "waiting_proposals": []}
    assert store.resume_window("window-1") == {"cleared": [], "waiting_proposals": []}
    assert store.active_pauses("window-1") == []
    failures = [{"campaign": 3, "reason": "workflow_failure"}, {"campaign": 4, "reason": "budget"}]
    assert store.pause_window("window-1", "failures", detail={"failures": failures}) is True
    assert store.resume_window("window-1") == {"cleared": ["failures"], "waiting_proposals": []}
    assert [(event.sequence, event.kind, event.event, event.detail) for event in store.pause_events("window-1")] == [
        (1, "operator", "pause", None), (2, "review", "pause", {"after_campaign": 1}), (3, "operator", "resume", None),
        (4, "review", "resume", None), (5, "failures", "pause", {"failures": failures}),
        (6, "failures", "resume", None)]
    assert [payload for kind, payload in messages(store) if kind == "paused"] == [
        {"kind": "review", "proposals": ["funding_skew", "basis_drift"], "failures": None},
        {"kind": "failures", "proposals": [], "failures": failures}]


def test_a_proposal_takes_one_disposition_and_an_approval_names_its_code_version(open_store, operator_store):
    store = open_store()
    first = loop_campaign(store)
    batch = store.declare_batch(first, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5), proposal={"name": "block"})
    plain = store.declare_batch(first, sequence=2, hypothesis=HYPOTHESIS, runs=runs(5))
    for refused in (dict(decision="approved"), dict(decision="declined", code_version="d" * 64),
                    dict(decision="approved", code_version="not a digest"), dict(decision="maybe")):
        with pytest.raises(ValueError):
            operator_store.record_disposition(batch.id, **refused)
    with pytest.raises(ValueError):
        operator_store.record_disposition(plain.id, decision="declined")
    operator_store.record_disposition(batch.id, decision="approved", code_version="d" * 64)
    with pytest.raises(ValueError):
        operator_store.record_disposition(batch.id, decision="declined")
    (record,) = store.block_proposals("window-1")
    assert (record.decision, record.approved_code_version) == ("approved", "d" * 64)
    assert store.waiting_proposals("window-1") == []


def test_the_window_status_reads_the_campaign_counts_pauses_stop_and_a_usage_limit_wait(open_store):
    from swarms.trading.loop.settings import LOOP_SETTINGS
    from swarms.trading.loop.significance import sharpe_bar

    store = open_store()
    empty = store.window_status("window-1")
    assert empty == {"campaign": None, "batch": None, "trial_count": None, "bar": None,
                     "cap_trials_left": LOOP_SETTINGS.trial_cap, "campaigns_left": LOOP_SETTINGS.campaign_limit,
                     "forward_slots_used": 0, "pauses": [], "stop": None, "waiting_until": None,
                     "campaign_running": False}
    store.backfill_legacy(LEGACY_RUNS)
    first = store.declare_loop_campaign(
        window_id="window-1", number=1, search_start=SEARCH_START, search_end=HOLDOUT_START, campaign_limit=10,
        declaration={"input_sets": ["P"], "significance": {"dsr_threshold": 0.8, "annualization_days": 365}})
    executed_batch(store, first)
    executed_batch(store, first, sequence=2)
    store.pause_window("window-1", "operator")
    reset = datetime(2026, 10, 21, 3, tzinfo=timezone.utc)
    store.end_call(begin(store, call_step("planning", 3), role="openai.planner").id, outcome="usage_limit",
                   reset_at=reset)
    status = store.window_status("window-1", now=datetime(2026, 10, 21, 1, tzinfo=timezone.utc))
    assert status == {"campaign": 1, "batch": 2, "trial_count": 3 + 10,
                      "bar": sharpe_bar(13, (HOLDOUT_START - SEARCH_START).days, dsr_threshold=0.8,
                                        annualization_days=365),
                      "cap_trials_left": LOOP_SETTINGS.trial_cap - 10,
                      "campaigns_left": LOOP_SETTINGS.campaign_limit - 1, "forward_slots_used": 0,
                      "pauses": ["operator"], "stop": None, "waiting_until": reset, "campaign_running": True}
    assert (status["trial_count"], LOOP_SETTINGS.trial_cap - status["cap_trials_left"]) == (
        store.trial_count(first), store.cap_trial_count("window-1"))
    assert store.window_status("window-1", now=reset)["waiting_until"] is None
    store.end_campaign(first, reason="batch_limit", judge=lambda count: Verdict(record={}))
    dry_run = store.declare_campaign(window_id="window-1", kind="exploration", search_start=SEARCH_START,
                                     search_end=HOLDOUT_START, declaration={"purpose": "phase 7 dry run"})
    store.declare_batch(dry_run, sequence=1, hypothesis=HYPOTHESIS, runs=runs(4))
    ended = store.window_status("window-1")
    assert (ended["campaign_running"], ended["trial_count"], ended["cap_trials_left"]) == (
        False, 3 + 10, LOOP_SETTINGS.trial_cap - 10)
    store.record_stop("window-1", {"stop": "campaign_limit", "cap_trials": 10, "campaigns": 1,
                                   "forward_slots_used": 0})
    assert store.window_status("window-1")["stop"] == "campaign_limit"


def test_a_database_bound_to_its_windows_refuses_declarations_and_the_runner_lock_for_any_other(open_store,
                                                                                               operator_store):
    store = open_store()
    unbound = campaign(store, window_id="window-9")
    with pytest.raises(WindowNotServed, match="does not serve window-1; it serves no window"):
        store.claim_runner(window_id="window-1", definition_sha256=DEFINITION)
    assert operator_store.bind_window("window-1", DEFINITION) is True
    assert operator_store.bind_window("window-1", DEFINITION) is False
    with pytest.raises(ValueError, match="a refreeze version rebinds it"):
        operator_store.bind_window("window-1", "8" * 64)
    with pytest.raises(ValueError):
        operator_store.bind_window("window-2", "not a digest")
    assert store.served_windows() == {"window-1": DEFINITION}
    for refused in (lambda: campaign(store, window_id="window-2"),
                    lambda: store.declare_loop_campaign(window_id="window-2", number=1, search_start=SEARCH_START,
                                                        search_end=HOLDOUT_START, declaration={}, campaign_limit=10),
                    lambda: store.declare_batch(unbound, sequence=1, hypothesis=HYPOTHESIS, runs=runs(5))):
        with pytest.raises(WindowNotServed, match="serves window-1, not window-"):
            refused()
    with pytest.raises(WindowNotServed, match="serves window-1 with definition 7{64}, not 8{64}"):
        store.claim_runner(window_id="window-1", definition_sha256="8" * 64)
    store.claim_runner(window_id="window-1", definition_sha256=DEFINITION)
    assert store.cap_campaigns("window-2") == [] and store.batches(unbound) == []
    assert campaign(store) in [found.id for found in store.campaigns("window-1")]


def test_the_runner_is_refused_by_the_database_role_when_it_binds_a_window_itself(backend, open_store):
    if backend[0] == "local":
        pytest.skip("the local store has no roles")
    import psycopg

    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        open_store().bind_window("window-1", DEFINITION)


def test_a_trials_starts_and_a_drafted_spans_reference_starts_are_counted_per_start(open_store):
    store = open_store()
    first = campaign(store)
    batch = store.declare_batch(first, sequence=1, hypothesis=HYPOTHESIS, runs=runs(2))
    one, other = batch.pending
    for _ in range(2):
        store.start_trial(one.id)
    store.start_trial(other.id)
    assert [store.trial_starts(trial.id) for trial in batch.pending] == [2, 1]
    with pytest.raises(ValueError):
        store.start_trial("never-declared")
    store.start_references("window-1", 3)
    assert [store.reference_starts("window-1", number) for number in (2, 3)] == [0, 1]
    assert store.reference_starts("window-2", 3) == 0


def test_a_message_that_reports_no_change_is_queued_on_its_own(open_store):
    store = open_store()
    store.queue_message("window-1", OperatorMessage(kind="stopped", payload={"reason": "artifact_mismatch",
                                                                             "detail": "the wrapper changed"}))
    assert messages(store) == [("stopped", {"reason": "artifact_mismatch", "detail": "the wrapper changed"})]


def test_the_latest_batch_reviews_come_newest_first(open_store):
    store = open_store()
    first = loop_campaign(store)
    for sequence in (1, 2, 3):
        batch = executed_batch(store, first, sequence=sequence)
        attempt = begin(store, call_step("review", sequence), role="openai.reporter")
        store.end_call(attempt.id, outcome="answered", response="{}", answer={"text": f"review {sequence}"})
        store.record_review(batch.id, attempt_id=attempt.id, review={"text": f"review {sequence}"})
    latest = store.latest_reviews("window-1", 2)
    assert [(review["campaign"], review["batch"], review["hypothesis"], review["review"]) for review in latest] == [
        (1, 3, "h1", "review 3"), (1, 2, "h1", "review 2")]
    assert latest[0]["reviewed_at"] >= latest[1]["reviewed_at"] and store.latest_reviews("window-2", 5) == []


def test_the_bot_reads_undelivered_messages_in_id_order_and_records_each_delivery_once(open_store, bot_store):
    store = open_store()
    store.record_stop("window-1", {"stop": "trial_cap", "cap_trials": 1, "campaigns": 1, "forward_slots_used": 0})
    store.record_stop("window-2", {"stop": "trial_cap", "cap_trials": 2, "campaigns": 1, "forward_slots_used": 0})
    first, second = bot_store.operator_messages()
    assert (first.id, first.window_id, second.id, second.window_id) == (1, "window-1", 2, "window-2")
    assert {first.source, second.source} == {"operator"}
    assert not store.delivered("operator", first.id)
    bot_store.record_delivery("operator", first.id)
    assert store.delivered("operator", first.id) and not store.delivered("operator", second.id)
    with pytest.raises(ValueError):
        bot_store.record_delivery("operator", first.id)
    with pytest.raises(ValueError):
        bot_store.record_delivery("operator", 99)
    assert [message.id for message in bot_store.operator_messages(undelivered=True)] == [second.id]
    assert bot_store.operator_messages("window-1", undelivered=True) == []


def test_a_batch_goes_out_to_run_only_once_the_bot_has_recorded_its_own_journal_line_as_delivered(open_store,
                                                                                                  bot_store):
    polls = []

    def waiting(seconds):
        polls.append(seconds)
        if len(polls) == 2:
            bot_store.record_delivery("operator", other_line)
        if len(polls) == 3:
            bot_store.record_delivery("operator", line)

    store = open_store(sleep=waiting)
    exploration, elsewhere = campaign(store), campaign(store)
    batch = store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(3))
    other = store.declare_batch(elsewhere, sequence=1, hypothesis=HYPOTHESIS, runs=runs(2))
    line, other_line = store.journal_line(batch.id), store.journal_line(other.id)
    assert store.pending_batch(exploration) == batch
    assert polls == [JOURNAL_POLL_SECONDS] * 3
    assert store.pending_batch(elsewhere) == other and store.pending_batch(exploration) == batch
    assert polls == [JOURNAL_POLL_SECONDS] * 3


def test_the_runner_cannot_record_its_own_journal_line_as_delivered_and_waits_for_the_bot(backend, open_store,
                                                                                         bot_store):
    if backend[0] == "local":
        pytest.skip("only our Postgres ledger keeps the bot's deliveries from the runner's role")
    from psycopg.errors import InsufficientPrivilege

    polls = []

    def acknowledging_itself(seconds):
        with pytest.raises(InsufficientPrivilege):
            store.record_delivery("operator", line)
        polls.append(seconds)
        if len(polls) == 2:
            bot_store.record_delivery("operator", line)

    store = open_store(sleep=acknowledging_itself)
    exploration = campaign(store)
    batch = store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(3))
    line = store.journal_line(batch.id)
    assert store.pending_batch(exploration) == batch and polls == [JOURNAL_POLL_SECONDS] * 2


def test_concurrent_writers_number_their_messages_in_the_order_they_commit(backend, open_store):
    store = open_store()
    leader, blocked = open_store(), []
    executing = leader._database.execute

    def stops_another_window():
        kind, location = backend
        follower = Store.local(location) if kind == "local" else Store.postgres(location)
        try:
            follower.record_stop("window-2", {"stop": "trial_cap", "cap_trials": 2, "campaigns": 1,
                                              "forward_slots_used": 0})
        finally:
            follower.close()

    def pauses_after_its_message(sql, parameters=()):
        found = executing(sql, parameters)
        if sql.startswith("insert into operator_messages") and not blocked:
            follower = threading.Thread(target=stops_another_window)
            follower.start()
            time.sleep(0.5)
            blocked.append(follower.is_alive())
            leader.follower = follower
        return found

    leader._database.execute = pauses_after_its_message
    leader.record_stop("window-1", {"stop": "trial_cap", "cap_trials": 1, "campaigns": 1, "forward_slots_used": 0})
    leader.follower.join(timeout=30)
    assert blocked == [True]
    assert [(message.id, message.window_id) for message in store.operator_messages()] == [(1, "window-1"),
                                                                                          (2, "window-2")]


def test_pausing_and_resuming_never_wait_for_a_campaign_end_that_is_still_judging(backend, open_store):
    if backend[0] == "local":
        pytest.skip("SQLite takes its one write lock for every transaction; the bot runs on Postgres")
    store, bot = open_store(), open_store()
    first = loop_campaign(store)
    executed_batch(store, first)
    judging, released = threading.Event(), threading.Event()

    def slow_judge(count):
        judging.set()
        released.wait(30)
        return Verdict(record={})

    ending = threading.Thread(target=store.end_campaign, args=(first,),
                              kwargs={"reason": "batch_limit", "judge": slow_judge})
    ending.start()
    assert judging.wait(10)
    started = time.monotonic()
    try:
        assert bot.pause_window("window-1", "operator") is True
        assert bot.window_status("window-1")["pauses"] == ["operator"]
        assert bot.resume_window("window-1") == {"cleared": ["operator"], "waiting_proposals": []}
        answered_within = time.monotonic() - started
    finally:
        released.set()
        ending.join(30)
    assert answered_within < 5 and first in store.campaign_ends("window-1")


def outside(trial_id, *, start="2020-01-01T00:00:00+00:00", end="2025-10-01T00:00:00+00:00"):
    return {"id": trial_id, "spec": {"analysis": "live-timing-replay", "replays": "8f04206a"}, "symbol": None,
            "period_start": start, "period_end": end, "declared_at": "2026-12-01T12:00:00+00:00"}


def test_outside_trials_count_toward_every_trial_count_their_period_overlaps(operator_store, open_store):
    store = open_store()
    exploration = campaign(store)
    store.declare_batch(exploration, sequence=1, hypothesis=HYPOTHESIS, runs=runs(6))
    holdout = outside("holdout", start="2025-10-01T00:00:00+00:00", end="2026-10-01T00:00:00+00:00")
    assert operator_store.declare_outside_trials([outside("search-a"), outside("search-b"), holdout]) == 3
    assert store.trial_count(exploration) == 6 + 2
    assert store.overlapping_trial_count(SEARCH_START, HOLDOUT_START) == 8


def test_an_outside_trial_records_its_result_once_and_no_other_trial_records_one(operator_store, open_store):
    store = open_store()
    batch = store.declare_batch(campaign(store), sequence=1, hypothesis=HYPOTHESIS, runs=runs(1))
    operator_store.declare_outside_trials([outside("search-a")])
    operator_store.record_outside_result("search-a", analysis="live-timing-replay", status="completed",
                                         record={"gates": {"G1": True}})
    assert operator_store.outside_results("live-timing-replay") == {
        "search-a": ("completed", {"gates": {"G1": True}})}
    assert operator_store.has_trial("search-a") and not operator_store.has_trial("search-b")
    with pytest.raises(ValueError):
        operator_store.record_outside_result("search-a", analysis="live-timing-replay", status="failed", record={})
    with pytest.raises(ValueError):
        operator_store.record_outside_result(batch.pending[0].id, analysis="live-timing-replay", status="completed",
                                             record={})


@pytest.mark.parametrize("change", [{"period_start": "2025-10-01T00:00:00+00:00"}, {"spec": {}},
                                    {"declared_at": "2026-12-01T12:00:00"}])
def test_an_invalid_outside_trial_is_rejected_whole(operator_store, change):
    with pytest.raises(ValueError):
        operator_store.declare_outside_trials([outside("search-a"), outside("search-b") | change])
    assert operator_store.overlapping_trial_count(SEARCH_START, HOLDOUT_START) == 0
