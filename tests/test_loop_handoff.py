"""Brief done-when 9: synthetic passing results reach the candidate handoff through the loop's result boundary."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from swarms.trading.loop.backtests import gate_input
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.protocol_settings import ProtocolSettings
from swarms.trading.statistics import fit_alpha
from swarms.trading.store import CandidateRecord
from tests.journal_bot import local_with_bot, runner_with_bot
from tests.loop_harness import (CODE_VERSION, DAYS, DEFINITION_SHA256, MANIFEST_SHA256, ROLES_SHA256, WINDOW_ID, Crash,
                                SyntheticBacktests, fast_directory, ledger_view, runner, synthetic_definition)
from tests.postgres_ledgers import postgres_ledger, server_url

FACTORS = pd.DataFrame(np.random.default_rng(7).normal(0, 0.02, (len(DAYS), 3)), index=DAYS,
                       columns=["B", "M_LS", "M_LO"])


@pytest.fixture(autouse=True)
def pinned_threads(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


@pytest.fixture
def directory(tmp_path):
    with fast_directory(tmp_path) as found:
        yield found


@pytest.fixture
def open_store(directory):
    opened = []

    def connect(name="ledger.sqlite3"):
        store = local_with_bot(directory / name)
        opened.append(store)
        return store

    yield connect
    for store in opened:
        store.close()


def splits_without_rank():
    """References whose momentum basket copies the market on the first half of the PBO blocks: every full-span fit
    holds, and the split that selects exactly those blocks cannot be scored."""
    settings = synthetic_definition().settings
    first_half = np.concatenate(np.array_split(np.arange(len(DAYS)), settings.pbo_blocks)[:settings.pbo_blocks // 2])
    references = FACTORS[["B", "M_LS"]].copy()
    references.iloc[first_half, 1] = references.iloc[first_half, 0]
    return references


def test_the_loop_runs_on_production_settings():
    assert synthetic_definition().settings == ProtocolSettings.load("plans/protocol-settings.json")
    assert runner(None).settings is LOOP_SETTINGS


def test_a_passing_result_is_selected_and_handed_off_with_its_frozen_exposures_and_verdict_provenance(open_store):
    store = open_store()
    ended = runner(store, backtests=SyntheticBacktests(FACTORS)).run_campaign()
    verdict = ended.verdict
    passed = sorted(trial_id for trial_id, gate in verdict["gates"].items() if gate["passed"])
    trials = {trial.id: trial for trial in store.campaign_trials(ended.campaign_id)}
    assert passed and {trials[trial_id].batch_id for trial_id in passed} == {store.batches(ended.campaign_id)[0].id}
    assert verdict["pbo_status"] == "computed" and 0 <= verdict["pbo"] < synthetic_definition().settings.pbo_threshold
    best = max(passed, key=lambda trial_id: (verdict["gates"][trial_id]["dsr"], trial_id))
    assert verdict["candidates"] == [best]
    (handed_off,) = store.candidates(ended.campaign_id)
    assert handed_off == CandidateRecord(
        trial_id=best, window_id=WINDOW_ID, campaign_id=ended.campaign_id, campaign_number=1, hypothesis_id="h1",
        rank=1, frozen_at=ended.ended_at,
        code_version=CODE_VERSION, manifest_sha256=MANIFEST_SHA256, roles_sha256=ROLES_SHA256,
        exposures=verdict["exposures"][best], alpha=handed_off.alpha, dsr=verdict["gates"][best]["dsr"],
        pbo=verdict["pbo"], trial_count=ended.trial_count)
    assert set(verdict["exposures"][best]) == {"B", "M_LS", "M_LO"}
    searched = gate_input(trials[best].summary).daily_returns
    assert list(handed_off.alpha) == [day.date().isoformat() for day in DAYS]
    assert list(handed_off.alpha.values()) == pytest.approx(
        fit_alpha(searched, FACTORS, settings=synthetic_definition().settings).alpha.tolist(), rel=1e-12, abs=1e-15)
    assert store.trial_count(ended.campaign_id) == ended.trial_count == 10
    assert [(message.kind, message.payload) for message in store.operator_messages(WINDOW_ID)
            if message.kind == "candidate_queued"] == [("candidate_queued", {
                "campaign": 1, "trial": best, "hypothesis": "h1", "rank": 1, "dsr": verdict["gates"][best]["dsr"],
                "pbo": verdict["pbo"]})]


def test_an_uncomputable_pbo_is_recorded_as_not_computable_and_hands_off_no_candidate(open_store):
    store = open_store()
    ended = runner(store, backtests=SyntheticBacktests(splits_without_rank())).run_campaign()
    assert any(gate["passed"] for gate in ended.verdict["gates"].values())
    assert (ended.verdict["pbo"], ended.verdict["pbo_status"], ended.verdict["candidates"]) == (
        None, "not computable", [])
    assert store.candidates(ended.campaign_id) == []


def test_a_crash_after_selection_rolls_the_end_back_and_the_resumed_end_hands_off_each_candidate_once(
        open_store, directory):
    reference = open_store("reference.sqlite3")
    runner(reference, backtests=SyntheticBacktests(FACTORS)).run_campaign()
    store = open_store()
    executing = store._database.execute

    def dies_once_the_candidates_are_written(sql, parameters=()):
        found = executing(sql, parameters)
        if sql.startswith("insert into candidates"):
            raise Crash
        return found

    store._database.execute = dies_once_the_candidates_are_written
    with pytest.raises(Crash):
        runner(store, backtests=SyntheticBacktests(FACTORS)).run_campaign()
    store.close()
    with sqlite3.connect(directory / "ledger.sqlite3") as connection:
        assert connection.execute("select (select count(*) from campaign_ends), (select count(*) from candidates)"
                                  ).fetchone() == (0, 0)
    resumed = open_store()
    ended = runner(resumed, backtests=SyntheticBacktests(FACTORS)).run_campaign()
    assert len(resumed.candidates(ended.campaign_id)) == 1
    assert ledger_view(resumed) == ledger_view(reference)


def test_the_handoff_reaches_the_confirmation_role_on_postgres(open_store):
    import psycopg

    local = open_store()
    runner(local, backtests=SyntheticBacktests(FACTORS)).run_campaign()
    with postgres_ledger(server_url(), windows={WINDOW_ID: DEFINITION_SHA256}) as ledger:
        store = runner_with_bot(ledger)
        try:
            ended = runner(store, backtests=SyntheticBacktests(FACTORS)).run_campaign()
            assert ledger_view(store) == ledger_view(local)
        finally:
            store.close()
        with psycopg.connect(ledger.confirmation, autocommit=True) as connection:
            handed_off = connection.execute("select window_id, campaign_id, campaign_number, rank, hypothesis_id, "
                                            "trial_count, alpha from candidates")
            assert handed_off.fetchall() == [(WINDOW_ID, ended.campaign_id, 1, 1, "h1", ended.trial_count,
                                              local.candidates(local.cap_campaigns(WINDOW_ID)[0].id)[0].alpha)]
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                connection.execute("select declaration ->> 'number' from campaigns")


def test_a_recorded_summary_keeps_every_gate_input_so_a_best_coin_failure_survives_the_round_trip(open_store):
    from swarms.trading.gates import GateInput, evaluate_gates
    from swarms.trading.store import RunDeclaration
    from tests.loop_harness import summary

    settings = synthetic_definition().settings
    returns = pd.Series(np.random.default_rng(321).normal(0.003, 0.01, len(DAYS)), index=DAYS)
    shares = {"distributed": (0.4, 0.3, 0.3), "one coin": (1.0, 0.0, 0.0)}
    store = open_store()
    campaign_id = store.declare_campaign(window_id=WINDOW_ID, kind="exploration", search_start=DAYS[0].to_pydatetime(),
                                         search_end=(DAYS[-1] + pd.Timedelta(days=1)).to_pydatetime(),
                                         declaration={"input_sets": ["P"]})
    batch = store.declare_batch(campaign_id, sequence=1, hypothesis={"id": "h1"},
                                runs=[RunDeclaration(spec={"coins": name}) for name in shares])
    for trial, coins in zip(batch.pending, shares.values()):
        store.record_summary(trial.id, summary(returns.to_numpy(), coins=coins))
    verdicts = {}
    for trial, (name, coins) in zip(store.campaign_trials(campaign_id), shares.items()):
        direct = GateInput(returns, returns - 0.0001, tuple(DAYS[::7]), tuple(returns.resample("7D").sum()),
                           {coin: float(returns.sum()) * share for coin, share in zip("ABC", coins)})
        verdicts[name] = evaluate_gates(gate_input(trial.summary), FACTORS, 200, [returns], settings=settings)
        assert verdicts[name] == evaluate_gates(direct, FACTORS, 200, [returns], settings=settings)
    assert verdicts["distributed"].passed
    assert {check for check, passed in verdicts["one coin"].checks.items() if not passed} == {"G9"}
