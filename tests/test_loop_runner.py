from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

import pytest

import numpy as np
import pandas as pd

from swarms.trading.approvals import Deployment, Unapproved
from swarms.trading.loop.answers import ANSWERS, Draft, Plan, hypothesis_bank, planned_runs, schema_sha256
from swarms.trading.loop.backtests import CampaignSpan, campaign_span
from swarms.trading.loop.calls import ScriptedAdapter
from swarms.trading.loop.reports import batch_report
from swarms.trading.loop.runner import RunnerRefused, Stopped, holdout_overlap_months, trusted_approvals
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.store import JOURNAL_POLL_SECONDS, AnotherRunner, RunDeclaration, Store, Verdict
from swarms.trading.strategy import StrategySpec
from tests.journal_bot import journal_bot, local_with_bot, runner_with_bot
from tests.loop_harness import (CODE_VERSION, COMMIT, DAYS, DEFINITION_SHA256, DRAFT, EDGE_THRESHOLD, MANIFEST_SHA256,
                                REFUSED_LOOKBACK, ROLES_SHA256, TOKENS_CROSSING_THE_BUDGET_WITH_A_PLAN, WINDOW_ID,
                                Crash, WRITES, CrashingStore, SyntheticBacktests, approvals, fast_directory,
                                HORIZONS, PLAIN_THRESHOLD, PROPOSAL, ledger_view, momentum_spec, plan, planned_batch,
                                proposing, runner, scripted, synthetic_definition, variation)
from tests.postgres_ledgers import postgres_ledger, server_url

ROOT = Path(__file__).resolve().parents[1]
UTC = timezone.utc
SEARCH = (datetime(2022, 10, 1, tzinfo=UTC), datetime(2025, 10, 1, tzinfo=UTC))
FACTORS = pd.DataFrame(np.random.default_rng(7).normal(0, 0.02, (len(DAYS), 3)), index=DAYS,
                       columns=["B", "M_LS", "M_LO"])
HOLDING_THE_LEDGER = """
import os, sys, time
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
from swarms.trading.store import Store
kind, location, window_id, definition_sha256 = sys.argv[1:]
store = Store.local(location) if kind == "local" else Store.postgres(location)
store.claim_runner(window_id=window_id, definition_sha256=definition_sha256)
print("holding", flush=True)
time.sleep(60)
"""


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


def claim(store):
    return store.claim_runner(window_id=WINDOW_ID, definition_sha256=DEFINITION_SHA256)


def claimed_soon(store, seconds=10):
    """The server lets go of a dead runner's session lock once it notices the connection is gone."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            return claim(store)
        except AnotherRunner:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def calls_of(store, number=1):
    return [(record.step.name, record.step.batch_sequence, record.outcome) for record in store.calls(WINDOW_ID, number)]


def seed_cap_trials(store, count):
    """An ended first campaign that used `count` of the window's cap trials."""
    campaign = store.declare_loop_campaign(window_id=WINDOW_ID, number=1, search_start=SEARCH[0], search_end=SEARCH[1],
                                           declaration={"input_sets": ["P"], "provider": "anthropic",
                                                        "holdout_overlap_months": 0},
                                           campaign_limit=10)
    seeded = StrategySpec.model_validate(momentum_spec(24)).model_dump(mode="json")
    batch = store.declare_batch(campaign, sequence=1, hypothesis={"id": "h1"},
                                runs=[RunDeclaration(spec=seeded) for _ in range(count)])
    for trial in batch.pending:
        store.record_failure(trial.id, "seeded")
    store.end_campaign(campaign, reason="batch_limit", judge=lambda trial_count: Verdict(record={"seeded": True}))
    store.record_narrative(campaign, ended={"campaign": 1, "reason": "batch_limit", "batches": 1, "trials_completed": 0,
                                            "trials_failed": count, "trial_count": count, "bar": None, "best_dsr": None,
                                            "pbo": None, "candidates": 0})


def planned_specs(prompt, bank):
    return [run.spec for run in planned_runs(Plan.model_validate(plan(prompt)), bank=bank, input_sets=["P"],
                                             timeframes=[24])]


def test_a_campaign_drafts_declares_executes_reviews_and_narrates_its_batches_until_its_budget_ends_it(open_store):
    store = open_store()
    adapter, backtests = scripted(), SyntheticBacktests()
    ended = runner(store, adapter=adapter, backtests=backtests).run_campaign()
    (campaign,) = store.cap_campaigns(WINDOW_ID)
    assert (ended.campaign_id, ended.reason, ended.trials, ended.trial_count) == (campaign.id, "budget", 10, 10)
    reviews = [prompt for role, prompt in adapter.asked if prompt.startswith("Review batch")]
    assert [(batch.sequence, batch.hypothesis, batch.review) for batch in store.batches(campaign.id)] == [
        (sequence, campaign.declaration["hypotheses"][1 - sequence % 2],
         {"text": f"reviewed {sha256(prompt.encode()).hexdigest()[:16]}"})
        for sequence, prompt in enumerate(reviews, 1)]
    trials = store.campaign_trials(campaign.id)
    bank = campaign.declaration["hypotheses"]
    assert [trial.spec for trial in trials] == [*planned_specs("Plan batch 1 of campaign 1", bank),
                                                *planned_specs("Plan batch 2 of campaign 1", bank)]
    assert {(trial.status, trial.summary["commit"]) for trial in trials} == {("completed", COMMIT)}
    assert calls_of(store) == [("drafting", 0, "answered"), ("planning", 1, "answered"), ("review", 1, "answered"),
                               ("planning", 2, "answered"), ("review", 2, "answered"), ("narrative", 0, "answered")]
    assert len(adapter.asked) == 6 and len(backtests.runs) == 10
    narrative = adapter.asked[-1][1]
    assert store.narratives(WINDOW_ID) == {campaign.id: f"narrated {sha256(narrative.encode()).hexdigest()[:16]}"}
    assert set(backtests.spans) == {CampaignSpan(*SEARCH, ("P",))}
    assert ended.verdict["pbo_status"] == "computed" and set(ended.verdict["gates"]) == {trial.id for trial in trials}
    assert [candidate.trial_id for candidate in store.candidates(campaign.id)] == ended.verdict["candidates"]
    assert store.trial_count(campaign.id) == 10


def test_a_declaration_records_its_provenance_models_cutoffs_holdout_overlap_input_sets_and_hypothesis_bank(open_store):
    store = open_store()
    runner(store).run_campaign()
    (campaign,) = store.cap_campaigns(WINDOW_ID)
    declaration = dict(campaign.declaration)
    (drafting,) = [record for record in store.calls(WINDOW_ID, 1) if record.step.name == "drafting"]
    assert declaration.pop("drafting") == {"attempt_id": drafting.id, "prompt_sha256": drafting.prompt_sha256}
    assert declaration.pop("schemas") == {kind: schema_sha256(model) for kind, model in ANSWERS.items()}
    astra = {"model": "gpt-6-astra", "knowledge_cutoff": "2026-04-30", "holdout_overlap_months": 7}
    assert declaration == {
        "number": 1, "provider": "openai", "provider_note": None, "holdout_overlap_months": 8,
        "roles": {"openai.drafter": astra, "openai.planner": astra,
                  "openai.reporter": {"model": "gpt-6.1-sol", "knowledge_cutoff": "2026-05-31",
                                      "holdout_overlap_months": 8}},
        "code_version": CODE_VERSION, "roles_sha256": ROLES_SHA256, "manifest_sha256": MANIFEST_SHA256,
        "deployed_commit": COMMIT, "token_budget": LOOP_SETTINGS.token_budget, "call_budget": LOOP_SETTINGS.call_budget,
        "call_ceiling": LOOP_SETTINGS.call_ceiling, "cap_trials_left": LOOP_SETTINGS.trial_cap,
        "significance": {"dsr_threshold": 0.8, "annualization_days": 365},
        "theme": DRAFT["theme"], "input_sets": ["P"], "timeframes": [24],
        "hypotheses": [{"id": f"h{number}"} | hypothesis for number, hypothesis in enumerate(DRAFT["hypotheses"], 1)]}
    assert (campaign.search_start, campaign.search_end) == SEARCH


def test_a_campaigns_holdout_overlap_is_the_windows_running_maximum_since_its_prompts_carry_earlier_campaigns_text(
        open_store):
    store = open_store()
    looped = runner(store)
    for _ in range(3):
        looped.run_campaign()
    declarations = [campaign.declaration for campaign in store.cap_campaigns(WINDOW_ID)]
    assert [(declaration["provider"], max(role["holdout_overlap_months"] for role in declaration["roles"].values()),
             declaration["holdout_overlap_months"]) for declaration in declarations] == [
        ("openai", 8, 8), ("anthropic", 9, 9), ("openai", 8, 9)]
    assert [message.payload["holdout_overlap_months"] for message in store.operator_messages(WINDOW_ID)
            if message.kind == "campaign_declared"] == [8, 9, 9]


@pytest.mark.parametrize("cutoff,months", [(date(2026, 4, 30), 7), (date(2026, 6, 30), 9), (date(2026, 4, 15), 7),
                                           (date(2025, 9, 30), 0), (date(2025, 10, 1), 1), (date(2027, 3, 1), 12)])
def test_the_holdout_overlap_counts_the_holdout_months_that_begin_within_a_models_knowledge(cutoff, months):
    assert holdout_overlap_months(cutoff, synthetic_definition()) == months


def test_a_campaigns_span_starts_at_the_latest_first_day_of_its_inputs_and_ends_at_the_holdout():
    starts = [("klines", "2022-10-01T00:00Z"), ("mark_prices", "2022-10-01T00:00Z"), ("funding", "2022-10-01T00:00Z"),
              ("premium_index", "2022-11-01T00:00Z"), ("metrics", "2023-12-01T08:00Z")]
    definition = synthetic_definition(input_starts=[{"symbol": "AAAUSDT", "input": name, "start": start}
                                                    for name, start in starts])
    assert campaign_span(definition, ["P"]) == CampaignSpan(*SEARCH, ("P",))
    assert campaign_span(definition, ["F", "P"]) == CampaignSpan(datetime(2022, 11, 1, tzinfo=UTC), SEARCH[1],
                                                                 ("P", "F"))
    assert campaign_span(definition, ["X", "P"]).start == datetime(2023, 12, 2, tzinfo=UTC)


def test_a_crash_after_any_durable_write_resumes_to_the_ledger_an_uninterrupted_run_reaches(directory):
    reference = CrashingStore(local_with_bot(directory / "reference.sqlite3"))
    reference_adapter = scripted(planned=proposing)
    assert runner(reference, adapter=reference_adapter).run() == "paused"
    expected = ledger_view(reference.store)
    reference.store.close()
    boundaries = set()
    for after in range(1, reference.writes + 1):
        path = directory / f"crashed-after-{after}.sqlite3"
        crashing, crashed_adapter = CrashingStore(local_with_bot(path), after), scripted(planned=proposing)
        with pytest.raises(Crash):
            runner(crashing, adapter=crashed_adapter).run()
        crashing.store.close()
        resumed_store, resumed_adapter = local_with_bot(path), scripted(planned=proposing)
        assert runner(resumed_store, adapter=resumed_adapter).run() == "paused"
        assert ledger_view(resumed_store) == expected, f"crash after write {after}, {crashing.crashed_after}"
        lost = [record for number in (1, 2) for record in resumed_store.calls(WINDOW_ID, number)
                if record.outcome == "lost"]
        assert len(lost) == (crashing.crashed_after == "begin_call")
        assert len(crashed_adapter.asked) + len(resumed_adapter.asked) == len(reference_adapter.asked)
        resumed_store.close()
        boundaries.add(crashing.crashed_after)
    assert boundaries == set(WRITES) - {"record_failure", "record_stop"}
    assert reference.writes == 2 * 40 + 1 and reference.written[-1] == "pause_window"


def test_a_crash_after_any_write_resumes_to_the_uninterrupted_ledger_when_a_plan_crosses_the_token_budget(directory):
    one_campaign = LOOP_SETTINGS.model_copy(update={"campaign_limit": 1})

    def campaign(store):
        adapter = scripted(tokens=TOKENS_CROSSING_THE_BUDGET_WITH_A_PLAN)
        assert runner(store, adapter=adapter, settings=one_campaign).run() == "campaign_limit"
        return adapter

    reference = CrashingStore(local_with_bot(directory / "reference.sqlite3"))
    asked = campaign(reference)
    expected = ledger_view(reference.store)
    reference.store.close()
    (ended,) = expected["campaigns"]
    assert ended["end"][:2] == ("budget", 10) and [review is None for _, _, review in ended["batches"]] == [False, True]
    for after in range(1, reference.writes + 1):
        path = directory / f"crashed-after-{after}.sqlite3"
        crashing = CrashingStore(local_with_bot(path), after)
        with pytest.raises(Crash):
            campaign(crashing)
        crashing.store.close()
        resumed = local_with_bot(path)
        resumed_asked = campaign(resumed)
        assert ledger_view(resumed) == expected, f"crash after write {after}, {crashing.crashed_after}"
        assert len(resumed_asked.asked) <= len(asked.asked)
        resumed.close()


def test_an_answer_lost_after_the_provider_gave_it_is_asked_again_and_the_ledger_keeps_both_attempts(open_store):
    reference = open_store("reference.sqlite3")
    runner(reference).run_campaign()
    store = open_store()
    answers, died = scripted(), []

    def dies_once_the_planner_answered(role, prompt):
        reply = answers.script(role, prompt)
        if role.endswith("planner") and not died:
            died.append(prompt)
            raise Crash
        return reply

    with pytest.raises(Crash):
        runner(store, adapter=ScriptedAdapter(dies_once_the_planner_answered)).run_campaign()
    store.close()
    resumed = open_store()
    runner(resumed).run_campaign()
    assert ledger_view(resumed) == ledger_view(reference)
    assert [record.outcome for record in resumed.calls(WINDOW_ID, 1) if record.step.name == "planning"][:2] == [
        "lost", "answered"]


def test_a_second_runner_cannot_start_while_one_holds_the_ledger(open_store):
    holding, second = open_store(), open_store()
    holding.bind_window(WINDOW_ID, DEFINITION_SHA256)
    claim(holding)
    adapter = scripted()
    with pytest.raises(AnotherRunner):
        runner(second, adapter=adapter).run_campaign()
    assert adapter.asked == [] and second.cap_campaigns(WINDOW_ID) == [] and second.calls(WINDOW_ID, 1) == []
    holding.close()
    assert runner(second).run_campaign().reason == "budget"


@pytest.mark.parametrize("kind", ["local", "postgres"])
def test_a_runner_process_holds_the_ledger_for_its_whole_life(kind, directory):
    def held(location):
        holder = subprocess.Popen([sys.executable, "-c", HOLDING_THE_LEDGER, kind, location, WINDOW_ID,
                                   DEFINITION_SHA256], cwd=ROOT, stdout=subprocess.PIPE, text=True)
        store = Store.local(location) if kind == "local" else Store.postgres(location)
        try:
            assert holder.stdout.readline().strip() == "holding"
            with pytest.raises(AnotherRunner):
                claim(store)
        finally:
            holder.kill()
            holder.wait()
        try:
            claimed_soon(store)
        finally:
            store.close()

    if kind == "local":
        bound = local_with_bot(directory / "ledger.sqlite3")
        bound.bind_window(WINDOW_ID, DEFINITION_SHA256)
        bound.close()
        held(str(directory / "ledger.sqlite3"))
        return
    with postgres_ledger(server_url(), windows={WINDOW_ID: DEFINITION_SHA256}) as ledger:
        held(ledger.runner)


def test_the_runner_refuses_to_start_unless_its_math_libraries_run_single_threaded(open_store, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    store = open_store()
    with pytest.raises(RunnerRefused, match="OMP_NUM_THREADS=1"):
        runner(store).run_campaign()
    claim(open_store())


def test_a_new_campaign_needs_its_windows_newest_approved_code_version_and_model_configuration(open_store):
    store = open_store()
    newer = approvals(synthetic_definition(), versions=(CODE_VERSION, "d" * 64))
    adapter = scripted()
    with pytest.raises(Unapproved):
        runner(store, adapter=adapter, approved=newer).run_campaign()
    assert adapter.asked == [] and store.cap_campaigns(WINDOW_ID) == []


def test_a_resumed_campaign_runs_exactly_its_recorded_code_version_and_model_configuration(open_store):
    crashing = CrashingStore(open_store("crashed.sqlite3"), after=7)
    with pytest.raises(Crash):
        runner(crashing).run_campaign()
    assert crashing.crashed_after == "declare_batch"
    crashing.store.close()
    store = open_store("crashed.sqlite3")
    newer = approvals(synthetic_definition(), versions=(CODE_VERSION, "d" * 64),
                      configurations=(ROLES_SHA256, "e" * 64))
    for deployment in (Deployment("d" * 64, "e" * 64), Deployment(CODE_VERSION, "e" * 64), Deployment("d" * 64,
                                                                                                    ROLES_SHA256)):
        adapter = scripted()
        with pytest.raises(Stopped, match="unapproved_resume: campaign 1: A resumed campaign needs its recorded"):
            runner(store, adapter=adapter, approved=newer, deployment=deployment).run_campaign()
        assert adapter.asked == []
    stopped = [message.payload for message in store.operator_messages(WINDOW_ID) if message.kind == "stopped"]
    assert len(stopped) == 3 and {payload["reason"] for payload in stopped} == {"unapproved_resume"}
    resumed = runner(store, approved=newer)
    assert resumed.run_campaign().reason == "budget"
    with pytest.raises(Unapproved, match="newest"):
        resumed.run_campaign()


def test_approval_files_are_trusted_only_when_root_alone_can_write_them_and_their_directory(tmp_path):
    from swarms.trading.approvals import Approvals

    directory = tmp_path / "schwarma"
    directory.mkdir()
    directory.chmod(0o755)
    expected = approvals(synthetic_definition())
    paths = {"code_versions": directory / "code-versions.toml",
             "model_configurations": directory / "model-configurations.toml"}
    paths["code_versions"].write_text(expected.code_versions.render())
    paths["model_configurations"].write_text(expected.model_configurations.render())
    for path in paths.values():
        path.chmod(0o644)
    owner = os.getuid()
    assert trusted_approvals(**paths, owner=owner) == Approvals.load(*paths.values()) == expected
    with pytest.raises(RunnerRefused, match="owned by root"):
        trusted_approvals(**paths, owner=owner + 1)
    for target, mode in ((paths["code_versions"], 0o664), (paths["model_configurations"], 0o646), (directory, 0o775)):
        target.chmod(mode)
        with pytest.raises(RunnerRefused, match=re.escape(str(target))):
            trusted_approvals(**paths, owner=owner)
        target.chmod(0o755 if target == directory else 0o644)
    linked = directory / "linked.toml"
    linked.symlink_to(paths["code_versions"])
    with pytest.raises(RunnerRefused, match="linked.toml"):
        trusted_approvals(code_versions=linked, model_configurations=paths["model_configurations"], owner=owner)
    with pytest.raises(RunnerRefused, match="missing"):
        trusted_approvals(code_versions=directory / "absent.toml", model_configurations=paths["model_configurations"],
                          owner=owner)


def test_the_window_stops_at_its_campaign_limit_and_a_restart_does_not_lift_it(open_store):
    store = open_store()
    adapter = scripted(tokens=LOOP_SETTINGS.token_budget // 2)
    assert runner(store, adapter=adapter).run() == "campaign_limit"
    ends = store.campaign_ends(WINDOW_ID).values()
    assert len(store.cap_campaigns(WINDOW_ID)) == LOOP_SETTINGS.campaign_limit == store.counted_campaigns(WINDOW_ID)
    assert {(end.reason, end.trials) for end in ends} == {("budget", 5)} and len(adapter.asked) == 3 * 10
    assert {batch.review for campaign in store.cap_campaigns(WINDOW_ID) for batch in store.batches(campaign.id)} == {
        None}
    store.close()
    restarted, again = open_store(), scripted()
    assert runner(restarted, adapter=again).run() == "campaign_limit" and again.asked == []
    assert [message.payload for message in restarted.operator_messages(WINDOW_ID)
            if message.kind == "window_stopped"] == [
        {"stop": "campaign_limit", "cap_trials": 50, "campaigns": 10, "forward_slots_used": 0}]


def test_the_window_stops_at_its_trial_cap_and_a_restart_does_not_lift_it(open_store):
    store = open_store()
    seed_cap_trials(store, LOOP_SETTINGS.trial_cap - 5)
    stopping = runner(store, adapter=scripted(tokens=1_000))
    ended = stopping.run_campaign()
    assert (ended.reason, ended.trials, store.cap_trial_count(WINDOW_ID)) == ("trial_cap", 5, LOOP_SETTINGS.trial_cap)
    assert stopping.run_campaign() == "trial_cap"
    store.close()
    restarted, again = open_store(), scripted()
    assert runner(restarted, adapter=again).run() == "trial_cap" and again.asked == []


def test_a_batch_that_does_not_fit_the_trial_cap_ends_its_campaign_and_the_window_stays_at_its_cap(open_store):
    store = open_store()
    seed_cap_trials(store, LOOP_SETTINGS.trial_cap - 6)
    stopping = runner(store, adapter=scripted(tokens=1_000, size=9))
    ended = stopping.run_campaign()
    assert (ended.reason, ended.trials, store.cap_trial_count(WINDOW_ID)) == ("trial_cap", 0,
                                                                             LOOP_SETTINGS.trial_cap - 6)
    assert calls_of(store, 2) == [("drafting", 0, "answered"), ("planning", 1, "answered")]
    assert stopping.run() == "trial_cap"
    assert store.narratives(WINDOW_ID)[ended.campaign_id] is None


def test_the_window_stops_once_its_forward_slots_are_used_but_a_running_campaign_finishes_first(open_store, directory):
    crashing = CrashingStore(open_store(), after=7)
    with pytest.raises(Crash):
        runner(crashing).run_campaign()
    crashing.store.close()
    store = open_store()
    trials = store.campaign_trials(store.cap_campaigns(WINDOW_ID)[0].id)
    with sqlite3.connect(directory / "ledger.sqlite3") as connection:
        for position, trial in enumerate(trials, 1):
            connection.execute("insert into forward_slots (trial_id, window_id, position, admitted_at) values "
                               "(?, ?, ?, ?)", (trial.id, WINDOW_ID, position, "2026-10-21T00:00:00.000000+00:00"))
    resumed = runner(store)
    assert resumed.run_campaign().reason == "budget"
    assert resumed.run() == "forward_slots"


def test_a_drafter_that_stays_invalid_declares_and_ends_its_campaign_without_trials_or_a_narrative(open_store):
    store = open_store()
    ended = runner(store, adapter=scripted(draft={"theme": "no hypotheses"})).run_campaign()
    (campaign,) = store.cap_campaigns(WINDOW_ID)
    assert (ended.reason, ended.trials, ended.verdict) == ("workflow_failure", 0, None)
    assert campaign.declaration["drafting_failure"] == "workflow_failure"
    assert not {"hypotheses", "input_sets", "drafting"} & set(campaign.declaration)
    assert (campaign.search_start, campaign.search_end) == SEARCH
    assert calls_of(store) == [("drafting", 0, "invalid")] * (1 + LOOP_SETTINGS.model_error_retries)
    assert store.narratives(WINDOW_ID) == {campaign.id: None} and store.counted_campaigns(WINDOW_ID) == 0


def test_a_planner_that_stays_invalid_ends_its_campaign_as_a_workflow_failure_with_its_batches_judged(open_store):
    def invents_a_hypothesis(prompt, size):
        planned = plan(prompt, size)
        return planned | {"hypothesis": "h9"} if "Plan batch 2 " in prompt else planned

    store = open_store()
    ended = runner(store, adapter=scripted(tokens=1_000, planned=invents_a_hypothesis)).run_campaign()
    assert (ended.reason, ended.trials) == ("workflow_failure", 5)
    errors = [record.error for record in store.calls(WINDOW_ID, 1) if record.outcome == "invalid"]
    assert len(errors) == 1 + LOOP_SETTINGS.model_error_retries and all("h9" in error for error in errors)


def test_a_planner_that_reruns_a_declared_structure_under_another_hypothesis_gets_the_refusal_back(open_store):
    def repeats_the_first_structure(prompt, size):
        planned = plan(prompt, size)
        if "Plan batch 2 " in prompt and "declared this strategy structure" not in prompt:
            return plan(prompt.replace("Plan batch 2 ", "Plan batch 1 "), size) | {"hypothesis": "h2"}
        return planned

    store = open_store()
    adapter = scripted(planned=repeats_the_first_structure)
    ended = runner(store, adapter=adapter).run_campaign()
    planning = [record for record in store.calls(WINDOW_ID, 1) if record.step == record.step.model_copy(
        update={"name": "planning", "batch_sequence": 2})]
    assert [record.outcome for record in planning] == ["invalid", "answered"]
    assert planning[0].error.startswith("Batch 1 declared this strategy structure under h1")
    assert (ended.trials, [batch.hypothesis["id"] for batch in store.batches(ended.campaign_id)]) == (10, ["h1", "h2"])


def test_the_runner_runs_a_batch_only_once_the_bot_has_recorded_its_journal_line_as_delivered(directory):
    path = directory / "ledger.sqlite3"
    backtests, polls = SyntheticBacktests(), []
    bot = journal_bot(lambda: Store.local(path))

    def bot_on_every_second_poll(seconds):
        polls.append((seconds, len(backtests.runs)))
        if len(polls) % 2 == 0:
            bot(seconds)

    store = Store.local(path, sleep=bot_on_every_second_poll)
    try:
        ended = runner(store, backtests=backtests).run_campaign()
    finally:
        store.close()
    assert (ended.reason, ended.trials) == ("budget", 10)
    assert polls == [(JOURNAL_POLL_SECONDS, 0)] * 2 + [(JOURNAL_POLL_SECONDS, 5)] * 2


def test_a_trial_the_engine_refuses_is_a_failed_trial_that_still_counts(open_store):
    def one_refused(prompt, size):
        planned = plan(prompt, size)
        centre = planned["centre"]
        return planned | {"centre": centre | {"nodes": [
            centre["nodes"][0] | {"params": [{"name": "hours", "value": 4320}]}, *centre["nodes"][1:]]}}

    store = open_store()
    adapter = scripted(planned=one_refused)
    ended = runner(store, adapter=adapter).run_campaign()
    trials = store.campaign_trials(ended.campaign_id)
    assert [trial.status for trial in trials].count("failed") == 2 and ended.trial_count == 10
    assert [trial.spec["nodes"][0]["params"]["hours"] for trial in trials[:5]] == [4320, 1320, 1440, 2160,
                                                                                    REFUSED_LOOKBACK]
    assert trials[4].summary == {"error": "the engine refused the spec"}
    review = next(prompt for _, prompt in adapter.asked if prompt.startswith("Review batch 1"))
    assert "Variations: 5 declared, 4 completed, 1 failed;" in review
    assert set(ended.verdict["pbo_excluded"]) == {trial.id for trial in trials if trial.status == "failed"}


def test_a_campaign_ends_after_its_batch_limit(open_store):
    store = open_store()
    ended = runner(store, adapter=scripted(tokens=1_000)).run_campaign()
    assert (ended.reason, ended.trials) == ("batch_limit", 5 * LOOP_SETTINGS.batch_limit)
    assert [batch.sequence for batch in store.batches(ended.campaign_id)] == list(
        range(1, LOOP_SETTINGS.batch_limit + 1))


class KilledOnOneTrial(SyntheticBacktests):
    """The kernel kills the runner whenever it runs the first batch's trial with a 48-hour lookback."""

    def run(self, span, spec, symbol):
        nodes = {node["id"]: node for node in spec["nodes"]}
        if nodes["ret"]["params"]["hours"] == 48 and nodes["up"]["params"]["threshold"] == EDGE_THRESHOLD:
            raise Crash("killed")
        return super().run(span, spec, symbol)


class RaisingOnOneTrial(SyntheticBacktests):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def run(self, span, spec, symbol):
        if spec["nodes"][0]["params"]["hours"] == 48:
            if self.error is None:
                return super().run(span, spec, symbol) | {"trades": float("nan")}
            raise self.error
        return super().run(span, spec, symbol)


@pytest.mark.parametrize("error,recorded", [
    (MemoryError("the pooled panel needs 41 GiB"), "MemoryError: the pooled panel needs 41 GiB"),
    (ZeroDivisionError(), "ZeroDivisionError"),
    (None, "Out of range float values are not JSON compliant")],
    ids=["memory", "unexpected", "unrecordable-summary"])
def test_any_exception_while_running_a_trial_or_recording_its_summary_fails_that_trial_and_it_still_counts(
        open_store, error, recorded):
    store = open_store()
    ended = runner(store, backtests=RaisingOnOneTrial(error)).run_campaign()
    trials = store.campaign_trials(ended.campaign_id)
    failed = [trial for trial in trials if trial.status == "failed"]
    assert (ended.reason, ended.trials, ended.trial_count, len(failed)) == ("budget", 10, 10, 2)
    assert {trial.summary["error"] for trial in failed} == {recorded}


def test_a_trial_the_runner_dies_running_on_every_start_fails_after_its_interrupted_starts_and_still_counts(
        open_store):
    store = open_store()
    for _ in range(LOOP_SETTINGS.interruptions_before_failure):
        with pytest.raises(Crash):
            runner(store, backtests=KilledOnOneTrial()).run_campaign()
    (killed,) = [trial for trial in store.campaign_trials(store.cap_campaigns(WINDOW_ID)[0].id)
                 if trial.status is None and trial.spec["nodes"][0]["params"]["hours"] == 48]
    assert store.trial_starts(killed.id) == LOOP_SETTINGS.interruptions_before_failure
    ended = runner(store, backtests=KilledOnOneTrial()).run_campaign()
    trials = {trial.id: trial for trial in store.campaign_trials(ended.campaign_id)}
    assert (ended.reason, ended.trials, ended.trial_count) == ("budget", 10, 10)
    assert trials[killed.id].status == "failed" and trials[killed.id].summary == {
        "error": "the runner stopped 3 times while running this trial"}
    assert [trial.status for trial in trials.values()].count("failed") == 1
    assert store.trial_starts(killed.id) == LOOP_SETTINGS.interruptions_before_failure


@pytest.mark.parametrize("error", [ValueError("Unbounded collateral-sensitive liquidation"),
                                   MemoryError("cannot allocate the reference portfolios")],
                         ids=["engine-refusal", "memory"])
def test_a_drafted_span_whose_reference_portfolios_fail_declares_a_campaign_that_ends_as_a_workflow_failure(
        open_store, error):
    class FailingReferences(SyntheticBacktests):
        def references(self, span):
            raise error

    store = open_store()
    adapter = scripted()
    assert runner(store, adapter=adapter, backtests=FailingReferences()).run() == "paused"
    campaigns = store.cap_campaigns(WINDOW_ID)
    assert [(campaign.declaration["number"], campaign.declaration["drafting_failure"]) for campaign in campaigns] == [
        (1, "workflow_failure"), (2, "workflow_failure")]
    assert all(str(error) in campaign.declaration["drafting_error"] for campaign in campaigns)
    assert {(end.reason, end.trials) for end in store.campaign_ends(WINDOW_ID).values()} == {("workflow_failure", 0)}
    assert [calls_of(store, number) for number in (1, 2)] == [[("drafting", 0, "answered")]] * 2
    assert store.active_pauses(WINDOW_ID) == ["failures"]


def test_a_drafted_span_the_runner_dies_computing_on_every_start_ends_its_campaign_as_a_workflow_failure(open_store):
    class KilledComputingReferences(SyntheticBacktests):
        def references(self, span):
            raise Crash("killed")

    store = open_store()
    for _ in range(LOOP_SETTINGS.interruptions_before_failure):
        with pytest.raises(Crash):
            runner(store, backtests=KilledComputingReferences()).run_campaign()
    assert store.cap_campaigns(WINDOW_ID) == []
    assert store.reference_starts(WINDOW_ID, 1) == LOOP_SETTINGS.interruptions_before_failure
    ended = runner(store, backtests=KilledComputingReferences()).run_campaign()
    (campaign,) = store.cap_campaigns(WINDOW_ID)
    assert (ended.reason, ended.trials, campaign.declaration["drafting_failure"]) == ("workflow_failure", 0,
                                                                                    "workflow_failure")
    assert campaign.declaration["drafting_error"] == (
        "the runner stopped 3 times while computing the drafted span's reference portfolios")
    assert calls_of(store) == [("drafting", 0, "answered")]


def test_a_batch_report_that_raises_ends_its_campaign_as_a_workflow_failure_without_a_verdict_or_candidates(
        open_store, monkeypatch):
    from swarms.trading.loop import runner as loop_runner

    reported = []

    def fails_for_the_second_batch(trials, references, trial_count, *, settings, earlier):
        reported.append(trials[0].batch_id)
        if len(set(reported)) == 2:
            raise ZeroDivisionError("division by zero")
        return batch_report(trials, references, trial_count, settings=settings, earlier=earlier)

    monkeypatch.setattr(loop_runner, "batch_report", fails_for_the_second_batch)
    store = open_store()
    ended = runner(store, backtests=SyntheticBacktests(FACTORS)).run_campaign()
    assert (ended.reason, ended.trials) == ("workflow_failure", 10)
    assert ended.verdict == {"error": "the report of batch 2 failed: ZeroDivisionError: division by zero",
                             "candidates": []}
    assert store.candidates(ended.campaign_id) == []
    assert [batch.review is None for batch in store.batches(ended.campaign_id)] == [False, True]
    assert store.narratives(WINDOW_ID)[ended.campaign_id].startswith("narrated")


@pytest.mark.parametrize("failing", ["judge", "references"])
def test_a_verdict_that_raises_ends_its_campaign_as_a_workflow_failure_with_the_error_and_no_candidates(
        open_store, monkeypatch, failing):
    from swarms.trading.loop import runner as loop_runner

    class FailingAtTheEnd(SyntheticBacktests):
        """References that fail once both batches ran and the second one's review has read them."""

        def references(self, span):
            if len(self.runs) == 10:
                self.read_after_the_runs = getattr(self, "read_after_the_runs", 0) + 1
                if self.read_after_the_runs == 2:
                    raise RuntimeError("singular matrix")
            return super().references(span)

    def failing_judge(*arguments, **keywords):
        raise RuntimeError("singular matrix")

    backtests = FailingAtTheEnd(FACTORS) if failing == "references" else SyntheticBacktests(FACTORS)
    if failing == "judge":
        monkeypatch.setattr(loop_runner, "judge", failing_judge)
    store = open_store()
    ended = runner(store, backtests=backtests).run_campaign()
    what = "the verdict" if failing == "judge" else "the reference portfolios"
    assert (ended.reason, ended.trials, ended.trial_count) == ("workflow_failure", 10, 10)
    assert ended.verdict == {"error": f"{what} failed: RuntimeError: singular matrix", "candidates": []}
    assert store.candidates(ended.campaign_id) == []
    (payload,) = [message.payload for message in store.operator_messages(WINDOW_ID) if message.kind == "campaign_ended"]
    assert (payload["reason"], payload["candidates"], payload["best_dsr"]) == ("workflow_failure", 0, None)


@pytest.mark.parametrize("after", [6, 7, 12, 19, 37, 38, 39, 40])
def test_a_campaign_resumes_on_postgres_as_the_runner_role_to_the_ledger_an_uninterrupted_local_run_reaches(
        open_store, after):
    one_campaign = LOOP_SETTINGS.model_copy(update={"campaign_limit": 1})
    local = open_store()
    assert runner(local, adapter=scripted(planned=proposing), settings=one_campaign).run() == "campaign_limit"
    with postgres_ledger(server_url(), windows={WINDOW_ID: DEFINITION_SHA256}) as ledger:
        crashing = CrashingStore(runner_with_bot(ledger), after)
        try:
            with pytest.raises(Crash):
                runner(crashing, adapter=scripted(planned=proposing), settings=one_campaign).run()
        finally:
            crashing.store.close()
        store = runner_with_bot(ledger)
        try:
            assert runner(store, adapter=scripted(planned=proposing), settings=one_campaign).run() == "campaign_limit"
            assert ledger_view(store) == ledger_view(local)
        finally:
            store.close()


def proposing_repeats(prompt, size):
    """Plans whose batches 1 and 2 propose one block, the second time in other capitals, and whose batch 3 proposes a
    block the language has."""
    planned = plan(prompt, size)
    names = {1: "funding_skew", 2: "Funding_Skew", 3: "ema"}
    batch, _ = planned_batch(prompt)
    return planned | {"proposal": PROPOSAL | {"name": names[batch]}} if batch in names else planned


def test_a_proposal_named_like_a_block_or_a_filed_proposal_is_not_filed_and_the_next_planner_is_told_why(open_store):
    store, adapter = open_store(), scripted(tokens=1_000, planned=proposing_repeats)
    runner(store, adapter=adapter).run_campaign()
    assert [record.proposal["name"] for record in store.block_proposals(WINDOW_ID)] == ["funding_skew"]
    fourth = next(prompt for _, prompt in adapter.asked if prompt.startswith("Plan batch 4 "))
    for expected in ("- funding_skew, with batch 1 of campaign 1: the skew of funding rates across coins; waiting for "
                     "the operator",
                     "- Funding_Skew, with batch 2 of campaign 1: not filed, since its name repeats a filed proposal",
                     "- ema, with batch 3 of campaign 1: not filed, since its name repeats a building block"):
        assert expected in fourth, expected


STOP_REFUSED = ("A campaign may end before its batch limit from batch 3 on, and only while none of its trials clears a "
                "DSR of 0.80 at the current trial count; plan this batch")


def stopping_at(stop_batch, *, edge):
    """Plans that end the campaign at `stop_batch`, and plan the batch instead once that is refused: the harness's
    plans when `edge`, else batches that test h2 without an edge."""
    def planned(prompt, size):
        batch, _ = planned_batch(prompt)
        if batch == stop_batch and "Your previous answer was invalid" not in prompt:
            return {"hypothesis": None, "centre": None, "varied": None, "size": None, "proposal": None,
                    "end_campaign": "both hypotheses met their disproof"}
        if edge:
            return plan(prompt, size)
        centre = momentum_spec(72 if batch <= len(HORIZONS) else 96, horizon=HORIZONS[(batch - 1) % len(HORIZONS)],
                               threshold=PLAIN_THRESHOLD, condition="ge")
        return {"hypothesis": "h2", "centre": variation(centre), "varied": ["nodes.ret.hours"], "size": 5,
                "proposal": None, "end_campaign": None}
    return planned


def refused_stops(store):
    return [call.error for call in store.calls(WINDOW_ID, 1) if call.step.name == "planning" and call.outcome == "invalid"]


def test_a_planner_ends_its_campaign_from_batch_3_while_no_trial_has_reached_the_dsr_threshold(open_store):
    store, adapter = open_store(), scripted(tokens=1_000, planned=stopping_at(3, edge=False))
    ended = runner(store, adapter=adapter).run_campaign()
    assert (ended.reason, ended.trials) == ("planner_stop", 10)
    assert "ended by its planner after 2 batches, saying: both hypotheses met their disproof" in adapter.asked[-1][1]


def test_a_planner_stop_before_batch_3_is_refused_and_the_planner_plans_the_batch_instead(open_store):
    store = open_store()
    ended = runner(store, adapter=scripted(tokens=1_000, planned=stopping_at(2, edge=False))).run_campaign()
    assert ended.reason != "planner_stop" and refused_stops(store) == [STOP_REFUSED]


def test_a_planner_stop_once_a_trial_has_reached_the_dsr_threshold_is_refused(open_store):
    store = open_store()
    ended = runner(store, adapter=scripted(tokens=1_000, planned=stopping_at(3, edge=True))).run_campaign()
    assert ended.reason != "planner_stop" and refused_stops(store) == [STOP_REFUSED]


def seed_campaign_2s_first_batch(store, search_start):
    """An ended campaign 1 over a span from `search_start` whose one batch ran exactly the trials campaign 2's first
    plan holds."""
    campaign = store.declare_loop_campaign(window_id=WINDOW_ID, number=1, search_start=search_start,
                                           search_end=SEARCH[1], declaration={"input_sets": ["P"], "provider": "anthropic",
                                                                              "holdout_overlap_months": 0},
                                           campaign_limit=10)
    runs = planned_runs(Plan.model_validate(plan("Plan batch 1 of campaign 2")),
                        bank=hypothesis_bank(Draft.model_validate(DRAFT)), input_sets=["P"], timeframes=[24])
    batch = store.declare_batch(campaign, sequence=1, hypothesis={"id": "h1"}, runs=runs)
    for trial in batch.pending:
        store.record_failure(trial.id, "seeded")
    store.end_campaign(campaign, reason="batch_limit", judge=lambda trial_count: Verdict(record={"seeded": True}))
    store.record_narrative(campaign, ended={"campaign": 1, "reason": "batch_limit", "batches": 1, "trials_completed": 0,
                                            "trials_failed": len(runs), "trial_count": len(runs), "bar": None,
                                            "best_dsr": None, "pbo": None, "candidates": 0})


def test_a_batch_repeating_a_campaign_over_the_same_span_is_refused(open_store):
    store = open_store()
    seed_campaign_2s_first_batch(store, SEARCH[0])
    ended = runner(store, adapter=scripted()).run_campaign()
    errors = [call.error for call in store.calls(WINDOW_ID, 2) if call.outcome == "invalid"]
    assert ended.reason == "workflow_failure" and errors and all("repeats a trial" in error for error in errors)


def test_a_batch_repeating_a_campaign_over_another_span_runs(open_store):
    store = open_store()
    seed_campaign_2s_first_batch(store, SEARCH[0] + timedelta(days=30))
    ended = runner(store, adapter=scripted()).run_campaign()
    assert ended.reason == "budget" and ended.trials == 10
