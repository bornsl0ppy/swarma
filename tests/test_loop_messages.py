"""Every message the runner sends is an outbox row written with the change it reports (5.7's seam)."""
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from swarms.trading.loop.calls import BrokenCredentials, CallFailed, Reply, ScriptedAdapter, UsageLimited
from swarms.trading.loop.runner import Stopped
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.store import MESSAGE_KEYS, CampaignEnd
from tests.journal_bot import local_with_bot
from tests.loop_harness import DAYS, WINDOW_ID, SyntheticBacktests, fast_directory, proposing, runner, scripted
from tests.test_loop_providers import Clock, failing
from tests.test_loop_runner import seed_cap_trials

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


def test_the_loop_writes_every_kind_of_operator_message_with_exactly_its_payload(directory):
    store, stopped = local_with_bot(directory / "ledger.sqlite3"), local_with_bot(directory / "stopped.sqlite3")
    exhausted, refused = local_with_bot(directory / "exhausted.sqlite3"), local_with_bot(directory / "refused.sqlite3")
    clock = Clock()
    try:
        planner_limited = failing("openai.planner", UsageLimited(clock.now + timedelta(hours=4)),
                                  adapter=scripted(planned=proposing))
        looped = runner(store, adapter=planner_limited, backtests=SyntheticBacktests(FACTORS), clock=clock,
                        sleep=clock.sleep)
        assert [isinstance(looped.run_campaign(), CampaignEnd) for _ in range(2)] == [True, True]
        assert looped.run_campaign() == "paused"
        for proposal in store.block_proposals(WINDOW_ID):
            store.record_disposition(proposal.batch_id, decision="declined")
        assert store.resume_window(WINDOW_ID)["cleared"] == ["review"]
        broken = failing("openai.drafter", BrokenCredentials("To use Codex with your ChatGPT plan, sign in again"))
        with pytest.raises(BrokenCredentials):
            runner(store, adapter=broken, backtests=SyntheticBacktests(FACTORS), clock=clock,
                   sleep=clock.sleep).run_campaign()
        seed_cap_trials(stopped, LOOP_SETTINGS.trial_cap - 4)
        assert runner(stopped).run() == "trial_cap"
        planner_down = failing("openai.planner", CallFailed("schwarma-ask exited 1: bad gateway"),
                               times=LOOP_SETTINGS.call_failures_before_end)
        assert runner(exhausted, adapter=planner_down, clock=clock, sleep=clock.sleep).run_campaign().reason == (
            "workflow_failure")
        refused.bind_window(WINDOW_ID, "8" * 64)
        with pytest.raises(Stopped):
            runner(refused).run_campaign()
        messages = [message for ledger in (store, stopped, exhausted, refused)
                    for message in ledger.operator_messages(WINDOW_ID)]
    finally:
        for ledger in (store, stopped, exhausted, refused):
            ledger.close()
    assert {message.kind for message in messages} == set(MESSAGE_KEYS)
    assert all(set(message.payload) == MESSAGE_KEYS[message.kind] for message in messages)
    first = {message.kind: message.payload for message in reversed(messages)}
    assert first["usage_wait"] == {"provider": "openai", "role": "openai.planner", "reset_at": "2026-10-21T16:00:00Z"}
    assert first["reseed"] == {"provider": "openai",
                               "detail": "To use Codex with your ChatGPT plan, sign in again"}
    assert first["paused"] == {"kind": "review", "proposals": ["funding_skew_1", "funding_skew_2"], "failures": None}
    assert first["candidate_queued"]["campaign"] == 1 and first["candidate_queued"]["rank"] == 1
    assert first["campaign_ended"]["campaign"] == 1 and first["campaign_ended"]["narrative"].startswith("narrated")
    assert first["campaign_declared"] | {"models": None} == {
        "campaign": 1, "provider": "openai", "provider_note": None, "models": None, "holdout_overlap_months": 8,
        "theme": "carry and momentum", "hypotheses": 2, "input_sets": ["P"], "timeframes": [24],
        "cap_trials_left": LOOP_SETTINGS.trial_cap, "campaigns_left": LOOP_SETTINGS.campaign_limit,
        "drafting_failure": None}
    assert first["window_stopped"] == {"stop": "trial_cap", "cap_trials": LOOP_SETTINGS.trial_cap - 4,
                                       "campaigns": 1, "forward_slots_used": 0}
    assert first["call_failures"] == {"provider": "openai", "role": "openai.planner",
                                      "step": {"campaign": 1, "batch": 1, "name": "planning"},
                                      "failures": LOOP_SETTINGS.call_failures_before_end,
                                      "last_error": "schwarma-ask exited 1: bad gateway"}
    assert first["stopped"]["reason"] == "database_window"
    kinds = [message.kind for message in messages]
    assert kinds.index("campaign_declared") < kinds.index("journal") < kinds.index("candidate_queued") < kinds.index(
        "campaign_ended")


def test_a_campaigns_end_message_carries_its_numbers_and_the_reporters_narrative(directory):
    store = local_with_bot(directory / "ledger.sqlite3")
    adapter = scripted()
    try:
        ended = runner(store, adapter=adapter, backtests=SyntheticBacktests(FACTORS)).run_campaign()
        narrative = adapter.asked[-1][1]
        assert narrative.startswith(f"Narrate the end of campaign 1 of window {WINDOW_ID}.")
        (payload,) = [message.payload for message in store.operator_messages(WINDOW_ID)
                      if message.kind == "campaign_ended"]
        verdict = ended.verdict
        assert payload == {
            "campaign": 1, "reason": "budget", "batches": 2, "trials_completed": 10, "trials_failed": 0,
            "trial_count": 10, "bar": payload["bar"], "best_dsr": max(gate["dsr"] for gate in verdict["gates"].values()),
            "pbo": verdict["pbo"], "candidates": len(verdict["candidates"]),
            "narrative": store.narratives(WINDOW_ID)[ended.campaign_id]}
        assert payload["bar"] > 0 and f"{payload['trial_count']:,}" in narrative
    finally:
        store.close()


def test_a_narrative_that_stays_invalid_leaves_it_empty_and_the_end_is_still_reported(directory):
    store = local_with_bot(directory / "ledger.sqlite3")
    answers = scripted()

    def no_narrative(role, prompt):
        reply = answers.script(role, prompt)
        return Reply("{}", tokens=1) if prompt.startswith("Narrate") else reply

    try:
        ended = runner(store, adapter=ScriptedAdapter(no_narrative)).run_campaign()
        assert store.narratives(WINDOW_ID) == {ended.campaign_id: None}
        assert [record.outcome for record in store.calls(WINDOW_ID, 1) if record.step.name == "narrative"] == [
            "invalid"] * (1 + LOOP_SETTINGS.model_error_retries)
        (payload,) = [message.payload for message in store.operator_messages(WINDOW_ID)
                      if message.kind == "campaign_ended"]
        assert payload["narrative"] is None and payload["reason"] == "budget"
        assert isinstance(runner(store).run_campaign(), CampaignEnd)
    finally:
        store.close()
