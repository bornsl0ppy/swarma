"""Campaigns alternate model providers; one down or limited at a campaign boundary passes the campaign to the other,
and a running campaign never switches (D26, 5.6 steps 1 and 8)."""
from datetime import datetime, timedelta, timezone

import pytest

from swarms.trading.loop.calls import BrokenCredentials, CallFailed, ScriptedAdapter, UsageLimited
from swarms.trading.loop.settings import LOOP_SETTINGS
from tests.journal_bot import local_with_bot
from tests.loop_harness import WINDOW_ID, Crash, CrashingStore, fast_directory, ledger_view, runner, scripted

NOW = datetime(2026, 10, 21, 12, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def pinned_threads(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


@pytest.fixture
def directory(tmp_path):
    with fast_directory(tmp_path) as found:
        yield found


class Clock:
    def __init__(self):
        self.now, self.waits = NOW, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += timedelta(seconds=seconds)


def failing(role, failure, times=1, adapter=None):
    """A scripted provider whose `role` fails its first calls with `failure`, then answers as usual."""
    answers, failed = adapter or scripted(), []

    def answer(asked_role, prompt):
        if asked_role == role and len(failed) < times:
            failed.append(prompt)
            raise failure
        return answers.script(asked_role, prompt)

    return ScriptedAdapter(answer)


def providers(store):
    return [(campaign.declaration["number"], campaign.declaration["provider"], campaign.declaration["provider_note"])
            for campaign in store.cap_campaigns(WINDOW_ID)]


def roles_asked(store, number):
    return {record.caller.role for record in store.calls(WINDOW_ID, number)}


def test_campaigns_alternate_providers_and_each_campaign_asks_only_its_own(directory):
    store = local_with_bot(directory / "ledger.sqlite3")
    try:
        looped = runner(store)
        ends = [looped.run_campaign() for _ in range(3)]
        assert [end.reason for end in ends] == ["budget"] * 3
        assert providers(store) == [(1, "openai", None), (2, "anthropic", None), (3, "openai", None)]
        assert roles_asked(store, 2) == {"anthropic.drafter", "anthropic.planner", "anthropic.reporter"}
        assert roles_asked(store, 3) == {"openai.drafter", "openai.planner", "openai.reporter"}
        declared = [message.payload for message in store.operator_messages(WINDOW_ID)
                    if message.kind == "campaign_declared"]
        assert [(payload["provider"], payload["models"]) for payload in declared][1] == ("anthropic", {
            "anthropic.drafter": "claude-opus-5-5", "anthropic.planner": "claude-opus-5-5",
            "anthropic.reporter": "claude-sonnet-5-5"})
    finally:
        store.close()


def test_the_first_provider_can_be_anthropic(directory):
    store = local_with_bot(directory / "ledger.sqlite3")
    try:
        runner(store, first_provider="anthropic").run_campaign()
        assert providers(store) == [(1, "anthropic", None)]
        with pytest.raises(ValueError):
            runner(store, first_provider="mistral")
    finally:
        store.close()


def test_a_provider_limited_at_a_campaign_boundary_passes_that_campaign_to_the_other_without_waiting(directory):
    store, clock = local_with_bot(directory / "ledger.sqlite3"), Clock()
    reset = NOW + timedelta(hours=5)
    try:
        looped = runner(store, adapter=failing("anthropic.drafter", UsageLimited(reset)), clock=clock,
                        sleep=clock.sleep)
        for _ in range(3):
            looped.run_campaign()
        assert providers(store) == [(1, "openai", None),
                                    (2, "openai", "anthropic was usage-limited until 2026-10-21T17:00:00Z"),
                                    (3, "anthropic", None)]
        assert [(record.caller.role, record.outcome) for record in store.calls(WINDOW_ID, 2)][:2] == [
            ("anthropic.drafter", "usage_limit"), ("openai.drafter", "answered")]
        assert clock.waits == [] and "usage_wait" not in {message.kind for message in
                                                          store.operator_messages(WINDOW_ID)}
        declared = [message.payload for message in store.operator_messages(WINDOW_ID)
                    if message.kind == "campaign_declared"]
        assert declared[1]["provider_note"] == "anthropic was usage-limited until 2026-10-21T17:00:00Z"
    finally:
        store.close()


def test_a_limit_that_has_passed_by_a_restart_keeps_the_preferred_provider(directory):
    path, clock = directory / "ledger.sqlite3", Clock()
    store = local_with_bot(path)
    adapter = failing("anthropic.drafter", UsageLimited(NOW + timedelta(hours=1)))
    try:
        runner(store, adapter=adapter, clock=clock, sleep=clock.sleep).run_campaign()
        store.close()
        store = CrashingStore(local_with_bot(path), after=2)
        with pytest.raises(Crash):
            runner(store, adapter=adapter, clock=clock, sleep=clock.sleep).run_campaign()
        assert store.crashed_after == "end_call"
        store.store.close()
        clock.now += timedelta(hours=2)
        store = local_with_bot(path)
        runner(store, clock=clock, sleep=clock.sleep).run_campaign()
        assert providers(store)[1] == (2, "anthropic", None)
    finally:
        store.close()


def test_a_provider_down_at_a_campaign_boundary_passes_that_campaign_to_the_other_at_once(directory):
    store, clock = local_with_bot(directory / "ledger.sqlite3"), Clock()
    try:
        looped = runner(store, adapter=failing("anthropic.drafter", CallFailed("schwarma-ask exited 1: bad gateway")),
                        clock=clock, sleep=clock.sleep)
        assert [looped.run_campaign().reason for _ in range(2)] == ["budget", "budget"]
        assert providers(store) == [(1, "openai", None),
                                    (2, "openai", "anthropic's call failed: schwarma-ask exited 1: bad gateway")]
        assert clock.waits == [] and [(record.caller.role, record.outcome) for record in store.calls(WINDOW_ID, 2)][
            :2] == [("anthropic.drafter", "call_failure"), ("openai.drafter", "answered")]
    finally:
        store.close()


def test_a_running_campaign_asks_a_failing_call_again_after_waits_and_ends_as_a_workflow_failure_after_too_many(
        directory):
    store, clock = local_with_bot(directory / "ledger.sqlite3"), Clock()
    limit = LOOP_SETTINGS.call_failures_before_end
    try:
        ended = runner(store, adapter=failing("openai.planner", CallFailed("schwarma-ask exited 1: the call exceeded "
                                                                           "its 3600 s bound"), times=limit),
                       clock=clock, sleep=clock.sleep).run_campaign()
        assert (ended.reason, ended.trials) == ("workflow_failure", 0)
        assert [record.outcome for record in store.calls(WINDOW_ID, 1) if record.step.name == "planning"] == [
            "call_failure"] * limit
        assert clock.waits == [minutes * 60 for minutes in (2, 4, 8, 16, 32, 60, 60)]
        assert [message.payload for message in store.operator_messages(WINDOW_ID)
                if message.kind == "call_failures"] == [
            {"provider": "openai", "role": "openai.planner", "step": {"campaign": 1, "batch": 1, "name": "planning"},
             "failures": limit, "last_error": "schwarma-ask exited 1: the call exceeded its 3600 s bound"}]
        assert runner(store, clock=clock, sleep=clock.sleep).run_campaign().reason == "budget"
    finally:
        store.close()


@pytest.mark.parametrize("outcome", [UsageLimited(NOW + timedelta(days=5)), CallFailed("schwarma-ask exited 1: bad "
                                                                                       "gateway"),
                                     BrokenCredentials("Please sign in again")],
                         ids=["usage-limit", "call-failure", "broken-credentials"])
def test_an_ended_campaigns_narrative_never_holds_the_boundary_for_its_provider(directory, outcome):
    store, clock = local_with_bot(directory / "ledger.sqlite3"), Clock()
    answers = scripted()

    def narrative_unavailable(role, prompt):
        if role == "openai.reporter" and prompt.startswith("Narrate"):
            raise outcome
        return answers.script(role, prompt)

    try:
        looped = runner(store, adapter=ScriptedAdapter(narrative_unavailable), clock=clock, sleep=clock.sleep)
        first = looped.run_campaign()
        assert store.narratives(WINDOW_ID) == {first.campaign_id: None}
        assert [message.payload["narrative"] for message in store.operator_messages(WINDOW_ID)
                if message.kind == "campaign_ended"] == [None]
        assert looped.run_campaign().reason == "budget" and providers(store)[1] == (2, "anthropic", None)
        assert clock.waits == [] and [record.outcome for record in store.calls(WINDOW_ID, 1)
                                      if record.step.name == "narrative"] == [
            {UsageLimited: "usage_limit", CallFailed: "call_failure", BrokenCredentials: "broken_credentials"}[
                type(outcome)]]
        alerts = [message.kind for message in store.operator_messages(WINDOW_ID) if message.kind in ("reseed",
                                                                                                    "usage_wait")]
        assert alerts == (["reseed"] if isinstance(outcome, BrokenCredentials) else [])
    finally:
        store.close()


def test_a_running_campaign_waits_out_its_providers_limit_instead_of_switching(directory):
    store, clock = local_with_bot(directory / "ledger.sqlite3"), Clock()
    try:
        ended = runner(store, adapter=failing("openai.planner", UsageLimited(NOW + timedelta(hours=4))), clock=clock,
                       sleep=clock.sleep).run_campaign()
        assert ended.reason == "budget" and providers(store) == [(1, "openai", None)]
        assert roles_asked(store, 1) == {"openai.drafter", "openai.planner", "openai.reporter"}
        assert clock.waits == [4 * 3600]
        assert [(message.kind, message.payload) for message in store.operator_messages(WINDOW_ID)
                if message.kind == "usage_wait"] == [
            ("usage_wait", {"provider": "openai", "role": "openai.planner", "reset_at": "2026-10-21T16:00:00Z"})]
    finally:
        store.close()


def test_when_both_providers_are_limited_the_campaign_waits_for_the_one_it_passed_to(directory):
    store, clock = local_with_bot(directory / "ledger.sqlite3"), Clock()
    adapter = failing("anthropic.drafter", UsageLimited(NOW + timedelta(hours=2)),
                      adapter=failing("openai.drafter", UsageLimited(NOW + timedelta(hours=6)), times=1))
    try:
        looped = runner(store, first_provider="anthropic", adapter=adapter, clock=clock, sleep=clock.sleep)
        looped.run_campaign()
        assert providers(store) == [(1, "openai", "anthropic was usage-limited until 2026-10-21T14:00:00Z")]
        assert clock.waits == [6 * 3600]
        assert [message.payload["role"] for message in store.operator_messages(WINDOW_ID)
                if message.kind == "usage_wait"] == ["openai.drafter"]
    finally:
        store.close()


def test_a_crash_at_any_write_around_a_provider_switch_resumes_to_the_uninterrupted_ledger(directory):
    def limited_once():
        return failing("anthropic.drafter", UsageLimited(NOW + timedelta(hours=5)))

    def two_campaigns(store, adapter):
        clock = Clock()
        assert runner(store, adapter=adapter, clock=clock, sleep=clock.sleep,
                      settings=LOOP_SETTINGS.model_copy(update={"campaign_limit": 2})).run() == "campaign_limit"

    reference = CrashingStore(local_with_bot(directory / "reference.sqlite3"))
    two_campaigns(reference, limited_once())
    expected = ledger_view(reference.store)
    reference.store.close()
    for after in range(1, reference.writes + 1):
        path = directory / f"crashed-after-{after}.sqlite3"
        crashing = CrashingStore(local_with_bot(path), after)
        with pytest.raises(Crash):
            two_campaigns(crashing, limited_once())
        crashing.store.close()
        resumed = local_with_bot(path)
        two_campaigns(resumed, limited_once())
        assert ledger_view(resumed) == expected, f"crash after write {after}, {crashing.crashed_after}"
        resumed.close()
