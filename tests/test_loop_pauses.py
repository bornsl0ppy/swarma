"""The window's pauses and stops at campaign boundaries (5.6 steps 1, 6 and 7; 5.7): two failed campaigns in a row,
proposals waiting after two campaigns, the operator's /pause, and the stops only a protocol change lifts."""
import pytest

from swarms.trading.loop.calls import ScriptedAdapter
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.store import CampaignEnd
from tests.journal_bot import local_with_bot
from tests.loop_harness import (WINDOW_ID, Crash, CrashingStore, fast_directory, ledger_view, proposing, runner,
                                scripted)
from tests.test_loop_runner import seed_cap_trials

NEWER = "d" * 64
INVALID_DRAFT = {"theme": "no hypotheses"}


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


def payloads(store, kind):
    return [message.payload for message in store.operator_messages(WINDOW_ID) if message.kind == kind]


def test_two_failed_campaigns_in_a_row_pause_the_window_until_the_operator_resumes_it(open_store):
    store = open_store()
    broken = scripted(draft=INVALID_DRAFT)
    assert runner(store, adapter=broken).run() == "paused"
    assert [(campaign.declaration["number"], campaign.declaration["provider"], campaign.declaration["drafting_failure"])
            for campaign in store.cap_campaigns(WINDOW_ID)] == [(1, "openai", "workflow_failure"),
                                                                 (2, "anthropic", "workflow_failure")]
    assert store.counted_campaigns(WINDOW_ID) == 0 and store.active_pauses(WINDOW_ID) == ["failures"]
    failures = [{"campaign": 1, "reason": "workflow_failure"}, {"campaign": 2, "reason": "workflow_failure"}]
    assert payloads(store, "paused") == [{"kind": "failures", "proposals": [], "failures": failures}]
    assert [payload["drafting_failure"] for payload in payloads(store, "campaign_declared")] == ["workflow_failure"] * 2
    store.close()
    restarted, again = open_store(), scripted()
    assert runner(restarted, adapter=again).run() == "paused" and again.asked == []
    assert len(payloads(restarted, "paused")) == 1
    assert restarted.resume_window(WINDOW_ID) == {"cleared": ["failures"], "waiting_proposals": []}
    assert runner(restarted, adapter=scripted(draft=INVALID_DRAFT)).run_campaign().reason == "workflow_failure"
    healthy = runner(restarted).run_campaign()
    assert isinstance(healthy, CampaignEnd) and healthy.reason == "budget"
    assert restarted.counted_campaigns(WINDOW_ID) == 1 and restarted.active_pauses(WINDOW_ID) == []


def test_campaigns_that_end_without_a_batch_short_of_the_cap_are_failures_that_never_count_toward_the_limit(
        open_store):
    store = open_store()
    assert runner(store, adapter=scripted(tokens=LOOP_SETTINGS.token_budget)).run() == "paused"
    assert {(end.reason, end.trials) for end in store.campaign_ends(WINDOW_ID).values()} == {("budget", 0)}
    assert payloads(store, "paused")[0]["failures"] == [{"campaign": 1, "reason": "budget"},
                                                        {"campaign": 2, "reason": "budget"}]
    assert store.counted_campaigns(WINDOW_ID) == 0


def test_a_failure_between_two_healthy_campaigns_does_not_pause_the_window(open_store):
    store = open_store()
    runner(store).run_campaign()
    runner(store, adapter=scripted(draft=INVALID_DRAFT)).run_campaign()
    assert isinstance(runner(store).run_campaign(), CampaignEnd)
    runner(store, adapter=scripted(draft=INVALID_DRAFT)).run_campaign()
    assert isinstance(runner(store).run_campaign(), CampaignEnd)
    assert store.active_pauses(WINDOW_ID) == [] and store.counted_campaigns(WINDOW_ID) == 3


def test_waiting_proposals_pause_the_window_after_two_campaigns_until_each_has_a_disposition(open_store):
    store = open_store()
    looped = runner(store, adapter=scripted(planned=proposing))
    assert isinstance(looped.run_campaign(), CampaignEnd) and isinstance(looped.run_campaign(), CampaignEnd)
    assert looped.run_campaign() == "paused" and store.active_pauses(WINDOW_ID) == ["review"]
    assert payloads(store, "paused") == [{"kind": "review", "proposals": ["funding_skew_1", "funding_skew_2"],
                                          "failures": None}]
    assert store.resume_window(WINDOW_ID) == {"cleared": [], "waiting_proposals": ["funding_skew_1",
                                                                                  "funding_skew_2"]}
    assert looped.run_campaign() == "paused"
    first, second = store.block_proposals(WINDOW_ID)
    assert (first.campaign_number, first.batch_sequence, first.proposal["name"]) == (1, 1, "funding_skew_1")
    store.record_disposition(first.batch_id, decision="declined")
    store.record_disposition(second.batch_id, decision="approved", code_version=NEWER)
    assert store.resume_window(WINDOW_ID) == {"cleared": ["review"], "waiting_proposals": []}
    assert isinstance(looped.run_campaign(), CampaignEnd)
    assert isinstance(looped.run_campaign(), CampaignEnd)
    assert looped.run_campaign() == "paused"
    assert payloads(store, "paused")[1]["proposals"] == ["funding_skew_3", "funding_skew_4"]
    assert [event.detail for event in store.pause_events(WINDOW_ID) if event.event == "pause"] == [
        {"after_campaign": 2}, {"after_campaign": 4}]


def test_an_operator_pause_takes_effect_at_the_next_campaign_boundary_and_survives_restarts(open_store):
    store = open_store()
    answers = scripted()

    def paused_by_the_operator_mid_campaign(role, prompt):
        if role.endswith("planner"):
            store.pause_window(WINDOW_ID, "operator")
        return answers.script(role, prompt)

    looped = runner(store, adapter=ScriptedAdapter(paused_by_the_operator_mid_campaign))
    assert looped.run_campaign().reason == "budget"
    assert looped.run() == "paused" and payloads(store, "paused") == []
    assert store.window_status(WINDOW_ID)["pauses"] == ["operator"]
    store.close()
    restarted = open_store()
    assert runner(restarted).run() == "paused" and len(restarted.cap_campaigns(WINDOW_ID)) == 1
    assert restarted.resume_window(WINDOW_ID) == {"cleared": ["operator"], "waiting_proposals": []}
    assert runner(restarted).run_campaign().reason == "budget"


def test_a_stop_outranks_a_pause_and_is_reported_once_however_often_the_runner_restarts(open_store):
    store = open_store()
    seed_cap_trials(store, LOOP_SETTINGS.trial_cap - 4)
    store.pause_window(WINDOW_ID, "operator")
    for _ in range(3):
        assert runner(store).run() == "trial_cap"
    assert payloads(store, "window_stopped") == [{"stop": "trial_cap", "cap_trials": LOOP_SETTINGS.trial_cap - 4,
                                                  "campaigns": 1, "forward_slots_used": 0}]
    assert store.window_status(WINDOW_ID)["stop"] == "trial_cap"


def test_a_crash_at_any_write_around_a_failures_pause_resumes_to_the_uninterrupted_ledger(directory):
    reference = CrashingStore(local_with_bot(directory / "reference.sqlite3"))
    assert runner(reference, adapter=scripted(draft=INVALID_DRAFT)).run() == "paused"
    expected = ledger_view(reference.store)
    reference.store.close()
    assert reference.written[-1] == "pause_window"
    for after in range(1, reference.writes + 1):
        path = directory / f"crashed-after-{after}.sqlite3"
        crashing = CrashingStore(local_with_bot(path), after)
        with pytest.raises(Crash):
            runner(crashing, adapter=scripted(draft=INVALID_DRAFT)).run()
        crashing.store.close()
        resumed = local_with_bot(path)
        assert runner(resumed, adapter=scripted(draft=INVALID_DRAFT)).run() == "paused"
        assert ledger_view(resumed) == expected, f"crash after write {after}, {crashing.crashed_after}"
        resumed.close()


def test_a_crash_at_any_write_around_a_stop_resumes_to_the_uninterrupted_ledger(directory):
    def stopped(store):
        seeded = not store.cap_campaigns(WINDOW_ID)
        if seeded:
            seed_cap_trials(store.store if isinstance(store, CrashingStore) else store, LOOP_SETTINGS.trial_cap - 5)
        assert runner(store, adapter=scripted(tokens=1_000)).run() == "trial_cap"

    reference = CrashingStore(local_with_bot(directory / "reference.sqlite3"))
    stopped(reference)
    expected = ledger_view(reference.store)
    reference.store.close()
    assert reference.written[-1] == "record_stop"
    for after in range(1, reference.writes + 1):
        path = directory / f"crashed-after-{after}.sqlite3"
        crashing = CrashingStore(local_with_bot(path), after)
        with pytest.raises(Crash):
            stopped(crashing)
        crashing.store.close()
        resumed = local_with_bot(path)
        stopped(resumed)
        assert ledger_view(resumed) == expected, f"crash after write {after}, {crashing.crashed_after}"
        resumed.close()
