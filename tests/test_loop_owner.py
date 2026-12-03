"""The ledger owner's host commands (5.6 step 8): bind the database to a window, and end a campaign the runner stopped
on because it can no longer resume it."""
import io

import pytest

from swarms.trading.approvals import Deployment
from swarms.trading.loop.owner import main
from swarms.trading.loop.runner import Stopped
from swarms.trading.store import AnotherRunner
from tests.journal_bot import local_with_bot
from tests.loop_harness import (CODE_VERSION, DEFINITION_SHA256, ROLES_SHA256, WINDOW_ID, Crash, CrashingStore,
                                approvals, fast_directory, runner, scripted, synthetic_definition)


@pytest.fixture(autouse=True)
def pinned_threads(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


@pytest.fixture
def ledger(tmp_path):
    with fast_directory(tmp_path) as directory:
        yield directory / "ledger.sqlite3"


def owner(ledger, *arguments, versions=(CODE_VERSION,)):
    out = io.StringIO()
    code = main(["--window", WINDOW_ID, *arguments], open_store=lambda conninfo: local_with_bot(ledger),
                load_approvals=lambda: approvals(synthetic_definition(), versions=versions), out=out)
    return code, out.getvalue()


def test_the_owner_binds_the_database_to_the_definition_the_windows_approved_freeze_records(ledger):
    assert owner(ledger, "bind") == (0, f"{WINDOW_ID} bound with definition {DEFINITION_SHA256}\n")
    assert owner(ledger, "bind") == (0, f"{WINDOW_ID} was bound already with definition {DEFINITION_SHA256}\n")
    store = local_with_bot(ledger)
    try:
        assert store.served_windows() == {WINDOW_ID: DEFINITION_SHA256}
        with pytest.raises(ValueError, match="a refreeze version rebinds it"):
            store.bind_window(WINDOW_ID, "8" * 64)
    finally:
        store.close()
    with pytest.raises(SystemExit, match="No code version of fixture-2026 is approved"):
        main(["--window", WINDOW_ID, "bind"], open_store=lambda conninfo: local_with_bot(ledger),
             load_approvals=lambda: approvals(synthetic_definition(), versions=()))


def test_a_campaign_the_runner_cannot_resume_is_ended_by_the_owner_and_the_window_goes_on(ledger):
    crashing = CrashingStore(local_with_bot(ledger), after=7)
    with pytest.raises(Crash):
        runner(crashing).run_campaign()
    assert crashing.crashed_after == "declare_batch"
    crashing.store.close()
    newer = approvals(synthetic_definition(), versions=(CODE_VERSION, "d" * 64))
    stopping = local_with_bot(ledger)
    with pytest.raises(Stopped, match="unapproved_resume"):
        runner(stopping, approved=newer, deployment=Deployment("d" * 64, ROLES_SHA256)).run_campaign()
    stopping.close()
    store = local_with_bot(ledger)
    try:
        held = local_with_bot(ledger)
        held.claim_runner(window_id=WINDOW_ID, definition_sha256=DEFINITION_SHA256)
        with pytest.raises(AnotherRunner):
            owner(ledger, "end-campaign", "1", versions=(CODE_VERSION, "d" * 64))
        held.close()
        with pytest.raises(SystemExit, match="has no campaign 2"):
            owner(ledger, "end-campaign", "2", versions=(CODE_VERSION, "d" * 64))
        assert owner(ledger, "end-campaign", "1", versions=(CODE_VERSION, "d" * 64)) == (
            0, "Campaign 1 ended as a workflow failure with 5 trials, at a trial count of 5\n")
        (campaign,) = store.cap_campaigns(WINDOW_ID)
        end = store.campaign_ends(WINDOW_ID)[campaign.id]
        failure = "campaign 1 was ended by the operator, since the runner could not resume it"
        assert (end.reason, end.trials, end.verdict) == ("workflow_failure", 5, {"error": failure, "candidates": []})
        assert {(trial.status, trial.summary["error"]) for trial in store.campaign_trials(campaign.id)} == {
            ("failed", failure)}
        with pytest.raises(SystemExit, match="ended already"):
            owner(ledger, "end-campaign", "1", versions=(CODE_VERSION, "d" * 64))
        adapter = scripted()
        ended = runner(store, adapter=adapter, approved=newer, deployment=Deployment("d" * 64, ROLES_SHA256)
                       ).run_campaign()
        assert store.narratives(WINDOW_ID)[campaign.id] is None and ended.reason == "budget"
        assert [role for role, prompt in adapter.asked if prompt.startswith("Narrate the end of campaign 1")] == []
        assert store.cap_campaigns(WINDOW_ID)[-1].declaration["code_version"] == "d" * 64
    finally:
        store.close()
