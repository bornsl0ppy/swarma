"""A refreeze in place (D21, decided 2026-11-04): a later code version that binds its window to a new definition, once
every completed trial of the window re-scores identically under it, and the ledger's move to that definition."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from swarms.trading.store import RunDeclaration, Store
from tests.journal_bot import local_with_bot

WINDOW = "window-1"
SEARCH_START, HOLDOUT_START = datetime(2020, 1, 1, tzinfo=timezone.utc), datetime(2025, 10, 1, tzinfo=timezone.utc)
APPROVED, CANDIDATE, COMMIT = "a" * 64, "b" * 64, "e" * 40
SUMMARY = {"daily_returns": [0.01, -0.02], "trades": 3, "flags": []}


def explored(path, completed=25):
    """A ledger serving the window, with one exploration campaign under the approved version: `completed` completed
    trials, more than a seeded sample holds, and one failed trial."""
    store = Store.local(path)
    try:
        store.bind_window(WINDOW, "1" * 64)
        campaign = store.declare_campaign(window_id=WINDOW, kind="exploration", search_start=SEARCH_START,
                                          search_end=HOLDOUT_START,
                                          declaration={"code_version": APPROVED, "input_sets": ["P"]})
        batch = store.declare_batch(campaign, sequence=1, hypothesis={"id": "h1"},
                                    runs=[RunDeclaration(spec={"variation": number}) for number in range(completed + 1)])
        for trial in batch.pending[:completed]:
            store.record_summary(trial.id, SUMMARY | {"commit": "f" * 40})
        store.record_failure(batch.pending[completed].id, "Ambiguous intrabar funding and liquidation order")
        return sorted(trial.id for trial in batch.pending[:completed])
    finally:
        store.close()


def verified(store, monkeypatch, *, reproduced=True, manifest="6" * 64):
    from swarms.trading import verification

    def child(candidate_root, module, *arguments, request=None):
        summary = SUMMARY if reproduced else SUMMARY | {"trades": 4}
        return [{"trial_id": trial["id"], "status": "completed", "summary": summary} for trial in request["trials"]]

    monkeypatch.setattr(verification, "candidate_process", child)
    exploration = SimpleNamespace(root="snapshot", manifest=SimpleNamespace(sha256=manifest, definition=SimpleNamespace(
        window_id=WINDOW, search_start=SEARCH_START, holdout_start=HOLDOUT_START)))
    return verification.verify_rescores(store, exploration=exploration, approved_versions={APPROVED},
                                        approved_version=APPROVED, approved_commit="f" * 40,
                                        candidate_version=CANDIDATE, candidate_commit=COMMIT,
                                        candidate_root="candidate", every_trial=True)


def test_a_refreeze_check_rescores_every_completed_trial_of_the_window_and_its_approval_requires_exactly_them(
        tmp_path, monkeypatch):
    from swarms.trading.confirmation_versions import refreeze_problems

    path = tmp_path / "ledger.sqlite3"
    every = explored(path)
    store = local_with_bot(path)
    try:
        assert refreeze_problems(store, WINDOW, CANDIDATE, COMMIT, {APPROVED}) == [
            f"no maintenance campaign of {WINDOW} re-scored a sample under {CANDIDATE}: run scripts/code_version.py "
            "refreeze first"]
        verification = verified(store, monkeypatch)
        assert list(verification.sample) == every and verification.mismatches == {}
        assert refreeze_problems(store, WINDOW, CANDIDATE, COMMIT, {APPROVED}) == []
        assert refreeze_problems(store, WINDOW, CANDIDATE, COMMIT, {"c" * 64}) == [
            f"{WINDOW} has no completed trial under an approved code version to re-score"]
    finally:
        store.close()


def test_a_refreeze_whose_rescores_differ_or_miss_a_completed_trial_proves_nothing(tmp_path, monkeypatch):
    from swarms.trading.confirmation_versions import refreeze_problems

    path = tmp_path / "ledger.sqlite3"
    every = explored(path, completed=3)
    store = local_with_bot(path)
    try:
        verification = verified(store, monkeypatch, reproduced=False)
        assert set(verification.mismatches) == set(every)
        assert refreeze_problems(store, WINDOW, CANDIDATE, COMMIT, {APPROVED}) == [
            f"the re-score of {trial} differs from its recorded research payload" for trial in every]
        campaign = store.declare_campaign(window_id=WINDOW, kind="exploration", search_start=SEARCH_START,
                                          search_end=HOLDOUT_START,
                                          declaration={"code_version": APPROVED, "input_sets": ["P"]})
        late, = store.declare_batch(campaign, sequence=1, hypothesis={"id": "h1"},
                                    runs=[RunDeclaration(spec={"variation": 99})]).pending
        store.record_summary(late.id, SUMMARY | {"commit": "f" * 40})
        assert (f"maintenance campaign {verification.campaign_id} re-scored {len(every)} trials, not the window's "
                f"{len(every) + 1} completed trials") in refreeze_problems(store, WINDOW, CANDIDATE, COMMIT, {APPROVED})
    finally:
        store.close()


def test_the_owner_rebinds_the_ledger_to_the_newest_freeze_only_from_an_earlier_one(tmp_path):
    from swarms.trading.approvals import Approvals, ApprovedCodeVersion, CodeVersions, ModelConfigurations
    from swarms.trading.loop.owner import main

    def freeze(version, digest, definition):
        return ApprovedCodeVersion(version=version, code_version=digest, commit="f" * 40,
                                   approved_at=datetime(2026, 11, 4, tzinfo=timezone.utc),
                                   definition_sha256=definition, exploration_definition_sha256="8" * 64)

    first, refrozen = freeze(1, APPROVED, "1" * 64), freeze(2, CANDIDATE, "2" * 64)
    path = tmp_path / "ledger.sqlite3"
    explored(path)

    def bind(*versions):
        printed = []
        main(["--ledger", str(path), "--window", WINDOW, "bind"], open_store=Store.local,
             load_approvals=lambda: Approvals(CodeVersions(windows={WINDOW: versions}), ModelConfigurations()),
             out=SimpleNamespace(write=printed.append, flush=lambda: None))
        return "".join(printed)

    assert bind(first) == f"{WINDOW} was bound already with definition {'1' * 64}\n"
    assert bind(first, refrozen) == f"{WINDOW} rebound from definition {'1' * 64} to {'2' * 64}\n"
    store = Store.local(path)
    try:
        assert store.served_windows() == {WINDOW: "2" * 64}
    finally:
        store.close()
    with pytest.raises(ValueError, match="a refreeze version rebinds it"):
        bind(freeze(1, APPROVED, "3" * 64))


def test_a_verification_resumes_only_on_the_snapshot_its_maintenance_campaign_declared(tmp_path, monkeypatch):
    from swarms.trading.verification import CandidateRefused

    path = tmp_path / "ledger.sqlite3"
    explored(path, completed=3)
    store = local_with_bot(path)
    try:
        declared = verified(store, monkeypatch)
        with pytest.raises(CandidateRefused, match=f"declared snapshot {'6' * 64}, not {'7' * 64}"):
            verified(store, monkeypatch, manifest="7" * 64)
        assert verified(store, monkeypatch).campaign_id == declared.campaign_id
    finally:
        store.close()
