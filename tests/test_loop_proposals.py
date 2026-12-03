"""The operator's host command for building-block proposals (D13): list them and record each one's disposition."""
import io
import json

import pytest

from swarms.trading.loop.proposals import OWNER_LEDGER, main
from swarms.trading.store import LEDGER_SOCKET
from tests.journal_bot import local_with_bot
from tests.loop_harness import (CODE_VERSION, WINDOW_ID, approvals, fast_directory, proposing, runner, scripted,
                                synthetic_definition)

NEWER, UNAPPROVED = "d" * 64, "e" * 64


@pytest.fixture(autouse=True)
def pinned_threads(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


@pytest.fixture
def ledger(tmp_path):
    with fast_directory(tmp_path) as directory:
        path = directory / "ledger.sqlite3"
        store = local_with_bot(path)
        try:
            looped = runner(store, adapter=scripted(planned=proposing))
            looped.run_campaign()
            looped.run_campaign()
        finally:
            store.close()
        yield path


def command(ledger, *arguments, versions=(CODE_VERSION, NEWER)):
    out = io.StringIO()
    code = main(["--window", WINDOW_ID, *arguments], open_store=lambda conninfo: local_with_bot(ledger),
                load_approvals=lambda: approvals(synthetic_definition(), versions=versions), out=out)
    return code, out.getvalue()


def batches(ledger):
    store = local_with_bot(ledger)
    try:
        return [record.batch_id for record in store.block_proposals(WINDOW_ID)]
    finally:
        store.close()


def test_the_command_logs_in_as_the_ledger_owner_by_default():
    assert OWNER_LEDGER == f"{LEDGER_SOCKET} user=schwarma_owner"


def test_the_operator_lists_the_proposals_with_their_dispositions(ledger):
    code, out = command(ledger, "list")
    listed = [json.loads(line) for line in out.splitlines()]
    assert code == 0 and [(item["campaign"], item["batch_sequence"], item["proposal"]["name"], item["decision"])
                          for item in listed] == [(1, 1, "funding_skew_1", None), (2, 1, "funding_skew_2", None)]
    assert listed[0]["proposal"]["code_sketch"] == "skew(funding)"


def test_a_proposal_is_declined_or_approved_once_with_a_later_approved_code_version(ledger):
    first, second = batches(ledger)
    assert command(ledger, "decline", first) == (0, "funding_skew_1: declined\n")
    with pytest.raises(SystemExit, match="declined already"):
        command(ledger, "approve", first, "--code-version", NEWER)
    for refused, error in ((UNAPPROVED, "no approved code version"), (CODE_VERSION, "after the one its campaign ran")):
        with pytest.raises(SystemExit, match=error):
            command(ledger, "approve", second, "--code-version", refused)
    assert command(ledger, "approve", second, "--code-version", NEWER) == (0, "funding_skew_2: approved\n")
    store = local_with_bot(ledger)
    try:
        assert [(record.decision, record.approved_code_version) for record in store.block_proposals(WINDOW_ID)] == [
            ("declined", None), ("approved", NEWER)]
        assert store.waiting_proposals(WINDOW_ID) == []
    finally:
        store.close()


def test_a_batch_without_a_proposal_takes_no_disposition(ledger):
    with pytest.raises(SystemExit, match="no proposal from batch never-declared"):
        command(ledger, "decline", "never-declared")
