"""The journal barrier (D16) on the entry points beside the runner's batches: a batch's trials run only once the bot has
recorded its journal line as delivered, and a send the bot never recorded holds the batch until the bot sends again."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from swarms.trading.store import JOURNAL_POLL_SECONDS, RunDeclaration, Store
from tests.journal_bot import journal_bot

WINDOW = "window-1"
SEARCH_START, HOLDOUT_START = datetime(2020, 1, 1, tzinfo=timezone.utc), datetime(2025, 10, 1, tzinfo=timezone.utc)
APPROVED, CANDIDATE = "a" * 64, "b" * 64
SUMMARY = {"daily_returns": [0.01, -0.02], "trades": 3}


class Crash(BaseException):
    pass


def explored(path):
    """A ledger whose window has one exploration campaign of three completed trials under the approved version."""
    store = Store.local(path)
    try:
        campaign = store.declare_campaign(window_id=WINDOW, kind="exploration", search_start=SEARCH_START,
                                          search_end=HOLDOUT_START,
                                          declaration={"code_version": APPROVED, "input_sets": ["P"]})
        batch = store.declare_batch(campaign, sequence=1, hypothesis={"id": "h1"},
                                    runs=[RunDeclaration(spec={"variation": number}) for number in range(3)])
        for trial in batch.pending:
            store.record_summary(trial.id, SUMMARY | {"commit": "f" * 40})
    finally:
        store.close()


def verify(store, monkeypatch, ran):
    """The verification re-scores of a candidate, with the child process that replays them in the candidate's checkout
    standing in as one that reproduces every recorded summary."""
    from swarms.trading import verification

    def child(candidate_root, module, *arguments, request=None):
        ran.append(module)
        return [{"trial_id": trial["id"], "status": "completed", "summary": SUMMARY} for trial in request["trials"]]

    monkeypatch.setattr(verification, "candidate_process", child)
    exploration = SimpleNamespace(root="snapshot", manifest=SimpleNamespace(sha256="6" * 64, definition=SimpleNamespace(
        window_id=WINDOW, search_start=SEARCH_START, holdout_start=HOLDOUT_START)))
    return verification.verify_rescores(store, exploration=exploration, approved_versions={APPROVED},
                                        approved_version=APPROVED, approved_commit="f" * 40,
                                        candidate_version=CANDIDATE, candidate_commit="e" * 40,
                                        candidate_root="candidate")


def test_verification_rescores_run_only_once_the_bot_has_recorded_their_journal_line_even_after_a_restart(
        tmp_path, monkeypatch):
    path = tmp_path / "ledger.sqlite3"
    explored(path)
    ran, polls = [], []

    def dies_waiting(seconds):
        polls.append(seconds)
        raise Crash

    store = Store.local(path, sleep=dies_waiting)
    with pytest.raises(Crash):
        verify(store, monkeypatch, ran)
    store.close()
    assert (ran, polls) == ([], [JOURNAL_POLL_SECONDS])
    bot = journal_bot(lambda: Store.local(path))

    def bot_on_the_second_poll(seconds):
        polls.append(seconds)
        assert ran == []
        if len(polls) == 3:
            bot(seconds)

    store = Store.local(path, sleep=bot_on_the_second_poll)
    try:
        verified = verify(store, monkeypatch, ran)
    finally:
        store.close()
    assert (ran, polls) == (["swarms.trading.run_summary"], [JOURNAL_POLL_SECONDS] * 3)
    assert len(verified.sample) == 3 and verified.mismatches == {}


def test_a_crash_between_a_telegram_send_and_its_record_leaves_the_batch_waiting_until_the_bot_sends_it_again(
        tmp_path):
    from operator_bot.bot import OperatorBot
    from operator_bot.bot_api import BotApi
    from tests.test_operator_bot import JOURNAL_CHAT, OPERATOR, TOKEN, Clock, FakeTelegram

    telegram, path = FakeTelegram(), tmp_path / "ledger.sqlite3"
    ledger, passes = Store.local(path), []
    record_delivery = ledger.record_delivery

    def crashes_once_sent(source, message_id):
        del ledger.record_delivery
        raise Crash

    def bot_process(seconds):
        """Each poll a bot process starts, sends what waits and records it; the first one dies in between."""
        bot = OperatorBot(BotApi(TOKEN, telegram.url), ledger, window_id=WINDOW, operator_chat=OPERATOR,
                          journal_chat=JOURNAL_CHAT, state_path=tmp_path / "state.json",
                          token_expiry_path=tmp_path / "claude-token.expires", clock=Clock())
        try:
            bot.step()
        except Crash:
            passes.append(("died", len(telegram.replies(JOURNAL_CHAT))))
            return
        passes.append(("recorded", len(telegram.replies(JOURNAL_CHAT))))

    store = Store.local(path, sleep=bot_process)
    try:
        campaign = store.declare_campaign(window_id=WINDOW, kind="exploration", search_start=SEARCH_START,
                                          search_end=HOLDOUT_START, declaration={"input_sets": ["P"]})
        batch = store.declare_batch(campaign, sequence=1, hypothesis={"id": "h1"},
                                    runs=[RunDeclaration(spec={"variation": number}) for number in range(5)])
        ledger.record_delivery = crashes_once_sent
        assert store.pending_batch(campaign) == batch
        assert passes == [("died", 1), ("recorded", 2)]
        first, second = telegram.replies(JOURNAL_CHAT)
        assert first == second and f"batch={batch.id}" in first
        assert ledger.record_delivery == record_delivery and store.delivered("operator", store.journal_line(batch.id))
    finally:
        store.close()
        ledger.close()
        telegram.server.shutdown()
