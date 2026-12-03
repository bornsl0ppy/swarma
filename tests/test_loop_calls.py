from datetime import date, datetime, timedelta, timezone

import pytest

from swarms.trading.loop.answers import ModelError, Report
from swarms.trading.loop.calls import (AnswerRefused, BrokenCredentials, BudgetExhausted, CallFailed, Calls, Reply,
                                       ScriptedAdapter, UsageLimited, WorkflowFailure, spending)
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.store import Caller, CallStep, Store

STEP = CallStep(window_id="fixture-2026", campaign_number=1, batch_sequence=1, name="review")
CALLER = Caller(role="openai.reporter", model="gpt-6.1-sol", knowledge_cutoff=date(2026, 4, 30), code_version="c" * 64,
                roles_sha256="b" * 64)
PROMPT = "Review batch 1 of campaign 1: 5 of 5 trials completed, 0 failed."
VALID = '{"text": "flat after costs"}'
PAPERS = ({"id": "2212.06888", "version": 6, "submitted": "2024-08-21"},)


class Crash(BaseException):
    pass


class Clock:
    def __init__(self):
        self.now = datetime(2026, 10, 21, 12, tzinfo=timezone.utc)
        self.waits = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += timedelta(seconds=seconds)


def scripted(*replies):
    queue = list(replies)

    def answer(role, prompt):
        reply = queue.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    return ScriptedAdapter(answer)


def never_asked():
    def refuse(role, prompt):
        raise AssertionError(f"{role} was asked again: {prompt}")

    return ScriptedAdapter(refuse)


@pytest.fixture
def store(tmp_path):
    opened = Store.local(tmp_path / "ledger.sqlite3")
    yield opened
    opened.close()


def calls(store, adapter, clock=None, settings=LOOP_SETTINGS):
    clock = clock or Clock()
    return Calls(store, adapter, settings=settings, clock=clock, sleep=clock.sleep)


def test_an_answer_is_stored_in_full_before_the_loop_gets_it_and_a_resumed_step_replays_it(store):
    adapter = scripted(Reply(VALID, usage={"input_tokens": 300, "output_tokens": 20}, tokens=320))
    answered = calls(store, adapter).ask(STEP, CALLER, PROMPT, Report)
    assert answered.value == Report(text="flat after costs") and adapter.asked == [("openai.reporter", PROMPT)]
    (record,) = store.calls("fixture-2026", 1)
    assert (record.id, record.step, record.caller, record.outcome, record.answer, record.tokens, record.papers) == (
        answered.attempt_id, STEP, CALLER, "answered", {"text": "flat after costs"}, 320, [])
    assert record.prompt_bytes == len(PROMPT.encode()) and record.output_bound == LOOP_SETTINGS.output_bound
    assert calls(store, never_asked()).ask(STEP, CALLER, "a prompt rebuilt after a restart", Report) == answered
    assert len(store.calls("fixture-2026", 1)) == 1


def test_an_invalid_answer_gets_its_validation_error_and_two_retries_then_the_step_is_a_workflow_failure(store):
    adapter = scripted(Reply("not json"), Reply('{"text": ""}'), Reply(VALID))
    assert calls(store, adapter).ask(STEP, CALLER, PROMPT, Report).value.text == "flat after costs"
    first, second, third = (prompt for _, prompt in adapter.asked)
    assert first == PROMPT and second.startswith(PROMPT) and third.startswith(PROMPT)
    assert "Invalid JSON" in second and "text" in third and "at least 1 character" in third
    assert [record.outcome for record in store.calls("fixture-2026", 1)] == ["invalid", "invalid", "answered"]
    hopeless = STEP.model_copy(update={"batch_sequence": 2})
    adapter = scripted(*[Reply("{}")] * 3)
    with pytest.raises(WorkflowFailure, match="review"):
        calls(store, adapter).ask(hopeless, CALLER, PROMPT, Report)
    assert len(adapter.asked) == 1 + LOOP_SETTINGS.model_error_retries


def test_a_domain_check_failing_is_a_model_error_like_a_schema_violation_and_sees_the_papers_served(store):
    seen = []

    def no_hedging(review, papers):
        seen.append(papers)
        if "maybe" in review.text:
            raise ModelError("A review states what the batch showed")

    adapter = scripted(Reply('{"text": "maybe flat"}', papers=PAPERS), Reply(VALID))
    assert calls(store, adapter).ask(STEP, CALLER, PROMPT, Report, no_hedging).value.text == "flat after costs"
    assert "A review states what the batch showed" in adapter.asked[1][1] and seen == [PAPERS, ()]
    assert [(record.outcome, record.papers) for record in store.calls("fixture-2026", 1)] == [
        ("invalid", list(PAPERS)), ("answered", [])]


def test_any_exception_from_validating_an_answer_is_a_model_error_recorded_with_its_message(store):
    def overflowing(review, papers):
        if "huge" in review.text:
            raise TypeError("ufunc 'isfinite' not supported for the input types")

    adapter = scripted(Reply('{"text": "huge"}', tokens=10), Reply(VALID, tokens=10))
    assert calls(store, adapter).ask(STEP, CALLER, PROMPT, Report, overflowing).value.text == "flat after costs"
    invalid, answered = store.calls("fixture-2026", 1)
    assert (invalid.outcome, answered.outcome) == ("invalid", "answered")
    assert invalid.error == "TypeError: ufunc 'isfinite' not supported for the input types"
    assert invalid.error in adapter.asked[1][1]


def test_retry_counts_are_read_from_the_records_so_a_restart_resets_none(store):
    with pytest.raises(Crash):
        calls(store, scripted(Reply("{}"), Reply("{}"), Crash())).ask(STEP, CALLER, PROMPT, Report)
    adapter = scripted(Reply("{}"))
    with pytest.raises(WorkflowFailure):
        calls(store, adapter).ask(STEP, CALLER, PROMPT, Report)
    assert [record.outcome for record in store.calls("fixture-2026", 1)] == ["invalid", "invalid", "lost", "invalid"]


def test_an_answer_lost_before_it_was_recorded_is_asked_again_and_debits_its_prompt_and_the_output_bound(store):
    with pytest.raises(Crash):
        calls(store, scripted(Crash())).ask(STEP, CALLER, PROMPT, Report)
    (unfinished,) = store.calls("fixture-2026", 1)
    assert unfinished.outcome is None
    adapter = scripted(Reply(VALID, tokens=320))
    calls(store, adapter).ask(STEP, CALLER, PROMPT, Report)
    lost, answered = store.calls("fixture-2026", 1)
    assert (lost.id, lost.outcome, answered.outcome, answered.attempt) == (unfinished.id, "lost", "answered", 2)
    assert spending(store.calls("fixture-2026", 1)) == spending([lost, answered])
    spent = calls(store, never_asked()).spending("fixture-2026", 1)
    assert (spent.calls, spent.tokens, spent.unmetered_calls) == (
        2, len(PROMPT.encode()) + LOOP_SETTINGS.output_bound + 320, 1)


def test_a_usage_limit_waits_until_its_reset_then_asks_again_and_costs_nothing(store):
    clock = Clock()
    reset = clock.now + timedelta(hours=4)
    adapter = scripted(UsageLimited(reset), Reply(VALID, tokens=320))
    calls(store, adapter, clock).ask(STEP, CALLER, PROMPT, Report)
    assert clock.waits == [4 * 3600] and [prompt for _, prompt in adapter.asked] == [PROMPT, PROMPT]
    limited, answered = store.calls("fixture-2026", 1)
    assert (limited.outcome, limited.reset_at, answered.outcome) == ("usage_limit", reset, "answered")
    assert spending([limited, answered]).calls == 1
    already = STEP.model_copy(update={"batch_sequence": 2})
    calls(store, scripted(UsageLimited(clock.now - timedelta(minutes=5)), Reply(VALID)), clock).ask(
        already, CALLER, PROMPT, Report)
    assert clock.waits[-1] == 60
    assert [(message.kind, message.payload) for message in store.operator_messages("fixture-2026")] == [
        ("usage_wait", {"provider": "openai", "role": "openai.reporter", "reset_at": "2026-10-21T16:00:00Z"})]


def test_only_a_usage_limit_wait_over_three_hours_alerts_the_operator(store):
    clock = Clock()
    for sequence, hours in ((1, 3), (2, 3.01)):
        step = STEP.model_copy(update={"batch_sequence": sequence})
        calls(store, scripted(UsageLimited(clock.now + timedelta(hours=hours)), Reply(VALID)), clock).ask(
            step, CALLER, PROMPT, Report)
    assert [(message.kind, message.payload["reset_at"]) for message in store.operator_messages("fixture-2026")] == [
        ("usage_wait", "2026-10-21T18:00:36Z")]


def test_a_runner_restarted_during_a_usage_limit_wait_sleeps_out_the_rest_before_asking(store):
    clock = Clock()
    reset = clock.now + timedelta(hours=4)

    def interrupted(seconds):
        raise Crash

    with pytest.raises(Crash):
        Calls(store, scripted(UsageLimited(reset)), settings=LOOP_SETTINGS, clock=clock, sleep=interrupted).ask(
            STEP, CALLER, PROMPT, Report)
    clock.now += timedelta(hours=1)
    calls(store, scripted(Reply(VALID)), clock).ask(STEP, CALLER, PROMPT, Report)
    assert clock.waits == [3 * 3600]
    assert [message.kind for message in store.operator_messages("fixture-2026")] == ["usage_wait"]


def test_a_caller_that_would_rather_not_wait_gets_the_usage_limit_back_once_it_is_recorded(store):
    clock = Clock()
    reset = clock.now + timedelta(hours=5)
    with pytest.raises(UsageLimited) as raised:
        calls(store, scripted(UsageLimited(reset, papers=PAPERS)), clock).ask(STEP, CALLER, PROMPT, Report,
                                                                              wait=False)
    assert raised.value.reset_at == reset and clock.waits == []
    with pytest.raises(UsageLimited):
        calls(store, never_asked(), clock).ask(STEP, CALLER, PROMPT, Report, wait=False)
    (limited,) = store.calls("fixture-2026", 1)
    assert (limited.outcome, limited.papers) == ("usage_limit", list(PAPERS))
    assert store.operator_messages("fixture-2026") == []


def test_broken_credentials_are_recorded_with_a_reseed_alert_then_raised_and_asked_again_on_restart(store):
    broken = BrokenCredentials("codex login expired", papers=PAPERS)
    with pytest.raises(BrokenCredentials):
        calls(store, scripted(broken)).ask(STEP, CALLER, PROMPT, Report)
    calls(store, scripted(Reply(VALID, tokens=320))).ask(STEP, CALLER, PROMPT, Report)
    failed, answered = store.calls("fixture-2026", 1)
    assert (failed.outcome, failed.error, failed.papers, answered.attempt) == (
        "broken_credentials", str(broken), list(PAPERS), 2)
    assert calls(store, never_asked()).spending("fixture-2026", 1).tokens == 320
    assert [(message.kind, message.payload) for message in store.operator_messages("fixture-2026")] == [
        ("reseed", {"provider": "openai", "detail": "codex login expired"})]


def test_a_call_failure_is_asked_again_in_process_after_waits_that_double_from_two_minutes_up_to_an_hour(store):
    clock = Clock()
    failures = [CallFailed(f"schwarma-ask exited 1: bad gateway {number}", papers=PAPERS) for number in range(1, 8)]
    adapter = scripted(*failures, Reply(VALID, tokens=320))
    assert calls(store, adapter, clock).ask(STEP, CALLER, PROMPT, Report).value.text == "flat after costs"
    assert clock.waits == [minutes * 60 for minutes in (2, 4, 8, 16, 32, 60, 60)]
    assert [prompt for _, prompt in adapter.asked] == [PROMPT] * 8
    records = store.calls("fixture-2026", 1)
    assert [(record.outcome, record.error) for record in records] == [
        ("call_failure", str(failure)) for failure in failures] + [("answered", None)]
    assert records[0].papers == list(PAPERS) and store.operator_messages("fixture-2026") == []
    assert calls(store, never_asked()).spending("fixture-2026", 1).tokens == 7 * (
        len(PROMPT.encode()) + LOOP_SETTINGS.output_bound) + 320


def test_a_step_whose_calls_keep_failing_ends_its_campaign_as_a_workflow_failure_with_a_call_failures_alert(store):
    clock = Clock()
    limit = LOOP_SETTINGS.call_failures_before_end
    adapter = scripted(*[CallFailed(f"schwarma-ask exited 1: timeout {number}") for number in range(1, limit + 1)])
    with pytest.raises(WorkflowFailure, match=f"review failed {limit} times in a row, the last: schwarma-ask exited 1: "
                                              f"timeout {limit}"):
        calls(store, adapter, clock).ask(STEP, CALLER, PROMPT, Report)
    assert len(adapter.asked) == limit and len(clock.waits) == limit - 1
    assert [(message.kind, message.payload) for message in store.operator_messages("fixture-2026")] == [
        ("call_failures", {"provider": "openai", "role": "openai.reporter",
                           "step": {"campaign": 1, "batch": 1, "name": "review"}, "failures": limit,
                           "last_error": f"schwarma-ask exited 1: timeout {limit}"})]
    with pytest.raises(WorkflowFailure, match="in a row"):
        calls(store, never_asked(), clock).ask(STEP, CALLER, PROMPT, Report)
    assert len(store.operator_messages("fixture-2026")) == 1


def test_call_failures_in_a_row_are_counted_from_the_records_so_a_restart_resets_none(store):
    clock = Clock()
    limit = LOOP_SETTINGS.call_failures_before_end

    def interrupted(seconds):
        raise Crash

    with pytest.raises(Crash):
        Calls(store, scripted(CallFailed("bad gateway")), settings=LOOP_SETTINGS, clock=clock,
              sleep=interrupted).ask(STEP, CALLER, PROMPT, Report)
    adapter = scripted(*[CallFailed("bad gateway")] * (limit - 1))
    with pytest.raises(WorkflowFailure):
        calls(store, adapter, clock).ask(STEP, CALLER, PROMPT, Report)
    assert len(adapter.asked) == limit - 1 and clock.waits[0] == 2 * 60
    assert [message.payload["failures"] for message in store.operator_messages("fixture-2026")] == [limit]


def test_an_answer_breaks_a_run_of_call_failures(store):
    clock = Clock()
    calls(store, scripted(CallFailed("bad gateway"), Reply('{"text": ""}'), CallFailed("bad gateway"), Reply(VALID)),
          clock).ask(STEP, CALLER, PROMPT, Report)
    assert clock.waits == [2 * 60, 2 * 60]


def test_a_caller_that_would_rather_not_wait_gets_a_call_failure_back_once_it_is_recorded(store):
    clock = Clock()
    with pytest.raises(CallFailed, match="bad gateway"):
        calls(store, scripted(CallFailed("bad gateway", papers=PAPERS)), clock).ask(STEP, CALLER, PROMPT, Report,
                                                                                   wait=False)
    with pytest.raises(CallFailed, match="bad gateway"):
        calls(store, never_asked(), clock).ask(STEP, CALLER, PROMPT, Report, wait=False)
    assert clock.waits == [] and [record.outcome for record in store.calls("fixture-2026", 1)] == ["call_failure"]


def test_an_answer_the_wrapper_withheld_for_its_size_is_a_model_error_whose_reason_the_model_gets_back(store):
    withheld = AnswerRefused("the answer is 91,234 bytes; an answer may hold at most 65,536", usage={"tokens": 900},
                             tokens=900, papers=PAPERS)
    adapter = scripted(withheld, Reply(VALID, tokens=320))
    assert calls(store, adapter).ask(STEP, CALLER, PROMPT, Report).value.text == "flat after costs"
    assert str(withheld) in adapter.asked[1][1]
    refused, answered = store.calls("fixture-2026", 1)
    assert (refused.outcome, refused.error, refused.tokens, refused.papers) == ("invalid", str(withheld), 900,
                                                                                list(PAPERS))
    assert calls(store, never_asked()).spending("fixture-2026", 1).tokens == 900 + 320


def test_the_budgets_are_checked_before_every_attempt_unless_the_caller_asks_outside_them(store):
    settings = LOOP_SETTINGS.model_copy(update={"token_budget": 1_000})
    adapter = scripted(Reply("{}", tokens=1_000), Reply(VALID))
    with pytest.raises(BudgetExhausted, match="budget"):
        calls(store, adapter, settings=settings).ask(STEP, CALLER, PROMPT, Report)
    assert len(adapter.asked) == 1
    narrative = STEP.model_copy(update={"batch_sequence": 0, "name": "narrative"})
    assert calls(store, scripted(Reply(VALID)), settings=settings).ask(
        narrative, CALLER, PROMPT, Report, budgeted=False).value.text == "flat after costs"
    unmetered = LOOP_SETTINGS.model_copy(update={"call_budget": 1})
    other = STEP.model_copy(update={"batch_sequence": 3})
    with pytest.raises(BudgetExhausted):
        calls(store, never_asked(), settings=unmetered).ask(other, CALLER, PROMPT, Report)


def test_the_call_ceiling_leaves_no_room_for_another_attempt_and_counts_every_step_of_the_campaign(store):
    settings = LOOP_SETTINGS.model_copy(update={"call_ceiling": 3})
    calls(store, scripted(Reply(VALID)), settings=settings).ask(STEP, CALLER, PROMPT, Report)
    other = STEP.model_copy(update={"batch_sequence": 2})
    adapter = scripted(Reply("{}"), Reply("{}"), Reply(VALID))
    with pytest.raises(BudgetExhausted):
        calls(store, adapter, settings=settings).ask(other, CALLER, PROMPT, Report)
    assert len(adapter.asked) == 2
    assert calls(store, never_asked(), settings=settings).spending("fixture-2026", 1).exhausted(settings)


def test_budgets_count_reported_tokens_and_fall_back_to_counting_calls_where_a_cli_reports_none(store):
    first = STEP
    calls(store, scripted(Reply(VALID, tokens=4_000))).ask(first, CALLER, PROMPT, Report)
    unmetered = STEP.model_copy(update={"batch_sequence": 2})
    calls(store, scripted(Reply(VALID))).ask(unmetered, CALLER, PROMPT, Report)
    spent = calls(store, never_asked()).spending("fixture-2026", 1)
    assert (spent.calls, spent.tokens, spent.unmetered_calls) == (2, 4_000, 1)
    assert not spent.exhausted(LOOP_SETTINGS)
    assert spent.exhausted(LOOP_SETTINGS.model_copy(update={"token_budget": 4_000}))
    assert spent.exhausted(LOOP_SETTINGS.model_copy(update={"call_budget": 1}))


def test_a_limit_already_reset_is_waited_out_briefly_even_by_a_caller_that_would_rather_not_wait(store):
    clock = Clock()
    adapter = scripted(UsageLimited(clock.now - timedelta(minutes=5)), Reply(VALID))
    assert calls(store, adapter, clock).ask(STEP, CALLER, PROMPT, Report, wait=False).value.text == (
        "flat after costs")
    assert clock.waits == [60] and len(adapter.asked) == 2


def test_retries_are_counted_per_role_so_a_provider_that_takes_over_a_step_gets_its_own(store):
    with pytest.raises(UsageLimited):
        calls(store, scripted(Reply("{}"), Reply("{}"), UsageLimited(Clock().now + timedelta(hours=1)))).ask(
            STEP, CALLER, PROMPT, Report, wait=False)
    other = CALLER.model_copy(update={"role": "anthropic.reporter", "model": "claude-sonnet-5-5"})
    adapter = scripted(Reply("{}"), Reply("{}"), Reply(VALID))
    assert calls(store, adapter).ask(STEP, other, PROMPT, Report).value.text == "flat after costs"
    assert [(record.caller.role, record.outcome) for record in store.calls("fixture-2026", 1)] == [
        ("openai.reporter", "invalid"), ("openai.reporter", "invalid"), ("openai.reporter", "usage_limit"),
        ("anthropic.reporter", "invalid"), ("anthropic.reporter", "invalid"), ("anthropic.reporter", "answered")]


def test_a_step_answered_under_another_code_version_or_model_configuration_is_asked_again(store):
    calls(store, scripted(Reply(VALID))).ask(STEP, CALLER, PROMPT, Report)
    approved_later = CALLER.model_copy(update={"code_version": "d" * 64})
    adapter = scripted(Reply('{"text": "asked again"}'))
    assert calls(store, adapter).ask(STEP, approved_later, PROMPT, Report).value.text == "asked again"
    assert [record.caller.code_version for record in store.calls("fixture-2026", 1)] == ["c" * 64, "d" * 64]
