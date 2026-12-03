from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import time
from typing import Callable

from pydantic import BaseModel, ValidationError

from swarms.trading.loop.answers import schema_sha256
from swarms.trading.store import Caller, CallStep, OperatorMessage

MINIMUM_WAIT = timedelta(minutes=1)


@dataclass(frozen=True)
class Reply:
    """What a provider returned for one call: the answer's text, the token usage its CLI reported if any, and the papers
    the paper tool served."""
    answer: str
    usage: dict | None = None
    tokens: int | None = None
    papers: tuple = ()


class ProviderOutcome(Exception):
    """A call that returned no answer; the papers served before it ended are kept with its record."""

    def __init__(self, message, papers=()):
        super().__init__(message)
        self.papers = tuple(papers)


class UsageLimited(ProviderOutcome):
    def __init__(self, reset_at: datetime, papers=()):
        super().__init__(f"usage limited until {reset_at.isoformat()}", papers)
        self.reset_at = reset_at


class BrokenCredentials(ProviderOutcome):
    pass


class CallFailed(ProviderOutcome):
    pass


class AnswerRefused(ProviderOutcome):
    """The wrapper withheld the model's answer, as one over its output bound: a model error the model gets back."""

    def __init__(self, message, usage=None, tokens=None, papers=()):
        super().__init__(message, papers)
        self.usage, self.tokens = usage, tokens


class StepFailed(Exception):
    """A step got no valid answer, which ends its campaign for the reason this names."""
    reason: str


class WorkflowFailure(StepFailed):
    reason = "workflow_failure"


class CallFailuresExhausted(WorkflowFailure):
    """So many call failures in a row of one step that its campaign ends as a workflow failure."""


class BudgetExhausted(StepFailed):
    reason = "budget"


class ScriptedAdapter:
    """Answers every call from a script instead of a provider; tests drive the loop through it."""

    def __init__(self, script: Callable[[str, str], Reply]):
        self.script = script
        self.asked = []

    def ask(self, role, prompt, schema) -> Reply:
        self.asked.append((role, prompt))
        return self.script(role, prompt)


@dataclass(frozen=True)
class Answer:
    attempt_id: str
    prompt_sha256: str
    value: BaseModel


@dataclass(frozen=True)
class Spending:
    """What a campaign's calls cost its budgets, read from the call records alone so a restart resets nothing."""
    calls: int
    tokens: int
    unmetered_calls: int

    def exhausted(self, settings) -> bool:
        return (self.tokens >= settings.token_budget or self.unmetered_calls >= settings.call_budget
                or self.calls >= settings.call_ceiling)


def spending(records) -> Spending:
    """Usage limits cost nothing. A call the runner never saw answered debits its maximum, the prompt plus the output
    bound, and counts against the call budget too; an answer without reported tokens counts only there."""
    calls = tokens = unmetered = 0
    for record in records:
        if record.outcome == "usage_limit":
            continue
        calls += 1
        if record.outcome in (None, "lost", "call_failure"):
            tokens += record.prompt_bytes + record.output_bound
            unmetered += 1
        elif record.outcome in ("answered", "invalid"):
            if record.tokens is None:
                unmetered += 1
            else:
                tokens += record.tokens
    return Spending(calls, tokens, unmetered)


class Calls:
    """Model calls with durable records.

    Each attempt is written before the call and completed after it. A validated answer is stored in full before the loop
    acts on it, and asking a step again replays it, so only an answer lost before it was recorded is ever asked twice.
    The check runs before every attempt and refuses one the host is no longer set up for.
    """

    def __init__(self, store, adapter, *, settings, clock=lambda: datetime.now(timezone.utc), sleep=time.sleep,
                 check=lambda caller: None):
        self.store, self.adapter, self.settings, self.clock, self.sleep = store, adapter, settings, clock, sleep
        self.check = check

    def recorded(self, step: CallStep, caller: Caller):
        """The step's answered record for the caller, which asking it again replays, or None."""
        return next((record for record in self.store.calls(step.window_id, step.campaign_number)
                     if record.step == step and record.outcome == "answered" and record.caller == caller), None)

    def ask(self, step: CallStep, caller: Caller, prompt: str, schema: type[BaseModel],
            validate: Callable[[BaseModel, tuple], None] | None = None, *, wait=True, budgeted=True) -> Answer:
        """The step's validated answer: replayed when recorded, else asked, with the retries the settings allow for a
        model error, counted per role. The validation sees the answer and the papers its call was served.

        A usage limit waits out its reset, with an alert when that takes long. A call failure is asked again after a
        wait that doubles with each failure in a row, until so many in a row end the step with an alert; a caller
        that would rather not wait gets either back once it is recorded. Broken credentials are recorded with a
        reseed alert and raised. Every attempt needs the campaign's budgets left, unless the caller asks outside
        them, and room under its call ceiling.
        """
        while True:
            campaign = self.store.calls(step.window_id, step.campaign_number)
            records = [record for record in campaign if record.step == step]
            replayed = next((record for record in records if record.outcome == "answered" and record.caller == caller),
                            None)
            if replayed is not None:
                return Answer(replayed.id, replayed.prompt_sha256, schema.model_validate(replayed.answer))
            for record in records:
                if record.outcome is None:
                    self.store.end_call(record.id, outcome="lost")
            own = [record for record in records if record.caller.role == caller.role]
            invalid = [record for record in own if record.outcome == "invalid"]
            if len(invalid) > self.settings.model_error_retries:
                raise WorkflowFailure(f"{step.name} got {len(invalid)} invalid answers, the last: {invalid[-1].error}")
            failures = _failures_in_a_row(own)
            if failures >= self.settings.call_failures_before_end:
                raise CallFailuresExhausted(f"{step.name} failed {failures} times in a row, the last: "
                                            f"{own[-1].error}")
            if failures and not wait:
                raise CallFailed(own[-1].error)
            limited = own[-1].reset_at if own and own[-1].outcome == "usage_limit" else None
            if limited is not None and not wait and limited > self.clock():
                raise UsageLimited(limited)
            spent = spending(campaign)
            if spent.calls >= self.settings.call_ceiling or (budgeted and spent.exhausted(self.settings)):
                raise BudgetExhausted(f"campaign {step.campaign_number} has spent its budget: {spent.calls} calls, "
                                      f"{spent.tokens:,} tokens, {spent.unmetered_calls} without a token count")
            if failures:
                self.sleep(self._failure_wait_seconds(failures))
            elif limited is not None:
                self._wait_until(limited)
            self.check(caller)
            asked = prompt if not invalid else (f"{prompt}\n\nYour previous answer was invalid: {invalid[-1].error}\n"
                                                "Answer again, following the schema.")
            prompt_sha256 = sha256(asked.encode()).hexdigest()
            attempt = self.store.begin_call(step, caller, prompt_sha256=prompt_sha256,
                                            schema_sha256=schema_sha256(schema), prompt_bytes=len(asked.encode()),
                                            output_bound=self.settings.output_bound)
            try:
                reply = self.adapter.ask(caller.role, asked, schema)
            except UsageLimited as limited:
                waits = wait or limited.reset_at <= self.clock()
                long_wait = limited.reset_at - self.clock() > timedelta(hours=self.settings.usage_wait_alert_hours)
                self.store.end_call(attempt.id, outcome="usage_limit", reset_at=limited.reset_at, papers=limited.papers,
                                    alert=OperatorMessage(kind="usage_wait", payload={
                                        "provider": caller.provider, "role": caller.role,
                                        "reset_at": _iso(limited.reset_at)}) if waits and long_wait else None)
                if not waits:
                    raise
                self._wait_until(limited.reset_at, minimum=MINIMUM_WAIT)
                continue
            except BrokenCredentials as broken:
                self.store.end_call(attempt.id, outcome="broken_credentials", error=str(broken), papers=broken.papers,
                                    alert=OperatorMessage(kind="reseed", payload={"provider": caller.provider,
                                                                                  "detail": str(broken)}))
                raise
            except CallFailed as failure:
                ended = failures + 1 >= self.settings.call_failures_before_end
                self.store.end_call(attempt.id, outcome="call_failure", error=str(failure), papers=failure.papers,
                                    alert=OperatorMessage(kind="call_failures", payload={
                                        "provider": caller.provider, "role": caller.role,
                                        "step": {"campaign": step.campaign_number, "batch": step.batch_sequence,
                                                 "name": step.name},
                                        "failures": failures + 1, "last_error": str(failure)}) if ended else None)
                if not wait:
                    raise
                continue
            except AnswerRefused as refused:
                self.store.end_call(attempt.id, outcome="invalid", response="", error=str(refused), usage=refused.usage,
                                    tokens=refused.tokens, papers=refused.papers)
                continue
            try:
                value = schema.model_validate_json(reply.answer)
                if validate is not None:
                    validate(value, reply.papers)
            except Exception as error:
                self.store.end_call(attempt.id, outcome="invalid", response=reply.answer, error=_described(error),
                                    usage=reply.usage, tokens=reply.tokens, papers=reply.papers)
                continue
            self.store.end_call(attempt.id, outcome="answered", response=reply.answer,
                                answer=value.model_dump(mode="json"), usage=reply.usage, tokens=reply.tokens,
                                papers=reply.papers)
            return Answer(attempt.id, prompt_sha256, value)

    def spending(self, window_id, campaign_number) -> Spending:
        return spending(self.store.calls(window_id, campaign_number))

    def _failure_wait_seconds(self, failures):
        """The wait before asking again after `failures` call failures in a row: doubling from the first wait up to the
        cap."""
        return 60 * min(self.settings.call_failure_wait_minutes * 2 ** (failures - 1),
                        self.settings.call_failure_wait_cap_minutes)

    def _wait_until(self, reset_at, minimum=timedelta(0)):
        wait = max(reset_at - self.clock(), minimum)
        if wait > timedelta(0):
            self.sleep(wait.total_seconds())


def _failures_in_a_row(records):
    """The call failures that end the records, counted back to the first other outcome."""
    count = 0
    for record in reversed(records):
        if record.outcome != "call_failure":
            break
        count += 1
    return count


def _described(error):
    if isinstance(error, ValidationError):
        return "; ".join(f"{'.'.join(map(str, problem['loc'])) or 'answer'}: {problem['msg']}"
                         for problem in error.errors())
    return described(error)


def described(error) -> str:
    """An exception as a record states it: a refusal by its message, anything unexpected with its type too."""
    if isinstance(error, ValueError) and str(error):
        return str(error)
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def _iso(instant):
    return instant.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
