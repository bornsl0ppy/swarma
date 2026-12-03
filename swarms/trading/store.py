from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Annotated, Callable, Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

MIGRATIONS = Path(__file__).resolve().parents[2] / "supabase" / "migrations"
LEDGER_SCHEMA = MIGRATIONS / "20261011000000_trial_ledger.sql"
LOOP_SCHEMA = MIGRATIONS / "20261020000200_campaign_loop.sql"
SEAM_SCHEMA = MIGRATIONS / "20261020000400_operator_seam.sql"
STARTS_SCHEMA = MIGRATIONS / "20261022000000_start_markers.sql"
WINDOWS_SCHEMA = MIGRATIONS / "20261022000100_database_windows.sql"
CONFIRMATION_SCHEMA = MIGRATIONS / "20261023000200_confirmation.sql"
LEDGER_PORT = 5433
LEDGER_SOCKET = f"host=/var/run/postgresql port={LEDGER_PORT} dbname=schwarma"
RUNNER_LEDGER = f"{LEDGER_SOCKET} user=schwarma_runner"
FIXTURE_LEDGER_SOCKET = f"host=/var/run/postgresql port={LEDGER_PORT} dbname=schwarma_fixture"
RESTORE_MARKER = Path("/etc/schwarma/ledger-restored")
DRY_RUN_PURPOSE = "phase 7 dry run"
JOURNAL_POLL_SECONDS = 5
_DIGEST = "^[0-9a-f]{64}$"
PAUSE_KINDS = ("operator", "review", "failures")
MESSAGE_KEYS = {
    "campaign_declared": frozenset({"campaign", "provider", "provider_note", "models", "holdout_overlap_months", "theme",
                                    "hypotheses", "input_sets", "timeframes", "cap_trials_left", "campaigns_left",
                                    "drafting_failure"}),
    "campaign_ended": frozenset({"campaign", "reason", "batches", "trials_completed", "trials_failed", "trial_count",
                                 "bar", "best_dsr", "pbo", "candidates", "narrative"}),
    "candidate_queued": frozenset({"campaign", "trial", "hypothesis", "rank", "dsr", "pbo"}),
    "window_stopped": frozenset({"stop", "cap_trials", "campaigns", "forward_slots_used"}),
    "paused": frozenset({"kind", "proposals", "failures"}),
    "reseed": frozenset({"provider", "detail"}),
    "usage_wait": frozenset({"provider", "role", "reset_at"}),
    "journal": frozenset({"sequence", "campaign", "batch", "trials_sha256", "trial_count"}),
    "call_failures": frozenset({"provider", "role", "step", "failures", "last_error"}),
    "stopped": frozenset({"reason", "detail"}),
}
STOP_REASONS = ("unapproved_resume", "artifact_mismatch", "manifest_mismatch", "database_window")
OUTBOXES = {"operator": ("operator_messages", "operator_message_deliveries"),
            "confirmation": ("confirmation_messages", "confirmation_message_deliveries")}


class AnotherRunner(RuntimeError):
    pass


class WindowNotServed(ValueError):
    pass


class TrialCapReached(ValueError):
    pass


class CampaignLimitReached(ValueError):
    pass


class RunDeclaration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    spec: dict
    symbol: str | None = None
    rescore_of: str | None = None


@dataclass(frozen=True)
class Trial:
    id: str
    spec: dict
    symbol: str | None
    rescore_of: str | None = None


@dataclass(frozen=True)
class Batch:
    id: str
    campaign_id: str
    sequence: int
    hypothesis: dict
    pending: tuple[Trial, ...]


@dataclass(frozen=True)
class CampaignRecord:
    id: str
    window_id: str
    kind: str
    search_start: datetime
    search_end: datetime
    declaration: dict


@dataclass(frozen=True)
class TrialRecord:
    id: str
    campaign_id: str
    rescore_of: str | None
    spec: dict
    symbol: str | None
    status: str | None
    summary: dict | None
    batch_id: str


@dataclass(frozen=True)
class TrialOutcome:
    id: str
    batch_id: str
    status: str | None


@dataclass(frozen=True)
class DeclaredTrial:
    id: str
    batch_sequence: int
    spec: dict
    symbol: str | None


@dataclass(frozen=True)
class BatchRecord:
    id: str
    sequence: int
    hypothesis: dict
    review: dict | None


class CallStep(BaseModel):
    """A step of a loop campaign that asks a model: the window's campaign number, its batch (0 for the campaign's own
    steps) and what is asked. Retries and replays are counted per step."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    window_id: str = Field(min_length=1)
    campaign_number: int = Field(gt=0, strict=True)
    batch_sequence: int = Field(ge=0, strict=True)
    name: Literal["drafting", "planning", "review", "narrative"]


class Caller(BaseModel):
    """Who answers a call, and the approved code version and model configuration that ask it."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    role: str = Field(pattern=r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")
    model: str = Field(min_length=1)
    knowledge_cutoff: date
    code_version: str = Field(pattern=_DIGEST)
    roles_sha256: str = Field(pattern=_DIGEST)

    @property
    def provider(self) -> str:
        return self.role.split(".")[0]


@dataclass(frozen=True)
class CallAttempt:
    id: str
    attempt: int


@dataclass(frozen=True)
class CallRecord:
    """An attempt and its outcome: None while it has no recorded outcome, as when the runner died during the call."""
    id: str
    step: CallStep
    attempt: int
    caller: Caller
    prompt_sha256: str
    schema_sha256: str
    prompt_bytes: int
    output_bound: int
    outcome: str | None
    answer: dict | None
    error: str | None
    tokens: int | None
    reset_at: datetime | None
    papers: list | None


class Handoff(BaseModel):
    """A selected candidate as the candidates table hands it to confirmation: never a holdout result. Its alpha is the
    dated search-period daily alpha the verdict computed, each UTC day's ISO date with its value."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    trial_id: str = Field(min_length=1)
    hypothesis_id: str = Field(min_length=1)
    code_version: str = Field(pattern=_DIGEST)
    manifest_sha256: str = Field(pattern=_DIGEST)
    roles_sha256: str = Field(pattern=_DIGEST)
    exposures: dict[str, float]
    alpha: dict[str, Annotated[float, Field(allow_inf_nan=False)]] = Field(min_length=1)
    dsr: float = Field(allow_inf_nan=False)
    pbo: float = Field(ge=0, le=1)

    @field_validator("alpha")
    @classmethod
    def dated(cls, alpha):
        for day in alpha:
            if date.fromisoformat(day).isoformat() != day:
                raise ValueError(f"Alpha is keyed by ISO dates, not {day!r}")
        return alpha


class Verdict(BaseModel):
    """A campaign verdict as its end records it, with its candidates in rank order."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    record: dict
    candidates: tuple[Handoff, ...] = ()


@dataclass(frozen=True)
class CampaignEnd:
    campaign_id: str
    reason: str
    trials: int
    trial_count: int
    verdict: dict | None
    ended_at: datetime


@dataclass(frozen=True)
class CandidateRecord:
    trial_id: str
    window_id: str
    campaign_id: str
    campaign_number: int
    hypothesis_id: str
    rank: int
    frozen_at: datetime
    code_version: str
    manifest_sha256: str
    roles_sha256: str
    exposures: dict
    alpha: dict
    dsr: float
    pbo: float
    trial_count: int


class OperatorMessage(BaseModel):
    """A message for the operator, written in the transaction of the change it reports; the bot delivers it."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["campaign_declared", "campaign_ended", "candidate_queued", "window_stopped", "paused", "reseed",
                  "usage_wait", "journal", "call_failures", "stopped"]
    payload: dict

    @model_validator(mode="after")
    def complete(self):
        if set(self.payload) != MESSAGE_KEYS[self.kind]:
            raise ValueError(f"A {self.kind} message carries exactly {sorted(MESSAGE_KEYS[self.kind])}")
        if self.kind == "stopped" and self.payload["reason"] not in STOP_REASONS:
            raise ValueError(f"A runner stops for one of {', '.join(STOP_REASONS)}")
        return self


@dataclass(frozen=True)
class OperatorMessageRecord:
    """A message of one of the two outboxes: its id is its number within its source's outbox."""
    id: int
    window_id: str
    kind: str
    payload: dict
    created_at: datetime
    source: str


@dataclass(frozen=True)
class PauseEvent:
    sequence: int
    kind: str
    event: str
    detail: dict | None
    recorded_at: datetime


@dataclass(frozen=True)
class ProposalRecord:
    """A building block the planner proposed with a batch, and the operator's disposition once recorded."""
    batch_id: str
    campaign_id: str
    campaign_number: int | None
    batch_sequence: int
    code_version: str | None
    proposal: dict
    proposed_at: datetime
    decision: str | None
    approved_code_version: str | None


class _Campaign(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    window_id: str = Field(min_length=1)
    kind: Literal["exploration", "literature", "maintenance"]
    search_start: AwareDatetime
    search_end: AwareDatetime
    declaration: dict

    @model_validator(mode="after")
    def ordered(self):
        if self.search_start >= self.search_end:
            raise ValueError("A campaign's search period must be ordered")
        return self


class _Batch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    sequence: int = Field(gt=0, strict=True)
    hypothesis: dict
    runs: list[RunDeclaration] = Field(min_length=1)


class _CallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    step: CallStep
    caller: Caller
    prompt_sha256: str = Field(pattern=_DIGEST)
    schema_sha256: str = Field(pattern=_DIGEST)
    prompt_bytes: int = Field(ge=0, strict=True)
    output_bound: int = Field(gt=0, strict=True)


class _CallOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    outcome: Literal["answered", "invalid", "usage_limit", "broken_credentials", "call_failure", "lost"]
    response: str | None = None
    answer: dict | None = None
    error: str | None = None
    usage: dict | None = None
    tokens: int | None = Field(default=None, ge=0, strict=True)
    reset_at: AwareDatetime | None = None
    papers: list[dict] | None = None

    @model_validator(mode="after")
    def consistent(self):
        if (self.outcome == "answered") != (self.answer is not None):
            raise ValueError("Only an answered call stores its validated answer")
        if (self.outcome in ("answered", "invalid")) != (self.response is not None):
            raise ValueError("Answered and invalid calls keep the response they got")
        if (self.outcome == "usage_limit") != (self.reset_at is not None):
            raise ValueError("A usage limit records when it resets")
        return self


class _LegacyRun(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    id: str = Field(min_length=1)
    timestamp: AwareDatetime
    symbol: str
    timeframe: str
    strategy_spec: dict
    params: dict | None

    @property
    def data_end(self):
        cutoff = self.strategy_spec.get("data_cutoff")
        return self.timestamp if cutoff is None else _INSTANT.validate_python(cutoff)


class _OutsideTrial(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(min_length=1)
    spec: dict = Field(min_length=1)
    symbol: str | None
    period_start: AwareDatetime
    period_end: AwareDatetime
    declared_at: AwareDatetime

    @model_validator(mode="after")
    def ordered(self):
        if self.period_start >= self.period_end:
            raise ValueError("An outside trial's period starts before it ends")
        return self


_INSTANT = TypeAdapter(AwareDatetime)
_LEGACY_RUNS = TypeAdapter(list[_LegacyRun])
_OUTSIDE_TRIALS = TypeAdapter(list[_OutsideTrial])
_OUTSIDE_STATUS = TypeAdapter(Literal["completed", "failed"])
_END_REASON = TypeAdapter(Literal["batch_limit", "budget", "trial_cap", "workflow_failure", "planner_stop"])
_PAUSE_KIND = TypeAdapter(Literal["operator", "review", "failures"])
_DECISION = TypeAdapter(Literal["approved", "declined"])
_SHA256 = TypeAdapter(Annotated[str, Field(pattern=_DIGEST)])

_ORDINARY_COUNT = """
select count(*) from trials
join campaigns target on target.id = ?
where (trials.period_start is null or trials.period_start < target.search_end)
  and trials.period_end > target.search_start
"""
_LITERATURE_COUNT = """
select count(*) from trials
join batches on batches.id = trials.batch_id
join campaigns family on family.id = batches.campaign_id
join campaigns target on target.id = ?
where family.kind = 'literature' and family.window_id = target.window_id
"""
_RESCORABLE = """
select 1 from trials
join batches on batches.id = trials.batch_id
join campaigns on campaigns.id = batches.campaign_id
join run_summaries on run_summaries.trial_id = trials.id
where trials.id = ? and campaigns.kind = 'exploration' and campaigns.window_id = ?
  and run_summaries.status = 'completed'
"""
_TRIAL_RECORDS = """
select trials.id, batches.campaign_id, trials.rescore_of, trials.spec, trials.symbol, run_summaries.status,
       run_summaries.summary, trials.batch_id
from trials
join batches on batches.id = trials.batch_id
left join run_summaries on run_summaries.trial_id = trials.id
"""
_OVERLAPPING_COUNT = """
select count(*) from trials where (period_start is null or period_start < ?) and period_end > ?
"""
_STATUS_COUNTS = """
select
    (select count(*) from trials join batches on batches.id = trials.batch_id
     join campaigns on campaigns.id = batches.campaign_id
     where campaigns.window_id = ?1 and campaigns.kind = 'exploration'
       and coalesce(json_extract(campaigns.declaration, '$.purpose'), '') <> ?3),
    coalesce((select trial_count from campaign_ends where campaign_id = ?2),
             (select count(*) from trials join campaigns target on target.id = ?2
              where (trials.period_start is null or trials.period_start < target.search_end)
                and trials.period_end > target.search_start)),
    exists (select 1 from campaign_ends where campaign_id = ?2),
    (select call_outcomes.reset_at from call_attempts
     left join call_outcomes on call_outcomes.attempt_id = call_attempts.id
     where call_attempts.window_id = ?1 order by call_attempts.asked_at desc limit 1)
"""
_CALLS = """
select call_attempts.id, call_attempts.window_id, call_attempts.campaign_number, call_attempts.batch_sequence,
       call_attempts.step, call_attempts.attempt, call_attempts.role, call_attempts.model,
       call_attempts.knowledge_cutoff, call_attempts.code_version, call_attempts.roles_sha256,
       call_attempts.prompt_sha256, call_attempts.schema_sha256, call_attempts.prompt_bytes, call_attempts.output_bound,
       call_outcomes.outcome, call_outcomes.answer, call_outcomes.error, call_outcomes.tokens, call_outcomes.reset_at,
       call_outcomes.papers
from call_attempts
left join call_outcomes on call_outcomes.attempt_id = call_attempts.id
where call_attempts.window_id = ? and call_attempts.campaign_number = ?
order by call_attempts.asked_at, call_attempts.batch_sequence, call_attempts.attempt
"""


class Store:
    """The trial ledger. `sleep` waits between the polls of a journal wait, which only the bot ends."""

    def __init__(self, database, *, sleep=time.sleep):
        self._database, self._sleep = database, sleep

    @classmethod
    def local(cls, path, *, sleep=time.sleep):
        return cls(_Sqlite(path), sleep=sleep)

    @classmethod
    def postgres(cls, conninfo, *, sleep=time.sleep):
        return cls(_Postgres(conninfo), sleep=sleep)

    def close(self):
        self._database.close()

    def claim_runner(self, *, window_id, definition_sha256):
        """Hold the ledger's runner lock for the rest of this connection's life, for a window the database serves with
        that frozen definition; a second runner may not start."""
        served = self.served_windows()
        if served.get(window_id) != definition_sha256:
            raise WindowNotServed(
                f"This ledger serves {window_id} with definition {served[window_id]}, not {definition_sha256}"
                if window_id in served else f"This ledger does not serve {window_id}; it serves "
                                            f"{', '.join(sorted(served)) or 'no window'}")
        if not self._database.claim("runner"):
            raise AnotherRunner("Another runner holds the ledger; a second runner may not start")

    def bind_window(self, window_id, definition_sha256) -> bool:
        """List a window this database serves, with its frozen definition's hash, once; the owner does this. False
        when it is listed with that hash already."""
        definition_sha256 = _SHA256.validate_python(definition_sha256)
        with self._transaction() as execute:
            found = execute("select definition_sha256 from database_windows where window_id = ?", (window_id,))
            if found:
                if found[0][0] != definition_sha256:
                    raise ValueError(f"This ledger serves {window_id} with definition {found[0][0]}; a refreeze "
                                     "version rebinds it to another")
                return False
            execute("insert into database_windows (window_id, definition_sha256, bound_at) values (?, ?, ?)",
                    (window_id, definition_sha256, _now()))
            return True

    def rebind_window(self, window_id, previous_sha256, definition_sha256):
        """Move a window this database serves from one frozen definition to the next, as an approved refreeze version
        binds it; the owner does this, holding the runner lock."""
        definition_sha256 = _SHA256.validate_python(definition_sha256)
        with self._transaction() as execute:
            found = execute("select definition_sha256 from database_windows where window_id = ?", (window_id,))
            if not found or found[0][0] != previous_sha256:
                raise ValueError(f"This ledger doesn't serve {window_id} with definition {previous_sha256}")
            execute("update database_windows set definition_sha256 = ?, bound_at = ? where window_id = ?",
                    (definition_sha256, _now(), window_id))

    def served_windows(self) -> dict[str, str]:
        """The windows this database serves, each with its frozen definition's hash."""
        return dict(self._database.execute("select window_id, definition_sha256 from database_windows"))

    def queue_message(self, window_id, message: OperatorMessage):
        """Queue a message that reports no change of the ledger, such as the runner refusing to go on."""
        with self._transaction() as execute:
            self._send(execute, window_id, message)

    def declare_campaign(self, *, window_id, kind, search_start, search_end, declaration) -> str:
        campaign = _Campaign(window_id=window_id, kind=kind, search_start=search_start,
                             search_end=search_end, declaration=declaration)
        with self._transaction() as execute:
            self._serves(execute, window_id)
            return self._insert_campaign(execute, campaign)

    def declare_loop_campaign(self, *, window_id, number, search_start, search_end, declaration, campaign_limit,
                              announcement: OperatorMessage | None = None) -> str:
        """Declare a window's campaign `number`, the next after its earlier cap campaigns, while fewer than the
        campaign limit of them declared a batch, with the message that announces it."""
        campaign = _Campaign(window_id=window_id, kind="exploration", search_start=search_start,
                             search_end=search_end, declaration=declaration | {"number": number})
        with self._transaction() as execute:
            self._database.serialize(execute, window_id)
            self._serves(execute, window_id)
            earlier = len(self.cap_campaigns(window_id))
            if self.counted_campaigns(window_id) >= campaign_limit:
                raise CampaignLimitReached(f"{window_id} has run all {campaign_limit} of its campaigns")
            if isinstance(number, bool) or number != earlier + 1:
                raise ValueError(f"{window_id}'s next campaign is number {earlier + 1}, not {number}")
            campaign_id = self._insert_campaign(execute, campaign)
            if announcement is not None:
                self._send(execute, window_id, announcement)
            return campaign_id

    def declare_batch(self, campaign_id, *, sequence, hypothesis, runs, trial_cap=None, proposal=None) -> Batch:
        """Declare a batch and its trials in one transaction, with any building block it proposes and its journal
        line, numbered after the window's earlier batch lines. Given the trial cap, the trials must fit what the window
        has left of it."""
        batch = _Batch(sequence=sequence, hypothesis=hypothesis, runs=runs)
        if proposal is not None and not isinstance(proposal, dict):
            raise ValueError("A building block proposal is a record")
        batch_id, declared_at = str(uuid4()), _now()
        with self._transaction() as execute:
            campaign = self._campaign_record(campaign_id)
            self._database.serialize(execute, campaign.window_id)
            self._serves(execute, campaign.window_id)
            if self._ended(campaign_id):
                raise ValueError(f"Campaign {campaign_id} has ended; the store takes no more declarations for it")
            if trial_cap is not None:
                if not _counts_toward_cap(campaign):
                    raise ValueError("Only a window's exploration campaigns reserve trials against its trial cap")
                used = self.cap_trial_count(campaign.window_id)
                if used + len(batch.runs) > trial_cap:
                    raise TrialCapReached(f"{campaign.window_id} has {trial_cap - used} of its {trial_cap} cap trials "
                                          f"left, and the batch declares {len(batch.runs)}")
            family = _family(campaign.kind, campaign.window_id)
            execute("insert into batches (id, campaign_id, sequence, hypothesis, declared_at) values (?, ?, ?, ?, ?)",
                    (batch_id, campaign_id, batch.sequence, _json(batch.hypothesis), declared_at))
            trials = []
            for ordinal, run in enumerate(batch.runs):
                if run.rescore_of is not None and self._trial_family(execute, run.rescore_of) != family:
                    raise ValueError("A re-score must stay in the family of the trial it re-scores")
                if campaign.kind == "maintenance" and (run.rescore_of is None or not execute(
                        _RESCORABLE, (run.rescore_of, campaign.window_id))):
                    raise ValueError("A maintenance campaign only re-scores completed trials of its window's "
                                     "exploration campaigns")
                trial = Trial(str(uuid4()), run.spec, run.symbol, run.rescore_of)
                execute("insert into trials (id, kind, batch_id, ordinal, rescore_of, spec, symbol, period_start, "
                        "period_end, declared_at) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (trial.id, "run" if run.rescore_of is None else "rescore", batch_id, ordinal, run.rescore_of,
                         _json(run.spec), run.symbol, _instant(campaign.search_start), _instant(campaign.search_end),
                         declared_at))
                trials.append(trial)
            if proposal is not None:
                execute("insert into block_proposals (batch_id, proposal, proposed_at) values (?, ?, ?)",
                        (batch_id, _json(proposal), declared_at))
            journaled = execute("select count(*) from operator_messages where window_id = ? and kind = 'journal'",
                                (campaign.window_id,))[0][0]
            self._send(execute, campaign.window_id, OperatorMessage(kind="journal", payload={
                "sequence": journaled + 1, "campaign": campaign_id, "batch": batch_id,
                "trials_sha256": trials_sha256(trial.id for trial in trials),
                "trial_count": self._live_trial_count(campaign_id, campaign.kind)}))
        return Batch(batch_id, campaign_id, batch.sequence, batch.hypothesis, tuple(trials))

    def backfill_legacy(self, runs) -> int:
        runs = _LEGACY_RUNS.validate_python(list(runs))
        with self._transaction() as execute:
            for run in runs:
                # Legacy runs never recorded their data start; a null start overlaps every earlier search period.
                execute("insert into trials (id, kind, spec, symbol, period_end, declared_at) "
                        "values (?, 'legacy', ?, ?, ?, ?)",
                        (run.id, _json({"timeframe": run.timeframe, "strategy_spec": run.strategy_spec,
                                        "params": run.params}),
                         run.symbol, _instant(run.data_end), _instant(run.timestamp)))
        return len(runs)

    def declare_outside_trials(self, trials) -> int:
        """Write runs made outside the campaign loop on a window's data, such as the live-timing replay or a study on a
        window's snapshot, before they run. Each belongs to no batch and counts toward every trial count its period
        overlaps, like a run (protocol section 7, 2026-12-01)."""
        trials = _OUTSIDE_TRIALS.validate_python(list(trials))
        with self._transaction() as execute:
            for trial in trials:
                execute("insert into trials (id, kind, spec, symbol, period_start, period_end, declared_at) "
                        "values (?, 'outside', ?, ?, ?, ?, ?)",
                        (trial.id, _json(trial.spec), trial.symbol, _instant(trial.period_start),
                         _instant(trial.period_end), _instant(trial.declared_at)))
        return len(trials)

    def record_outside_result(self, trial_id, *, analysis, status, record: dict):
        """An outside trial's one result, which the owner records."""
        status = _OUTSIDE_STATUS.validate_python(status)
        with self._transaction() as execute:
            if not execute("select 1 from trials where id = ? and kind = 'outside'", (trial_id,)):
                raise ValueError("Only an outside trial records an outside result")
            execute("insert into outside_results (trial_id, analysis, status, record, recorded_at) values "
                    "(?, ?, ?, ?, ?)", (trial_id, analysis, status, _json(record), _now()))

    def has_trial(self, trial_id) -> bool:
        return bool(self._database.execute("select 1 from trials where id = ?", (trial_id,)))

    def outside_results(self, analysis) -> dict[str, tuple[str, dict]]:
        return {trial_id: (status, _load(record)) for trial_id, status, record in self._database.execute(
            "select trial_id, status, record from outside_results where analysis = ? order by trial_id", (analysis,))}

    def start_trial(self, trial_id):
        """Mark that a trial's execution starts, before it runs: a start its outcome never followed was interrupted."""
        with self._transaction() as execute:
            execute("insert into trial_starts (trial_id, start, started_at) values "
                    "(?, (select count(*) + 1 from trial_starts where trial_id = ?), ?)", (trial_id, trial_id, _now()))

    def trial_starts(self, trial_id) -> int:
        return self._database.execute("select count(*) from trial_starts where trial_id = ?", (trial_id,))[0][0]

    def start_references(self, window_id, campaign_number):
        """Mark that the reference portfolios of a drafted campaign's span are computed, before its declaration."""
        with self._transaction() as execute:
            execute("insert into reference_starts (window_id, campaign_number, start, started_at) values (?, ?, "
                    "(select count(*) + 1 from reference_starts where window_id = ? and campaign_number = ?), ?)",
                    (window_id, campaign_number, window_id, campaign_number, _now()))

    def reference_starts(self, window_id, campaign_number) -> int:
        return self._database.execute("select count(*) from reference_starts where window_id = ? and "
                                      "campaign_number = ?", (window_id, campaign_number))[0][0]

    def record_summary(self, trial_id, summary: dict):
        self._record(trial_id, "completed", summary)

    def record_failure(self, trial_id, error: str):
        self._record(trial_id, "failed", {"error": error})

    def record_review(self, batch_id, *, attempt_id, review: dict):
        """A batch counts as reviewed once this record exists: an answered call made once every trial had an
        outcome."""
        with self._transaction() as execute:
            if not execute("select 1 from batches where id = ?", (batch_id,)):
                raise ValueError(f"Unknown batch: {batch_id}")
            if execute("select 1 from trials where batch_id = ? and id not in (select trial_id from run_summaries)",
                       (batch_id,)):
                raise ValueError("A batch is reviewed only once every trial has an outcome")
            if execute("select outcome from call_outcomes where attempt_id = ?", (attempt_id,)) != [("answered",)]:
                raise ValueError("A batch review is the answer of an answered call")
            execute("insert into batch_reviews (batch_id, attempt_id, review, recorded_at) values (?, ?, ?, ?)",
                    (batch_id, attempt_id, _json(review), _now()))

    def begin_call(self, step: CallStep, caller: Caller, *, prompt_sha256, schema_sha256, prompt_bytes,
                   output_bound) -> CallAttempt:
        """Record an attempt before the call is made: its step, role, model, knowledge cutoff and prompt digest."""
        request = _CallRequest(step=step, caller=caller, prompt_sha256=prompt_sha256, schema_sha256=schema_sha256,
                               prompt_bytes=prompt_bytes, output_bound=output_bound)
        attempt_id = str(uuid4())
        with self._transaction() as execute:
            attempt = 1 + execute("select count(*) from call_attempts where window_id = ? and campaign_number = ? "
                                  "and batch_sequence = ? and step = ?",
                                  (step.window_id, step.campaign_number, step.batch_sequence, step.name))[0][0]
            execute("insert into call_attempts (id, window_id, campaign_number, batch_sequence, step, attempt, role, "
                    "provider, model, knowledge_cutoff, code_version, roles_sha256, prompt_sha256, schema_sha256, "
                    "prompt_bytes, output_bound, asked_at) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (attempt_id, step.window_id, step.campaign_number, step.batch_sequence, step.name, attempt,
                     caller.role, caller.provider, caller.model, caller.knowledge_cutoff.isoformat(),
                     caller.code_version, caller.roles_sha256, request.prompt_sha256, request.schema_sha256,
                     request.prompt_bytes, request.output_bound, _now()))
        return CallAttempt(attempt_id, attempt)

    def end_call(self, attempt_id, *, outcome, response=None, answer=None, error=None, usage=None, tokens=None,
                 reset_at=None, papers=None, alert: OperatorMessage | None = None):
        """Complete an attempt with its outcome and the papers the call was served, once; an answered call stores its
        validated answer in full. An alert the outcome raises is written with it."""
        ended = _CallOutcome(outcome=outcome, response=response, answer=answer, error=error, usage=usage,
                             tokens=tokens, reset_at=reset_at, papers=None if papers is None else list(papers))
        with self._transaction() as execute:
            execute("insert into call_outcomes (attempt_id, outcome, response, answer, error, usage, tokens, reset_at, "
                    "papers, recorded_at) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (attempt_id, ended.outcome, ended.response, None if ended.answer is None else _json(ended.answer),
                     ended.error, None if ended.usage is None else _json(ended.usage), ended.tokens,
                     None if ended.reset_at is None else _instant(ended.reset_at),
                     None if ended.papers is None else _json(ended.papers), _now()))
            if alert is not None:
                window_id = execute("select window_id from call_attempts where id = ?", (attempt_id,))[0][0]
                self._send(execute, window_id, alert)

    def calls(self, window_id, campaign_number) -> list[CallRecord]:
        return [CallRecord(attempt_id, CallStep(window_id=window, campaign_number=number, batch_sequence=sequence,
                                                name=step),
                           attempt, Caller(role=role, model=model, knowledge_cutoff=_date(cutoff),
                                           code_version=code_version, roles_sha256=roles_sha256),
                           prompt_sha256, schema_sha256, prompt_bytes, output_bound, outcome,
                           None if answer is None else _load(answer), error, tokens,
                           None if reset_at is None else _aware(reset_at), None if papers is None else _load(papers))
                for (attempt_id, window, number, sequence, step, attempt, role, model, cutoff, code_version,
                     roles_sha256, prompt_sha256, schema_sha256, prompt_bytes, output_bound, outcome, answer, error,
                     tokens, reset_at, papers) in self._database.execute(_CALLS, (window_id, campaign_number))]

    def end_campaign(self, campaign_id, *, reason, judge: Callable[[int], Verdict]) -> CampaignEnd:
        """End a campaign in one transaction: freeze its trial count, record the verdict judged at that count and its
        candidates, and mark it ended. A campaign without trials ends without a verdict."""
        reason = _END_REASON.validate_python(reason)
        with self._transaction() as execute:
            campaign = self._campaign_record(campaign_id)
            self._database.serialize(execute, campaign.window_id)
            if self._ended(campaign_id):
                raise ValueError(f"Campaign {campaign_id} has ended already")
            trials = self.campaign_trials(campaign_id)
            if any(trial.status is None for trial in trials):
                raise ValueError("A campaign ends only once every declared trial has an outcome")
            trial_count = self._live_trial_count(campaign_id, campaign.kind)
            verdict = Verdict.model_validate(judge(trial_count)) if trials else None
            candidates = () if verdict is None else verdict.candidates
            if candidates and (not _counts_toward_cap(campaign) or "number" not in campaign.declaration):
                raise ValueError("Only a window's numbered exploration campaigns hand off a candidate")
            completed = {trial.id for trial in trials if trial.status == "completed"}
            if any(candidate.trial_id not in completed for candidate in candidates):
                raise ValueError("A candidate is a completed trial of its campaign")
            ended_at = _now()
            execute("insert into campaign_ends (campaign_id, reason, trials, trial_count, verdict, ended_at) "
                    "values (?, ?, ?, ?, ?, ?)", (campaign_id, reason, len(trials), trial_count,
                                                  None if verdict is None else _json(verdict.record), ended_at))
            for rank, candidate in enumerate(candidates, 1):
                execute("insert into candidates (trial_id, window_id, campaign_id, campaign_number, hypothesis_id, "
                        "rank, frozen_at, code_version, manifest_sha256, roles_sha256, exposures, alpha, dsr, pbo, "
                        "trial_count) values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (candidate.trial_id, campaign.window_id, campaign_id, campaign.declaration["number"],
                         candidate.hypothesis_id, rank, ended_at, candidate.code_version, candidate.manifest_sha256,
                         candidate.roles_sha256, _json(candidate.exposures), _json(candidate.alpha), candidate.dsr,
                         candidate.pbo, trial_count))
                self._send(execute, campaign.window_id, OperatorMessage(kind="candidate_queued", payload={
                    "campaign": campaign.declaration["number"], "trial": candidate.trial_id,
                    "hypothesis": candidate.hypothesis_id, "rank": rank, "dsr": candidate.dsr, "pbo": candidate.pbo}))
        return CampaignEnd(campaign_id, reason, len(trials), trial_count, None if verdict is None else verdict.record,
                           _aware(ended_at))

    def pending_batch(self, campaign_id) -> Batch | None:
        """The campaign's earliest batch with trials still lacking outcomes, and those trials, to run. It is how every
        entry point gets a batch's trials to run, so each waits here, polling, until the bot has recorded the batch's
        journal line as delivered (D16): a batch runs only once its declaration has left the host."""
        execute = self._database.execute
        self._campaign(execute, campaign_id)
        found = execute("select id, sequence, hypothesis from batches where campaign_id = ? and exists "
                        "(select 1 from trials where batch_id = batches.id and id not in "
                        "(select trial_id from run_summaries)) order by sequence limit 1", (campaign_id,))
        if not found:
            return None
        batch_id, sequence, hypothesis = found[0]
        line = self.journal_line(batch_id)
        while not self.delivered("operator", line):
            self._sleep(JOURNAL_POLL_SECONDS)
        rows = execute("select id, spec, symbol, rescore_of from trials where batch_id = ? and id not in "
                       "(select trial_id from run_summaries) order by ordinal", (batch_id,))
        return Batch(batch_id, campaign_id, sequence, _load(hypothesis),
                     tuple(Trial(trial_id, _load(spec), symbol, rescore_of) for trial_id, spec, symbol, rescore_of
                           in rows))

    def journal_line(self, batch_id) -> int:
        """The id of the batch's journal line in the runner's outbox."""
        found = self._database.execute("select id from operator_messages where kind = 'journal' and "
                                       "payload ->> 'batch' = ?", (batch_id,))
        if not found:
            raise ValueError(f"Batch {batch_id} has no journal line in this ledger")
        return found[0][0]

    def batches(self, campaign_id) -> list[BatchRecord]:
        execute = self._database.execute
        self._campaign(execute, campaign_id)
        return [BatchRecord(batch_id, sequence, _load(hypothesis), None if review is None else _load(review))
                for batch_id, sequence, hypothesis, review in execute(
                    "select batches.id, batches.sequence, batches.hypothesis, batch_reviews.review from batches "
                    "left join batch_reviews on batch_reviews.batch_id = batches.id where batches.campaign_id = ? "
                    "order by batches.sequence", (campaign_id,))]

    def trial_count(self, campaign_id) -> int:
        """The campaign's research family count: live while it runs, frozen when it ends."""
        execute = self._database.execute
        kind = self._campaign(execute, campaign_id)[0]
        frozen = execute("select trial_count from campaign_ends where campaign_id = ?", (campaign_id,))
        return frozen[0][0] if frozen else self._live_trial_count(campaign_id, kind)

    def cap_campaigns(self, window_id) -> list[CampaignRecord]:
        """The campaigns the trial cap and the campaign limit count: the window's exploration campaigns except the
        phase 7 dry run (D28)."""
        return [campaign for campaign in self.campaigns(window_id) if _counts_toward_cap(campaign)]

    def cap_trial_count(self, window_id) -> int:
        """The trials a window's trial cap counts: its exploration campaigns' except the phase 7 dry run's (D28)."""
        capped = [campaign.id for campaign in self.cap_campaigns(window_id)]
        if not capped:
            return 0
        return self._database.execute("select count(*) from trials join batches on batches.id = trials.batch_id "
                                      f"where batches.campaign_id in ({_placeholders(capped)})", tuple(capped))[0][0]

    def forward_slots_used(self, window_id) -> int:
        return self._database.execute(self._database.forward_slot_count, (window_id,))[0][0]

    def campaigns(self, window_id) -> list[CampaignRecord]:
        found = self._database.execute("select id, window_id, kind, search_start, search_end, declaration "
                                       "from campaigns where window_id = ? order by declared_at, id", (window_id,))
        return [CampaignRecord(campaign_id, window, kind, _aware(start), _aware(end), _load(declaration))
                for campaign_id, window, kind, start, end, declaration in found]

    def campaign_ends(self, window_id) -> dict[str, CampaignEnd]:
        found = self._database.execute(
            "select campaign_ends.campaign_id, campaign_ends.reason, campaign_ends.trials, campaign_ends.trial_count, "
            "campaign_ends.verdict, campaign_ends.ended_at from campaign_ends "
            "join campaigns on campaigns.id = campaign_ends.campaign_id where campaigns.window_id = ?", (window_id,))
        return {campaign_id: CampaignEnd(campaign_id, reason, trials, trial_count,
                                         None if verdict is None else _load(verdict), _aware(ended_at))
                for campaign_id, reason, trials, trial_count, verdict, ended_at in found}

    def candidates(self, campaign_id) -> list[CandidateRecord]:
        found = self._database.execute(
            "select trial_id, window_id, campaign_id, campaign_number, hypothesis_id, rank, frozen_at, code_version, "
            "manifest_sha256, roles_sha256, exposures, alpha, dsr, pbo, trial_count from candidates "
            "where campaign_id = ? order by rank", (campaign_id,))
        return [CandidateRecord(trial_id, window_id, campaign, number, hypothesis_id, rank, _aware(frozen_at),
                                code_version, manifest, roles_sha256, _load(exposures), _load(alpha), dsr, pbo,
                                trial_count)
                for (trial_id, window_id, campaign, number, hypothesis_id, rank, frozen_at, code_version, manifest,
                     roles_sha256, exposures, alpha, dsr, pbo, trial_count) in found]

    def counted_campaigns(self, window_id) -> int:
        """The cap campaigns the campaign limit counts: those that declared a batch (D28)."""
        capped = [campaign.id for campaign in self.cap_campaigns(window_id)]
        if not capped:
            return 0
        return self._database.execute(f"select count(distinct campaign_id) from batches where campaign_id in "
                                      f"({_placeholders(capped)})", tuple(capped))[0][0]

    def overlapping_trial_count(self, search_start, search_end) -> int:
        """The ordinary family's count for a search period no campaign has declared yet."""
        return self._database.execute(_OVERLAPPING_COUNT, (_instant(_INSTANT.validate_python(search_end)),
                                                           _instant(_INSTANT.validate_python(search_start))))[0][0]

    def record_narrative(self, campaign_id, *, attempt_id=None, narrative=None, ended: dict):
        """Complete an ended campaign with the reporter's narrative, or none, and the message that reports its end."""
        if (attempt_id is None) != (narrative is None):
            raise ValueError("A narrative is the answer of an answered call")
        with self._transaction() as execute:
            campaign = self._campaign_record(campaign_id)
            if attempt_id is not None and execute("select outcome from call_outcomes where attempt_id = ?",
                                                  (attempt_id,)) != [("answered",)]:
                raise ValueError("A narrative is the answer of an answered call")
            execute("insert into campaign_narratives (campaign_id, attempt_id, narrative, recorded_at) "
                    "values (?, ?, ?, ?)", (campaign_id, attempt_id, narrative, _now()))
            self._send(execute, campaign.window_id,
                       OperatorMessage(kind="campaign_ended", payload=ended | {"narrative": narrative}))

    def narratives(self, window_id) -> dict[str, str | None]:
        """The recorded narratives of the window's ended campaigns; a campaign missing here still owes its record."""
        return dict(self._database.execute(
            "select campaign_narratives.campaign_id, campaign_narratives.narrative from campaign_narratives "
            "join campaigns on campaigns.id = campaign_narratives.campaign_id where campaigns.window_id = ?",
            (window_id,)))

    def record_stop(self, window_id, stop: dict) -> bool:
        """Report the stop a window reached, once; False when it was reported already."""
        message = OperatorMessage(kind="window_stopped", payload=stop)
        with self._transaction() as execute:
            self._database.serialize(execute, window_id)
            if self.recorded_stop(window_id) is not None:
                return False
            self._send(execute, window_id, message)
            return True

    def recorded_stop(self, window_id) -> str | None:
        found = self._database.execute("select payload from operator_messages where window_id = ? and "
                                       "kind = 'window_stopped' order by id limit 1", (window_id,))
        return _load(found[0][0])["stop"] if found else None

    def pause_window(self, window_id, kind, *, detail=None) -> bool:
        """Pause the window from its next campaign boundary; False when that kind of pause is in effect already. A
        review or failures pause is reported with the proposals waiting for a disposition."""
        kind = _PAUSE_KIND.validate_python(kind)
        if (kind == "operator") != (detail is None) or not isinstance(detail, (dict, type(None))):
            raise ValueError("Review and failures pauses record what raised them; an operator pause records nothing")
        with self._transaction() as execute:
            self._database.serialize_pauses(execute, window_id)
            if kind in self.active_pauses(window_id):
                return False
            self._pause_event(execute, window_id, kind, "pause", detail)
            if kind != "operator":
                self._send(execute, window_id, OperatorMessage(kind="paused", payload={
                    "kind": kind, "proposals": self.waiting_proposals(window_id),
                    "failures": detail.get("failures") if kind == "failures" else None}))
            return True

    def resume_window(self, window_id) -> dict:
        """Clear the operator and failures pauses, and the review pause once every proposal has a disposition."""
        with self._transaction() as execute:
            self._database.serialize_pauses(execute, window_id)
            active, waiting = self.active_pauses(window_id), self.waiting_proposals(window_id)
            held = "review" in active and bool(waiting)
            cleared = [kind for kind in active if not (kind == "review" and held)]
            for kind in cleared:
                self._pause_event(execute, window_id, kind, "resume", None)
        return {"cleared": cleared, "waiting_proposals": waiting if held else []}

    def active_pauses(self, window_id) -> list[str]:
        latest = {event.kind: event.event for event in self.pause_events(window_id)}
        return [kind for kind in PAUSE_KINDS if latest.get(kind) == "pause"]

    def pause_events(self, window_id) -> list[PauseEvent]:
        return [PauseEvent(sequence, kind, event, None if detail is None else _load(detail), _aware(recorded_at))
                for sequence, kind, event, detail, recorded_at in self._database.execute(
                    "select sequence, kind, event, detail, recorded_at from window_pauses where window_id = ? "
                    "order by sequence", (window_id,))]

    def block_proposals(self, window_id) -> list[ProposalRecord]:
        found = self._database.execute(
            "select block_proposals.batch_id, campaigns.id, campaigns.declaration, batches.sequence, "
            "block_proposals.proposal, block_proposals.proposed_at, proposal_dispositions.decision, "
            "proposal_dispositions.code_version from block_proposals "
            "join batches on batches.id = block_proposals.batch_id "
            "join campaigns on campaigns.id = batches.campaign_id "
            "left join proposal_dispositions on proposal_dispositions.batch_id = block_proposals.batch_id "
            "where campaigns.window_id = ? order by block_proposals.proposed_at, block_proposals.batch_id",
            (window_id,))
        return [ProposalRecord(batch_id, campaign_id, _load(declaration).get("number"), sequence,
                               _load(declaration).get("code_version"), _load(proposal), _aware(proposed_at), decision,
                               approved)
                for batch_id, campaign_id, declaration, sequence, proposal, proposed_at, decision, approved in found]

    def waiting_proposals(self, window_id) -> list[str]:
        """The names of the window's proposals that have no disposition yet."""
        return [record.proposal.get("name", record.batch_id) for record in self.block_proposals(window_id)
                if record.decision is None]

    def record_disposition(self, batch_id, *, decision, code_version=None):
        """The operator's decision on a proposal: declined, or approved with the code version that added the block."""
        decision = _DECISION.validate_python(decision)
        if (decision == "approved") != (code_version is not None):
            raise ValueError("An approved proposal names the code version that added its block")
        if code_version is not None:
            code_version = _SHA256.validate_python(code_version)
        with self._transaction() as execute:
            execute("insert into proposal_dispositions (batch_id, decision, code_version, recorded_at) "
                    "values (?, ?, ?, ?)", (batch_id, decision, code_version, _now()))

    def window_status(self, window_id, *, now=None) -> dict:
        """What the window is doing, as the operator's /status reads it. A campaign is running while the window's
        latest campaign has not ended: an operator pause is then pending, and takes effect at its end. It reads trial
        and call counts only through window_status_counts on Postgres, so the bot's role needs no trial or call
        record."""
        from swarms.trading.loop.settings import LOOP_SETTINGS
        from swarms.trading.loop.significance import sharpe_bar

        numbered = [campaign for campaign in self.cap_campaigns(window_id) if "number" in campaign.declaration]
        current = numbered[-1] if numbered else None
        batches = self.batches(current.id) if current else []
        cap_trials, trial_count, ended, reset_at = self._database.status_counts(window_id, current.id if current
                                                                                 else None)
        trial_count = trial_count if current else None
        significance = current.declaration.get("significance") if current else None
        now = now or datetime.now(timezone.utc)
        waiting = _aware(reset_at) if reset_at is not None and _aware(reset_at) > now else None
        return {"campaign": current.declaration["number"] if current else None,
                "batch": batches[-1].sequence if batches else None, "trial_count": trial_count,
                "bar": None if significance is None else sharpe_bar(
                    trial_count, (current.search_end - current.search_start).days, **significance),
                "cap_trials_left": LOOP_SETTINGS.trial_cap - cap_trials,
                "campaigns_left": LOOP_SETTINGS.campaign_limit - self.counted_campaigns(window_id),
                "forward_slots_used": self.forward_slots_used(window_id), "pauses": self.active_pauses(window_id),
                "stop": self.recorded_stop(window_id), "waiting_until": waiting,
                "campaign_running": current is not None and not ended}

    def latest_reviews(self, window_id, limit) -> list[dict]:
        """The window's newest batch reviews first, as the operator's /batches reads them."""
        found = self._database.execute(
            "select campaigns.declaration, batches.sequence, batches.hypothesis, batch_reviews.review, "
            "batch_reviews.recorded_at from batch_reviews join batches on batches.id = batch_reviews.batch_id "
            "join campaigns on campaigns.id = batches.campaign_id where campaigns.window_id = ? "
            "order by batch_reviews.recorded_at desc, batches.sequence desc limit ?", (window_id, limit))
        return [{"campaign": _load(declaration).get("number"), "batch": sequence,
                 "hypothesis": _load(hypothesis).get("id"), "review": _load(review).get("text"),
                 "reviewed_at": _aware(recorded_at)}
                for declaration, sequence, hypothesis, review, recorded_at in found]

    def operator_messages(self, window_id=None, *, undelivered=False) -> list[OperatorMessageRecord]:
        """The runner's outbox in id order: a window's messages or all of them, optionally only those without a
        delivery."""
        return self._outbox("operator", window_id, undelivered)

    def confirmation_messages(self, window_id=None, *, undelivered=False) -> list[OperatorMessageRecord]:
        """Confirmation's outbox, numbered apart from the runner's, as the bot reads it to deliver."""
        return self._outbox("confirmation", window_id, undelivered)

    def record_delivery(self, source, message_id):
        """The bot sent the message of the source's outbox; each message is delivered once."""
        deliveries = OUTBOXES[source][1]
        with self._transaction() as execute:
            execute(f"insert into {deliveries} (message_id, delivered_at) values (?, ?)", (message_id, _now()))

    def delivered(self, source, message_id) -> bool:
        """Whether the bot recorded the message of the source's outbox as delivered: what a journal wait checks."""
        deliveries = OUTBOXES[source][1]
        return bool(self._database.execute(f"select 1 from {deliveries} where message_id = ?", (message_id,)))

    def _outbox(self, source, window_id, undelivered):
        messages, deliveries = OUTBOXES[source]
        conditions = ([] if window_id is None else ["window_id = ?"]) + (
            [f"id not in (select message_id from {deliveries})"] if undelivered else [])
        found = self._database.execute(
            f"select id, window_id, kind, payload, created_at from {messages}"
            + (f" where {' and '.join(conditions)}" if conditions else "") + " order by id",
            () if window_id is None else (window_id,))
        return [OperatorMessageRecord(message_id, window, kind, _load(payload), _aware(created_at), source)
                for message_id, window, kind, payload, created_at in found]

    def completed_trial_ids(self, campaign_ids) -> list[str]:
        if not campaign_ids:
            return []
        found = self._database.execute(
            "select trials.id from trials join batches on batches.id = trials.batch_id "
            "join run_summaries on run_summaries.trial_id = trials.id "
            f"where batches.campaign_id in ({_placeholders(campaign_ids)}) and run_summaries.status = 'completed' "
            "order by trials.id", tuple(campaign_ids))
        return [trial_id for trial_id, in found]

    def trial_records(self, trial_ids) -> list[TrialRecord]:
        if not trial_ids:
            return []
        found = {record.id: record for record in self._trial_records(
            f"where trials.id in ({_placeholders(trial_ids)})", tuple(trial_ids))}
        missing = sorted(set(trial_ids) - set(found))
        if missing:
            raise ValueError(f"Unknown trials: {missing}")
        return [found[trial_id] for trial_id in trial_ids]

    def campaign_trials(self, campaign_id) -> list[TrialRecord]:
        self._campaign(self._database.execute, campaign_id)
        return self._trial_records("where batches.campaign_id = ? order by batches.sequence, trials.ordinal",
                                   (campaign_id,))

    def declared_trials(self, campaign_id) -> list[DeclaredTrial]:
        """A campaign's trials as declared, without their outcomes or summaries, in declaration order."""
        self._campaign(self._database.execute, campaign_id)
        return [DeclaredTrial(trial_id, sequence, _load(spec), symbol) for trial_id, sequence, spec, symbol
                in self._database.execute(
                    "select trials.id, batches.sequence, trials.spec, trials.symbol from trials "
                    "join batches on batches.id = trials.batch_id where batches.campaign_id = ? "
                    "order by batches.sequence, trials.ordinal", (campaign_id,))]

    def trial_outcomes(self, campaign_id) -> list[TrialOutcome]:
        """A campaign's trials with their outcomes but not their summaries, in declaration order."""
        self._campaign(self._database.execute, campaign_id)
        return [TrialOutcome(trial_id, batch_id, status) for trial_id, batch_id, status in self._database.execute(
            "select trials.id, trials.batch_id, run_summaries.status from trials "
            "join batches on batches.id = trials.batch_id left join run_summaries on run_summaries.trial_id = trials.id "
            "where batches.campaign_id = ? order by batches.sequence, trials.ordinal", (campaign_id,))]

    def _trial_records(self, condition, parameters):
        return [TrialRecord(trial_id, campaign_id, rescore_of, _load(spec), symbol, status,
                            None if summary is None else _load(summary), batch_id)
                for trial_id, campaign_id, rescore_of, spec, symbol, status, summary, batch_id
                in self._database.execute(_TRIAL_RECORDS + condition, parameters)]

    def _insert_campaign(self, execute, campaign):
        campaign_id = str(uuid4())
        execute("insert into campaigns (id, window_id, kind, search_start, search_end, declaration, declared_at) "
                "values (?, ?, ?, ?, ?, ?, ?)",
                (campaign_id, campaign.window_id, campaign.kind, _instant(campaign.search_start),
                 _instant(campaign.search_end), _json(campaign.declaration), _now()))
        return campaign_id

    def _send(self, execute, window_id, message: OperatorMessage):
        self._database.serialize_outbox(execute, "operator")
        execute("insert into operator_messages (id, window_id, kind, payload, created_at) "
                "values ((select coalesce(max(id), 0) + 1 from operator_messages), ?, ?, ?, ?)",
                (window_id, message.kind, _json(message.payload), _now()))

    def _pause_event(self, execute, window_id, kind, event, detail):
        execute("insert into window_pauses (window_id, sequence, kind, event, detail, recorded_at) "
                "values (?, (select coalesce(max(sequence), 0) + 1 from window_pauses where window_id = ?), ?, ?, ?, ?)",
                (window_id, window_id, kind, event, None if detail is None else _json(detail), _now()))

    def _serves(self, execute, window_id):
        served = [listed for listed, in execute("select window_id from database_windows")]
        if served and window_id not in served:
            raise WindowNotServed(f"This ledger serves {', '.join(sorted(served))}, not {window_id}")

    def _live_trial_count(self, campaign_id, kind):
        return self._database.execute(_LITERATURE_COUNT if kind == "literature" else _ORDINARY_COUNT,
                                      (campaign_id,))[0][0]

    def _ended(self, campaign_id):
        return bool(self._database.execute("select 1 from campaign_ends where campaign_id = ?", (campaign_id,)))

    def _record(self, trial_id, status, summary):
        with self._transaction() as execute:
            execute("insert into run_summaries (trial_id, status, summary, recorded_at) values (?, ?, ?, ?)",
                    (trial_id, status, _json(summary), _now()))

    def _trial_family(self, execute, trial_id):
        found = execute("select campaigns.kind, campaigns.window_id from trials "
                        "left join batches on batches.id = trials.batch_id "
                        "left join campaigns on campaigns.id = batches.campaign_id where trials.id = ?", (trial_id,))
        if not found:
            raise ValueError(f"Unknown trial: {trial_id}")
        return _family(*found[0])

    def _campaign(self, execute, campaign_id):
        found = execute("select kind, window_id, search_start, search_end from campaigns where id = ?", (campaign_id,))
        if not found:
            raise ValueError(f"Unknown campaign: {campaign_id}")
        return found[0]

    def _campaign_record(self, campaign_id):
        found = self._database.execute("select id, window_id, kind, search_start, search_end, declaration "
                                       "from campaigns where id = ?", (campaign_id,))
        if not found:
            raise ValueError(f"Unknown campaign: {campaign_id}")
        found_id, window_id, kind, start, end, declaration = found[0]
        return CampaignRecord(found_id, window_id, kind, _aware(start), _aware(end), _load(declaration))

    @contextmanager
    def _transaction(self):
        try:
            with self._database.transaction():
                yield self._database.execute
        except self._database.integrity_error as error:
            raise ValueError(f"The store rejected the write: {error}") from error


class _Sqlite:
    integrity_error = sqlite3.IntegrityError
    forward_slot_count = "select count(*) from forward_slots where window_id = ?"

    def __init__(self, path):
        self.path = Path(path)
        self.locks = {}
        self.connection = sqlite3.connect(path, isolation_level=None)
        self.connection.execute("pragma foreign_keys = on")
        for schema in (LEDGER_SCHEMA, LOOP_SCHEMA, SEAM_SCHEMA, STARTS_SCHEMA, WINDOWS_SCHEMA, CONFIRMATION_SCHEMA):
            self.connection.executescript(schema.read_text())

    def execute(self, sql, parameters=()):
        return self.connection.execute(sql, parameters).fetchall()

    @contextmanager
    def transaction(self):
        self.connection.execute("begin immediate")
        try:
            yield
        except BaseException:
            self.connection.execute("rollback")
            raise
        self.connection.execute("commit")

    def serialize(self, execute, window_id):
        """Begin immediate already holds the database's only write lock for the whole transaction."""

    def status_counts(self, window_id, campaign_id):
        return self.execute(_STATUS_COUNTS, (window_id, campaign_id, DRY_RUN_PURPOSE))[0]

    def serialize_outbox(self, execute, source):
        """Begin immediate already holds the database's only write lock for the whole transaction."""

    def serialize_pauses(self, execute, window_id):
        """Begin immediate already holds the database's only write lock for the whole transaction."""

    def claim(self, name):
        """Hold the named lock, a file beside the ledger, until the connection closes; False while another holds it."""
        import fcntl

        if name not in self.locks:
            self.locks[name] = open(self.path.with_name(f"{self.path.name}.{name}"), "a")
        try:
            fcntl.flock(self.locks[name], fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def close(self):
        self.connection.close()
        for lock in self.locks.values():
            lock.close()


class _Postgres:
    forward_slot_count = "select forward_slots_used(?)"

    def __init__(self, conninfo):
        import psycopg

        self.integrity_error = psycopg.IntegrityError
        self.connection = psycopg.connect(conninfo, autocommit=True)

    def execute(self, sql, parameters=()):
        cursor = self.connection.execute(sql.replace("?", "%s"), parameters)
        return cursor.fetchall() if cursor.description else []

    def transaction(self):
        return self.connection.transaction()

    def serialize(self, execute, window_id):
        execute("select pg_advisory_xact_lock(?)", (_lock_key(f"window {window_id}"),))

    def status_counts(self, window_id, campaign_id):
        return self.execute("select cap_trials, trial_count, ended, reset_at from window_status_counts(?, ?)",
                            (window_id, campaign_id))[0]

    def serialize_outbox(self, execute, source):
        """Each outbox numbers its messages in the order their transactions commit, so the bot delivers them in that
        order."""
        execute("select pg_advisory_xact_lock(?)", (_lock_key(f"{source} messages"),))

    def serialize_pauses(self, execute, window_id):
        """Pause events take a lock of their own, never the window's, which a campaign's end holds while it judges:
        the operator's /pause and /resume answer within seconds."""
        execute("select pg_advisory_xact_lock(?)", (_lock_key(f"pauses {window_id}"),))

    def claim(self, name):
        """Hold the named lock for the rest of the session; False while another session holds it."""
        return self.execute("select pg_try_advisory_lock(?)", (_lock_key(name),))[0][0]

    def close(self):
        self.connection.close()


def trials_sha256(trial_ids) -> str:
    """The journal's digest of a batch's trials: their ids in declaration order, one per line."""
    return sha256("\n".join(trial_ids).encode()).hexdigest()


def awaiting_reconciliation(marker=RESTORE_MARKER) -> str | None:
    """Why the runner, the bot and confirmation may not start: a restored ledger whose journal reconciliation has not
    passed yet (D16), or None. The restore leaves the root-owned marker and only a full reconciliation removes it."""
    if not os.path.lexists(marker):
        return None
    return (f"The ledger was restored, and {marker} stays until every journal line matches it; reconcile it first, as "
            "root: python -m scripts.restore_ledger reconcile --export <the journal chat's result.json>")


def _counts_toward_cap(campaign):
    return campaign.kind == "exploration" and campaign.declaration.get("purpose") != DRY_RUN_PURPOSE


def _lock_key(name):
    return int.from_bytes(sha256(f"schwarma {name}".encode()).digest()[:8], "big", signed=True)


def _family(kind, window_id):
    return ("literature", window_id) if kind == "literature" else ("ordinary",)


def _instant(value: datetime) -> str:
    # SQLite compares stored instants as text, so every instant shares one UTC format.
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _now():
    return _instant(datetime.now(timezone.utc))


def _aware(value) -> datetime:
    instant = datetime.fromisoformat(value) if isinstance(value, str) else value
    return instant.astimezone(timezone.utc)


def _date(value) -> date:
    return date.fromisoformat(value) if isinstance(value, str) else value


def _placeholders(values):
    return ", ".join("?" for _ in values)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _load(value):
    return json.loads(value) if isinstance(value, str) else value
