"""The campaign loop (D25, D28): one runner drafts, declares, executes, reviews, ends and narrates a window's campaigns,
alternating model providers, until the window stops or pauses.

Every step leaves a durable record before the next begins, so a restart resumes from the ledger alone: it finishes a
declared batch's pending trials, reviews an executed batch, narrates an ended campaign, replays a recorded answer and
never declares twice. Stops and pauses follow from the records too, so a restart lifts none of them.

The runner reads what the host has installed afresh at each campaign boundary and before each model call, and stops,
with a message saying why, when the host no longer matches what a campaign recorded: a restart could not fix that.
"""
from dataclasses import dataclass
from datetime import date, datetime, timezone
import os
from pathlib import Path
import stat
import time

import pandas as pd

from swarms.trading.approvals import CODE_VERSIONS, MODEL_CONFIGURATIONS, Approvals, Deployment, Unapproved
from swarms.trading.blocks import registry
from swarms.trading.loop import answers, prompts
from swarms.trading.loop.backtests import CampaignSpan, campaign_span, judge
from swarms.trading.loop.calls import (CallFailed, Calls, ProviderOutcome, StepFailed, UsageLimited, WorkflowFailure,
                                       described)
from swarms.trading.loop.reports import batch_report, campaign_end_numbers, returns_digest
from swarms.trading.loop.significance import sharpe_bar
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.neighbourhood import SIZES
from swarms.trading.store import Caller, CallStep, OperatorMessage, TrialCapReached, Verdict, WindowNotServed
from swarms.trading.window_manifest import WindowDefinition

PINNED_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
ROLE_KINDS = ("drafter", "planner", "reporter")
PROVIDERS = ("openai", "anthropic")
PAUSED = "paused"


class RunnerRefused(RuntimeError):
    pass


class Unjudgeable(WorkflowFailure):
    """A computation the campaign's verdict rests on failed: the campaign ends without a verdict or candidates."""


class Stopped(Exception):
    """The runner can't go on until the operator acts; its stopped message says why. A restart changes nothing."""

    def __init__(self, reason, detail):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


@dataclass(frozen=True)
class Window:
    """The data window the runner explores: the exploration snapshot's definition and manifest hash."""
    definition: WindowDefinition
    manifest_sha256: str

    @classmethod
    def of(cls, exploration):
        return cls(exploration.manifest.definition, exploration.manifest.sha256)


def trusted_approvals(code_versions=CODE_VERSIONS, model_configurations=MODEL_CONFIGURATIONS, *, owner=0) -> Approvals:
    """The approval files, trusted only when root owns them and their directories and nobody else can write any."""
    for path in (Path(code_versions), Path(model_configurations)):
        for checked, kind in ((path, stat.S_ISREG), (path.parent, stat.S_ISDIR)):
            try:
                status = checked.lstat()
            except FileNotFoundError as missing:
                raise RunnerRefused(f"{checked} is missing") from missing
            if not kind(status.st_mode) or status.st_uid != owner or status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise RunnerRefused(f"{checked} must be owned by root and writable by nobody else")
    return Approvals.load(code_versions, model_configurations)


def holdout_overlap_months(knowledge_cutoff: date, definition) -> int:
    """The months of the window's holdout that start within a model's knowledge (D26)."""
    months, month = 0, pd.Timestamp(definition.holdout_start)
    while month < pd.Timestamp(definition.cutoff) and month.date() <= knowledge_cutoff:
        months, month = months + 1, month + pd.DateOffset(months=1)
    return months


class Runner:
    """Runs a window's campaigns one after another until a stop that only a protocol change lifts (D28), or a pause.

    The adapter answers model calls, the backtests run trials and reference portfolios, and the installation reads the
    host's approvals, deployment and installed artifacts; all are seams, so tests use a scripted adapter, synthetic
    results and a host they set. Campaigns alternate providers, starting with the first provider.
    """

    def __init__(self, store, *, window, installation, deployed_commit, adapter, backtests, first_provider="openai",
                 settings=LOOP_SETTINGS, clock=lambda: datetime.now(timezone.utc), sleep=time.sleep):
        if first_provider not in PROVIDERS:
            raise ValueError(f"The first provider is one of {', '.join(PROVIDERS)}")
        self.store, self.window, self.installation = store, window, installation
        self.deployed_commit, self.backtests, self.first_provider = deployed_commit, backtests, first_provider
        self.settings, self.clock = settings, clock
        self.calls = Calls(store, adapter, settings=settings, clock=clock, sleep=sleep, check=self._check_call)
        self._started, self._blocks, self._digests = False, None, {}

    @property
    def window_id(self):
        return self.window.definition.window_id

    @property
    def protocol(self):
        return self.window.definition.settings

    def run(self) -> str:
        """Run campaigns until the window stops or pauses; the stop, or "paused", is returned."""
        while True:
            outcome = self.run_campaign()
            if isinstance(outcome, str):
                return outcome

    def run_campaign(self):
        """Resume the window's unended campaign, or start its next one, and run it to its end; or return why the window
        takes no new campaign: its stop, or "paused" while a pause is in effect.

        The approvals and the deployment are read afresh at every boundary, so a newer approved version or model
        configuration is taken up by the next campaign without a restart."""
        self._start()
        approvals, deployment = self.installation.approvals(), self.installation.deployment()
        campaigns = self._numbered()
        ends = self.store.campaign_ends(self.window_id)
        if campaigns and campaigns[-1].id not in ends:
            campaign = campaigns[-1]
            return self._run(campaign, self._resumed_callers(campaign, approvals, deployment))
        self._narrate_ended(campaigns, ends, approvals, deployment)
        halt = self._halt(campaigns, ends)
        if halt is not None:
            return halt
        self._check_installed()
        approval = approvals.for_new_campaign(self.window.definition, deployment)
        return self._run(*self._declare(len(self.store.cap_campaigns(self.window_id)) + 1,
                                        campaigns[-1] if campaigns else None, approval))

    def stop(self) -> str | None:
        """Why the window takes no new campaign: its forward slots, its campaign limit or its trial cap (D28)."""
        if self.store.forward_slots_used(self.window_id) >= self.protocol.forward_slots:
            return "forward_slots"
        if self.store.counted_campaigns(self.window_id) >= self.settings.campaign_limit:
            return "campaign_limit"
        if (any(end.reason == "trial_cap" for end in self.store.campaign_ends(self.window_id).values())
                or self.store.cap_trial_count(self.window_id) + min(SIZES) > self.settings.trial_cap):
            return "trial_cap"
        return None

    def _start(self):
        """Once per process: the threads pinned, the snapshot's definition the one the window's approved freeze bound,
        the ledger serving that window and held by this runner alone, and the host's installed artifacts approved."""
        if self._started:
            return
        unpinned = [name for name in PINNED_THREADS if os.environ.get(name) != "1"]
        if unpinned:
            raise RunnerRefused(f"The runner needs {' and '.join(f'{name}=1' for name in unpinned)} so trials re-score "
                                "identically")
        freeze = self.installation.approvals().freeze(self.window_id)
        if self.window.definition.sha256 != freeze.exploration_definition_sha256:
            raise self._stop("manifest_mismatch", f"the snapshot carries definition {self.window.definition.sha256}, "
                                                  f"not {freeze.exploration_definition_sha256}, the search-only form "
                                                  f"of the definition {self.window_id} froze")
        try:
            self.store.claim_runner(window_id=self.window_id, definition_sha256=freeze.definition_sha256)
        except WindowNotServed as refused:
            raise self._stop("database_window", str(refused)) from refused
        self._check_installed()
        self._started = True

    def _stop(self, reason, detail):
        self.store.queue_message(self.window_id, OperatorMessage(kind="stopped", payload={"reason": reason,
                                                                                          "detail": detail}))
        return Stopped(reason, detail)

    def _check_installed(self):
        problems = self.installation.mismatches(self.window.definition)
        if problems:
            raise self._stop("artifact_mismatch", "; ".join(problems))

    def _check_call(self, caller):
        """Before every model call: the host still runs the code version and the roles.toml its campaign recorded,
        with every installed artifact approved."""
        deployment = self.installation.deployment()
        if deployment != Deployment(caller.code_version, caller.roles_sha256):
            raise self._stop("artifact_mismatch", f"{caller.role}'s campaign runs code version {caller.code_version} "
                                                  f"with roles.toml {caller.roles_sha256}; the host now has "
                                                  f"{deployment.code_version} with {deployment.model_configuration}")
        self._check_installed()

    def _numbered(self):
        return [campaign for campaign in self.store.cap_campaigns(self.window_id) if "number" in campaign.declaration]

    def _resumed(self, campaign, approvals, deployment):
        recorded = Deployment(campaign.declaration["code_version"], campaign.declaration["roles_sha256"])
        return approvals.for_resumed_campaign(self.window.definition, recorded, deployment)

    def _resumed_callers(self, campaign, approvals, deployment):
        """A resumed campaign runs on the snapshot, code version and model configuration it recorded, or not at all:
        the runner stops rather than restart into the same refusal."""
        number = campaign.declaration["number"]
        if campaign.declaration["manifest_sha256"] != self.window.manifest_sha256:
            raise self._stop("manifest_mismatch", f"campaign {number} ran on snapshot "
                                                  f"{campaign.declaration['manifest_sha256']}, not "
                                                  f"{self.window.manifest_sha256}")
        try:
            callers = self._callers(campaign.declaration["provider"], self._resumed(campaign, approvals, deployment))
        except Unapproved as refused:
            raise self._stop("unapproved_resume", f"campaign {number}: {refused}") from refused
        self._check_installed()
        return callers

    def _callers(self, provider, approval):
        roles = approval.model_configuration.roles
        missing = [f"{provider}.{kind}" for kind in ROLE_KINDS if f"{provider}.{kind}" not in roles]
        if missing:
            raise Unapproved(f"The approved model configuration has no {', '.join(missing)}")
        return {kind: Caller(role=f"{provider}.{kind}", model=roles[f"{provider}.{kind}"].model,
                             knowledge_cutoff=roles[f"{provider}.{kind}"].knowledge_cutoff,
                             code_version=approval.code_version.code_version,
                             roles_sha256=approval.model_configuration.roles_sha256)
                for kind in ROLE_KINDS}

    def _halt(self, campaigns, ends):
        """The window's stop, reported once, or "paused" once a pause is in effect; two failed campaigns in a row and
        proposals waiting after enough campaigns pause it first."""
        stop = self.stop()
        if stop is not None:
            self.store.record_stop(self.window_id, {
                "stop": stop, "cap_trials": self.store.cap_trial_count(self.window_id),
                "campaigns": self.store.counted_campaigns(self.window_id),
                "forward_slots_used": self.store.forward_slots_used(self.window_id)})
            return stop
        events = self.store.pause_events(self.window_id)
        failures = self._failures(campaigns, ends, events)
        if failures:
            self.store.pause_window(self.window_id, "failures", detail={"failures": failures})
        if campaigns and self._review_due(campaigns, events):
            self.store.pause_window(self.window_id, "review",
                                    detail={"after_campaign": campaigns[-1].declaration["number"]})
        return PAUSED if self.store.active_pauses(self.window_id) else None

    def _failures(self, campaigns, ends, events):
        """The last failed campaigns in a row since the last failures pause, once there are enough of them: a workflow
        failure, or an end without a batch short of the cap."""
        covered = max((failure["campaign"] for event in events if event.kind == "failures" and event.event == "pause"
                       for failure in event.detail["failures"]), default=0)
        streak = []
        for campaign in campaigns:
            number, end = campaign.declaration["number"], ends[campaign.id]
            if number <= covered:
                continue
            if end.reason == "workflow_failure" or (end.trials == 0 and end.reason != "trial_cap"):
                streak.append({"campaign": number, "reason": end.reason})
            else:
                streak = []
        return streak[-self.settings.failures_before_pause:] if len(
            streak) >= self.settings.failures_before_pause else None

    def _review_due(self, campaigns, events):
        if not self.store.waiting_proposals(self.window_id):
            return False
        last = max((event.detail["after_campaign"] for event in events if event.kind == "review"
                    and event.event == "pause"), default=0)
        return sum(campaign.declaration["number"] > last for campaign in campaigns) >= (
            self.settings.campaigns_between_reviews)

    def _declare(self, number, previous, approval):
        """Draft and declare campaign `number` with the provider after the previous campaign's, or the other one while
        that one is limited or down; a drafter that stays invalid declares a campaign that ends at once.

        The campaign's holdout overlap is the window's running maximum: its drafting prompt carries earlier campaigns'
        text, written by models that may know more of the holdout than its own (D26)."""
        definition = self.window.definition
        preferred = self.first_provider if previous is None else _other(previous.declaration["provider"])
        step = CallStep(window_id=self.window_id, campaign_number=number, batch_sequence=0, name="drafting")
        earlier = [campaign.declaration["holdout_overlap_months"] for campaign in self._numbered()]
        while True:
            provider, note = self._drafting_provider(step, preferred)
            callers = self._callers(provider, approval)
            cap_trials = self.store.cap_trial_count(self.window_id)
            overlaps = {caller.role: holdout_overlap_months(caller.knowledge_cutoff, definition)
                        for caller in callers.values()}
            declaration = {
                "provider": provider, "provider_note": note,
                "roles": {caller.role: {"model": caller.model, "knowledge_cutoff": caller.knowledge_cutoff.isoformat(),
                                        "holdout_overlap_months": overlaps[caller.role]}
                          for caller in callers.values()},
                "holdout_overlap_months": max([*overlaps.values(), *earlier]),
                "code_version": approval.code_version.code_version,
                "roles_sha256": approval.model_configuration.roles_sha256,
                "manifest_sha256": self.window.manifest_sha256, "deployed_commit": self.deployed_commit,
                "schemas": {kind: answers.schema_sha256(model) for kind, model in answers.ANSWERS.items()},
                "token_budget": self.settings.token_budget, "call_budget": self.settings.call_budget,
                "call_ceiling": self.settings.call_ceiling, "cap_trials_left": self.settings.trial_cap - cap_trials,
                "significance": {"dsr_threshold": self.protocol.dsr_threshold,
                                 "annualization_days": self.protocol.annualization_days}}
            try:
                drafted = self.calls.ask(
                    step, callers["drafter"], self._drafting_prompt(number, cap_trials), answers.Draft,
                    lambda draft, papers: answers.check_draft(
                        draft, papers, coins=self.backtests.coins(campaign_span(definition, draft.input_sets))),
                    wait=provider != preferred)
            except (UsageLimited, CallFailed):
                continue
            except StepFailed as failure:
                return self._declared(number, definition.search_start, definition.holdout_start, declaration | {
                    "drafting_failure": failure.reason, "drafting_error": str(failure)}), callers
            span = campaign_span(definition, drafted.value.input_sets)
            drafting = {"attempt_id": drafted.attempt_id, "prompt_sha256": drafted.prompt_sha256}
            failure = self._reference_failure(number, span)
            if failure is not None:
                return self._declared(number, definition.search_start, definition.holdout_start, declaration | {
                    "drafting_failure": WorkflowFailure.reason, "drafting_error": failure,
                    "drafting": drafting}), callers
            return self._declared(number, span.start, span.end, declaration | {
                "drafting": drafting, "theme": drafted.value.theme,
                "hypotheses": answers.hypothesis_bank(drafted.value), "input_sets": list(span.input_sets),
                "timeframes": list(drafted.value.timeframes)}), callers

    def _reference_failure(self, number, span):
        """Why the reference portfolios of a drafted campaign's span cannot be computed, or None once they are: an
        error, or a runner that died computing them at every start."""
        starts = self.store.reference_starts(self.window_id, number)
        if starts >= self.settings.interruptions_before_failure:
            return f"the runner stopped {starts} times while computing the drafted span's reference portfolios"
        self.store.start_references(self.window_id, number)
        try:
            self.backtests.references(span)
        except Exception as error:
            return f"the drafted span's reference portfolios failed: {described(error)}"
        return None

    def _drafting_provider(self, step, preferred):
        """The provider that drafts the campaign, and why it is not the preferred one: the records show the preferred
        provider limited past now or failing at this boundary, or the other one already drafting. The one it passes to
        waits out its own limits and failures."""
        records = [record for record in self.store.calls(self.window_id, step.campaign_number) if record.step == step]
        fallback = _other(preferred)
        if any(record.caller.provider == fallback for record in records):
            before = [record for record in records if record.caller.provider == preferred]
            return fallback, _unavailable(preferred, before[-1]) if before else None
        if records and (records[-1].outcome == "call_failure"
                        or (records[-1].outcome == "usage_limit" and records[-1].reset_at > self.clock())):
            return fallback, _unavailable(preferred, records[-1])
        return preferred, None

    def _declared(self, number, start, end, declaration):
        failure = declaration.get("drafting_failure")
        announcement = OperatorMessage(kind="campaign_declared", payload={
            "campaign": number, "provider": declaration["provider"], "provider_note": declaration["provider_note"],
            "models": {role: entry["model"] for role, entry in declaration["roles"].items()},
            "holdout_overlap_months": declaration["holdout_overlap_months"], "theme": declaration.get("theme"),
            "hypotheses": None if failure else len(declaration["hypotheses"]),
            "input_sets": declaration.get("input_sets"), "timeframes": declaration.get("timeframes"),
            "cap_trials_left": declaration["cap_trials_left"],
            "campaigns_left": self.settings.campaign_limit - self.store.counted_campaigns(self.window_id),
            "drafting_failure": failure})
        campaign_id = self.store.declare_loop_campaign(window_id=self.window_id, number=number, search_start=start,
                                                       search_end=end, declaration=declaration,
                                                       campaign_limit=self.settings.campaign_limit,
                                                       announcement=announcement)
        return next(campaign for campaign in self.store.cap_campaigns(self.window_id) if campaign.id == campaign_id)

    def _run(self, campaign, callers):
        reason, failure = campaign.declaration.get("drafting_failure"), None
        if reason is None:
            try:
                while reason is None:
                    reason = self._next_batch(campaign, callers)
            except Unjudgeable as unjudgeable:
                reason, failure = unjudgeable.reason, str(unjudgeable)
            except StepFailed as stepped:
                reason = stepped.reason
        ended = self._end(campaign, reason, failure)
        self._narrate(campaign, ended, callers["reporter"])
        return ended

    def _next_batch(self, campaign, callers):
        """Finish the latest batch from its last durable record and declare the next, or name why the campaign
        ends. A plan answered before a crash is declared whatever its own tokens cost, as it would have been."""
        batches = self.store.batches(campaign.id)
        if batches:
            pending = self.store.pending_batch(campaign.id)
            if pending is not None:
                self._execute(CampaignSpan.of(campaign), pending)
            if batches[-1].review is None:
                self._review(campaign, batches[-1], callers["reporter"])
                batches = self.store.batches(campaign.id)
        number = campaign.declaration["number"]
        if len(batches) >= self.settings.batch_limit:
            return "batch_limit"
        sequence, bank = len(batches) + 1, campaign.declaration["hypotheses"]
        step = CallStep(window_id=self.window_id, campaign_number=number, batch_sequence=sequence, name="planning")
        if (self.calls.recorded(step, callers["planner"]) is None
                and self.calls.spending(self.window_id, number).exhausted(self.settings)):
            return "budget"
        if self.store.cap_trial_count(self.window_id) + min(SIZES) > self.settings.trial_cap:
            return "trial_cap"
        plan = self.calls.ask(step, callers["planner"], self._planning_prompt(campaign, sequence, batches), answers.Plan,
                              lambda answer, papers: self._checked_plan(campaign, sequence, batches, answer)).value
        if plan.end_campaign is not None:
            return "planner_stop"
        try:
            self.store.declare_batch(campaign.id, sequence=sequence,
                                     hypothesis=next(item for item in bank if item["id"] == plan.hypothesis),
                                     runs=self._planned(campaign, plan), trial_cap=self.settings.trial_cap,
                                     proposal=None if plan.proposal is None or self._repeated(plan.proposal.name)
                                     else plan.proposal.model_dump(mode="json"))
        except TrialCapReached:
            return "trial_cap"
        return None

    def _checked_plan(self, campaign, sequence, batches, plan):
        """A planned batch compiles and repeats nothing; an end comes from batch 3 on, and only while none of the
        campaign's trials clears the DSR threshold at the current trial count, the count its verdict would judge, so a
        stopped campaign never yields a candidate."""
        if plan.end_campaign is None:
            self._planned(campaign, plan)
        elif sequence < answers.FIRST_STOP_BATCH or any(
                report.best is not None and report.best.dsr >= self.protocol.dsr_threshold
                for report in self._reports(campaign, batches).values()):
            raise answers.ModelError(
                f"A campaign may end before its batch limit from batch {answers.FIRST_STOP_BATCH} on, and only while "
                f"none of its trials clears a DSR of {self.protocol.dsr_threshold:.2f} at the current trial count; plan "
                "this batch")

    def _planned(self, campaign, plan):
        declaration = campaign.declaration
        return answers.planned_runs(plan, bank=declaration["hypotheses"], input_sets=declaration["input_sets"],
                                    timeframes=declaration["timeframes"], declared=self._declared_structures(campaign),
                                    repeats=self._window_strategies(campaign))

    def _repeated(self, name):
        """What a proposed block's name repeats, whatever its capitals: a building block, a proposal the window filed, or
        None, when the proposal is filed for the operator."""
        name = name.strip().lower()
        if name in registry():
            return "a building block"
        if name in {record.proposal["name"].strip().lower() for record in self.store.block_proposals(self.window_id)}:
            return "a filed proposal"
        return None

    def _proposals(self, campaign, batches):
        """The window's filed proposals with their dispositions, and the campaign's plans whose proposal was not filed,
        with the reason recomputed from the plan the ledger recorded."""
        filed = self.store.block_proposals(self.window_id)
        summaries = [prompts.ProposalSummary(record.proposal["name"], record.campaign_number, record.batch_sequence,
                                             f"{record.proposal['measure']}; " + {
                                                 None: "waiting for the operator", "approved": "approved",
                                                 "declined": "declined"}[record.decision])
                     for record in filed]
        declared = {batch.sequence for batch in batches}
        filed_here = {record.batch_sequence for record in filed if record.campaign_id == campaign.id}
        number = campaign.declaration["number"]
        for call in self.store.calls(self.window_id, number):
            if (call.step.name != "planning" or call.outcome != "answered" or call.answer.get("proposal") is None
                    or call.step.batch_sequence not in declared or call.step.batch_sequence in filed_here):
                continue
            name = call.answer["proposal"]["name"]
            summaries.append(prompts.ProposalSummary(name, number, call.step.batch_sequence,
                                                     f"not filed, since its name repeats {self._repeated(name)}"))
        return sorted(summaries, key=lambda summary: (summary.campaign, summary.batch))

    def _window_strategies(self, current):
        """The digest of each strategy the window's loop campaigns over the current campaign's span declared, with the
        batch that first ran it: the campaigns the cap counts, with a number, so never the phase 7 dry run. Over another
        span the same strategy is another trial, with other returns."""
        repeats = {}
        for campaign in self.store.cap_campaigns(self.window_id):
            if ("number" not in campaign.declaration or (campaign.search_start, campaign.search_end)
                    != (current.search_start, current.search_end)):
                continue
            for trial in self.store.declared_trials(campaign.id):
                if trial.id not in self._digests:
                    self._digests[trial.id] = answers.strategy_digest(trial.spec, trial.symbol)
                repeats.setdefault(self._digests[trial.id],
                                   f"batch {trial.batch_sequence} of campaign {campaign.declaration['number']}")
        return repeats

    def _declared_structures(self, campaign):
        """Each strategy structure the campaign declared, with the batch and the hypothesis that first ran it."""
        batches = {batch.id: (batch.sequence, batch.hypothesis["id"]) for batch in self.store.batches(campaign.id)}
        declared = {}
        for trial in self.store.campaign_trials(campaign.id):
            declared.setdefault(answers.strategy_structure(trial.spec, trial.symbol), batches[trial.batch_id])
        return declared

    def _execute(self, span, batch):
        """Run the batch's pending trials, each marked as started first: any failure is that trial's outcome, and a
        trial the runner died on at every start fails once its interruptions are spent."""
        for trial in batch.pending:
            starts = self.store.trial_starts(trial.id)
            if starts >= self.settings.interruptions_before_failure:
                self.store.record_failure(trial.id, f"the runner stopped {starts} times while running this trial")
                continue
            self.store.start_trial(trial.id)
            started = time.perf_counter()
            try:
                summary = self.backtests.run(span, trial.spec, trial.symbol)
                self.store.record_summary(trial.id, summary | {
                    "wall_seconds": round(time.perf_counter() - started, 3), "commit": self.deployed_commit})
            except Exception as error:
                self.store.record_failure(trial.id, described(error))

    def _reports(self, campaign, batches):
        """Each batch's report at the campaign's current trial count, by batch sequence."""
        trials = self.store.campaign_trials(campaign.id)
        trial_count = self.store.trial_count(campaign.id)
        sequences = {batch.id: batch.sequence for batch in self.store.batches(campaign.id)}
        traded = [(sequences[trial.batch_id], returns_digest(trial.summary)) for trial in trials
                  if trial.status == "completed" and trial.summary["trades"]]
        reports = {}
        for batch in batches:
            earlier = {}
            for sequence, digest in traded:
                if sequence < batch.sequence:
                    earlier.setdefault(digest, sequence)
            try:
                reports[batch.sequence] = batch_report(
                    [trial for trial in trials if trial.batch_id == batch.id],
                    self.backtests.references(CampaignSpan.of(campaign)), trial_count, settings=self.protocol,
                    earlier=earlier)
            except Exception as error:
                raise Unjudgeable(f"the report of batch {batch.sequence} failed: {described(error)}") from error
        return reports

    def _review(self, campaign, batch, caller):
        number = campaign.declaration["number"]
        report = self._reports(campaign, [batch])[batch.sequence]
        step = CallStep(window_id=self.window_id, campaign_number=number, batch_sequence=batch.sequence, name="review")
        trials = [trial for trial in self.store.declared_trials(campaign.id) if trial.batch_sequence == batch.sequence]
        reviewed = self.calls.ask(step, caller, prompts.review_prompt(
            number, batch.sequence, self.window_id, prompts.BankHypothesis.of(batch.hypothesis),
            prompts.BatchDesign.of(trials), report, prompts.Rules.of(self.protocol, self.settings)), answers.Report)
        self.store.record_review(batch.id, attempt_id=reviewed.attempt_id,
                                 review=reviewed.value.model_dump(mode="json"))

    def _end(self, campaign, reason, failure=None):
        """End the campaign with its verdict at the frozen trial count; a computation the verdict rests on that fails
        ends it as a workflow failure, its record naming the error, without a verdict or candidates."""
        trials = self.store.campaign_trials(campaign.id)
        if failure is None and trials:
            try:
                return self.store.end_campaign(campaign.id, reason=reason, judge=self._judge(campaign, trials))
            except Unjudgeable as unjudgeable:
                failure = str(unjudgeable)
        return self.store.end_campaign(campaign.id, reason=reason if failure is None else WorkflowFailure.reason,
                                       judge=lambda trial_count: Verdict(record={"error": failure, "candidates": []}))

    def _judge(self, campaign, trials):
        batches = self.store.batches(campaign.id)
        provenance = {name: campaign.declaration[name] for name in ("code_version", "manifest_sha256", "roles_sha256")}
        try:
            references = self.backtests.references(CampaignSpan.of(campaign))
        except Exception as error:
            raise Unjudgeable(f"the reference portfolios failed: {described(error)}") from error

        def judged(trial_count):
            try:
                return judge(trials, batches, references, trial_count, settings=self.protocol, provenance=provenance)
            except Exception as error:
                raise Unjudgeable(f"the verdict failed: {described(error)}") from error

        return judged

    def _narrate_ended(self, campaigns, ends, approvals, deployment):
        """Complete every ended campaign that still owes its narrative record, as after a crash at its end; one whose
        code version or model configuration is no longer the deployed one gets none."""
        recorded = self.store.narratives(self.window_id)
        for campaign in campaigns:
            if campaign.id in ends and campaign.id not in recorded:
                try:
                    caller = self._callers(campaign.declaration["provider"],
                                           self._resumed(campaign, approvals, deployment))["reporter"]
                except Unapproved:
                    caller = None
                self._narrate(campaign, ends[campaign.id], caller)

    def _narrate(self, campaign, ended, caller):
        """The reporter's narrative of an ended campaign, recorded with the message that reports the end. A campaign
        without a batch gets none, and a narrative that fails, or meets a usage limit, a call failure or broken
        credentials, leaves it empty: it never holds the boundary. It is asked outside the campaign's budgets."""
        number, batches = campaign.declaration["number"], self.store.batches(campaign.id)
        numbers = campaign_end_numbers(number, ended, len(batches), self.store.trial_outcomes(campaign.id),
                                       days=(campaign.search_end - campaign.search_start).days,
                                       settings=self.protocol)
        stop_reason = None if ended.reason != "planner_stop" else next(
            call.answer["end_campaign"] for call in reversed(self.store.calls(self.window_id, number))
            if call.step.name == "planning" and call.outcome == "answered" and call.answer.get("end_campaign"))
        narrative = attempt_id = None
        if batches and caller is not None:
            step = CallStep(window_id=self.window_id, campaign_number=number, batch_sequence=0, name="narrative")
            reviews = [(batch.sequence, batch.hypothesis["id"], (batch.review or {}).get("text", ""))
                       for batch in batches]
            try:
                answered = self.calls.ask(step, caller, prompts.narrative_prompt(
                    prompts.CampaignContext.of(campaign), numbers, reviews, self.window_id, stop_reason), answers.Report,
                    wait=False, budgeted=False)
                narrative, attempt_id = answered.value.text, answered.attempt_id
            except (StepFailed, ProviderOutcome):
                pass
        self.store.record_narrative(campaign.id, attempt_id=attempt_id, narrative=narrative, ended=numbers)

    def _drafting_prompt(self, number, cap_trials):
        definition = self.window.definition
        ends, narratives = self.store.campaign_ends(self.window_id), self.store.narratives(self.window_id)
        earlier = [prompts.CampaignSummary.of(campaign, ends[campaign.id], self.store.batches(campaign.id),
                                              self.store.trial_outcomes(campaign.id), narratives.get(campaign.id))
                   for campaign in self._numbered() if campaign.id in ends]
        trial_count = self.store.overlapping_trial_count(definition.search_start, definition.holdout_start)
        counts = prompts.Counts(trial_count, self._bar(trial_count, (definition.holdout_start
                                                                     - definition.search_start).days),
                                self.protocol.dsr_threshold, self.settings.trial_cap - cap_trials)
        return prompts.drafting_prompt(number, prompts.SearchPeriod.of(definition, self.settings),
                                       prompts.Rules.of(self.protocol, self.settings), counts, earlier,
                                       self._catalogue())

    def _planning_prompt(self, campaign, sequence, batches):
        span = CampaignSpan.of(campaign)
        trial_count = self.store.trial_count(campaign.id)
        reports = self._reports(campaign, batches)
        declared = self.store.declared_trials(campaign.id)
        summaries = [prompts.BatchSummary(batch.sequence, batch.hypothesis["id"],
                                          prompts.BatchDesign.of([trial for trial in declared
                                                                  if trial.batch_sequence == batch.sequence]),
                                          reports[batch.sequence], (batch.review or {}).get("text"))
                     for batch in batches]
        counts = prompts.Counts(trial_count, self._bar(trial_count, span.days), self.protocol.dsr_threshold,
                                self.settings.trial_cap - self.store.cap_trial_count(self.window_id))
        return prompts.planning_prompt(prompts.CampaignContext.of(campaign), sequence, summaries, counts,
                                       prompts.Rules.of(self.protocol, self.settings), self.window_id,
                                       self._catalogue(), self._proposals(campaign, batches))

    def _bar(self, trial_count, days):
        return sharpe_bar(trial_count, days, dsr_threshold=self.protocol.dsr_threshold,
                          annualization_days=self.protocol.annualization_days)

    def _catalogue(self):
        if self._blocks is None:
            self._blocks = prompts.catalogue(registry())
        return self._blocks


def _other(provider):
    return next(other for other in PROVIDERS if other != provider)


def _unavailable(provider, record):
    if record.outcome == "usage_limit":
        return f"{provider} was usage-limited until {record.reset_at.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    return f"{provider}'s call failed: {record.error}"
