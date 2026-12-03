"""A synthetic window, a scripted provider and synthetic results for driving the campaign loop in tests."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd

from swarms.trading.approvals import (ApprovedCodeVersion, ApprovedModelConfiguration, Approvals, CodeVersions,
                                      Deployment, ModelConfigurations, RoleModel)
from swarms.trading.loop.calls import Reply, ScriptedAdapter
from swarms.trading.loop.runner import Runner, Window
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.run_summary import MEASUREMENTS
from swarms.trading.store import trials_sha256

WINDOW_ID = "fixture-2026"
CODE_VERSION, ROLES_SHA256, MANIFEST_SHA256 = "c" * 64, "b" * 64, "a" * 64
DEFINITION_SHA256 = "7" * 64
COMMIT = "0123456789abcdef0123456789abcdef01234567"
DAYS = pd.date_range("2022-10-01", "2025-10-01", inclusive="left", tz="UTC")
EDGE_DRIFT = 0.0015
EDGE_THRESHOLD, PLAIN_THRESHOLD = 0.8, 0.7
LOOKBACKS = (24, 48, 72, 96, 120, 168, 240, 288, 336, 480)
HORIZONS = (24, 48, 72, 96, 120, 168, 240, 288, 336, 480, 528, 672, 720, 1200, 1320, 1440, 2160, 4320)
CENTRE_LOOKBACKS = (72, 96, 120)
VARIED = {5: ["nodes.ret.hours"], 9: ["nodes.ret.hours", "exits.horizon.hours"]}
REFUSED_LOOKBACK = 8760
ROLES = {"openai.drafter": RoleModel(model="gpt-6-astra", knowledge_cutoff=date(2026, 4, 30)),
         "openai.planner": RoleModel(model="gpt-6-astra", knowledge_cutoff=date(2026, 4, 30)),
         "openai.reporter": RoleModel(model="gpt-6.1-sol", knowledge_cutoff=date(2026, 5, 31)),
         "anthropic.drafter": RoleModel(model="claude-opus-5-5", knowledge_cutoff=date(2026, 6, 30)),
         "anthropic.planner": RoleModel(model="claude-opus-5-5", knowledge_cutoff=date(2026, 6, 30)),
         "anthropic.reporter": RoleModel(model="claude-sonnet-5-5", knowledge_cutoff=date(2026, 6, 30))}
DRAFT = {"theme": "carry and momentum", "input_sets": ["P"], "timeframes": [24],
         "hypotheses": [{"mechanism": "persistent drift", "expected": "steady gains", "disproof": "no drift",
                         "papers": [], "coins": []},
                        {"mechanism": "noise", "expected": "nothing", "disproof": "any edge", "papers": [],
                         "coins": []}]}
TOKENS_ENDING_AFTER_TWO_BATCHES = LOOP_SETTINGS.token_budget // 5
TOKENS_CROSSING_THE_BUDGET_WITH_A_PLAN = LOOP_SETTINGS.token_budget // 4
PROPOSAL = {"name": "funding_skew", "measure": "the skew of funding rates across coins",
            "mechanism": "crowded carry unwinds", "inputs": ["funding_rate"], "code_sketch": "skew(funding)"}


class Crash(BaseException):
    pass


@contextmanager
def fast_directory(fallback):
    """A directory in memory where the machine has one, so a local ledger's many commits stay cheap."""
    shared = Path("/dev/shm")
    if not (shared.is_dir() and os.access(shared, os.W_OK)):
        yield fallback
        return
    with tempfile.TemporaryDirectory(dir=shared, prefix="schwarma-ledger-") as directory:
        yield Path(directory)


def synthetic_definition(**changes):
    from swarms.trading.window_manifest import WindowDefinition
    from tests.test_window_manifest import definition_data

    return WindowDefinition.model_validate(definition_data() | {
        "window_id": WINDOW_ID, "search_start": "2022-10-01T00:00:00Z", "holdout_start": "2025-10-01T00:00:00Z",
        "cutoff": "2026-10-01T00:00:00Z", "input_starts": [], "code_version": CODE_VERSION} | changes)


def approvals(definition, versions=(CODE_VERSION,), configurations=(ROLES_SHA256,)):
    """Approvals whose version 1 binds the window to a frozen definition whose search-only form is `definition`."""
    approved_at = datetime(2026, 10, 21, tzinfo=timezone.utc)
    freeze = {"definition_sha256": DEFINITION_SHA256, "exploration_definition_sha256": definition.sha256}
    return Approvals(
        CodeVersions(windows={definition.window_id: tuple(
            ApprovedCodeVersion(version=number, code_version=digest, commit="f" * 40, approved_at=approved_at,
                                **(freeze if number == 1 else {}))
            for number, digest in enumerate(versions, 1))}),
        ModelConfigurations(configurations=tuple(
            ApprovedModelConfiguration(roles_sha256=digest, approved_at=approved_at, roles=ROLES)
            for digest in configurations)))


def summary(returns, days=DAYS, coins=(0.4, 0.3, 0.3)):
    series = pd.Series(returns, index=days)
    total = float(series.sum())
    return {"pooled": True, "days": [day.date().isoformat() for day in days], "daily_returns": series.tolist(),
            "stressed_returns": (series - 0.0001).tolist(),
            "entry_days": [day.date().isoformat() for day in days[::7]],
            "trade_pnl": series.resample("7D").sum().tolist(),
            "coin_pnl": {coin: total * share for coin, share in zip("ABC", coins)},
            "trades": len(days[::7]), "skipped_entries": 0, "flags": []}


def momentum_spec(lookback, *, horizon=24, cooldown=0, threshold=EDGE_THRESHOLD, timeframe=24, condition="gt"):
    """A strategy spec in the language's own form: long the coins whose return ranks above the threshold."""
    return {"timeframe_hours": timeframe, "input_sets": ["P"],
            "nodes": [{"id": "ret", "block": "pct", "inputs": {"x": "$close"}, "params": {"hours": lookback}},
                      {"id": "rank", "block": "cs_rank", "inputs": {"x": "ret"}, "params": {}},
                      {"id": "up", "block": condition, "inputs": {"x": "rank"}, "params": {"threshold": threshold}}],
            "long": "up", "short": None, "universe_filter": None, "rebalance": None,
            "entry": {"trigger": "level", "cooldown_hours": cooldown, "opposite": "ignore"},
            "exits": [{"kind": "horizon", "hours": horizon, "multiplier": 1, "unit": "fraction", "input": None,
                       "trail_kind": "chandelier"}]}


def variation(spec, symbol=None):
    """A spec as a planner writes it under the strict schema: ports and parameters as lists."""
    defaults = {"short": None, "universe_filter": None, "rebalance": None,
                "entry": {"trigger": "level", "cooldown_hours": 0, "opposite": "ignore"}}
    exit_defaults = {"hours": None, "multiplier": 1, "unit": "fraction", "input": None, "trail_kind": "chandelier"}
    return defaults | {key: value for key, value in spec.items() if key not in ("nodes", "exits")} | {
        "symbol": symbol,
        "nodes": [{"id": node["id"], "block": node["block"],
                   "inputs": [{"port": port, "source": source} for port, source in node["inputs"].items()],
                   "params": [{"name": name, "value": value} for name, value in node.get("params", {}).items()]}
                  for node in spec["nodes"]],
        "exits": [exit_defaults | exit for exit in spec.get("exits", ())]}


class SyntheticBacktests:
    """Results without a market: a spec's drift follows its threshold and its seed follows the spec itself."""

    def __init__(self, references=None, days=DAYS):
        self.days = days
        self._references = pd.DataFrame(index=days) if references is None else references
        self.spans, self.runs = [], []

    def references(self, span):
        self.spans.append(span)
        return self._references

    def coins(self, span):
        return frozenset({"BTCUSDT", "ETHUSDT"})

    def run(self, span, spec, symbol):
        self.runs.append(spec)
        nodes = {node["id"]: node for node in spec["nodes"]}
        if nodes["ret"]["params"]["hours"] == REFUSED_LOOKBACK:
            raise ValueError("the engine refused the spec")
        seed = int(sha256(json.dumps([spec, symbol], sort_keys=True).encode()).hexdigest()[:8], 16)
        drift = EDGE_DRIFT if nodes["up"]["params"]["threshold"] == EDGE_THRESHOLD else 0.0
        return summary(np.random.default_rng(seed).normal(drift, 0.01, len(self.days)), self.days)


def planned_batch(prompt):
    return map(int, re.search(r"Plan batch (\d+) of campaign (\d+)", prompt).groups())


def plan(prompt, size=5):
    """Odd batches test h1 with the edge's threshold, even ones h2 on a structure of its own: a strategy structure is
    tested under one hypothesis. Every batch of the window gets a centre of its own, its horizon, cooldown and lookback
    counting through their grids, since a batch the window ran already is refused; it varies the lookback around the
    centre, and the horizon too when it runs 9 trials."""
    batch, campaign = planned_batch(prompt)
    hypothesis = "h1" if batch % 2 else "h2"
    threshold, condition = (EDGE_THRESHOLD, "gt") if hypothesis == "h1" else (PLAIN_THRESHOLD, "ge")
    position = (campaign - 1) * LOOP_SETTINGS.batch_limit + batch - 1
    centre = momentum_spec(CENTRE_LOOKBACKS[position // (len(HORIZONS) * len(LOOKBACKS)) % len(CENTRE_LOOKBACKS)],
                           horizon=HORIZONS[position % len(HORIZONS)],
                           cooldown=LOOKBACKS[position // len(HORIZONS) % len(LOOKBACKS)], threshold=threshold,
                           condition=condition)
    return {"hypothesis": hypothesis, "centre": variation(centre), "varied": VARIED[size], "size": size,
            "proposal": None, "end_campaign": None}


def proposing(prompt, size):
    """Plans that propose a building block with the first batch of every campaign."""
    planned = plan(prompt, size)
    batch, campaign = planned_batch(prompt)
    return planned | {"proposal": PROPOSAL | {"name": f"funding_skew_{campaign}"}} if batch == 1 else planned


def report(prompt):
    digest = sha256(prompt.encode()).hexdigest()[:16]
    if prompt.startswith("Narrate"):
        return {"text": f"narrated {digest}"}
    return {"text": f"reviewed {digest}"}


def scripted(tokens=TOKENS_ENDING_AFTER_TWO_BATCHES, size=5, draft=DRAFT, planned=plan, papers=()):
    """A provider that answers every role deterministically from its prompt, so a resumed run gets the same answers."""
    def answer(role, prompt):
        kind = role.split(".")[1]
        if kind == "drafter":
            body = draft
        elif kind == "planner":
            body = planned(prompt, size)
        else:
            body = report(prompt)
        return Reply(json.dumps(body), usage={"total_tokens": tokens}, tokens=tokens, papers=tuple(papers))

    return ScriptedAdapter(answer)


def installed_host(root, definition, approved=None):
    """A host tree the runner's real installation reads: the checkout's host artifacts where they are installed, the
    window's paper cutoff, the checkout's roles.toml, and approval files only root, here the test's user, can write."""
    from swarms.trading.approvals import INSTALLED, paper_cutoff, paper_cutoff_path
    from swarms.trading.loop.installation import Installation
    from tests.checkouts import ROOT

    installed = {relative: root / "installed" / relative for relative in INSTALLED}
    for relative, path in installed.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / relative).read_bytes())
    cutoff = paper_cutoff_path(definition.window_id, root / "windows")
    cutoff.parent.mkdir(parents=True)
    cutoff.write_text(paper_cutoff(definition))
    (root / "roles.toml").write_text((ROOT / "host" / "roles.toml").read_text())
    approvals_directory = root / "approvals"
    approvals_directory.mkdir(mode=0o755)
    approvals_directory.chmod(0o755)
    files = {"code_versions": approvals_directory / "code-versions.toml",
             "model_configurations": approvals_directory / "model-configurations.toml"}
    approved = approved or approvals(definition)
    files["code_versions"].write_text(approved.code_versions.render())
    files["model_configurations"].write_text(approved.model_configurations.render())
    for path in files.values():
        path.chmod(0o644)
    return Installation(ROOT, roles=root / "roles.toml", installed=installed, windows=root / "windows",
                        owner=os.getuid(), **files)


@dataclass
class ScriptedInstallation:
    """A host whose approvals, deployment and installed artifacts a test sets, and may change while the loop runs."""
    approved: Approvals
    deployed: Deployment
    problems: list = field(default_factory=list)

    def approvals(self):
        return self.approved

    def deployment(self):
        return self.deployed

    def mismatches(self, definition):
        return list(self.problems)


def runner(store, *, adapter=None, backtests=None, definition=None, manifest_sha256=MANIFEST_SHA256, approved=None,
           deployment=Deployment(CODE_VERSION, ROLES_SHA256), installation=None, **options):
    """A runner on a ledger that serves its window; on Postgres the owner binds the window before the test."""
    definition = definition or synthetic_definition()
    if store is not None and definition.window_id not in store.served_windows():
        store.bind_window(definition.window_id, DEFINITION_SHA256)
    return Runner(store, window=Window(definition, manifest_sha256),
                  installation=installation or ScriptedInstallation(approved or approvals(definition), deployment),
                  deployed_commit=COMMIT, adapter=adapter or scripted(), backtests=backtests or SyntheticBacktests(),
                  **options)


WRITES = ("declare_loop_campaign", "declare_batch", "record_summary", "record_failure", "record_review", "begin_call",
          "end_call", "end_campaign", "record_narrative", "record_stop", "pause_window", "start_trial",
          "start_references")


class CrashingStore:
    """A store that counts its durable writes and, given a number, dies right after that write."""

    def __init__(self, store, after=None):
        self.store, self.after, self.writes, self.crashed_after = store, after, 0, None
        self.written = []

    def __getattr__(self, name):
        attribute = getattr(self.store, name)
        if name not in WRITES:
            return attribute

        def write(*arguments, **keywords):
            written = attribute(*arguments, **keywords)
            if name in ("record_stop", "pause_window") and not written:
                return written
            self.writes += 1
            self.written.append(name)
            if self.writes == self.after:
                self.crashed_after = name
                raise Crash(name)
            return written

        return write


def ledger_view(store, window_id=WINDOW_ID):
    """Everything the ledger holds for a window's campaigns and its seam, with ids, times and measurements left out."""
    ends = store.campaign_ends(window_id)
    narratives = store.narratives(window_id)
    names, digests, view = {}, {}, []
    for campaign in store.cap_campaigns(window_id):
        trials = store.campaign_trials(campaign.id)
        batches = {batch.id: batch for batch in store.batches(campaign.id)}
        number = campaign.declaration["number"]
        names[campaign.id] = f"campaign {number}"
        ordinals = {}
        for batch in batches.values():
            names[batch.id] = f"campaign {number} batch {batch.sequence}"
        for trial in trials:
            sequence = batches[trial.batch_id].sequence
            ordinals[sequence] = ordinals.get(sequence, -1) + 1
            names[trial.id] = f"campaign {number} batch {sequence} trial {ordinals[sequence]}"
        for batch_id in batches:
            digests[batch_id] = trials_sha256(trial.id for trial in trials if trial.batch_id == batch_id)
        end = ends.get(campaign.id)
        view.append({
            "declaration": {key: value for key, value in campaign.declaration.items() if key != "drafting"},
            "span": (campaign.search_start, campaign.search_end),
            "batches": [(batch.sequence, batch.hypothesis, batch.review) for batch in batches.values()],
            "trials": [(names[trial.id], trial.spec, trial.symbol, trial.status,
                        None if trial.summary is None else {key: value for key, value in trial.summary.items()
                                                            if key not in MEASUREMENTS})
                       for trial in trials],
            "end": None if end is None else (end.reason, end.trials, end.trial_count, _renamed(end.verdict, names)),
            "narrative": narratives.get(campaign.id, "unrecorded"),
            "candidates": [(names[candidate.trial_id], candidate.window_id, candidate.campaign_number,
                            candidate.hypothesis_id, candidate.rank, candidate.code_version, candidate.manifest_sha256,
                            candidate.roles_sha256, candidate.exposures, candidate.alpha, candidate.dsr, candidate.pbo,
                            candidate.trial_count, candidate.frozen_at == end.ended_at)
                           for candidate in store.candidates(campaign.id)],
            "calls": [(record.step.name, record.step.batch_sequence, record.caller.role, record.outcome, record.answer,
                       record.error) for record in store.calls(window_id, number) if record.outcome != "lost"],
        })
    return {"campaigns": view,
            "messages": [(message.kind, _renamed(_journaled(message, digests), names))
                         for message in store.operator_messages(window_id)],
            "pauses": [(event.kind, event.event, event.detail) for event in store.pause_events(window_id)],
            "proposals": [(names[record.batch_id], record.proposal, record.decision)
                          for record in store.block_proposals(window_id)]}


def _journaled(message, digests):
    """A journal line's digest checked against its batch's trial ids, which differ between runs."""
    if message.kind != "journal":
        return message.payload
    assert message.payload["trials_sha256"] == digests[message.payload["batch"]]
    return message.payload | {"trials_sha256": "the batch's trial ids"}


def _renamed(value, names):
    if isinstance(value, dict):
        return {names.get(key, key): _renamed(item, names) for key, item in value.items()}
    if isinstance(value, list):
        return [_renamed(item, names) for item in value]
    return names.get(value, value) if isinstance(value, str) else value


MONTHS = {name: number for number, name in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})(?:-(\d{2}))?\b")
MONTH_YEAR = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* (\d{4})\b")
HALF_YEAR = re.compile(r"\b(\d{4})H([12])\b")


def leaks(prompt, holdout_start, forbidden=()):
    """What a prompt holds from the sealed holdout onwards: dates at or after its start, as days, months or half-years,
    and any of the forbidden strings."""
    found = [text for text in forbidden if text in prompt]
    holdout = (holdout_start.year, holdout_start.month, holdout_start.day)
    for match in ISO_DATE.finditer(prompt):
        year, month, day = int(match[1]), int(match[2]), int(match[3] or 1)
        if 1 <= month <= 12 and (year, month, day if match[3] else 31) >= holdout:
            found.append(match[0])
    for match in MONTH_YEAR.finditer(prompt):
        if (int(match[2]), MONTHS[match[1]], 31) >= holdout:
            found.append(match[0])
    for match in HALF_YEAR.finditer(prompt):
        if (int(match[1]), 1 if match[2] == "1" else 7, 1) >= holdout:
            found.append(match[0])
    return found
