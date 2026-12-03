"""The fixture window as confirmation reads it, ledgers on both backends with each role's connection, and synthetic
reads, for driving the confirmation service in tests."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from swarms.trading.approvals import (ApprovedCodeVersion, Approvals, CodeVersions, Deployment,
                                      ModelConfigurations)
from swarms.trading.confirmation_records import ConfirmationRecords
from swarms.trading.confirmation_read import HoldoutRead
from swarms.trading.store import Handoff, RunDeclaration, Store, Verdict

WINDOW_ID = "fixture-confirmation"
TABLES = ("klines", "mark_prices", "funding", "premium_index", "metrics")
SEARCH_START, HOLDOUT_START = pd.Timestamp("2024-01-01T00:00Z"), pd.Timestamp("2024-02-20T00:00Z")
CUTOFF, FORWARD_END = pd.Timestamp("2024-03-20T00:00Z"), pd.Timestamp("2024-03-30T00:00Z")
CODE_VERSION, REPAIR, MANIFEST_SHA256, ROLES_SHA256 = "c" * 64, "e" * 64, "a" * 64, "b" * 64
APPROVED_AT = datetime(2026, 10, 21, tzinfo=timezone.utc)
_ELIGIBILITY = {}


def fixture_definition(**changes):
    """The fixture window with a one-month holdout inside its data, so a read covers it with forward data after it."""
    from scripts.build_fixture_window import fixture_inputs
    from swarms.trading.window_manifest import WindowDefinition
    from tests.fixture_window import load_fixture_window
    from tests.test_window_manifest import definition_data

    data = definition_data()
    return WindowDefinition.model_validate(data | {
        "window_id": WINDOW_ID, "search_start": SEARCH_START.isoformat(), "holdout_start": HOLDOUT_START.isoformat(),
        "cutoff": CUTOFF.isoformat(), "symbol_map": fixture_inputs(load_fixture_window().metadata)["symbol_map"],
        "input_starts": [], "settings": data["settings"] | {"holdout_months": 1}} | changes)


def fixture_tables():
    from tests.fixture_window import load_fixture_window

    fixture = load_fixture_window()
    return {name: fixture.tables[name] for name in TABLES}


def builder_tolerated(definition, tables):
    """The funding gaps the window builder tolerates and records in a confirmation snapshot, from its own reader's
    rule: a contract listed inside the holdout first settles up to one interval after its listing."""
    from swarms.trading.binance_archives import _funding_coverage

    settings = definition.settings
    context = (HOLDOUT_START - pd.Timedelta(minutes=settings.funding_delay_minutes, nanoseconds=1)).floor("D")
    funding = tables["funding"]
    tolerated = []
    for record in definition.symbol_map:
        left = max(context, pd.Timestamp(record.listed_at))
        right = min(FORWARD_END, pd.Timestamp(record.delisted_at or FORWARD_END))
        if right <= left:
            continue
        settled = funding[funding.symbol == record.symbol]
        findings, recorded = _funding_coverage(
            settled[settled.settlement_time.ge(left) & settled.settlement_time.lt(right)].reset_index(drop=True),
            left, right, settled[settled.settlement_time.lt(left)])
        assert not findings, findings
        if recorded:
            tolerated.append({"symbol": record.symbol, "input": "funding", "kind": "fundingRate", "interval": None,
                              "start": left.isoformat(), "end": right.isoformat(), "findings": recorded})
    return tolerated


def write_snapshots(directory, definition=None, tables=None, *, tolerated=None, source_archives=(),
                    confirmation_name="confirmation"):
    """The window's exploration snapshot and a confirmation snapshot with forward data after the cutoff, opened."""
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.snapshots import SnapshotManifest, write_snapshot
    from swarms.trading.universe import build_eligibility
    from tests.checkouts import ROOT

    definition = definition or fixture_definition()
    tables = dict(tables or fixture_tables())
    tables["lifecycle_bars"] = tables["klines"].iloc[:0]

    def eligibility(start, end):
        key = (start, end, sha256(pd.util.hash_pandas_object(tables["klines"]).to_numpy().tobytes()).hexdigest())
        if key not in _ELIGIBILITY:
            _ELIGIBILITY[key] = build_eligibility(tables["klines"], definition.symbol_map, start=start, end=end,
                                                  settings=definition.settings)
        return _ELIGIBILITY[key]

    exploration = directory / "exploration"
    if not exploration.exists():
        write_snapshot(exploration, definition, tables | {"eligibility": eligibility(SEARCH_START, HOLDOUT_START)},
                       stage="exploration")
    sealed = tables | {"eligibility": eligibility(HOLDOUT_START, FORWARD_END)}
    manifest = write_snapshot(directory / confirmation_name, definition, sealed, stage="confirmation",
                              endbound=FORWARD_END, source_archives=source_archives,
                              tolerated=builder_tolerated(definition, tables) if tolerated is None else tolerated)
    searched = SnapshotManifest.model_validate_json((exploration / "manifest.json").read_bytes())
    return (ExplorationData(exploration, expected_sha256=searched.sha256, source_root=ROOT),
            ConfirmationData(directory / confirmation_name, expected_sha256=manifest.sha256, source_root=ROOT))


def momentum(lookback=120, horizon=240, *, inputs=("P",)):
    """Long the coins whose return ranks in the top fifth, on 4h bars."""
    return {"timeframe_hours": 4, "input_sets": list(inputs),
            "nodes": [{"id": "ret", "block": "pct", "inputs": {"x": "$close"}, "params": {"hours": lookback}},
                      {"id": "rank", "block": "cs_rank", "inputs": {"x": "ret"}},
                      {"id": "up", "block": "gt", "inputs": {"x": "rank"}, "params": {"threshold": .8}}],
            "long": "up", "exits": [{"kind": "horizon", "hours": horizon}]}


def reads_source(source):
    """A spec that goes long while a source is above zero, on 4h bars."""
    sets = {"premium_close": ["P", "F"], "open_interest": ["P", "X"]}[source]
    return {"timeframe_hours": 4, "input_sets": sets,
            "nodes": [{"id": "up", "block": "gt", "inputs": {"x": f"${source}"}, "params": {"threshold": 0}}],
            "long": "up", "exits": [{"kind": "horizon", "hours": 24}]}


def alpha(seed, days=400, start="2024-01-01"):
    """A dated search-period alpha, distinct per seed."""
    index = pd.date_range(start, periods=days, freq="D", tz="UTC")
    return {day.date().isoformat(): float(value) for day, value in
            zip(index, np.random.default_rng(seed).normal(0.001, 0.01, days))}


def near_copy_of(stored, seed):
    """An alpha that correlates far above the limit with `stored`."""
    noise = np.random.default_rng(seed).normal(0, 0.001, len(stored))
    return {day: value + float(shift) for (day, value), shift in zip(stored.items(), noise)}


@dataclass(frozen=True)
class Ledgers:
    """One ledger as each role reaches it: the runner, confirmation, the bot and the owner."""
    runner: str
    confirmation: str
    bot: str
    owner: str
    local: bool

    def store(self, role="runner"):
        return Store.local(getattr(self, role)) if self.local else Store.postgres(getattr(self, role))

    def reads(self, role="confirmation"):
        location = getattr(self, role)
        return ConfirmationRecords.local(location) if self.local else ConfirmationRecords.postgres(location)


@contextmanager
def ledgers(kind, directory):
    if kind == "local":
        path = str(directory / "ledger.sqlite3")
        yield Ledgers(path, path, path, path, True)
        return
    from tests.postgres_ledgers import postgres_ledger, server_url

    with postgres_ledger(server_url()) as ledger:
        yield Ledgers(ledger.runner, ledger.confirmation, ledger.bot, ledger.owner, False)


def session(ledgers, ledger):
    """The backend of a Postgres ledger connection, which a test waits on after closing it; None locally."""
    return None if ledgers.local else ledger._database.execute("select pg_backend_pid()")[0][0]


def ended(ledgers, sessions):
    """Return once the given backends have ended. Postgres frees a session's advisory locks, the runner lock and the
    confirmation lock, only when its backend ends, a moment after the client closed the connection, so a claim right
    after a close can still find the lock held; a local ledger's lock goes with its file at once."""
    sessions = [pid for pid in sessions if pid is not None]
    if not sessions:
        return
    watcher, deadline = ledgers.store("owner"), time.monotonic() + 10
    try:
        while watcher._database.execute("select count(*) from pg_stat_activity where pid in (" +
                                        ", ".join("?" for _ in sessions) + ")", tuple(sessions))[0][0]:
            assert time.monotonic() < deadline, f"the backends {sessions} never ended"
            time.sleep(0.02)
    finally:
        watcher.close()


def release(ledgers, ledger):
    """Close a connection that held a lock, and return once the lock is free for the next claim."""
    pid = session(ledgers, ledger)
    ledger.close()
    ended(ledgers, [pid])


def hand_off(store, window_id, number, picks, *, code_version=CODE_VERSION, manifest_sha256=MANIFEST_SHA256):
    """Campaign `number` of the window ends with a candidate per pick, in rank order: each pick names its spec, its coin
    and its alpha. The candidate trial ids come back in rank order."""
    campaign = store.declare_loop_campaign(window_id=window_id, number=number, search_start=SEARCH_START,
                                           search_end=HOLDOUT_START, declaration={"input_sets": ["P"]},
                                           campaign_limit=10)
    batch = store.declare_batch(campaign, sequence=1, hypothesis={"id": "h1"}, runs=[
        RunDeclaration(spec=pick["spec"], symbol=pick.get("symbol")) for pick in picks])
    for trial in batch.pending:
        store.record_summary(trial.id, {"daily_returns": [0.001]})
    candidates = tuple(Handoff(trial_id=trial.id, hypothesis_id=f"h{rank}", code_version=code_version,
                               manifest_sha256=manifest_sha256, roles_sha256=ROLES_SHA256, exposures={"B": 0.1},
                               alpha=pick["alpha"], dsr=0.9, pbo=0.1)
                       for rank, (trial, pick) in enumerate(zip(batch.pending, picks), 1))
    store.end_campaign(campaign, reason="batch_limit",
                       judge=lambda count: Verdict(record={"pbo": 0.1}, candidates=candidates))
    return [trial.id for trial in batch.pending]


def approvals_of(definition, public, versions=(CODE_VERSION,), repairs=()):
    """Approvals whose version 1 froze `definition` and its search-only form `public`; each version in `repairs` is
    marked as the repair of its predecessor."""
    return Approvals(CodeVersions(windows={definition.window_id: tuple(
        ApprovedCodeVersion(version=number, code_version=digest, commit="f" * 40, approved_at=APPROVED_AT,
                            repair_of=versions[number - 2] if digest in repairs else None,
                            **({"definition_sha256": definition.sha256,
                                "exploration_definition_sha256": public.sha256} if number == 1 else {}))
        for number, digest in enumerate(versions, 1))}), ModelConfigurations())


@dataclass
class Host:
    """A host whose approvals, deployed code version and installed artifacts a test sets and may change."""
    approved: Approvals
    code_version: str = CODE_VERSION
    problems: list = field(default_factory=list)

    def approvals(self):
        return self.approved

    def deployment(self):
        return Deployment(self.code_version, ROLES_SHA256)

    def mismatches(self, definition):
        return list(self.problems)


def snapshot_stand_ins(definition, *, confirmation_sha256="9" * 64):
    """Opened snapshots as the service sees them, without data: their definitions and manifest hashes."""
    from swarms.trading.snapshots import _public_definition

    public = _public_definition(definition)
    return (SimpleNamespace(manifest=SimpleNamespace(definition=public, sha256=MANIFEST_SHA256)),
            SimpleNamespace(manifest=SimpleNamespace(definition=definition, sha256=confirmation_sha256)))


class SyntheticRead:
    """Reads that decide from the candidate's spec alone: its `holdout` key passes or fails it. It records each read's
    spec and coin and can be made to fail or crash."""

    def __init__(self):
        self.reads, self.failures = [], []

    def __call__(self, candidate, exploration, confirmation):
        self.reads.append((candidate.spec, candidate.symbol))
        if self.failures:
            raise self.failures.pop(0)
        passed = candidate.spec.get("holdout", "pass") == "pass"
        gates = {name: passed for name in ("G2", "G5", "G7", "G9")}
        numbers = {"G2": {"stressed_return": 0.12 if passed else -0.03}, "G5": {"drawdown": 0.05, "limit": 0.2},
                   "G7": {"without_best_days": 0.05, "without_best_month": 0.02},
                   "G9": {"without_best_coin": 0.08}}
        return HoldoutRead(passed, gates, numbers, {"requested_venue": "binance", "admitted": True, "reasons": []},
                           (), f"{len(self.reads):064x}")
