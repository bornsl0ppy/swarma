"""Phase 7 dry run: re-score the Codex campaign's 200 single-coin runs on a window's exploration snapshot (D30).

The batch is declared before any re-score runs, a crashed run resumes through the ledger, and no candidate is emitted.
"""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import pandas as pd

from swarms.trading.campaign_data import CampaignData
from swarms.trading.campaign_verdict import CampaignTrial, evaluate_campaign
from swarms.trading.execution import MarketData
from swarms.trading.exploration_data import ExplorationData
from swarms.trading.gates import GateInput, gate_input
from swarms.trading.store import DRY_RUN_PURPOSE, RUNNER_LEDGER, RunDeclaration, Store, Trial
from swarms.trading.strategy import compile_spec, run_strategy
from swarms.trading.strategy_examples import legacy_spec
from swarms.trading.strategy_inputs import prepare_inputs

CODEX_CAMPAIGN = "binance-20261006-seed42"
HYPOTHESIS = {"id": f"rescore:{CODEX_CAMPAIGN}", "rescores": CODEX_CAMPAIGN,
              "mechanism": "none: the batch re-scores legacy runs under the protocol (D30)"}
D9_FAILURE = "D9: {timeframe} bars are shorter than 1h, so the configuration cannot run on hourly data"


@dataclass(frozen=True)
class Outcome:
    trial_id: str
    rescore_of: str
    spec: dict
    symbol: str | None
    status: str | None
    summary: dict | None


class Ledger(Store):
    """The trial ledger plus the reads the dry run needs.

    store.py is part of window 1's frozen code hashes, so these reads live here until the next freeze.
    """

    def legacy_trials(self, legacy_campaign) -> list[Trial]:
        found = self._database.execute("select id, spec, symbol from trials where kind = 'legacy' order by declared_at, id")
        trials = [Trial(trial_id, _value(spec), symbol) for trial_id, spec, symbol in found]
        return [trial for trial in trials if trial.spec["strategy_spec"].get("campaign_id") == legacy_campaign]

    def dry_run_campaign(self, window_id) -> tuple[str, dict] | None:
        found = self._database.execute("select id, declaration from campaigns where window_id = ? and kind = 'exploration' "
                                       "order by declared_at, id", (window_id,))
        campaigns = [(campaign_id, _value(declaration)) for campaign_id, declaration in found
                     if _value(declaration).get("purpose") == DRY_RUN_PURPOSE]
        if len(campaigns) > 1:
            raise ValueError(f"The ledger holds {len(campaigns)} dry-run campaigns for {window_id}")
        return campaigns[0] if campaigns else None

    def first_batch(self, campaign_id) -> tuple[str, dict] | None:
        found = self._database.execute("select id, hypothesis from batches where campaign_id = ? and sequence = 1",
                                       (campaign_id,))
        return (found[0][0], _value(found[0][1])) if found else None

    def outcomes(self, batch_id) -> list[Outcome]:
        found = self._database.execute(
            "select trials.id, trials.rescore_of, trials.spec, trials.symbol, run_summaries.status, run_summaries.summary "
            "from trials left join run_summaries on run_summaries.trial_id = trials.id "
            "where trials.batch_id = ? order by trials.ordinal", (batch_id,))
        return [Outcome(trial_id, rescore_of, _value(spec), symbol, status, None if summary is None else _value(summary))
                for trial_id, rescore_of, spec, symbol, status, summary in found]


def _value(stored):
    return json.loads(stored) if isinstance(stored, str) else stored


def translate(legacy: Trial, *, contracts, universe) -> RunDeclaration:
    """The re-score of one legacy run: its strategy spec on the window's contract, or why it cannot run."""
    params = legacy.spec["params"]
    record = {"strategy_type": legacy.spec["strategy_spec"]["strategy_type"], "timeframe": legacy.spec["timeframe"],
              "params": params, "symbol": legacy.symbol}
    symbol = legacy.symbol.replace("/", "")
    hours = pd.Timedelta(record["timeframe"].replace("d", "D")) / pd.Timedelta(hours=1)
    hours = int(hours) if hours.is_integer() else hours
    strategy = reason = None
    if hours < 1:
        reason = D9_FAILURE.format(timeframe=record["timeframe"])
    elif symbol not in contracts:
        reason = f"{symbol} is not a contract in the window's symbol map"
    elif symbol not in universe:
        reason = f"{symbol} is never eligible during the search period (D7)"
    else:
        try:
            spec = legacy_spec(record["strategy_type"], params["lookback"], params["horizon"], params["threshold"],
                               timeframe_hours=hours)
            strategy = compile_spec(spec).spec.model_dump(mode="json")
        except ValueError as error:
            reason = f"The strategy language cannot express it: {error}"
    return RunDeclaration(spec={"legacy": record, "strategy": strategy, "cannot_run": reason},
                          symbol=symbol if symbol in contracts else None, rescore_of=legacy.id)


def coin_market(market: MarketData, symbol) -> MarketData:
    """The campaign market narrowed to one coin, so its single-coin run stakes the whole unit budget on it."""
    def narrowed(frame):
        return None if frame is None else frame[frame.symbol == symbol].reset_index(drop=True)

    return replace(market, klines=narrowed(market.klines), mark_prices=narrowed(market.mark_prices),
                   funding=narrowed(market.funding), eligibility=narrowed(market.eligibility),
                   lifecycle_bars=narrowed(market.lifecycle_bars))


def rescore(market: MarketData, strategy: dict, *, start, end, settings):
    compiled = compile_spec(strategy)
    prepared, inputs, eligible = prepare_inputs(market, timeframe_hours=compiled.spec.timeframe_hours, settings=settings)
    return run_strategy(prepared, compiled, inputs, eligible, start=start, end=end, settings=settings)


def run_summary(result, *, settings) -> dict:
    """What the campaign verdict reads back for a single-coin run, plus its diagnostics.

    G6 counts trades here and distinct entry days for pooled rules, so the summary keeps the entry days.
    """
    measured = gate_input(result, pooled=False, settings=settings)
    return {"daily_returns": measured.daily_returns.tolist(), "stressed_returns": measured.stressed_returns.tolist(),
            "entry_days": [day.isoformat() for day in result.entry_days], "trade_pnl": list(measured.trade_pnl),
            "coin_pnl": measured.coin_pnl, "trades": len(result.trades), "skipped_entries": len(result.skipped_entries),
            "flags": list(result.flags)}


def _gate_input(summary, days) -> GateInput:
    return GateInput(pd.Series(summary["daily_returns"], index=days, dtype=float),
                     pd.Series(summary["stressed_returns"], index=days, dtype=float),
                     tuple(pd.Timestamp(day, tz="UTC") for day in summary["entry_days"]),
                     tuple(summary["trade_pnl"]), summary["coin_pnl"], pooled=False)


def _measured(work):
    """Run work; return its value, wall seconds, resident bytes before it and the peak resident bytes while it ran."""
    # Writing 5 resets the kernel's peak resident set size (VmHWM) to the current one.
    Path("/proc/self/clear_refs").write_text("5")
    baseline = _resident_bytes("VmRSS")
    started = perf_counter()
    value = work()
    return value, perf_counter() - started, baseline, _resident_bytes("VmHWM")


def _resident_bytes(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1]) * 1024
    raise ValueError(f"/proc/self/status lacks {field}")


def _gib(size):
    return f"{size / 2**30:.2f} GiB"


def run_dry_run(exploration: ExplorationData, *, open_ledger, deployed_commit, definition_sha256, report_path) -> dict:
    """Declare the re-scores unless a crashed run already did, re-score the pending ones, then judge and report the campaign.

    The campaign data and reference portfolios load first: they are no trial, a failure there leaves the ledger
    untouched, and the ledger connection opens only afterwards, so it never idles through the longest steps.
    """
    window = exploration.manifest.definition
    start, end, settings = window.search_start, window.holdout_start, exploration.settings
    campaign, seconds, _, peak = _measured(lambda: CampaignData(exploration, start=start, end=end, input_sets=("P",)))
    print(f"campaign data: {len(campaign.symbols)} contracts in {seconds:.1f} s, peak {_gib(peak)}", flush=True)
    references, seconds, _, peak = _measured(lambda: campaign.references(start=start, end=end))
    print(f"reference portfolios: {seconds:.1f} s, peak {_gib(peak)}", flush=True)
    ledger = open_ledger()
    try:
        campaign_id, declaration = _declared_campaign(ledger, exploration, deployed_commit=deployed_commit,
                                                      definition_sha256=definition_sha256)
        batch_id, hypothesis = ledger.first_batch(campaign_id) or _declared_batch(ledger, campaign_id, campaign, window)
        _rescore_pending(ledger, campaign_id, campaign, start=start, end=end, settings=settings,
                         deployed_commit=deployed_commit)
        outcomes = ledger.outcomes(batch_id)
        trial_count = ledger.trial_count(campaign_id)
    finally:
        ledger.close()
    trials = [CampaignTrial(outcome.rescore_of, batch_id, hypothesis["id"],
                            _gate_input(outcome.summary, references.index) if outcome.status == "completed" else None)
              for outcome in outcomes]
    verdict = evaluate_campaign(trials, references, trial_count, settings=settings)
    report = campaign_report(campaign_id=campaign_id, window=window, declaration=declaration, trial_count=trial_count,
                             outcomes=outcomes, verdict=verdict, references=references)
    temporary = Path(report_path).with_name(f".{Path(report_path).name}.partial")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(report_path)
    return report


def _declared_campaign(ledger, exploration, *, deployed_commit, definition_sha256):
    window = exploration.manifest.definition
    found = ledger.dry_run_campaign(window.window_id)
    if found is not None:
        campaign_id, declaration = found
        if (declaration["definition_sha256"], declaration["manifest_sha256"]) != (definition_sha256, exploration.manifest.sha256):
            raise ValueError("The dry-run campaign was declared on another window build")
        return campaign_id, declaration
    declaration = {"purpose": DRY_RUN_PURPOSE, "rescores": CODEX_CAMPAIGN, "input_sets": ["P"], "candidates": "none (D30)",
                   "deployed_commit": deployed_commit, "definition_sha256": definition_sha256,
                   "manifest_sha256": exploration.manifest.sha256}
    return ledger.declare_campaign(window_id=window.window_id, kind="exploration", search_start=window.search_start,
                                   search_end=window.holdout_start, declaration=declaration), declaration


def _declared_batch(ledger, campaign_id, campaign, window):
    eligibility = campaign.market.eligibility
    contracts = {record.symbol for record in window.symbol_map}
    universe = set(eligibility.loc[eligibility.eligible, "symbol"])
    runs = [translate(trial, contracts=contracts, universe=universe) for trial in ledger.legacy_trials(CODEX_CAMPAIGN)]
    batch = ledger.declare_batch(campaign_id, sequence=1, hypothesis=HYPOTHESIS, runs=runs)
    print(f"declared {len(runs)} re-scores in batch {batch.id} of campaign {campaign_id}", flush=True)
    return batch.id, batch.hypothesis


def _rescore_pending(ledger, campaign_id, campaign, *, start, end, settings, deployed_commit):
    pending = ledger.pending_batch(campaign_id)
    trials = pending.pending if pending else ()
    markets = {}
    for position, trial in enumerate(trials, 1):
        legacy = trial.spec["legacy"]
        label = f"[{position}/{len(trials)}] {legacy['symbol']} {legacy['timeframe']} {legacy['strategy_type']}"
        if trial.spec["strategy"] is None:
            ledger.record_failure(trial.id, trial.spec["cannot_run"])
            print(f"{label}: cannot run: {trial.spec['cannot_run']}", flush=True)
            continue
        if trial.symbol not in markets:
            markets[trial.symbol] = coin_market(campaign.market, trial.symbol)
        try:
            summary, seconds, baseline, peak = _measured(lambda: run_summary(rescore(
                markets[trial.symbol], trial.spec["strategy"], start=start, end=end, settings=settings), settings=settings))
        except ValueError as error:
            ledger.record_failure(trial.id, str(error))
            print(f"{label}: failed: {error}", flush=True)
            continue
        ledger.record_summary(trial.id, summary | {"wall_seconds": round(seconds, 3), "baseline_rss_bytes": baseline,
                                                   "peak_rss_bytes": peak, "commit": deployed_commit})
        print(f"{label}: {summary['trades']} trades in {seconds:.1f} s, peak {_gib(peak)}", flush=True)


def campaign_report(*, campaign_id, window, declaration, trial_count, outcomes, verdict, references) -> dict:
    """Everything but measurements follows from the ledger and the snapshot; measurements were recorded with each re-score."""
    passed = [outcome for outcome in outcomes if verdict.gates[outcome.rescore_of].passed]
    completed = [outcome for outcome in outcomes if outcome.status == "completed"]
    failed = [outcome for outcome in outcomes if outcome.status == "failed"]
    if passed:
        headline = (f"{len(passed)} of {len(outcomes)} re-scores passed the risk gate: "
                    + "; ".join(_described(outcome) for outcome in passed) + ". D30: the dry run emits no candidate.")
    else:
        headline = f"None of the {len(outcomes)} re-scores passed the risk gate; the dry run emits no candidate (D30)."
    return {
        "headline": headline,
        "passed_risk_gate": [outcome.rescore_of for outcome in passed],
        "candidates_emitted": [],
        "candidates_withheld": [candidate.run_id for candidate in verdict.candidates],
        "campaign": {"id": campaign_id, "window_id": window.window_id, "search_start": window.search_start.isoformat(),
                     "search_end": window.holdout_start.isoformat(), "declaration": _canonical(declaration),
                     "trial_count": trial_count, "rescore_commits": sorted({outcome.summary["commit"] for outcome in completed})},
        "rescores": {"declared": len(outcomes), "completed": len(completed), "failed": len(failed),
                     "failure_reasons": dict(Counter(outcome.summary["error"] for outcome in failed))},
        "pbo": verdict.pbo,
        "pbo_excluded": list(verdict.pbo_excluded),
        "pbo_degenerate": list(verdict.pbo_degenerate),
        "reference_flags": list(references.attrs.get("flags", ())),
        "trials": [_trial_entry(outcome, verdict) for outcome in outcomes],
        "measurements": _measurements(completed),
    }


def _canonical(stored):
    # The local store keeps JSON text in sorted key order while Postgres jsonb reorders keys, so sort them for one report.
    return json.loads(json.dumps(stored, sort_keys=True))


def _described(outcome):
    legacy = outcome.spec["legacy"]
    params = legacy["params"]
    return (f"{outcome.symbol} {legacy['timeframe']} {legacy['strategy_type']} lookback {params['lookback']} "
            f"horizon {params['horizon']} threshold {params['threshold']} (re-scores {outcome.rescore_of})")


def _trial_entry(outcome, verdict):
    gate = verdict.gates[outcome.rescore_of]
    completed = outcome.status == "completed"
    exposures = verdict.exposures[outcome.rescore_of] if completed else None
    return {"rescore_of": outcome.rescore_of, "trial_id": outcome.trial_id, "symbol": outcome.symbol,
            "legacy": _canonical(outcome.spec["legacy"]), "strategy": _canonical(outcome.spec["strategy"]),
            "status": outcome.status, "failure": None if completed else outcome.summary["error"],
            "passed": gate.passed, "dsr": float(gate.dsr), "checks": gate.checks,
            "exposures": None if exposures is None else {name: float(value) for name, value in exposures.items()},
            "base_return": float(sum(outcome.summary["daily_returns"])) if completed else None,
            "stressed_return": float(sum(outcome.summary["stressed_returns"])) if completed else None,
            "trades": outcome.summary["trades"] if completed else None,
            "skipped_entries": outcome.summary["skipped_entries"] if completed else None,
            "flags": outcome.summary["flags"] if completed else None}


def _measurements(completed):
    by_timeframe = {}
    for outcome in completed:
        by_timeframe.setdefault(outcome.spec["legacy"]["timeframe"], []).append(outcome.summary)
    return {
        "by_timeframe": {timeframe: {"rescores": len(summaries),
                                     "wall_seconds_total": round(sum(summary["wall_seconds"] for summary in summaries), 3),
                                     "wall_seconds_max": max(summary["wall_seconds"] for summary in summaries),
                                     "peak_rss_bytes_max": max(summary["peak_rss_bytes"] for summary in summaries)}
                         for timeframe, summaries in by_timeframe.items()},
        "rescores": {outcome.rescore_of: {name: outcome.summary[name]
                                          for name in ("wall_seconds", "baseline_rss_bytes", "peak_rss_bytes")}
                     for outcome in completed},
    }


def deployed_commit(source_root) -> str:
    root = Path(source_root).resolve()
    # The checkout belongs to root; naming it safe lets the runner's user read its HEAD.
    return subprocess.run(["git", "-c", f"safe.directory={root}", "-C", str(root), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()


def _sha256(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("expected a lowercase SHA-256 hex digest")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description="Declare and re-score the Codex campaign's runs on a window's exploration "
                                                 "snapshot.")
    parser.add_argument("--snapshot", type=Path, required=True, help="the exploration snapshot directory")
    parser.add_argument("--manifest-sha256", type=_sha256, required=True)
    parser.add_argument("--definition-sha256", type=_sha256, required=True,
                        help="the frozen window definition's hash, recorded as given: the runner cannot read the definition")
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ledger", default=RUNNER_LEDGER,
                        help="the trial ledger's conninfo; by default the runner's role on our cluster's socket")
    args = parser.parse_args(argv)
    commit = deployed_commit(args.source_root)
    exploration = ExplorationData(args.snapshot, expected_sha256=args.manifest_sha256, source_root=args.source_root)
    report = run_dry_run(exploration, open_ledger=lambda: Ledger.postgres(args.ledger), deployed_commit=commit,
                         definition_sha256=args.definition_sha256, report_path=args.report)
    print(report["headline"], flush=True)


if __name__ == "__main__":
    main()
