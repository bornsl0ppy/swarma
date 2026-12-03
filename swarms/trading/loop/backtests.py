from dataclasses import dataclass
from datetime import datetime, time as midnight, timedelta, timezone

import pandas as pd

from swarms.trading.campaign_data import CampaignData
from swarms.trading.campaign_verdict import CampaignTrial, evaluate_campaign
from swarms.trading.gates import GateInput, stored_alpha
from swarms.trading.run_summary import run_trial
from swarms.trading.store import Handoff, Verdict

INPUT_SET_SOURCES = {"P": ("klines", "mark_prices", "funding"), "F": ("funding", "premium_index"), "X": ("metrics",)}


@dataclass(frozen=True)
class CampaignSpan:
    """The data a campaign's runs read: its common span and input sets."""
    start: datetime
    end: datetime
    input_sets: tuple[str, ...]

    @classmethod
    def of(cls, campaign):
        return cls(campaign.search_start, campaign.search_end, tuple(campaign.declaration["input_sets"]))

    @property
    def days(self) -> int:
        return (self.end - self.start).days


def campaign_span(definition, input_sets) -> CampaignSpan:
    """A campaign's common span: from the latest first day among its inputs to the holdout start (D11)."""
    sources = {source for input_set in input_sets for source in INPUT_SET_SOURCES[input_set]}
    starts = [min(item.start for item in definition.input_starts if item.input == source) for source in sorted(sources)
              if any(item.input == source for item in definition.input_starts)]
    latest = max([definition.search_start, *starts]).astimezone(timezone.utc)
    start = latest if latest.time() == midnight.min else datetime.combine(latest.date() + timedelta(days=1),
                                                                          midnight.min, timezone.utc)
    return CampaignSpan(start, definition.holdout_start, tuple(sorted(set(input_sets), key="PFX".index)))


class SnapshotBacktests:
    """The loop's result boundary on an exploration snapshot, holding one campaign's data at a time.

    Trials run through run_summary.run_trial on the CampaignData the verification mode opens to re-score them, so a
    later code version can reproduce every recorded summary exactly.
    """

    def __init__(self, exploration):
        self.exploration = exploration
        self._opened = None

    def references(self, span: CampaignSpan) -> pd.DataFrame:
        return self._campaign(span).references(start=span.start, end=span.end)

    def coins(self, span: CampaignSpan) -> frozenset[str]:
        """The contracts eligible on some day of the span."""
        return self._campaign(span).eligible_symbols

    def run(self, span: CampaignSpan, spec, symbol) -> dict:
        return run_trial(self._campaign(span), spec, symbol=symbol, start=span.start, end=span.end)

    def _campaign(self, span):
        if self._opened is None or self._opened[0] != span:
            self._opened = span, CampaignData(self.exploration, start=span.start, end=span.end,
                                              input_sets=span.input_sets)
        return self._opened[1]


def gate_input(summary) -> GateInput:
    """A recorded summary as the risk gate reads it."""
    days = pd.DatetimeIndex(summary["days"], tz="UTC")
    return GateInput(pd.Series(summary["daily_returns"], index=days, dtype=float),
                     pd.Series(summary["stressed_returns"], index=days, dtype=float),
                     tuple(pd.Timestamp(day, tz="UTC") for day in summary["entry_days"]), tuple(summary["trade_pnl"]),
                     summary["coin_pnl"], pooled=summary["pooled"])


def judge(trials, batches, references, trial_count, *, settings, provenance) -> Verdict:
    """The campaign verdict at the frozen trial count, from the summaries the ledger recorded, with its candidates.

    A PBO is not computable when a trial passed the risk gate but the campaign's splits cannot be scored; it is then
    recorded as such, never as 1, and no candidate is selected.
    """
    hypotheses = {batch.id: batch.hypothesis["id"] for batch in batches}
    verdict = evaluate_campaign([CampaignTrial(trial.id, trial.batch_id, hypotheses[trial.batch_id],
                                               gate_input(trial.summary) if trial.status == "completed" else None)
                                 for trial in trials], references, trial_count, settings=settings)
    exposures = {trial_id: {factor: float(value) for factor, value in verdict.exposures[trial_id].items()}
                 for trial_id in verdict.exposures.columns}
    if verdict.pbo is not None:
        status = "computed"
    elif any(gate.passed for gate in verdict.gates.values()):
        status = "not computable"
    else:
        status = "no trial passed the risk gate"
    record = {"pbo": verdict.pbo, "pbo_status": status, "pbo_excluded": list(verdict.pbo_excluded),
              "pbo_degenerate": list(verdict.pbo_degenerate),
              "gates": {trial_id: {"passed": gate.passed, "dsr": float(gate.dsr), "checks": gate.checks}
                        for trial_id, gate in verdict.gates.items()},
              "exposures": exposures, "candidates": [candidate.run_id for candidate in verdict.candidates]}
    return Verdict(record=record, candidates=tuple(
        Handoff(trial_id=candidate.run_id, hypothesis_id=candidate.hypothesis_id, exposures=exposures[candidate.run_id],
                alpha=stored_alpha(candidate.alpha), dsr=float(candidate.gate_result.dsr), pbo=verdict.pbo,
                **provenance)
        for candidate in verdict.candidates))
