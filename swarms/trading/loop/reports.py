"""The deterministic numbers the loop shows a model or the operator (D25, D27).

A batch report is what the review reads: the best run by DSR, as candidate selection ranks runs, with its alpha Sharpe
and one standard error from G1's autocorrelation-adjusted variance, its DSR at the current trial count against the
threshold, and per-half-year and per-coin breakdowns, never a raw run list. A Sharpe bar for an independent, normally
distributed alpha would misstate what that run needs, so the report shows none.
"""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math

import numpy as np
import pandas as pd

from swarms.trading.gates import plateau_fraction
from swarms.trading.loop.backtests import gate_input
from swarms.trading.loop.significance import sharpe_bar
from swarms.trading.statistics import fit_alpha_many, sharpe_statistics_many

COINS_SHOWN = 3
ERROR_SHOWN = 300


@dataclass(frozen=True)
class BestRun:
    sharpe: float
    standard_error: float
    dsr: float
    net_return: float
    stressed_return: float
    trades: int
    pooled: bool


@dataclass(frozen=True)
class HalfYear:
    label: str
    full: bool
    best_return: float | None
    profitable: int


@dataclass(frozen=True)
class CoinBreakdown:
    coins: int
    gains: tuple[tuple[str, float], ...]
    losses: tuple[tuple[str, float], ...]
    without_best: float | None


@dataclass(frozen=True)
class BatchReport:
    variations: int
    completed: int
    failed: int
    profitable: int
    profitable_stressed: int
    trial_count: int
    dsr_threshold: float
    never_traded: int
    median_trades: float | None
    worst_case_liquidations: int
    worst_case_variations: int
    failures: tuple[tuple[str, int], ...]
    repeats: tuple[tuple[int, int], ...]
    best: BestRun | None
    plateau: int | None
    half_years: tuple[HalfYear, ...]
    coins: CoinBreakdown | None


def batch_report(trials, references: pd.DataFrame, trial_count, *, settings, earlier=None) -> BatchReport:
    """A batch's trials summarized for its review, in their declaration order, at the campaign's current trial count.
    `earlier` maps the returns digest of each traded trial of the campaign's earlier batches to the first batch that
    ran it, so the report can name the batch a traded variation repeats exactly."""
    completed = [trial for trial in trials if trial.status == "completed"]
    measured = {trial.id: gate_input(trial.summary) for trial in completed}
    trades = [trial.summary["trades"] for trial in completed]
    traded = [returns_digest(trial.summary) for trial in completed if trial.summary["trades"]]
    worst_cases = [sum(flag.startswith("worst_case_liquidation:") for flag in trial.summary["flags"])
                   for trial in completed]
    repeats = Counter(earlier[digest] for digest in traded if digest in (earlier or {}))
    report = dict(variations=len(trials), completed=len(completed), failed=len(trials) - len(completed),
                  profitable=sum(series.daily_returns.sum() > 0 for series in measured.values()),
                  profitable_stressed=sum(series.stressed_returns.sum() > 0 for series in measured.values()),
                  trial_count=trial_count, dsr_threshold=settings.dsr_threshold,
                  never_traded=sum(count == 0 for count in trades),
                  median_trades=float(np.median(trades)) if trades else None,
                  worst_case_liquidations=sum(worst_cases), worst_case_variations=sum(map(bool, worst_cases)),
                  failures=tuple(sorted(Counter(trial.summary["error"][:ERROR_SHOWN] for trial in trials
                                                if trial.status == "failed").items(),
                                        key=lambda item: (-item[1], item[0]))),
                  repeats=tuple(sorted(repeats.items())))
    if not measured:
        return BatchReport(**report, best=None, plateau=None, half_years=(), coins=None)
    returns = pd.DataFrame({trial_id: series.daily_returns for trial_id, series in measured.items()})
    alpha, _, _ = fit_alpha_many(returns, references, settings=settings)
    statistics = sharpe_statistics_many(alpha, trial_count, settings=settings)
    usable = [trial.id for trial in completed if np.isfinite(statistics.annual_sharpe[trial.id])]
    best_id = min(usable, key=lambda trial_id: (-statistics.dsr[trial_id], trial_id)) if usable else None
    best = None
    if best_id is not None:
        series = measured[best_id]
        best = BestRun(sharpe=float(statistics.annual_sharpe[best_id]),
                       standard_error=float(statistics.standard_error[best_id]
                                            * math.sqrt(settings.annualization_days)),
                       dsr=float(statistics.dsr[best_id]), net_return=float(series.daily_returns.sum()),
                       stressed_return=float(series.stressed_returns.sum()),
                       trades=int(next(trial for trial in completed if trial.id == best_id).summary["trades"]),
                       pooled=series.pooled)
    plateau = None if best_id is None else round(plateau_fraction(
        measured[best_id].daily_returns, [measured[trial.id].daily_returns if trial.id in measured else None
                                          for trial in trials]) * len(trials))
    return BatchReport(**report, best=best, plateau=plateau, half_years=_half_years(returns, best_id),
                       coins=None if best_id is None else _coins(measured[best_id]))


def _half_years(returns, best_id):
    labels = pd.Index([f"{day.year}H{1 if day.month <= 6 else 2}" for day in returns.index])
    halves = []
    for label in dict.fromkeys(labels):
        rows = returns[labels == label]
        year, half = int(label[:4]), int(label[-1])
        first = pd.Timestamp(year, 1 if half == 1 else 7, 1, tz="UTC")
        last = pd.Timestamp(year, 6, 30, tz="UTC") if half == 1 else pd.Timestamp(year, 12, 31, tz="UTC")
        sums = rows.sum()
        halves.append(HalfYear(label=label, full=rows.index[0] == first and rows.index[-1] == last,
                               best_return=None if best_id is None else float(sums[best_id]),
                               profitable=int((sums > 0).sum())))
    return tuple(halves)


def _coins(series):
    ranked = sorted(series.coin_pnl.items(), key=lambda item: (-item[1], item[0]))
    gains = tuple((coin, float(pnl)) for coin, pnl in ranked[:COINS_SHOWN] if pnl > 0)
    losses = tuple((coin, float(pnl)) for coin, pnl in reversed(ranked[-COINS_SHOWN:]) if pnl < 0)
    total = sum(series.coin_pnl.values())
    without_best = float(total - ranked[0][1]) if series.pooled and ranked else None
    return CoinBreakdown(coins=len(ranked), gains=gains, losses=losses, without_best=without_best)


def render_batch_report(report: BatchReport) -> str:
    lines = [f"Variations: {report.variations} declared, {report.completed} completed, {report.failed} failed; "
             f"{report.profitable} profitable after base costs, {report.profitable_stressed} under the cost stress."]
    if report.median_trades is not None:
        lines.append(f"Trades per completed variation: median {report.median_trades:g}; {report.never_traded} never "
                     "traded.")
    if report.worst_case_liquidations:
        lines.append(f"{_many(report.worst_case_liquidations, 'liquidation', 'liquidations')} in "
                     f"{_many(report.worst_case_variations, 'variation', 'variations')} happened in bars that couldn't "
                     "show the order of events, so each took the worse outcome: liquidated, losing its whole stake.")
    if report.failures:
        lines.append("Failures: " + "; ".join(f"{count} × {error}" for error, count in report.failures) + ".")
    for sequence, count in report.repeats:
        lines.append(f"{_many(count, 'variation', 'variations')} returned exactly what batch {sequence} did.")
    best = report.best
    if best is None:
        lines.append("No completed variation has a measurable alpha.")
    else:
        verdict = (f"indistinguishable from luck after {report.trial_count:,} trials" if best.dsr < report.dsr_threshold
                   else f"above the threshold at {report.trial_count:,} trials so far, though the verdict uses the "
                        "trial count at the campaign's end")
        lines.append(f"Best run by DSR: alpha Sharpe {best.sharpe:.2f} ± {best.standard_error:.2f} (annualized, one "
                     f"standard error), DSR {best.dsr:.2f} against the {report.dsr_threshold:.2f} threshold: "
                     f"{verdict}.")
        lines.append(f"Its net return over the span: {_percent(best.net_return)} after base costs, "
                     f"{_percent(best.stressed_return)} under the cost stress, from {best.trades} trades, "
                     f"{'pooled over every eligible coin' if best.pooled else 'on one coin'}.")
        lines.append(f"The plateau gate counts {report.plateau} of {report.variations} variations profitable for it, "
                     "leaving out copies of its daily returns.")
    if report.half_years:
        lines.append("Per half-year, the best run's net return and the completed variations profitable: " + "; ".join(
            f"{half.label}{'' if half.full else ' (partial)'} "
            f"{'n/a' if half.best_return is None else _percent(half.best_return)}, "
            f"{half.profitable} of {report.completed}" for half in report.half_years) + ".")
    if report.coins is not None:
        coins = report.coins
        parts = [f"{coins.coins} {'coin' if coins.coins == 1 else 'coins'}"]
        if coins.gains:
            parts.append("largest gains " + ", ".join(f"{coin} {_percent(pnl)}" for coin, pnl in coins.gains))
        if coins.losses:
            parts.append("largest losses " + ", ".join(f"{coin} {_percent(pnl)}" for coin, pnl in coins.losses))
        if coins.without_best is not None:
            parts.append(f"without its best coin {_percent(coins.without_best)}")
        lines.append("Per coin, the best run's P&L: " + "; ".join(parts) + ".")
    return "\n".join(lines)


def returns_digest(summary) -> str:
    """A completed trial's daily returns as one digest: equal digests, equal returns."""
    return sha256(json.dumps(summary["daily_returns"]).encode()).hexdigest()


def _many(count, one, more):
    return f"{count} {one if count == 1 else more}"


def campaign_end_numbers(number, end, batches, trials, *, days, settings) -> dict:
    """The deterministic numbers of a campaign's end message, at its frozen trial count."""
    verdict = end.verdict or {}
    gates = verdict.get("gates", {})
    return {"campaign": number, "reason": end.reason, "batches": batches,
            "trials_completed": sum(trial.status == "completed" for trial in trials),
            "trials_failed": sum(trial.status == "failed" for trial in trials), "trial_count": end.trial_count,
            "bar": sharpe_bar(end.trial_count, days, dsr_threshold=settings.dsr_threshold,
                              annualization_days=settings.annualization_days),
            "best_dsr": max((gate["dsr"] for gate in gates.values()), default=None), "pbo": verdict.get("pbo"),
            "candidates": len(verdict.get("candidates", []))}


def _percent(value):
    return f"{value:+.2%}"
