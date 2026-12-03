from swarms.trading.protocol_settings import ProtocolSettings

from dataclasses import dataclass, field
from datetime import timezone
import math
from typing import Iterable, Literal, Mapping

import numpy as np
import pandas as pd

from swarms.trading.statistics import fit_alpha, sharpe_statistics
from swarms.trading.results import RunResult


@dataclass(frozen=True)
class GateInput:
    daily_returns: pd.Series
    stressed_returns: pd.Series
    entry_days: tuple
    trade_pnl: tuple[float, ...]
    coin_pnl: dict[str, float]
    pooled: bool = True


@dataclass(frozen=True)
class GateResult:
    """Each check's verdict and the DSR; a holdout read's result also holds the number behind each check."""
    checks: dict[str, bool]
    dsr: float
    numbers: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(self.checks.values())


@dataclass(frozen=True)
class Candidate:
    """A measured run as selection ranks it: its risk gate result and its dated search-period daily alpha, the series
    the campaign verdict computed."""
    run_id: str
    hypothesis_id: str
    gate_result: GateResult
    alpha: pd.Series = field(compare=False, repr=False)


@dataclass(frozen=True)
class Admission:
    """Where a candidate that passed its holdout read goes in its window: a forward slot at a position, overflow, or a
    refused near-copy of the slot-holder it names."""
    route: Literal["slot", "overflow", "near_copy"]
    position: int | None = None
    holder: str | None = None


def select_candidates(candidates, pbo: float, *, settings: ProtocolSettings) -> tuple[Candidate, ...]:
    """The campaign's candidates in DSR order, none when its PBO reaches the limit: at most the candidate limit, one
    per hypothesis, and none a near-copy of a candidate selected before it (D14)."""
    if not 0 <= pbo < settings.pbo_threshold:
        return ()
    ranked = sorted((row for row in candidates if row.gate_result.passed
                     and set(row.gate_result.checks) == {f"G{number}" for number in range(1, 10)}),
                    key=lambda row: (-row.gate_result.dsr, row.run_id))
    selected = []
    for candidate in ranked:
        if all(candidate.hypothesis_id != chosen.hypothesis_id
               and not near_copy(candidate.alpha, chosen.alpha, settings=settings) for chosen in selected):
            selected.append(candidate)
        if len(selected) == settings.campaign_candidate_limit:
            break
    return tuple(selected)


def admit(alpha: pd.Series, holders: Mapping[str, pd.Series], consumed_positions: Iterable[int], *,
          settings: ProtocolSettings) -> Admission:
    """Route a candidate that passed its holdout read, taken in the window's queue order (D18). `holders` maps each
    slot-holder's trial id to its alpha in slot order, and `consumed_positions` holds every slot position the window
    has consumed, lost reads' included. The candidate is refused as a near-copy of the first holder whose alpha it
    copies; otherwise it takes the position after the last consumed one while that is within the window's slots, and
    overflows after."""
    for holder, held in holders.items():
        if near_copy(alpha, held, settings=settings):
            return Admission("near_copy", holder=holder)
    position = max(consumed_positions, default=0) + 1
    return Admission("slot", position=position) if position <= settings.forward_slots else Admission("overflow")


def near_copy(first: pd.Series, second: pd.Series, *, settings: ProtocolSettings) -> bool:
    """Whether two dated alpha series correlate above the protocol's limit (D14, D18): Pearson correlation over the UTC
    days both cover. With fewer shared days than the protocol's minimum, or a series that holds a non-finite value or is
    constant on the shared days, the correlation is unavailable, which counts as a near-copy."""
    for series in (first, second):
        days = series.index
        if (not isinstance(days, pd.DatetimeIndex) or str(days.tz) != "UTC" or not days.is_unique
                or not (days == days.normalize()).all()):
            raise ValueError("A dated alpha series holds one value per UTC day")
    if not (np.isfinite(first.to_numpy(dtype=float)).all() and np.isfinite(second.to_numpy(dtype=float)).all()):
        return True
    shared = first.index.intersection(second.index)
    if len(shared) < settings.candidate_correlation_min_days:
        return True
    paired = np.column_stack([series.reindex(shared).to_numpy(dtype=float) for series in (first, second)])
    if (np.ptp(paired, axis=0) <= 128 * np.finfo(float).eps * np.max(np.abs(paired), axis=0)).any():
        return True
    centered = paired - paired.mean(axis=0)
    squares = centered.T @ centered
    return bool(squares[0, 1] / np.sqrt(squares[0, 0] * squares[1, 1]) > settings.candidate_correlation_limit)


def stored_alpha(alpha: pd.Series) -> dict[str, float]:
    """A dated alpha series as a candidate row stores it: each UTC day's ISO date with its value."""
    return {day.date().isoformat(): float(value) for day, value in alpha.items()}


def dated_alpha(stored: Mapping[str, float]) -> pd.Series:
    """A candidate row's stored alpha as the dated series near_copy reads."""
    return pd.Series(list(stored.values()), index=pd.DatetimeIndex(list(stored), tz="UTC"), dtype=float)


def gate_input(result: RunResult, pooled: bool = True, *, settings: ProtocolSettings) -> GateInput:
    trade_pnl = {trade.id: 0.0 for trade in result.trades}
    for piece in result.daily_pnl:
        trade_pnl[piece.trade_id] += piece.gross_pnl + piece.funding_pnl
    for leg in result.cost_legs:
        trade_pnl[leg.trade_id] -= leg.notional * settings.base_fee_per_side
    coins = {}
    for trade in result.trades:
        coins[trade.symbol] = coins.get(trade.symbol, 0.0) + trade_pnl[trade.id]
    entries = tuple(trade.entry_time for trade in result.trades
                    if trade.entry_time.astimezone(timezone.utc).date() >= result.start)
    returns, stressed = result.daily_returns_at(settings.base_fee_per_side, settings.stress_fee_per_side)
    return GateInput(returns, stressed, entries, tuple(trade_pnl.values()), coins, pooled)


def evaluate_gates(inputs: GateInput, factors: pd.DataFrame, trial_count: int,
                   batch, *, settings: ProtocolSettings) -> GateResult:
    """G1-G9 on the search period. `batch` holds the daily returns of every trial the run's batch declared, the run's
    own among them and None for a failed trial."""
    returns = inputs.daily_returns
    failed = GateResult({f"G{number}": False for number in range(1, 10)}, 0.0)
    if not _valid_calendar(inputs):
        return failed
    try:
        alpha = fit_alpha(returns, factors, settings=settings)
        dsr = sharpe_statistics(alpha.alpha, trial_count, settings=settings).dsr
    except (ValueError, np.linalg.LinAlgError):
        return failed
    months = settings.consistency_period_months
    periods = returns.groupby([returns.index.year, (returns.index.month - 1) // months])
    sizes = periods.size()
    starts = [pd.Timestamp(year, period * months + 1, 1) for year, period in sizes.index]
    lengths = [(start + pd.DateOffset(months=months) - start).days for start in starts]
    half_years = periods.sum()[sizes.to_numpy() == lengths]
    recent_start = returns.index[-1] + pd.Timedelta(days=1) - pd.DateOffset(years=settings.recent_years)
    if inputs.pooled:
        count = len({pd.Timestamp(day).tz_convert("UTC").date() for day in inputs.entry_days})
    else:
        count = len(inputs.trade_pnl)
    checks = {
        "G1": dsr >= settings.dsr_threshold,
        "G3": len(half_years) > 0 and (half_years > 0).mean() >= settings.profitable_period_fraction,
        "G4": returns.index[0] <= recent_start and returns.loc[recent_start:].sum() > 0,
        "G6": count >= settings.minimum_entries,
        "G8": plateau_fraction(returns, batch) >= settings.plateau_fraction,
    }
    checks.update(evaluate_holdout(inputs, settings=settings).checks)
    return GateResult({name: bool(passed) for name, passed in checks.items()}, dsr)


def plateau_fraction(returns: pd.Series, batch) -> float:
    """G8's share of the batch's declared trials that are profitable after base costs: the run itself counts, another
    trial whose daily returns are identical to the run's own doesn't, and a failed trial (None) counts as unprofitable.
    `batch` holds every declared trial's daily returns, the run's own among them."""
    others = [other for other in batch if other is None or not _identical(other, returns)]
    if len(others) == len(batch):
        raise ValueError("A run's batch holds the run's own daily returns")
    return (_profitable(returns) + sum(other is not None and _profitable(other) for other in others)) / len(batch)


def _identical(first, second):
    return first.index.equals(second.index) and np.array_equal(first.to_numpy(dtype=float),
                                                               second.to_numpy(dtype=float), equal_nan=True)


def _profitable(returns):
    total = float(np.sum(returns.to_numpy(dtype=float)))
    return bool(np.isfinite(total) and total > 0)


def evaluate_holdout(inputs: GateInput, *, settings: ProtocolSettings) -> GateResult:
    """G2, G5, G7 and (pooled) G9 on a holdout read, with the number each decides on: the return after stressed costs,
    the worst drawdown and its limit, the return without the best days and without the best month (pooled) or without
    the best trades (single-coin), and the return without the best coin."""
    returns = inputs.daily_returns
    if not _valid_calendar(inputs):
        return GateResult({name: False for name in ("G2", "G5", "G7", "G9")}, 0.0)
    if inputs.pooled:
        months = returns.groupby([returns.index.year, returns.index.month]).sum()
        best_days = returns.nlargest(settings.concentration_days).index
        best_months = months.nlargest(settings.concentration_months).index
        concentration = {"without_best_days": float(returns.drop(best_days).sum()),
                         "without_best_month": float(months.drop(best_months).sum())}
    else:
        trades = sorted(inputs.trade_pnl, reverse=True)
        concentration = {"without_best_trades": float(sum(trades[settings.concentration_trades:]))}
    coins = sorted(inputs.coin_pnl.values(), reverse=True)
    drawdown, limit = drawdown_and_limit(returns, settings=settings)
    numbers = {"G2": {"stressed_return": float(inputs.stressed_returns.sum())},
               "G5": {"drawdown": drawdown, "limit": limit},
               "G7": concentration,
               "G9": {"without_best_coin": float(sum(coins[settings.concentration_coins:]))} if inputs.pooled else None}
    checks = {
        "G2": numbers["G2"]["stressed_return"] > 0,
        "G5": _within_limit(drawdown, limit),
        "G7": all(value > 0 for value in concentration.values()),
        "G9": not inputs.pooled or numbers["G9"]["without_best_coin"] > 0,
    }
    return GateResult({name: bool(passed) for name, passed in checks.items()}, 0.0, numbers)


def _valid_calendar(inputs):
    returns = inputs.daily_returns
    if not isinstance(returns.index, pd.DatetimeIndex) or len(returns) < 3 or str(returns.index.tz) != "UTC":
        return False
    expected = pd.date_range(returns.index[0], periods=len(returns), freq="D")
    return (returns.index.equals(expected) and (returns.index == returns.index.normalize()).all()
            and returns.index.equals(inputs.stressed_returns.index)
            and np.isfinite(returns).all() and np.isfinite(inputs.stressed_returns).all())


def passes_drawdown(returns: pd.Series, *, settings: ProtocolSettings) -> bool:
    if len(returns) < 2 or not np.isfinite(returns).all():
        return False
    return _within_limit(*drawdown_and_limit(returns, settings=settings))


def drawdown_and_limit(returns: pd.Series, *, settings: ProtocolSettings) -> tuple[float, float]:
    """G5's worst drawdown of the cumulative daily returns, and its limit: the multiple of the annualized volatility."""
    cumulative = np.r_[0.0, returns.cumsum().to_numpy()]
    drawdown = np.max(np.maximum.accumulate(cumulative) - cumulative)
    volatility = returns.std(ddof=1) * np.sqrt(settings.annualization_days)
    return float(drawdown), float(settings.drawdown_volatility_multiple * volatility)


def _within_limit(drawdown, limit):
    return bool(drawdown <= limit or math.isclose(drawdown, limit, rel_tol=1e-12, abs_tol=0))
