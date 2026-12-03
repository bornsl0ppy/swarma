"""Simple test-only implementations that faster production paths must match exactly."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import timedelta
from hashlib import sha256
import math
from numbers import Real
from types import SimpleNamespace

import numpy as np
import pandas as pd

from swarms.trading.execution import ExecutionPolicy, ExitRule, MarketData
from swarms.trading.protocol_settings import ProtocolSettings
from swarms.trading.results import RunResult
from swarms.trading.strategy_inputs import (
    _METRIC_NAMES, _PRICE_REDUCERS, _clocks, _epoch_hours, _funding_history, _known, _resample_lifecycle, _weighted_premium,
)


def eager_prepare_inputs(market, *, timeframe_hours, settings, premium=None, metrics=None):
    """Builds every source panel up front."""
    if isinstance(timeframe_hours, (bool, np.bool_)) or not isinstance(timeframe_hours, Real) or timeframe_hours not in (1, 4, 24):
        raise ValueError("Unsupported decision timeframe")
    bars = _clocks(market.klines, ("open_time", "close_time", "available_at")).sort_values(["symbol", "open_time"])
    if bars.empty or bars.duplicated(["symbol", "open_time"]).any():
        raise ValueError("Raw price bars must be present and unique")
    duration = pd.Timedelta(hours=timeframe_hours)
    base_duration = pd.Timedelta(hours=1)
    if ((bars.close_time - bars.open_time).ne(base_duration).any()
            or not bars.open_time.eq(bars.open_time.dt.floor(base_duration)).all()
            or (bars.available_at < bars.close_time).any()):
        raise ValueError("Raw bars must be hourly on the UTC grid with causal availability")
    bar_floor = bars.close_time + pd.Timedelta(seconds=settings.bar_delay_seconds)
    bars["available_at"] = bars.available_at.where(bars.available_at >= bar_floor, bar_floor)
    expected = int(duration / base_duration)
    bars["_group"] = bars.open_time.dt.floor(duration)
    columns = {column: reducer for column, reducer in _PRICE_REDUCERS.items() if column in bars}
    grouped = bars.groupby(["symbol", "_group"], sort=True)
    complete = grouped.size().eq(expected)
    resampled = grouped.agg(columns | {"available_at": "max"})
    for field in columns:
        resampled[field] = resampled[field].where(grouped[field].count().eq(expected))
    resampled = resampled[complete].reset_index()
    resampled = resampled.rename(columns={"_group": "open_time"})
    resampled["close_time"] = resampled.open_time + duration
    clock = pd.date_range(bars.open_time.min().ceil(duration) + duration,
                          bars.close_time.max().floor(duration), freq=duration)
    symbols = pd.Index(sorted(bars.symbol.unique()))

    def panel(frame, field):
        return frame.pivot(index="close_time", columns="symbol", values=field).reindex(index=clock, columns=symbols).rename_axis(index=None, columns=None)

    known = resampled.copy()
    known.loc[known.available_at > known.close_time, list(columns)] = np.nan
    inputs = {column: panel(known, column) for column in columns}
    previous = bars.groupby("symbol").shift(1)
    continuous = bars.open_time.eq(previous.close_time)
    continuous &= previous.available_at.le(bars["_group"] + duration)
    change = np.log(bars.close / previous.close).where(continuous)
    for name, sign in (("hourly_variance", None), ("hourly_up_variance", 1), ("hourly_down_variance", -1)):
        squares = change ** 2 if sign is None else (change ** 2).where(sign * change > 0, 0).where(change.notna())
        bars[name] = squares
        total = bars.groupby(["symbol", "_group"])[name].sum(min_count=expected).reset_index()
        total["close_time"] = total["_group"] + duration
        inputs[name] = panel(total, name).where(inputs["close"].notna())
    listings = pd.DataFrame(np.nan, index=clock, columns=symbols)
    for symbol in symbols:
        listed = market.metadata.get("symbols", {}).get(symbol, {}).get("listed_at")
        if listed is not None:
            listed = pd.Timestamp(listed)
            if listed.tz is None:
                raise ValueError("Listing timestamps must be timezone-aware")
            listings.loc[clock >= listed, symbol] = listed.value / 3.6e12
    inputs["listing_time_hours"] = listings
    staleness = {"funding": settings.funding_staleness_hours,
                 "metrics": settings.metrics_staleness_hours,
                 "premium": timeframe_hours * settings.premium_staleness_bars}
    decisions = pd.DataFrame({"symbol": np.tile(symbols, len(clock)), "decision_time": clock.repeat(len(symbols))})
    funding_fields = ["funding_rate", "interval_hours", "settlement_time_hours", "next_funding_time_hours", "funding_mean_3", "funding_mean_9"]
    for field in funding_fields:
        inputs[field] = pd.DataFrame(np.nan, index=clock, columns=symbols)
    if not market.funding.empty:
        funding = _clocks(market.funding, ("settlement_time", "available_at"))
        floor = funding.settlement_time + pd.Timedelta(minutes=settings.funding_delay_minutes) + pd.Timedelta(nanoseconds=1)
        funding["available_at"] = funding.available_at.where(funding.available_at >= floor, floor)
        funding["funding_rate"] = funding.rate
        funding["interval_hours"] = funding.get("interval_hours", np.nan)
        funding["interval_hours"] = funding.interval_hours.where(funding.interval_hours > 0)
        funding["settlement_time_hours"] = _epoch_hours(funding.settlement_time)
        funding["next_funding_time_hours"] = funding.settlement_time_hours + funding.interval_hours
        funding = _funding_history(funding)
        known_funding = _known(funding, decisions, funding_fields, "settlement_time", staleness["funding"])
        expired = known_funding.next_funding_time_hours < _epoch_hours(known_funding.close_time)
        known_funding.loc[expired, "next_funding_time_hours"] = np.nan
        inputs.update({field: panel(known_funding, field) for field in funding_fields})
    if metrics is not None and not metrics.empty:
        observations = _clocks(metrics, ("observed_at", "available_at"))
        floor = observations.observed_at + pd.Timedelta(seconds=settings.metrics_delay_seconds)
        observations["available_at"] = observations.available_at.where(observations.available_at >= floor, floor)
        fields = [canonical for original, canonical in _METRIC_NAMES.items() if original in observations]
        observations = observations.rename(columns=_METRIC_NAMES)
        known_metrics = _known(observations, decisions, fields, "observed_at", staleness["metrics"])
        inputs.update({field: panel(known_metrics, field) for field in fields})
    if premium is not None and not premium.empty:
        observations = _clocks(premium, ("open_time", "close_time", "available_at"))
        floor = observations.close_time + pd.Timedelta(seconds=settings.bar_delay_seconds)
        observations["available_at"] = observations.available_at.where(observations.available_at >= floor, floor)
        if (observations.close_time - observations.open_time).ne(pd.Timedelta(hours=1)).any():
            raise ValueError("Premium features require completed hourly source bars")
        published = observations.rename(columns={"close_time": "observed_at", "close": "premium_close"})
        known_premium = _known(published, decisions, ["premium_close"], "observed_at", staleness["premium"])
        inputs["premium_close"] = panel(known_premium, "premium_close")
        inputs["weighted_premium"] = _weighted_premium(observations, inputs, clock, symbols, staleness["premium"])
    eligibility = _clocks(market.eligibility, ("day",))
    if (not eligibility.day.eq(eligibility.day.dt.floor("D")).all()
            or any(not isinstance(value, (bool, np.bool_)) for value in eligibility.eligible)):
        raise ValueError("Eligibility requires explicit booleans on UTC days")
    universe = eligibility.pivot(index="day", columns="symbol", values="eligible")
    eligible = universe.reindex(clock.floor("D")).set_axis(clock).reindex(columns=symbols).fillna(False).astype(bool)
    eligible = eligible.rename_axis(index=None, columns=None)
    lifecycle = _resample_lifecycle(market, bars, duration, base_duration, columns, settings)
    return replace(market, klines=resampled, lifecycle_bars=lifecycle), inputs, eligible


def evaluate_strategy_in_three_passes(compiled, inputs, eligible):
    """Every node evaluated on eligibility, again on available members and again inside the universe filter."""
    spec = compiled.spec
    if (not isinstance(eligible.index, pd.DatetimeIndex) or str(eligible.index.tz) != "UTC"
            or not eligible.index.is_unique or not eligible.index.is_monotonic_increasing
            or not eligible.columns.is_unique or eligible.empty):
        raise ValueError("Strategy inputs require unique aligned UTC clocks and coins")
    expected = pd.date_range(eligible.index[0], periods=len(eligible),
                             freq=pd.Timedelta(hours=spec.timeframe_hours))
    if not expected.equals(eligible.index):
        raise ValueError("Strategy inputs must cover every decision bar")
    if eligible.isna().any().any() or any(not pd.api.types.is_bool_dtype(dtype) for dtype in eligible.dtypes):
        raise ValueError("Eligibility must be an explicit boolean panel")
    values = {}
    inapplicable = {}
    for source in compiled.required_sources:
        if source not in inputs:
            raise ValueError(f"Missing strategy input {source}")
        panel = inputs[source]
        if not panel.index.equals(eligible.index) or not panel.columns.equals(eligible.columns):
            raise ValueError("Strategy inputs must be aligned before evaluation")
        if any(not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype) for dtype in panel.dtypes):
            raise ValueError("Strategy source values must be numeric")
        if np.isinf(panel.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError("Strategy source values must be finite or unavailable")
        values[f"${source}"] = panel
        inapplicable[f"${source}"] = pd.DataFrame(False, index=eligible.index, columns=eligible.columns)

    def evaluate_nodes(membership, frozen_filter=None, scope_membership=None):
        scope_membership = eligible if scope_membership is None else scope_membership
        for node in compiled.nodes:
            if node.id == spec.universe_filter and frozen_filter is not None:
                values[node.id] = frozen_filter
                continue
            ports = {port: values[reference] for port, reference in node.inputs.items()}
            ready = pd.DataFrame(True, index=eligible.index, columns=eligible.columns)
            absent = ~ready
            missing = ~ready
            for name, port in ports.items():
                ready &= port.notna()
                unavailable_scope = inapplicable[node.inputs[name]]
                absent |= unavailable_scope
                missing |= port.isna() & ~unavailable_scope
            history = node.block.warmup(node.params, spec.timeframe_hours) + 1
            ready = ready.rolling(history).sum().eq(history)
            absent = absent.rolling(history, min_periods=1).max().eq(1)
            missing = missing.rolling(history, min_periods=1).max().eq(1)
            output = node.block.evaluate(ports, node.params, membership & ready, spec.timeframe_hours)
            if node.block.name in ("and", "or"):
                output = (ports["a"] & ports["b"] if node.block.name == "and" else ports["a"] | ports["b"]).where(~missing)
            if isinstance(output, pd.Series):
                output = pd.DataFrame({symbol: output for symbol in eligible.columns})
            if not output.index.equals(eligible.index) or not output.columns.equals(eligible.columns):
                raise ValueError(f"Building block {node.block.name} changed the aligned axes")
            if node.block.output_type == "float":
                output = output.astype(float).where(np.isfinite(output))
            else:
                output = output.astype("boolean")
            if node.block.shape != "market" and node.block.name not in ("and", "or"):
                output = output.where(ready)
            output = output.copy()
            output.iloc[:node.warmup_bars] = pd.NA if node.block.output_type == "bool" else np.nan
            values[node.id] = output
            scoped = output.isna() & absent & ~missing
            if node.block.shape == "cross_sectional":
                scoped |= ~scope_membership
            elif node.block.shape == "market":
                scoped.loc[:, :] = False
            inapplicable[node.id] = scoped

    active = eligible.copy()
    evaluate_nodes(active)
    for reference in compiled.membership_inputs:
        active &= values[reference].notna()
    evaluate_nodes(active)
    if spec.universe_filter is not None:
        frozen_filter = values[spec.universe_filter].copy()
        active &= frozen_filter.fillna(False).astype(bool)
        scope_membership = eligible & ~frozen_filter.eq(False).fillna(False)
        evaluate_nodes(active, frozen_filter, scope_membership)
    required_outputs = (spec.long, spec.short, spec.rebalance, *compiled.decision_inputs.values())
    for reference in required_outputs:
        if reference is not None:
            active &= values[reference].notna()
    false = pd.DataFrame(False, index=eligible.index, columns=eligible.columns)
    long = values[spec.long].fillna(False).astype(bool) & active if spec.long else false
    short = values[spec.short].fillna(False).astype(bool) & active if spec.short else false
    if (long & short).any().any():
        raise ValueError("Long and short entry conditions overlap")
    decisions = pd.DataFrame({
        "symbol": np.tile(eligible.columns, len(eligible)),
        "decision_time": eligible.index.repeat(len(eligible.columns)),
        "side": (long.astype(int) - short.astype(int)).to_numpy().reshape(-1),
        "eligible": active.to_numpy().reshape(-1),
    })
    for column, reference in compiled.decision_inputs.items():
        output = values[reference]
        if column == "signal_exit":
            output = output.mask(inapplicable[reference], False)
        decisions[column] = output.to_numpy().reshape(-1)
    if spec.rebalance:
        decisions["rebalance"] = values[spec.rebalance].fillna(False).to_numpy(dtype=bool).reshape(-1)
    return decisions


def table_by_full_read(snapshot, name, *, start, end, symbols=None):
    """Decodes the whole artifact before selecting rows."""
    from io import BytesIO

    from swarms.trading.snapshots import TABLE_CLOCK

    artifact = next(item for item in snapshot.manifest.artifacts if item.table == name)
    frame = pd.read_parquet(BytesIO((snapshot.root / artifact.path).read_bytes()))
    clock = TABLE_CLOCK[name]
    selected = frame[clock].ge(start) & frame[clock].lt(end)
    if symbols is not None:
        selected &= frame.symbol.isin(symbols)
    return frame.loc[selected].reset_index(drop=True)


def reference_returns_by_scan(market, *, start, end, settings):
    """Scans each contract's settlements on every bar and accumulates returns in the frame."""
    fee_per_side = settings.base_fee_per_side
    validate_market(market)
    start_time, end_time = pd.to_datetime(start, utc=True).as_unit("ns"), pd.to_datetime(end, utc=True).as_unit("ns")
    returns = pd.DataFrame(0., index=pd.date_range(start_time, end_time, inclusive="left", freq="D"),
                           columns=["B", "M_LS", "M_LO"])
    eligibility = {(pd.Timestamp(row.day).date(), row.symbol): row.eligible
                   for row in market.eligibility.itertuples()}
    eligible_by_day = defaultdict(set)
    for (day, symbol), eligible in eligibility.items():
        if eligible:
            eligible_by_day[day].add(symbol)
    positions = {name: {} for name in returns.columns}
    bars = market.klines if market.lifecycle_bars is None else pd.concat([market.klines, market.lifecycle_bars], ignore_index=True)
    bars = bars.sort_values(["open_time", "symbol"])
    intervals = bars.loc[(bars.open_time >= start_time) & (bars.open_time < end_time),
                         ["open_time", "close_time"]].groupby("open_time", as_index=False).close_time.max()
    if (intervals.empty or intervals.iloc[0].open_time != start_time or
            intervals.iloc[-1].close_time != end_time or
            any(left != right for left, right in zip(intervals.close_time.iloc[:-1], intervals.open_time.iloc[1:]))):
        raise ValueError("Incomplete reference price coverage")
    daily_closes = {(row.symbol, row.close_time): row for row in bars.itertuples()
                    if row.close_time == row.close_time.normalize()}
    funding = defaultdict(list)
    for event in market.funding.sort_values("settlement_time").itertuples():
        funding[event.symbol].append(event)
    delistings = defaultdict(list)
    for symbol, info in market.metadata["symbols"].items():
        if info.get("delisted_at"):
            delistings[pd.Timestamp(info["delisted_at"])].append((symbol, info))
    frames = dict(tuple(bars.groupby("open_time", sort=False)))
    mark_rows = strategy_marks(bars, market.mark_prices)
    flags = set()
    for opened in sorted(set(frames) | set(delistings)):
        if not start_time <= opened < end_time:
            continue
        frame = frames.get(opened, bars.iloc[:0])
        day = opened.normalize()
        rows = {row.symbol: row for row in frame.itertuples()}
        stopping = {symbol for symbol, _ in delistings[opened]}
        for name, held in positions.items():
            for symbol, position in held.items():
                for event in funding[symbol]:
                    if event.settlement_time == opened and (symbol in rows or symbol in stopping):
                        amount = -position["quantity"] * event.mark_price * event.rate
                        returns.at[day, name] += amount
                        position["funding"] += amount
            for symbol, info in delistings[opened]:
                if symbol not in held:
                    continue
                position = held.pop(symbol)
                price = info.get("settlement_price") if info.get("settlement_source") else None
                if price is None:
                    history = market.mark_prices[(market.mark_prices.symbol == symbol) &
                                                 (market.mark_prices.close_time <= opened)]
                    if history.empty:
                        raise ValueError(f"Missing reference delisting mark: {symbol}")
                    price = history.sort_values("close_time").iloc[-1].close
                    flags.add(f"delisting_fallback:{symbol}")
                returns.at[day, name] += position["quantity"] * (price - position["price"])
                returns.at[day, name] -= abs(position["quantity"]) * price * fee_per_side
            if frame.empty:
                continue
            if set(held) - set(rows):
                raise ValueError("Missing prices for an open reference holding")
            for symbol, position in held.items():
                mark = mark_rows[symbol, opened]
                liquidation_exit(
                    side=1 if position["quantity"] > 0 else -1, entry_price=position["entry_price"],
                    stake=position["stake"], cumulative_funding=position["funding"], mark_open=mark.open,
                    mark_high=mark.open, mark_low=mark.open, tiers=maintenance_tiers(market.metadata, opened), settings=settings,
                    depleted_collateral_liquidates=True)
        if frame.empty:
            continue
        if opened == day:
            if eligible_by_day[day.date()] - set(rows):
                raise ValueError("Missing price coverage for an eligible reference coin")
            eligible = sorted(eligible_by_day[day.date()])
            weights = {name: {} for name in returns.columns}
            if len(eligible) >= settings.reference_min_coins:
                weights["B"] = dict.fromkeys(eligible, settings.concurrent_notional_budget / len(eligible))
                rank_end = day - pd.Timedelta(days=settings.reference_lag_days)
                rank_start = rank_end - pd.Timedelta(days=settings.reference_momentum_days)
                scores = {symbol: daily_closes[symbol, rank_end].close / daily_closes[symbol, rank_start].close - 1
                          for symbol in eligible
                          if (symbol, rank_end) in daily_closes and (symbol, rank_start) in daily_closes
                          and daily_closes[symbol, rank_end].available_at <= day
                          and daily_closes[symbol, rank_start].available_at <= day}
                if len(scores) >= settings.reference_min_coins:
                    ranked = sorted(scores, key=lambda symbol: (-scores[symbol], symbol))
                    third = int(len(ranked) * settings.reference_tail_fraction)
                    weights["M_LO"] = dict.fromkeys(ranked[:third], settings.concurrent_notional_budget / third)
                    weights["M_LS"] = dict.fromkeys(ranked[:third], settings.concurrent_notional_budget * settings.reference_long_short_leg / third)
                    weights["M_LS"].update(dict.fromkeys(ranked[-third:], -settings.concurrent_notional_budget * settings.reference_long_short_leg / third))
            for name, held in positions.items():
                for symbol in sorted(set(held) | set(weights[name])):
                    row = rows[symbol]
                    previous = held.get(symbol, {"quantity": 0., "price": row.open})
                    quantity = weights[name].get(symbol, 0.) / row.open
                    returns.at[day, name] += previous["quantity"] * (row.open - previous["price"])
                    returns.at[day, name] -= abs(quantity - previous["quantity"]) * row.open * fee_per_side
                    if quantity:
                        held[symbol] = {"quantity": quantity, "price": row.open,
                                        "entry_price": row.open, "stake": abs(weights[name][symbol]), "funding": 0.}
                    else:
                        held.pop(symbol, None)
        for name, held in positions.items():
            for symbol, position in list(held.items()):
                row = rows[symbol]
                intrabar = [event for event in funding[symbol] if opened < event.settlement_time < row.close_time]
                minimum_funding = position["funding"]
                for event in intrabar:
                    amount = -position["quantity"] * event.mark_price * event.rate
                    returns.at[event.settlement_time.normalize(), name] += amount
                    position["funding"] += amount
                    minimum_funding = min(minimum_funding, position["funding"])
                mark = mark_rows[symbol, opened]
                if any(opened < pd.Timestamp(tier["effective_at"]) < row.close_time
                       for tier in market.metadata["maintenance_margin_tiers"] if tier.get("effective_at")):
                    raise ValueError("Ambiguous intrabar maintenance tier change")
                liquidation_price = liquidation_exit(
                    side=1 if position["quantity"] > 0 else -1, entry_price=position["entry_price"],
                    stake=position["stake"], cumulative_funding=minimum_funding, mark_open=mark.open,
                    mark_high=mark.high, mark_low=mark.low, tiers=maintenance_tiers(market.metadata, opened), settings=settings,
                    depleted_collateral_liquidates=True)
                if liquidation_price is not None:
                    if intrabar:
                        raise ValueError("Ambiguous intrabar reference funding and liquidation")
                    returns.at[day, name] += position["quantity"] * (liquidation_price - position["price"])
                    kept_margin = (position["stake"] + position["quantity"] * (liquidation_price - position["entry_price"])
                                   + position["funding"])
                    returns.at[day, name] -= kept_margin
                    returns.at[day, name] -= abs(position["quantity"]) * liquidation_price * fee_per_side
                    held.pop(symbol)
                    flags.add(f"reference_liquidation:{name}:{symbol}:{opened.isoformat()}")
                    continue
                returns.at[day, name] += position["quantity"] * (row.close - position["price"])
                position["price"] = row.close
    returns.attrs["flags"] = tuple(sorted(flags))
    return returns


@dataclass(frozen=True)
class TradeContext:
    entry_time: pd.Timestamp
    entry_price: float
    side: int
    sigma: float | None = None
    atr: float | None = None
    bars_held: int = 0
    running_high: float = 0.
    running_low: float = float("inf")
    trailing_level: float | None = None


def _number(observation, column):
    value = getattr(observation, column, None)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError(f"Missing or invalid {column} at the decision time")
    return float(value)


def _condition(observation, column):
    value = getattr(observation, column, None)
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Missing or invalid {column} at the decision time")
    return bool(value)


def _entry_context(policy, observation, row, side):
    snapshots = {rule.unit: _number(observation, rule.unit) for rule in policy.exits
                 if rule.kind in ("stop", "take_profit") and rule.unit != "fraction"}
    return TradeContext(row.open_time, row.open, side, **snapshots)


def _exit_decision(policy, context, close, observation):
    priority = ("stop", "take_profit", "trail", "signal", "horizon")
    for rule in sorted(policy.exits, key=lambda rule: priority.index(rule.kind)):
        if rule.kind in ("stop", "take_profit"):
            unit = context.entry_price
            if rule.unit == "sigma":
                unit *= context.sigma
            elif rule.unit == "atr":
                unit = context.atr
            distance = rule.multiplier * unit
            movement = context.side * (close - context.entry_price)
            if (rule.kind == "stop" and movement <= -distance) or (rule.kind == "take_profit" and movement >= distance):
                return context, rule.kind
        if rule.kind == "trail":
            if rule.trail_kind == "chandelier":
                extreme = context.running_high if context.side == 1 else context.running_low
                level = extreme - context.side * rule.multiplier * _number(observation, rule.column or "trail_atr")
            else:
                level = _number(observation, rule.column or "trail_midline")
            if context.trailing_level is not None:
                level = max(level, context.trailing_level) if context.side == 1 else min(level, context.trailing_level)
            context = replace(context, trailing_level=level)
            if context.side * (close - level) <= 0:
                return context, "trail"
        if rule.kind == "signal" and _condition(observation, rule.column or "signal_exit"):
            return context, "signal"
        if rule.kind == "horizon" and context.bars_held >= rule.bars:
            return context, "horizon"
    return context, None


class FundingIndex:
    """Funding settlements by contract, sorted by settlement time."""

    def __init__(self, funding: pd.DataFrame):
        self._at = {}
        rows = defaultdict(list)
        for settlement in funding.sort_values("settlement_time").itertuples():
            self._at[settlement.symbol, settlement.settlement_time] = settlement
            rows[settlement.symbol].append(settlement)
        self._rows = {symbol: ([row.settlement_time for row in settled], settled) for symbol, settled in rows.items()}

    def at(self, symbol, time):
        return self._at.get((symbol, time))

    def between(self, symbol, start, end):
        """Settlements strictly after start and strictly before end."""
        times, rows = self._rows.get(symbol, ([], []))
        return rows[bisect_right(times, start):bisect_left(times, end)]


def _fill_rank(opened, symbol):
    """Same-bar entries take the budget in this order: reproducible, and neutral across symbols, unlike sorting by name."""
    return sha256(f"{opened.isoformat()} {symbol}".encode()).digest()


def run_by_row_maps(market: MarketData, signals: pd.DataFrame, *, start, end, settings, horizon: int | None = None,
                    policy: ExecutionPolicy | None = None) -> RunResult:
    """The engine before its market index: validates the market and maps every row to a namedtuple on each run."""
    if horizon is not None and policy is not None:
        raise ValueError("Supply exactly one horizon or execution policy")
    if policy is None:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("The horizon must be a positive integer bar count")
        policy = ExecutionPolicy((ExitRule("horizon", bars=horizon),))
    klines, mark_prices, funding = market.klines, market.mark_prices, market.funding
    eligibility, metadata = market.eligibility, market.metadata
    mark_rows = validate_market(market)
    execution_bars = klines if market.lifecycle_bars is None else pd.concat([klines, market.lifecycle_bars], ignore_index=True)
    lifecycle_keys = set() if market.lifecycle_bars is None else set(zip(market.lifecycle_bars.symbol, market.lifecycle_bars.open_time))
    _validate_clocks(signals, ["decision_time"])
    if any(isinstance(side, (bool, np.bool_)) or side not in (-1, 0, 1) for side in signals.side):
        raise ValueError("Signal side must be -1, 0 or 1")
    if signals.duplicated(["symbol", "decision_time"]).any():
        raise ValueError("Duplicate signal observations")
    start_time, end_time = pd.to_datetime(start, utc=True).as_unit("ns"), pd.to_datetime(end, utc=True).as_unit("ns")
    bar_duration = klines.iloc[0].close_time - klines.iloc[0].open_time
    for symbol, rows in execution_bars.groupby("symbol"):
        info = metadata["symbols"][symbol]
        listed = info.get("listed_at")
        required_start = max(start_time, pd.Timestamp(listed).ceil(bar_duration)) if listed else start_time
        if rows.open_time.min() > required_start:
            raise ValueError(f"Prices do not cover the reporting period: {symbol}")
        delisted = info.get("delisted_at")
        required_end = min(end_time, pd.Timestamp(delisted)) if delisted else end_time
        if rows.close_time.max() < required_end:
            raise ValueError(f"Prices do not cover the reporting period: {symbol}")
    bar_availability = {(row.symbol, row.close_time): row.available_at for row in klines.itertuples()}
    price_dependent_exit = any(rule.kind in ("stop", "take_profit", "trail") for rule in policy.exits)
    for signal in signals.itertuples():
        if bar_availability.get((signal.symbol, signal.decision_time), pd.Timestamp.max.tz_localize("UTC")) > signal.decision_time:
            raise ValueError("Signal decision bar is not available at the decision time")
        if policy.rebalance:
            _condition(signal, "rebalance")
    entries = {(row.symbol, row.decision_time): row for row in signals.itertuples()}
    eligible = {(row.symbol, pd.Timestamp(row.day).date()): row.eligible for row in eligibility.itertuples()}
    counts = eligibility.groupby("day").eligible.sum()
    counts = {pd.Timestamp(day).date(): int(count) for day, count in counts.items()}
    decision_counts = {}
    if "eligible" in signals or policy.rebalance:
        decision_symbols = {clock: set(rows.symbol) for clock, rows in klines[klines.available_at <= klines.close_time].groupby("close_time")}
        for decision_time, observations in signals.groupby("decision_time"):
            if set(observations.symbol) != decision_symbols.get(decision_time, set()):
                raise ValueError("Decision eligibility and rebalance snapshots must cover every available coin")
            if "eligible" in signals:
                decision_counts[decision_time] = sum(_condition(row, "eligible") and eligible.get((row.symbol, decision_time.date()), False)
                                                     for row in observations.itertuples())
    settlements = FundingIndex(funding)
    positions, trades, legs, marks = {}, [], [], []
    cooldown_until = {}
    edge_ready = defaultdict(lambda: True)
    skipped, flags = [], []
    pieces = defaultdict(lambda: [0., 0.])
    delistings = defaultdict(list)
    for symbol, info in metadata["symbols"].items():
        if info.get("delisted_at"):
            delistings[pd.Timestamp(info["delisted_at"])].append((symbol, info))

    def close_position(symbol, time, price, reason):
        position = positions.pop(symbol)
        trade = position["trade"]
        quantity = trade["stake"] / trade["entry_price"]
        trade.update(exit_time=time, exit_price=price, exit_reason=reason)
        pieces[trade["id"], time.date()][0] += trade["side"] * quantity * (price - position["price"])
        legs.append({"trade_id": trade["id"], "kind": "exit", "time": time, "notional": quantity * price})
        cooldown_until[symbol] = time.ceil(bar_duration) + policy.cooldown_bars * bar_duration
        edge_ready[symbol] = False

    frames = defaultdict(list)
    for row in execution_bars.sort_values(["open_time", "symbol"]).itertuples():
        frames[row.open_time].append(row)
    for opened in sorted(set(frames) | set(delistings)):
        if opened >= end_time:
            continue
        rows = frames.get(opened, ())
        funding_symbols = {row.symbol for row in rows} | {symbol for symbol, _ in delistings[opened]}
        exited = set()
        replacements = set()
        for symbol, position in positions.items():
            settlement = settlements.at(symbol, opened)
            if settlement is not None and symbol in funding_symbols:
                trade = position["trade"]
                amount = -trade["side"] * trade["stake"] / trade["entry_price"] * settlement.mark_price * settlement.rate
                pieces[trade["id"], opened.date()][1] += amount
                position["funding"] += amount
        for symbol, info in delistings[opened]:
            if symbol not in positions:
                continue
            price = info.get("settlement_price") if info.get("settlement_source") else None
            if price is None:
                history = mark_prices[(mark_prices.symbol == symbol) & (mark_prices.close_time <= opened)]
                if history.empty:
                    raise ValueError(f"Missing delisting settlement and fallback mark: {symbol}")
                price = history.sort_values("close_time").iloc[-1].close
                flags.append(f"delisting_fallback:{symbol}")
            close_position(symbol, opened, price, "delisting")
            exited.add(symbol)
        for row in rows:
            position = positions.get(row.symbol)
            observation = entries.get((row.symbol, row.open_time))
            reason = None
            if position:
                if price_dependent_exit and bar_availability[row.symbol, row.open_time] > row.open_time:
                    raise ValueError("Exit decision bar is not available at the decision time")
                position["context"], reason = _exit_decision(policy, position["context"], position["price"], observation)
            if position and reason is None and observation is not None:
                scheduled = not policy.rebalance or observation.rebalance
                opposite = scheduled and policy.opposite == "flip" and observation.side == -position["trade"]["side"]
                rebalance = (policy.rebalance and getattr(observation, "rebalance", False)
                             and getattr(observation, "eligible", True)
                             and eligible.get((row.symbol, row.open_time.date()), False)
                             and observation.side != position["trade"]["side"])
                if opposite or rebalance:
                    reason = "signal"
                    replacements.add(row.symbol)
            if reason:
                trade = position["trade"]
                mark = mark_rows[row.symbol, row.open_time]
                liquidation_exit(side=trade["side"], entry_price=trade["entry_price"], stake=trade["stake"],
                                 cumulative_funding=position["funding"], mark_open=mark.open,
                                 mark_high=mark.open, mark_low=mark.open, tiers=maintenance_tiers(metadata, row.open_time), settings=settings)
                close_position(row.symbol, row.open_time, row.open, reason)
                exited.add(row.symbol)
        requested = []
        for row in rows:
            symbol = row.symbol
            position = positions.get(symbol)
            observation = entries.get((symbol, row.open_time))
            side = observation.side if observation else 0
            if (observation is not None and observation.side == 0
                    and getattr(observation, "eligible", True) and symbol not in exited):
                edge_ready[symbol] = True
            if policy.trigger == "edge" and side:
                side = side if edge_ready[symbol] else 0
                edge_ready[symbol] = False
            if policy.rebalance and not getattr(observation, "rebalance", False):
                side = 0
            if row.open_time < cooldown_until.get(symbol, row.open_time):
                side = 0
            if not position and (symbol not in exited or symbol in replacements) and side:
                if not eligible.get((symbol, row.open_time.date()), False) or not getattr(observation, "eligible", True):
                    skipped.append({"symbol": symbol, "time": row.open_time, "reason": "ineligible"})
                    continue
                requested.append((row, observation, side))
        stakes = {}
        if requested:
            target = settings.concurrent_notional_budget / decision_counts.get(opened, counts[opened.date()])
            open_stake = sum(item["trade"]["stake"] for item in positions.values())
            for row, _, _ in sorted(requested, key=lambda entry: _fill_rank(opened, entry[0].symbol)):
                available = max(0., settings.concurrent_notional_budget - open_stake)
                if available >= target * settings.minimum_entry_fraction - 1e-12:
                    stakes[row.symbol] = min(target, available)
                    open_stake += stakes[row.symbol]
        for row, observation, side in requested:
            symbol = row.symbol
            if symbol not in stakes:
                skipped.append({"symbol": symbol, "time": row.open_time, "reason": "insufficient_budget"})
                continue
            context = _entry_context(policy, observation, row, side)
            trade = {"id": str(len(trades)), "symbol": symbol, "side": side, "stake": stakes[symbol],
                     "entry_time": row.open_time, "entry_price": row.open}
            trades.append(trade)
            legs.append({"trade_id": trade["id"], "kind": "entry", "time": row.open_time, "notional": trade["stake"]})
            positions[symbol] = {"trade": trade, "price": row.open, "funding": 0., "context": context}
            edge_ready[symbol] = False
        for row in rows:
            symbol = row.symbol
            position = positions.get(symbol)
            if position:
                trade = position["trade"]
                intrabar_funding = settlements.between(symbol, row.open_time, row.close_time)
                minimum_funding = position["funding"]
                for settlement in intrabar_funding:
                    amount = -trade["side"] * trade["stake"] / trade["entry_price"] * settlement.mark_price * settlement.rate
                    pieces[trade["id"], settlement.settlement_time.date()][1] += amount
                    position["funding"] += amount
                    minimum_funding = min(minimum_funding, position["funding"])
                mark = mark_rows[symbol, row.open_time]
                if any(row.open_time < pd.Timestamp(tier["effective_at"]) < row.close_time
                       for tier in metadata["maintenance_margin_tiers"] if tier.get("effective_at")):
                    raise ValueError("Ambiguous intrabar maintenance tier change")
                active_tiers = maintenance_tiers(metadata, row.open_time)
                trigger = liquidation_exit(side=trade["side"], entry_price=trade["entry_price"], stake=trade["stake"],
                                           cumulative_funding=minimum_funding, mark_open=mark.open,
                                           mark_high=mark.high, mark_low=mark.low, tiers=active_tiers, settings=settings)
                if trigger is not None:
                    if intrabar_funding:
                        raise ValueError("Ambiguous intrabar funding and liquidation order")
                    exit_time = row.close_time - pd.Timedelta(microseconds=1)
                    close_position(symbol, exit_time, trigger, "liquidation")
                    quantity = trade["side"] * trade["stake"] / trade["entry_price"]
                    kept_margin = trade["stake"] + quantity * (trigger - trade["entry_price"]) + position["funding"]
                    pieces[trade["id"], exit_time.date()][0] -= kept_margin
                    continue
                day = (row.close_time - pd.Timedelta(nanoseconds=1)).date()
                pieces[trade["id"], day][0] += trade["side"] * trade["stake"] * (row.close - position["price"]) / trade["entry_price"]
                position["price"] = row.close
                if (symbol, row.open_time) not in lifecycle_keys:
                    context = position["context"]
                    position["context"] = replace(context, bars_held=context.bars_held + 1,
                                                  running_high=max(context.running_high, row.high),
                                                  running_low=min(context.running_low, row.low))
                if row.close_time in (start_time, end_time):
                    marks.append({"trade_id": trade["id"], "time": row.close_time, "price": row.close})
    trades = [trade for trade in trades if trade.get("exit_time", end_time) >= start_time]
    trade_ids = {trade["id"] for trade in trades}
    legs = [leg for leg in legs if start_time <= leg["time"] < end_time]
    marks = [mark for mark in marks if mark["trade_id"] in trade_ids]
    daily = [{"trade_id": trade_id, "day": day, "gross_pnl": gross, "funding_pnl": fund}
             for (trade_id, day), (gross, fund) in sorted(pieces.items()) if start_time.date() <= day < end_time.date()]
    return RunResult(start=start_time.date(), end=end_time.date(), trades=trades, daily_pnl=daily,
                     cost_legs=legs, boundary_marks=marks, flags=flags,
                     skipped_entries=[row for row in skipped if start_time <= row["time"] < end_time],
                     eligible_coin_counts=[counts.get(start_time.date() + timedelta(days=i), 0)
                                           for i in range((end_time - start_time).days)])


def _liquidation_price(trade, tiers, collateral, exit_fee=0.):
    quantity = trade["stake"] / trade["entry_price"]
    lower_cap = 0.
    for tier in tiers:
        trigger = (quantity * trade["entry_price"] - trade["side"] * (collateral + tier["cumulative_amount"])) / (quantity * (1 - trade["side"] * (tier["rate"] + exit_fee)))
        cap = tier["notional_cap"]
        if trigger <= 0 or lower_cap <= quantity * trigger and (cap is None or quantity * trigger <= cap):
            return trigger
        lower_cap = cap
    raise ValueError("Maintenance tiers do not bound the liquidation price")


def liquidation_exit(*, side, entry_price, stake, cumulative_funding, mark_open, mark_high, mark_low, tiers, settings: ProtocolSettings,
                     depleted_collateral_liquidates=False):
    """Tier caps and cumulative amounts use the same normalized notional units as stake.

    A bar crossing only the trigger of the collateral that stress fees and paid funding leave raises, since that exit
    hangs on margin bookkeeping the engine does not model. With depleted_collateral_liquidates it exits there instead,
    as funding comes out of isolated margin.
    """
    trade = {"side": side, "entry_price": entry_price, "stake": stake}
    trigger = _liquidation_price(trade, tiers, stake)
    crossed = mark_high >= trigger if side == -1 else trigger > 0 and mark_low <= trigger
    gapped = mark_open >= trigger if side == -1 else trigger > 0 and mark_open <= trigger
    if gapped:
        raise ValueError("Mark gap through liquidation trigger")
    depleted = stake * (1 - settings.stress_fee_per_side) + min(0., cumulative_funding)
    sensitive = _liquidation_price(trade, tiers, depleted, exit_fee=settings.stress_fee_per_side)
    sensitive_crossed = mark_high >= sensitive if side == -1 else sensitive > 0 and mark_low <= sensitive
    if sensitive_crossed and not crossed:
        if not depleted_collateral_liquidates:
            raise ValueError("Unbounded collateral-sensitive liquidation")
        sensitive_gapped = mark_open >= sensitive if side == -1 else mark_open <= sensitive
        if sensitive_gapped:
            raise ValueError("Mark gap through liquidation trigger")
        return sensitive
    return trigger if crossed else None


def maintenance_tiers(metadata, time):
    tiers = metadata.get("maintenance_margin_tiers", ())
    applicable = [tier for tier in tiers if "effective_at" not in tier or pd.Timestamp(tier["effective_at"]) <= time]
    if not applicable:
        raise ValueError("Maintenance margin tiers are missing at this time")
    latest = max(pd.Timestamp(tier.get("effective_at", "1900-01-01T00:00Z")) for tier in applicable)
    return [tier for tier in applicable if pd.Timestamp(tier.get("effective_at", "1900-01-01T00:00Z")) == latest]


def strategy_marks(klines, marks):
    """Aggregate complete mark intervals to the strategy bars without filling gaps."""
    by_symbol = {}
    for symbol, frame in marks.sort_values("open_time").groupby("symbol"):
        rows = list(frame.itertuples())
        by_symbol[symbol] = ([row.open_time for row in rows], rows)
    combined = {}
    for bar in klines.itertuples():
        clocks, rows = by_symbol.get(bar.symbol, ([], []))
        selected = rows[bisect_left(clocks, bar.open_time):bisect_left(clocks, bar.close_time)]
        if not selected or selected[0].open_time != bar.open_time or selected[-1].close_time != bar.close_time:
            raise ValueError("Mark prices must completely cover every strategy bar")
        combined[bar.symbol, bar.open_time] = SimpleNamespace(
            open=selected[0].open, high=max(row.high for row in selected), low=min(row.low for row in selected))
    return combined


def validate_market(market: MarketData) -> dict:
    """Validate UTC observations, coverage and accounting inputs; return the marks of every execution bar."""
    klines, mark_prices, funding = market.klines, market.mark_prices, market.funding
    eligibility, metadata = market.eligibility, market.metadata
    if metadata.get('window_sha256') and metadata.get('delisting_fallback') != 'last_mark_with_flag':
        raise ValueError('Manifest-backed markets must declare the delisting fallback')
    price_tables = (klines, mark_prices) if market.lifecycle_bars is None else (klines, mark_prices, market.lifecycle_bars)
    if market.lifecycle_bars is not None:
        _validate_clocks(market.lifecycle_bars, ['open_time', 'close_time', 'available_at'])
        if market.lifecycle_bars.duplicated('symbol').any():
            raise ValueError('Each symbol has at most one final lifecycle segment')
        if len(market.lifecycle_bars) and not len(klines):
            raise ValueError('Lifecycle segments require prior complete strategy bars')
        for row in market.lifecycle_bars.itertuples():
            info = metadata['symbols'].get(row.symbol, {})
            stopped = pd.Timestamp(info.get('delisted_at'))
            previous = klines[klines.symbol == row.symbol]
            timeframe = klines.iloc[0].close_time - klines.iloc[0].open_time
            if (pd.isna(stopped) or row.close_time != stopped or row.open_time != stopped.floor(timeframe)
                    or not pd.Timedelta(0) < row.close_time - row.open_time < timeframe
                    or previous.empty or previous.close_time.max() != row.open_time):
                raise ValueError('Lifecycle segment must exactly cover the final partial contract interval')
    for table, clocks in ((klines, ["open_time", "close_time", "available_at"]),
                          (mark_prices, ["open_time", "close_time", "available_at"]),
                          (funding, ["settlement_time", "available_at"]),
                          (eligibility, ["day"])):
        _validate_clocks(table, clocks)
    for table, keys in ((klines, ["symbol", "open_time"]), (mark_prices, ["symbol", "open_time"]),
                        (funding, ["symbol", "settlement_time"]),
                        (eligibility, ["symbol", "day"])):
        if table.duplicated(keys).any():
            raise ValueError(f"Duplicate observations for {keys}")
    if (klines.close_time - klines.open_time).nunique() > 1:
        raise ValueError("Strategy bars must share one fixed timeframe")
    for table in price_tables:
        if not table.available_at.ge(table.close_time).all() or not table.close_time.gt(table.open_time).all():
            raise ValueError("Invalid bar interval or availability clock")
        if not table.close_time.le(table.open_time.dt.floor("D") + pd.Timedelta(days=1)).all():
            raise ValueError("Bars must stay within one UTC day for daily accounting")
        prices = table[["open", "high", "low", "close"]]
        if not np.isfinite(prices.to_numpy()).all() or not prices.gt(0).all().all() or not (
            table.high.ge(table[["open", "close"]].max(axis=1)).all() and
            table.low.le(table[["open", "close"]].min(axis=1)).all()
        ):
            raise ValueError("OHLC prices must be finite, positive and internally ordered")
        for symbol, rows in table.sort_values("open_time").groupby("symbol"):
            opened, closed = rows.open_time.tolist(), rows.close_time.tolist()
            if any(right != left for left, right in zip(closed[:-1], opened[1:])):
                raise ValueError(f"Bar gap or overlap: {symbol}")
    if len(klines):
        timeframe = klines.iloc[0].close_time - klines.iloc[0].open_time
        if not ((klines.open_time - klines.open_time.dt.normalize()) % timeframe).eq(pd.Timedelta(0)).all():
            raise ValueError("Strategy bars must align to the UTC timeframe grid")
    for symbol, info in metadata["symbols"].items():
        if info.get("delisted_at"):
            stopped = pd.Timestamp(info["delisted_at"])
            rows = klines[klines.symbol == symbol]
            if (rows.open_time.lt(stopped) & rows.close_time.gt(stopped)).any():
                raise ValueError("A delisting cannot fall inside an unresolved price bar")
    if any(not isinstance(value, (bool, np.bool_)) for value in eligibility.eligible):
        raise ValueError("Eligibility must contain explicit boolean observations")
    if any(pd.Timestamp(day) != pd.Timestamp(day).normalize() for day in eligibility.day):
        raise ValueError("Eligibility days must be UTC midnight")
    if set(eligibility.loc[eligibility.eligible, "symbol"]) - set(klines.symbol):
        raise ValueError("Missing prices for an eligible symbol")
    observed_days = set(zip(eligibility.symbol, eligibility.day))
    if not set(zip(klines.symbol, klines.open_time.dt.floor("D"))).issubset(observed_days):
        raise ValueError("Eligibility must cover each traded symbol and UTC day")
    if len(funding) and (not np.isfinite(funding[["rate", "mark_price"]].to_numpy()).all() or
                         not funding.mark_price.gt(0).all() or
                         not funding.available_at.ge(funding.settlement_time).all()):
        raise ValueError("Funding requires finite values, positive marks and causal availability")
    if not metadata.get("maintenance_margin_tiers"):
        raise ValueError("Maintenance margin tiers are required")
    schedules = defaultdict(list)
    for tier in metadata["maintenance_margin_tiers"]:
        if 'units' in tier and tier['units'] != 'capital':
            raise ValueError('Execution maintenance tiers must use normalized capital units')
        rate = tier.get("rate")
        if isinstance(rate, (bool, np.bool_)) or not isinstance(rate, Real) or not np.isfinite(rate) or not 0 <= rate < 1:
            raise ValueError("Maintenance tier rate must be finite and between zero and one")
        cap, amount = tier.get("notional_cap"), tier.get("cumulative_amount")
        if cap is not None and (isinstance(cap, (bool, np.bool_)) or not isinstance(cap, Real) or not np.isfinite(cap) or cap <= 0):
            raise ValueError("Maintenance tier cap must be finite and positive or unbounded")
        if isinstance(amount, (bool, np.bool_)) or not isinstance(amount, Real) or not np.isfinite(amount) or amount < 0:
            raise ValueError("Maintenance cumulative amount must be finite and nonnegative")
        effective_at = pd.Timestamp(tier.get("effective_at", "1900-01-01T00:00Z"))
        if pd.isna(effective_at) or effective_at.tzinfo is None or effective_at.utcoffset() != timedelta(0):
            raise ValueError("Maintenance schedule effective times must be explicit UTC instants")
        schedules[effective_at].append(tier)
    for schedule in schedules.values():
        previous_cap, previous_rate, previous_amount = 0., 0., 0.
        for tier in schedule:
            cap, rate, amount = tier["notional_cap"], tier["rate"], tier["cumulative_amount"]
            if (previous_cap is None or cap is not None and cap <= previous_cap or rate < previous_rate or
                    not np.isclose(amount, previous_amount + previous_cap * (rate - previous_rate), rtol=1e-9, atol=1e-12)):
                raise ValueError("Maintenance schedule must have ordered caps, nondecreasing rates and continuous amounts")
            previous_cap, previous_rate, previous_amount = cap, rate, amount
    if not set(zip(klines.symbol, klines.open_time)).issubset(set(zip(mark_prices.symbol, mark_prices.open_time))):
        raise ValueError("Mark prices must cover every traded bar")
    marks = strategy_marks(klines, mark_prices)
    if market.lifecycle_bars is not None:
        marks.update(strategy_marks(market.lifecycle_bars, mark_prices))
    return marks


def _validate_clocks(table, clocks):
    for clock in clocks:
        values = table[clock]
        if isinstance(values.dtype, pd.DatetimeTZDtype):
            if values.isna().any():
                raise ValueError(f"{clock} must contain timezone-aware clocks")
            if values.dt.tz_localize(None).ne(values.dt.tz_convert("UTC").dt.tz_localize(None)).any():
                raise ValueError(f"{clock} must use UTC")
            continue
        if any(pd.isna(value) or pd.Timestamp(value).tzinfo is None for value in table[clock]):
            raise ValueError(f"{clock} must contain timezone-aware clocks")
        if any(pd.Timestamp(value).utcoffset() != timedelta(0) for value in table[clock]):
            raise ValueError(f"{clock} must use UTC")


def daily_returns_by_writes(result, fee_per_side):
    """Writes each daily piece and fill fee into the series one at a time."""
    if not math.isfinite(fee_per_side) or fee_per_side < 0:
        raise ValueError("The fee per side must be finite and nonnegative")
    days = pd.date_range(result.start, result.end, inclusive="left", tz="UTC", unit="ns")
    returns = pd.Series(0.0, index=days, name="return")
    for piece in result.daily_pnl:
        returns.at[pd.Timestamp(piece.day, tz="UTC")] += piece.gross_pnl + piece.funding_pnl
    for leg in result.cost_legs:
        returns.at[pd.Timestamp(leg.time).tz_convert("UTC").floor("D")] -= leg.notional * fee_per_side
    return returns
