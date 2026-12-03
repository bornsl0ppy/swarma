from swarms.trading.protocol_settings import ProtocolSettings

from bisect import bisect_right
from collections import defaultdict, namedtuple
from dataclasses import dataclass, replace
from datetime import date, timedelta
from functools import cached_property
from hashlib import sha256
from keyword import iskeyword
from numbers import Real

import numpy as np
import pandas as pd

from swarms.trading.results import RunResult

DAY = 86_400_000_000_000
_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
_EXIT_PRIORITY = ("stop", "take_profit", "trail", "signal", "horizon")
_DECISION_BAR_LATE, _DECISION_BAR_MISSING = 1, 2


@dataclass(frozen=True)
class MarketData:
    """Market tables for execution, read as immutable: the first run or reference computation validates and indexes
    them once per instance."""

    klines: pd.DataFrame
    mark_prices: pd.DataFrame
    funding: pd.DataFrame
    eligibility: pd.DataFrame
    metadata: dict
    lifecycle_bars: pd.DataFrame | None = None

    @cached_property
    def index(self) -> "MarketIndex":
        return MarketIndex(self)

    def of_symbol(self, symbol) -> "MarketData":
        """The market of one coin, so a single-coin run stakes the whole unit budget on it."""
        def narrowed(frame):
            return None if frame is None else frame[frame.symbol == symbol].reset_index(drop=True)

        return replace(self, klines=narrowed(self.klines), mark_prices=narrowed(self.mark_prices),
                       funding=narrowed(self.funding), eligibility=narrowed(self.eligibility),
                       lifecycle_bars=narrowed(self.lifecycle_bars))


@dataclass(frozen=True)
class ExitRule:
    kind: str
    bars: int | None = None
    multiplier: float = 1.
    unit: str = "fraction"
    column: str | None = None
    trail_kind: str = "chandelier"

    def __post_init__(self):
        if self.kind not in ("horizon", "signal", "stop", "take_profit", "trail"):
            raise ValueError("Unknown exit kind")
        if self.kind == "horizon":
            if isinstance(self.bars, bool) or not isinstance(self.bars, int) or self.bars < 1:
                raise ValueError("The horizon must be a positive integer bar count")
        elif self.bars is not None:
            raise ValueError("Only a horizon exit takes a bar count")
        if isinstance(self.multiplier, (bool, np.bool_)) or not isinstance(self.multiplier, Real) or not np.isfinite(self.multiplier) or self.multiplier <= 0:
            raise ValueError("Exit multiplier must be finite and positive")
        if self.unit not in ("fraction", "sigma", "atr") or self.trail_kind not in ("chandelier", "donchian"):
            raise ValueError("Unknown exit unit or trail kind")
        if self.column is not None and (not isinstance(self.column, str) or not self.column.isidentifier()
                                        or self.column.startswith("_") or iskeyword(self.column)):
            raise ValueError("Exit column must be a named decision input")


@dataclass(frozen=True)
class ExecutionPolicy:
    exits: tuple[ExitRule, ...]
    trigger: str = "level"
    cooldown_bars: int = 0
    opposite: str = "ignore"
    rebalance: bool = False

    def __post_init__(self):
        if not isinstance(self.exits, tuple) or any(not isinstance(rule, ExitRule) for rule in self.exits):
            raise ValueError("Exits must be an immutable tuple of exit rules")
        if len({rule.kind for rule in self.exits}) != len(self.exits):
            raise ValueError("An execution policy cannot have duplicate exit kinds")
        if self.trigger not in ("level", "edge") or self.opposite not in ("ignore", "flip"):
            raise ValueError("Unknown entry trigger or opposite-signal behavior")
        if isinstance(self.cooldown_bars, bool) or not isinstance(self.cooldown_bars, int) or self.cooldown_bars < 0:
            raise ValueError("Cooldown must be a nonnegative integer bar count")
        if not isinstance(self.rebalance, bool):
            raise ValueError("Rebalance must be boolean")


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


def _entry_context(policy, observation, entry_time, entry_price, side):
    snapshots = {rule.unit: _number(observation, rule.unit) for rule in policy.exits
                 if rule.kind in ("stop", "take_profit") and rule.unit != "fraction"}
    return TradeContext(entry_time, entry_price, side, **snapshots)


def _exit_decision(rules, context, close, observation):
    """The first exit due among rules, which come in exit priority order."""
    for rule in rules:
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


def _fill_rank(opened, symbol):
    """Same-bar entries take the budget in this order: reproducible, and neutral across symbols, unlike sorting by name."""
    return sha256(f"{opened.isoformat()} {symbol}".encode()).digest()


def nanoseconds(values) -> np.ndarray:
    """UTC instants as int64 nanoseconds since the epoch."""
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8


def timestamp(nanoseconds_since_epoch) -> pd.Timestamp:
    return pd.Timestamp(nanoseconds_since_epoch, tz="UTC")


def utc_date(day_number) -> date:
    """The UTC date of a day number, nanoseconds // DAY."""
    return date.fromordinal(_EPOCH_ORDINAL + day_number)


class _Sorted:
    """Rows sorted by symbol code and then clock, searchable by (code, time) pairs."""

    def __init__(self, codes, times):
        self.order = np.lexsort((times, codes))
        self.codes, self.times = codes[self.order], times[self.order]
        self._clock = np.unique(self.times)
        self._width = len(self._clock) + 1
        self._keys = self.codes * self._width + np.searchsorted(self._clock, self.times)

    def search(self, codes, times, side="left"):
        """Each pair's first row of a later code, or of its code at a later time; side "left" counts its own time as later."""
        return np.searchsorted(self._keys, np.asarray(codes, dtype=np.int64) * self._width + np.searchsorted(self._clock, times, side))

    def matches(self, positions, codes, times):
        if not len(self.times):
            return np.zeros(len(positions), dtype=bool)
        clipped = np.minimum(positions, len(self.times) - 1)
        return (positions < len(self.times)) & (self.codes[clipped] == codes) & (self.times[clipped] == times)


class _TierSchedule:
    """maintenance_tiers at any time, evaluated once per span between the effective times where the applicable tiers change."""

    def __init__(self, metadata):
        tiers = metadata.get("maintenance_margin_tiers", ())
        self._changes = sorted({pd.Timestamp(tier["effective_at"]).value for tier in tiers if "effective_at" in tier})
        self._spans = []
        for time in [self._changes[0] - 1 if self._changes else 0, *self._changes]:
            try:
                self._spans.append(maintenance_tiers(metadata, timestamp(time)))
            except ValueError:
                self._spans.append(None)
        self._effective = sorted(pd.Timestamp(tier["effective_at"]).value for tier in tiers if tier.get("effective_at"))

    def at(self, time):
        tiers = self._spans[bisect_right(self._changes, time)]
        if tiers is None:
            raise ValueError("Maintenance margin tiers are missing at this time")
        return tiers

    def changes_inside(self, opened, closed):
        position = bisect_right(self._effective, opened)
        return position < len(self._effective) and self._effective[position] < closed

    def during(self, opened, closed):
        """The tiers in force at the open, then those after each change strictly inside the bar."""
        return [self.at(opened), *(self.at(change) for change in self._changes if opened < change < closed)]


class MarketIndex:
    """A validated market laid out for replay as integer clocks and column arrays.

    Execution bars, the klines and then any lifecycle tails, come in replay order: by open time, then symbol. Each
    carries its strategy-bar marks, its funding settlement at the open, the range of settlements strictly inside it,
    its symbol's eligibility on its UTC day and whether the kline closing at its open was published by then. Clocks
    are UTC nanoseconds and symbols are codes into the sorted `symbols`.
    """

    def __init__(self, market: MarketData):
        _check_market(market)
        klines, lifecycle = market.klines, market.lifecycle_bars
        tables = [klines] if lifecycle is None else [klines, lifecycle]
        self.symbols = sorted(set().union(*(table.symbol.unique() for table in tables)))
        self._symbol_index = pd.Index(self.symbols)
        code = np.concatenate([self.codes(table.symbol) for table in tables])
        opened = np.concatenate([nanoseconds(table.open_time) for table in tables])
        closed = np.concatenate([nanoseconds(table.close_time) for table in tables])
        by_symbol = np.lexsort((opened, code))
        mark_open, mark_high, mark_low = self._index_marks(market, code[by_symbol], opened[by_symbol], closed[by_symbol],
                                                           (np.arange(len(code)) < len(klines))[by_symbol])
        starts = np.searchsorted(code[by_symbol], np.arange(len(self.symbols)))
        self.first_open = opened[by_symbol][starts]
        self.last_close = np.maximum.reduceat(closed[by_symbol], starts) if len(starts) else starts
        replay = np.lexsort((code, opened))
        self.code, self.opened, self.closed = code[replay].astype(np.int32), opened[replay], closed[replay]
        self.available = np.concatenate([nanoseconds(table.available_at) for table in tables])[replay]
        self.open, self.high, self.low, self.close = (
            np.concatenate([table[column].to_numpy(dtype=float) for table in tables])[replay]
            for column in ("open", "high", "low", "close"))
        self.lifecycle = (np.arange(len(code)) >= len(klines))[replay]
        unsorted = np.empty(len(code), dtype=np.int64)
        unsorted[by_symbol] = np.arange(len(code))
        self.mark_open, self.mark_high, self.mark_low = (values[unsorted][replay] for values in (mark_open, mark_high, mark_low))
        self._row_clock = np.unique(self.opened)
        self._row_keys = np.searchsorted(self._row_clock, self.opened) * len(self.symbols) + self.code
        self.duration = None if not len(klines) else (klines.close_time.iloc[0] - klines.open_time.iloc[0]).value
        self._index_funding(market.funding)
        self._index_eligibility(market.eligibility)
        self._index_publication()
        self._index_steps(market)
        self.tiers = _TierSchedule(market.metadata)

    def codes(self, symbols) -> np.ndarray:
        """Symbol codes, -1 for symbols without execution bars."""
        return self._symbol_index.get_indexer(symbols)

    def _index_marks(self, market, code, opened, closed, kline):
        """Aggregate complete mark intervals to the bars, given in symbol order, without filling gaps.

        Also keeps each delisted contract's last mark close at or before its stop, the flagged settlement fallback.
        """
        prices = market.mark_prices
        mark_codes = self.codes(prices.symbol)
        kept = mark_codes >= 0
        marks = _Sorted(mark_codes[kept], nanoseconds(prices.open_time)[kept])
        mark_closed = nanoseconds(prices.close_time)[kept][marks.order]
        values = {column: prices[column].to_numpy(dtype=float)[kept][marks.order] for column in ("open", "high", "low", "close")}
        first = marks.search(code, opened)
        stop = marks.search(code, closed)
        starts_bar = marks.matches(first, code, opened)
        if not starts_bar[kline].all():
            raise ValueError("Mark prices must cover every traded bar")
        complete = starts_bar & (stop > first)
        if len(mark_closed):
            complete &= mark_closed[np.clip(stop - 1, 0, len(mark_closed) - 1)] == closed
        if not complete.all():
            raise ValueError("Mark prices must completely cover every strategy bar")
        self.fallback_marks = {}
        for symbol, info in market.metadata["symbols"].items():
            if info.get("delisted_at") and symbol in self._symbol_index:
                symbol_code = self._symbol_index.get_loc(symbol)
                symbol_first, symbol_stop = np.searchsorted(marks.codes, [symbol_code, symbol_code + 1])
                last = symbol_first + np.searchsorted(mark_closed[symbol_first:symbol_stop], pd.Timestamp(info["delisted_at"]).value,
                                                      "right") - 1
                self.fallback_marks[symbol] = values["close"].item(last) if last >= symbol_first else None
        if not len(code):
            return np.empty(0), np.empty(0), np.empty(0)
        bounds = np.empty(2 * len(code), dtype=np.int64)
        bounds[0::2], bounds[1::2] = first, stop
        high = np.maximum.reduceat(np.append(values["high"], -np.inf), bounds)[0::2]
        low = np.minimum.reduceat(np.append(values["low"], np.inf), bounds)[0::2]
        return values["open"][first], high, low

    def _index_funding(self, funding):
        funding_codes = self.codes(funding.symbol)
        kept = funding_codes >= 0
        settlements = _Sorted(funding_codes[kept], nanoseconds(funding.settlement_time)[kept])
        self._settlements = settlements
        self.funding_time = settlements.times
        self.funding_mark, self.funding_rate = (funding[column].to_numpy(dtype=float)[kept][settlements.order] if len(funding)
                                                else np.empty(0) for column in ("mark_price", "rate"))
        at_open = settlements.search(self.code, self.opened)
        self.funding_at = np.where(settlements.matches(at_open, self.code, self.opened), at_open, -1).astype(np.int32)
        self.funding_from = settlements.search(self.code, self.opened, "right").astype(np.int32)
        self.funding_to = settlements.search(self.code, self.closed).astype(np.int32)

    def _index_eligibility(self, eligibility):
        eligibility_codes = self.codes(eligibility.symbol)
        kept = eligibility_codes >= 0
        self._eligibility = _Sorted(eligibility_codes[kept], nanoseconds(eligibility.day)[kept] // DAY)
        self._eligible = eligibility.eligible.to_numpy(dtype=bool)[kept][self._eligibility.order]
        self.eligible_day = self.day_eligible(self.code, self.opened // DAY)
        counts = eligibility.groupby("day").eligible.sum()
        self.day_counts = {pd.Timestamp(day).date(): int(count) for day, count in counts.items()}

    def _index_publication(self):
        known = ~self.lifecycle & (self.available <= self.closed)
        self._known_times, self._known_counts = np.unique(self.closed[known], return_counts=True)
        previous = self.kline_closing(self.code, self.opened)
        late = self.available[np.maximum(previous, 0)] > self.opened if len(previous) else np.zeros(0, dtype=bool)
        self.decision_bar = np.where(previous < 0, _DECISION_BAR_MISSING, np.where(late, _DECISION_BAR_LATE, 0)).astype(np.int8)

    def _index_steps(self, market):
        delistings = defaultdict(list)
        for symbol, info in market.metadata["symbols"].items():
            if info.get("delisted_at"):
                delistings[pd.Timestamp(info["delisted_at"]).value].append((symbol, info))
        self.delistings = dict(delistings)
        times = np.union1d(self._row_clock, np.fromiter(delistings, dtype=np.int64, count=len(delistings)))
        self.steps = list(zip(times.tolist(), np.searchsorted(self.opened, times).tolist(),
                              np.searchsorted(self.opened, times, "right").tolist()))
        self.delisting_funding = {}
        for stopped, stopping in delistings.items():
            for symbol, _ in stopping:
                code = self.codes([symbol])
                if code[0] >= 0:
                    at = self._settlements.search(code, np.array([stopped]))
                    self.delisting_funding[symbol] = int(at[0]) if self._settlements.matches(at, code, np.array([stopped]))[0] else -1

    def row_at(self, codes, times) -> np.ndarray:
        """The execution bar of each symbol code opening at each time, -1 where none does."""
        if not len(self.opened):
            return np.full(len(codes), -1)
        rank = np.searchsorted(self._row_clock, times)
        clipped = np.minimum(rank, len(self._row_clock) - 1)
        keys = rank * len(self.symbols) + codes
        positions = np.minimum(np.searchsorted(self._row_keys, keys), len(self._row_keys) - 1)
        found = (rank < len(self._row_clock)) & (self._row_clock[clipped] == times) & (codes >= 0) & (self._row_keys[positions] == keys)
        return np.where(found, positions, -1)

    def kline_closing(self, codes, times) -> np.ndarray:
        """The kline of each symbol code closing at each time, -1 where none does."""
        if self.duration is None:
            return np.full(len(codes), -1)
        rows = self.row_at(codes, times - self.duration)
        return np.where((rows >= 0) & ~self.lifecycle[np.maximum(rows, 0)], rows, -1)

    def known_bars_closing(self, times) -> np.ndarray:
        """How many klines close at each time with their prices published by then."""
        positions = np.minimum(np.searchsorted(self._known_times, times), max(len(self._known_times) - 1, 0))
        if not len(self._known_times):
            return np.zeros(len(times), dtype=np.int64)
        return np.where(self._known_times[positions] == times, self._known_counts[positions], 0)

    def day_eligible(self, codes, days) -> np.ndarray:
        """Each symbol code's eligibility on each UTC day number, False where unobserved."""
        positions = self._eligibility.search(codes, days)
        found = self._eligibility.matches(positions, codes, days)
        if not len(self._eligible):
            return found
        return found & self._eligible[np.minimum(positions, len(self._eligible) - 1)]


class _Observations:
    """Signal rows read field by field exactly as DataFrame.itertuples yields them."""

    def __init__(self, signals):
        fields = namedtuple("Pandas", ["Index", *signals.columns], rename=True)._fields
        self._signals = signals
        self._positions = {field: position for position, field in enumerate(fields)}
        self._readers = {}

    def column(self, field):
        """The values itertuples reads for the field, None when its rows have no such field."""
        position = self._positions.get(field)
        if position is None:
            return None
        return self._signals.index if position == 0 else self._signals.iloc[:, position - 1]

    def value(self, row, field):
        reader = self._readers.get(field)
        if reader is None:
            values = self.column(field)
            if values is None:
                raise AttributeError(field)
            if isinstance(values.dtype, np.dtype) and values.dtype.kind not in "mM":
                reader = values.to_numpy().item
            else:
                array = values.array
                reader = lambda position: next(iter(array[position:position + 1]))  # noqa: E731
            self._readers[field] = reader
        return reader(row)


class _Observation:
    __slots__ = ("_observations", "_row")

    def __init__(self, observations, row):
        self._observations, self._row = observations, row

    def __getattr__(self, field):
        return self._observations.value(self._row, field)


def _booleans(values, size):
    """Which values are booleans, as _condition requires; none are when the field is absent."""
    if values is None:
        return np.zeros(size, dtype=bool)
    if isinstance(values.dtype, np.dtype) and values.dtype == np.bool_:
        return np.ones(size, dtype=bool)
    return np.fromiter((isinstance(value, (bool, np.bool_)) for value in values), dtype=bool, count=size)


def _truths(values):
    if isinstance(values.dtype, np.dtype) and values.dtype == np.bool_:
        return values.to_numpy()
    return np.fromiter((bool(value) for value in values), dtype=bool, count=len(values))


def run(market: MarketData, signals: pd.DataFrame, *, start, end, settings: ProtocolSettings, horizon: int | None = None,
        policy: ExecutionPolicy | None = None, stamp_price=None) -> RunResult:
    """Replay UTC bars; unresolved liquidation clocks label the bar's final microsecond.

    With `stamp_price`, a callable of a symbol and a bar's open time, the run fills at live timing: an exit or entry at
    a bar that opens on one of its symbol's funding settlements takes the price the callable gives for 60 seconds after
    the stamp, while its fill time stays the bar's open. Delisting and liquidation exits keep their own prices.
    """
    if horizon is not None and policy is not None:
        raise ValueError("Supply exactly one horizon or execution policy")
    if policy is None:
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("The horizon must be a positive integer bar count")
        policy = ExecutionPolicy((ExitRule("horizon", bars=horizon),))
    index = validate_market(market)
    _validate_clocks(signals, ["decision_time"])
    sides = signals.side
    if isinstance(sides.dtype, np.dtype) and sides.dtype.kind in "iuf":
        invalid_side = not np.isin(sides.to_numpy(), (-1, 0, 1)).all()
    else:
        invalid_side = any(isinstance(side, (bool, np.bool_)) or side not in (-1, 0, 1) for side in sides)
    if invalid_side:
        raise ValueError("Signal side must be -1, 0 or 1")
    if signals.duplicated(["symbol", "decision_time"]).any():
        raise ValueError("Duplicate signal observations")
    start_time, end_time = pd.to_datetime(start, utc=True).as_unit("ns"), pd.to_datetime(end, utc=True).as_unit("ns")
    bar_duration = market.klines.iloc[0].close_time - market.klines.iloc[0].open_time
    for code, symbol in enumerate(index.symbols):
        info = market.metadata["symbols"][symbol]
        listed = info.get("listed_at")
        required_start = max(start_time, pd.Timestamp(listed).ceil(bar_duration)) if listed else start_time
        if timestamp(index.first_open[code]) > required_start:
            raise ValueError(f"Prices do not cover the reporting period: {symbol}")
        delisted = info.get("delisted_at")
        required_end = min(end_time, pd.Timestamp(delisted)) if delisted else end_time
        if timestamp(index.last_close[code]) < required_end:
            raise ValueError(f"Prices do not cover the reporting period: {symbol}")
    observations = _Observations(signals)
    codes, decided = index.codes(signals.symbol), nanoseconds(signals.decision_time)
    decision_bars = index.kline_closing(codes, decided)
    available = np.append(index.available, np.iinfo(np.int64).max)[decision_bars] <= decided
    failed = ~available
    if policy.rebalance:
        failed |= ~_booleans(observations.column("rebalance"), len(signals))
    if failed.any():
        if not available[np.argmax(failed)]:
            raise ValueError("Signal decision bar is not available at the decision time")
        raise ValueError("Missing or invalid rebalance at the decision time")
    decision_counts = {}
    if "eligible" in signals or policy.rebalance:
        times, group = np.unique(decided, return_inverse=True)
        incomplete = np.bincount(group, minlength=len(times)) != index.known_bars_closing(times)
        invalid = np.zeros(len(times), dtype=bool)
        if "eligible" in signals:
            invalid = np.bincount(group[~_booleans(observations.column("eligible"), len(signals))], minlength=len(times)) > 0
        if (incomplete | invalid).any():
            if incomplete[np.argmax(incomplete | invalid)]:
                raise ValueError("Decision eligibility and rebalance snapshots must cover every available coin")
            raise ValueError("Missing or invalid eligible at the decision time")
        if "eligible" in signals:
            counted = _truths(observations.column("eligible")) & index.day_eligible(codes, decided // DAY)
            decision_counts = dict(zip(times.tolist(), np.bincount(group[counted], minlength=len(times)).tolist()))
    entries = index.row_at(codes, decided)
    matched = entries >= 0
    row_signal = np.full(len(index.opened), -1, dtype=np.int64)
    row_signal[entries[matched]] = np.flatnonzero(matched)
    side_values = observations.column("side").to_numpy()
    eligible_values = observations.column("eligible")
    row_side = np.append((side_values == 1).astype(np.int8) - (side_values == -1).astype(np.int8), 0)[row_signal]
    row_eligible = np.append(np.ones(len(signals), dtype=bool) if eligible_values is None else _truths(eligible_values), True)[row_signal]
    row_rebalance = np.append(_truths(observations.column("rebalance")) if policy.rebalance else np.zeros(len(signals), dtype=bool),
                              False)[row_signal]
    rules = sorted(policy.exits, key=lambda rule: _EXIT_PRIORITY.index(rule.kind))
    price_dependent_exit = any(rule.kind in ("stop", "take_profit", "trail") for rule in policy.exits)
    duration, cooldown = bar_duration.value, policy.cooldown_bars * bar_duration.value
    start_ns, end_ns = start_time.value, end_time.value
    positions, trades, legs, marks = {}, [], [], []
    cooldown_until = {}
    edge_ready = defaultdict(lambda: True)
    skipped, flags = [], []
    pieces = defaultdict(lambda: [0., 0.])

    def close_position(symbol, time, price, reason):
        position = positions.pop(symbol)
        trade = position["trade"]
        quantity = trade["stake"] / trade["entry_price"]
        stamp = timestamp(time)
        trade.update(exit_time=stamp, exit_price=price, exit_reason=reason)
        pieces[trade["id"], time // DAY][0] += trade["side"] * quantity * (price - position["price"])
        legs.append({"trade_id": trade["id"], "kind": "exit", "time": stamp, "notional": quantity * price})
        cooldown_until[symbol] = -(-time // duration) * duration + cooldown
        edge_ready[symbol] = False

    def liquidate(symbol, time, trigger):
        """Close at the trigger, where the exchange keeps the isolated margin left, so the trade's price and funding P&L
        come to minus its stake."""
        position = positions[symbol]
        trade = position["trade"]
        close_position(symbol, time, trigger, "liquidation")
        pieces[trade["id"], time // DAY][0] -= isolated_margin(
            stake=trade["stake"], quantity=trade["side"] * trade["stake"] / trade["entry_price"],
            entry_price=trade["entry_price"], price=trigger, funding=position["funding"])

    def charge(position, settlement, day):
        trade = position["trade"]
        amount = (-trade["side"] * trade["stake"] / trade["entry_price"] * index.funding_mark.item(settlement)
                  * index.funding_rate.item(settlement))
        pieces[trade["id"], day][1] += amount
        position["funding"] += amount

    def fill_price(row, symbol, stamp):
        if stamp_price is not None and index.funding_at.item(row) >= 0:
            return float(stamp_price(symbol, stamp))
        return index.open.item(row)

    for opened, first, last in index.steps:
        if opened >= end_ns:
            break
        day = opened // DAY
        stamp = timestamp(opened)
        names = [index.symbols[code] for code in index.code[first:last].tolist()]
        stopping = index.delistings.get(opened, ())
        if positions:
            for offset, settlement in enumerate(index.funding_at[first:last].tolist()):
                if settlement >= 0 and names[offset] in positions:
                    charge(positions[names[offset]], settlement, day)
            for symbol, _ in stopping:
                if symbol in positions and symbol not in names and index.delisting_funding.get(symbol, -1) >= 0:
                    charge(positions[symbol], index.delisting_funding[symbol], day)
        exited = set()
        replacements = set()
        for symbol, info in stopping:
            if symbol not in positions:
                continue
            price = info.get("settlement_price") if info.get("settlement_source") else None
            if price is None:
                price = index.fallback_marks.get(symbol)
                if price is None:
                    raise ValueError(f"Missing delisting settlement and fallback mark: {symbol}")
                flags.append(f"delisting_fallback:{symbol}")
            close_position(symbol, opened, price, "delisting")
            exited.add(symbol)
        for offset, symbol in enumerate(names):
            position = positions.get(symbol)
            if position is None:
                continue
            trade, mark_open = position["trade"], index.mark_open.item(first + offset)
            opening = liquidation_exit(side=trade["side"], entry_price=trade["entry_price"], stake=trade["stake"],
                                       cumulative_funding=position["funding"], mark_open=mark_open, mark_high=mark_open,
                                       mark_low=mark_open, tiers=index.tiers.at(opened), settings=settings)
            if opening is not None and opening[1] == "gap":
                # The mark opened past the trigger of the stake itself: liquidated in the gap, before this open's
                # exits, entries and funding inside the bar.
                flags.append(f"worst_case_liquidation:gap:{symbol}:{stamp.isoformat()}")
                liquidate(symbol, opened, mark_open)
                exited.add(symbol)
        held_through_gap = set()
        signal_rows = row_signal[first:last].tolist()
        if positions:
            for offset, symbol in enumerate(names):
                position = positions.get(symbol)
                if position is None:
                    continue
                row, signal = first + offset, signal_rows[offset]
                observation = None if signal < 0 else _Observation(observations, signal)
                if price_dependent_exit:
                    if index.decision_bar[row] == _DECISION_BAR_MISSING:
                        raise KeyError((symbol, stamp))
                    if index.decision_bar[row] == _DECISION_BAR_LATE:
                        raise ValueError("Exit decision bar is not available at the decision time")
                position["context"], reason = _exit_decision(rules, position["context"], position["price"], observation)
                if reason is None and observation is not None:
                    trade_side = position["trade"]["side"]
                    scheduled = not policy.rebalance or row_rebalance[row]
                    opposite = scheduled and policy.opposite == "flip" and row_side[row] == -trade_side
                    rebalance = (policy.rebalance and row_rebalance[row] and row_eligible[row] and index.eligible_day[row]
                                 and row_side[row] != trade_side)
                    if opposite or rebalance:
                        reason = "signal"
                        replacements.add(symbol)
                if reason:
                    trade = position["trade"]
                    mark_open = index.mark_open.item(row)
                    if liquidation_exit(side=trade["side"], entry_price=trade["entry_price"], stake=trade["stake"],
                                        cumulative_funding=position["funding"], mark_open=mark_open,
                                        mark_high=mark_open, mark_low=mark_open, tiers=index.tiers.at(opened),
                                        settings=settings):
                        # The open is past the trigger fees and paid funding leave, so the exit can't fill there:
                        # the position holds to the bar's liquidation.
                        held_through_gap.add(symbol)
                        replacements.discard(symbol)
                    else:
                        close_position(symbol, opened, fill_price(row, symbol, stamp), reason)
                        exited.add(symbol)
        requested = []
        for offset, signal in enumerate(signal_rows):
            if signal < 0:
                continue
            row, symbol = first + offset, names[offset]
            side = int(row_side[row])
            if side == 0 and row_eligible[row] and symbol not in exited:
                edge_ready[symbol] = True
            if policy.trigger == "edge" and side:
                side = side if edge_ready[symbol] else 0
                edge_ready[symbol] = False
            if policy.rebalance and not row_rebalance[row]:
                side = 0
            if opened < cooldown_until.get(symbol, opened):
                side = 0
            if symbol not in positions and (symbol not in exited or symbol in replacements) and side:
                if not index.eligible_day[row] or not row_eligible[row]:
                    skipped.append({"symbol": symbol, "time": stamp, "reason": "ineligible"})
                    continue
                requested.append((row, symbol, signal))
        stakes = {}
        if requested:
            target = settings.concurrent_notional_budget / decision_counts.get(opened, index.day_counts[utc_date(day)])
            open_stake = sum(item["trade"]["stake"] for item in positions.values())
            for _, symbol, _ in sorted(requested, key=lambda entry: _fill_rank(stamp, entry[1])):
                available_budget = max(0., settings.concurrent_notional_budget - open_stake)
                if available_budget >= target * settings.minimum_entry_fraction - 1e-12:
                    stakes[symbol] = min(target, available_budget)
                    open_stake += stakes[symbol]
        for row, symbol, signal in requested:
            if symbol not in stakes:
                skipped.append({"symbol": symbol, "time": stamp, "reason": "insufficient_budget"})
                continue
            observation = _Observation(observations, signal)
            side, price = observation.side, fill_price(row, symbol, stamp)
            context = _entry_context(policy, observation, stamp, price, side)
            trade = {"id": str(len(trades)), "symbol": symbol, "side": side, "stake": stakes[symbol],
                     "entry_time": stamp, "entry_price": price}
            trades.append(trade)
            legs.append({"trade_id": trade["id"], "kind": "entry", "time": stamp, "notional": trade["stake"]})
            positions[symbol] = {"trade": trade, "price": price, "funding": 0., "context": context}
            edge_ready[symbol] = False
        if not positions:
            continue
        for offset, symbol in enumerate(names):
            position = positions.get(symbol)
            if position is None:
                continue
            row = first + offset
            trade = position["trade"]
            inside = range(index.funding_from[row], index.funding_to[row])
            minimum_funding = position["funding"]
            for settlement in inside:
                charge(position, settlement, index.funding_time.item(settlement) // DAY)
                minimum_funding = min(minimum_funding, position["funding"])
            closed = index.closed.item(row)
            tier_sets = index.tiers.during(opened, closed)
            liquidations = [found for tiers in tier_sets if (found := liquidation_exit(
                side=trade["side"], entry_price=trade["entry_price"], stake=trade["stake"],
                cumulative_funding=minimum_funding, mark_open=index.mark_open.item(row),
                mark_high=index.mark_high.item(row), mark_low=index.mark_low.item(row), tiers=tiers,
                settings=settings))]
            if liquidations:
                price, worst_case = max(liquidations, key=lambda found: found[0])
                reasons = [*([worst_case] if worst_case else []), *(["tier_change"] if len(tier_sets) > 1 else []),
                           *(["funding_order"] if inside else [])]
                if symbol in held_through_gap and "depleted_gap" not in reasons:
                    reasons.insert(0, "depleted_gap")
                if reasons:
                    flags.append(f"worst_case_liquidation:{'+'.join(reasons)}:{symbol}:{stamp.isoformat()}")
                    # Every liquidation loses the stake, so the dearest exit it could have had, with the largest exit
                    # fee, is the worst: a short's at the bar's high, a long's at its most depleted trigger or the high.
                    if trade["side"] == -1:
                        price = index.mark_high.item(row)
                    else:
                        depleted = trade["stake"] * (1 - settings.stress_fee_per_side) + min(0., minimum_funding)
                        price = min(index.mark_high.item(row), max(
                            _liquidation_price(trade, tiers, depleted, exit_fee=settings.stress_fee_per_side)
                            for tiers in tier_sets))
                liquidate(symbol, closed - 1000, price)
                continue
            close = index.close.item(row)
            pieces[trade["id"], (closed - 1) // DAY][0] += trade["side"] * trade["stake"] * (close - position["price"]) / trade["entry_price"]
            position["price"] = close
            if not index.lifecycle[row]:
                context = position["context"]
                position["context"] = TradeContext(context.entry_time, context.entry_price, context.side, context.sigma,
                                                   context.atr, context.bars_held + 1,
                                                   max(context.running_high, index.high.item(row)),
                                                   min(context.running_low, index.low.item(row)), context.trailing_level)
            if closed in (start_ns, end_ns):
                marks.append({"trade_id": trade["id"], "time": timestamp(closed), "price": close})
    trades = [trade for trade in trades if trade.get("exit_time", end_time) >= start_time]
    trade_ids = {trade["id"] for trade in trades}
    legs = [leg for leg in legs if start_time <= leg["time"] < end_time]
    marks = [mark for mark in marks if mark["trade_id"] in trade_ids]
    first_day, end_day = start_ns // DAY, end_ns // DAY
    daily = [{"trade_id": trade_id, "day": utc_date(day), "gross_pnl": gross, "funding_pnl": fund}
             for (trade_id, day), (gross, fund) in sorted(pieces.items()) if first_day <= day < end_day]
    return RunResult(start=start_time.date(), end=end_time.date(), trades=trades, daily_pnl=daily,
                     cost_legs=legs, boundary_marks=marks, flags=flags,
                     skipped_entries=[row for row in skipped if start_time <= row["time"] < end_time],
                     eligible_coin_counts=[index.day_counts.get(start_time.date() + timedelta(days=i), 0)
                                           for i in range((end_time - start_time).days)])


def isolated_margin(*, stake, quantity, entry_price, price, funding) -> float:
    """The margin a 1x isolated position holds at a price: its stake plus its price P&L, quantity signed by side, and its
    funding since entry."""
    return stake + quantity * (price - entry_price) + funding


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


def liquidation_exit(*, side, entry_price, stake, cumulative_funding, mark_open, mark_high, mark_low, tiers, settings: ProtocolSettings):
    """The bar's liquidation as (exit price, worst case), or None. Tier caps and cumulative amounts use the same
    normalized notional units as stake.

    Three exits hang on what the bar's open, high and low can't show, so they take the worse outcome and name it: a bar
    crossing only the trigger of the collateral that stress fees and paid funding leave liquidates there
    ("depleted_collateral"), since funding comes out of isolated margin, and a bar opening past the trigger of the stake
    ("gap") or only past the depleted one ("depleted_gap") liquidates at its open.
    """
    trade = {"side": side, "entry_price": entry_price, "stake": stake}
    trigger = _liquidation_price(trade, tiers, stake)
    crossed = mark_high >= trigger if side == -1 else trigger > 0 and mark_low <= trigger
    gapped = mark_open >= trigger if side == -1 else trigger > 0 and mark_open <= trigger
    if gapped:
        return mark_open, "gap"
    depleted = stake * (1 - settings.stress_fee_per_side) + min(0., cumulative_funding)
    sensitive = _liquidation_price(trade, tiers, depleted, exit_fee=settings.stress_fee_per_side)
    sensitive_crossed = mark_high >= sensitive if side == -1 else sensitive > 0 and mark_low <= sensitive
    if sensitive_crossed and not crossed:
        sensitive_gapped = mark_open >= sensitive if side == -1 else mark_open <= sensitive
        return (mark_open, "depleted_gap") if sensitive_gapped else (sensitive, "depleted_collateral")
    return (trigger, None) if crossed else None


def maintenance_tiers(metadata, time):
    tiers = metadata.get("maintenance_margin_tiers", ())
    applicable = [tier for tier in tiers if "effective_at" not in tier or pd.Timestamp(tier["effective_at"]) <= time]
    if not applicable:
        raise ValueError("Maintenance margin tiers are missing at this time")
    latest = max(pd.Timestamp(tier.get("effective_at", "1900-01-01T00:00Z")) for tier in applicable)
    return [tier for tier in applicable if pd.Timestamp(tier.get("effective_at", "1900-01-01T00:00Z")) == latest]


def validate_market(market: MarketData) -> MarketIndex:
    """Validate UTC observations, coverage and accounting inputs once per market; return its replay index."""
    return market.index


def _check_market(market: MarketData):
    """Every check of validate_market before mark coverage, which the index checks as it aggregates the marks."""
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
        if len(market.lifecycle_bars):
            final_closes = klines.groupby('symbol').close_time.max()
            timeframe = klines.iloc[0].close_time - klines.iloc[0].open_time
        for row in market.lifecycle_bars.itertuples():
            info = metadata['symbols'].get(row.symbol, {})
            stopped = pd.Timestamp(info.get('delisted_at'))
            final_close = final_closes.get(row.symbol)
            if (pd.isna(stopped) or row.close_time != stopped or row.open_time != stopped.floor(timeframe)
                    or not pd.Timedelta(0) < row.close_time - row.open_time < timeframe
                    or final_close is None or final_close != row.open_time):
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
        _check_contiguous(table)
    if len(klines):
        timeframe = klines.iloc[0].close_time - klines.iloc[0].open_time
        if not ((klines.open_time - klines.open_time.dt.normalize()) % timeframe).eq(pd.Timedelta(0)).all():
            raise ValueError("Strategy bars must align to the UTC timeframe grid")
    delisted = [(symbol, info) for symbol, info in metadata["symbols"].items() if info.get("delisted_at")]
    if delisted:
        rows_by_symbol = klines.groupby("symbol").indices
        for symbol, info in delisted:
            stopped = pd.Timestamp(info["delisted_at"])
            rows = rows_by_symbol.get(symbol, np.empty(0, dtype=np.int64))
            if (klines.open_time.iloc[rows].lt(stopped) & klines.close_time.iloc[rows].gt(stopped)).any():
                raise ValueError("A delisting cannot fall inside an unresolved price bar")
    values = eligibility.eligible
    if not (isinstance(values.dtype, np.dtype) and values.dtype == np.bool_) and any(
            not isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError("Eligibility must contain explicit boolean observations")
    days = eligibility.day
    if isinstance(days.dtype, pd.DatetimeTZDtype):
        misaligned = not days.eq(days.dt.normalize()).all()
    else:
        misaligned = any(pd.Timestamp(day) != pd.Timestamp(day).normalize() for day in days)
    if misaligned:
        raise ValueError("Eligibility days must be UTC midnight")
    if set(eligibility.loc[eligibility.eligible, "symbol"].unique()) - set(klines.symbol.unique()):
        raise ValueError("Missing prices for an eligible symbol")
    observed = pd.Index(eligibility.symbol.unique())
    traded_codes = observed.get_indexer(klines.symbol)
    if (traded_codes < 0).any() or not np.isin(_day_keys(traded_codes, nanoseconds(klines.open_time) // DAY, len(observed)),
                                               _day_keys(observed.get_indexer(eligibility.symbol), nanoseconds(days) // DAY,
                                                         len(observed))).all():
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


def _day_keys(codes, days, width):
    return days * width + codes


def _check_contiguous(table):
    """Within each symbol, in symbol order, each bar opens where the previous one closed."""
    codes, symbols = pd.factorize(table.symbol, sort=True)
    kept = codes >= 0
    codes, opened, closed = codes[kept], nanoseconds(table.open_time)[kept], nanoseconds(table.close_time)[kept]
    order = np.lexsort((opened, codes))
    codes, opened, closed = codes[order], opened[order], closed[order]
    broken = np.flatnonzero((codes[1:] == codes[:-1]) & (closed[:-1] != opened[1:]))
    if len(broken):
        raise ValueError(f"Bar gap or overlap: {symbols[codes[broken[0] + 1]]}")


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
