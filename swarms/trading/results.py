import json
import math
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

PositiveAmount = Annotated[FiniteFloat, Field(gt=0)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Trade(Record):
    id: str
    symbol: str
    side: Literal[-1, 1]
    stake: PositiveAmount
    entry_time: AwareDatetime
    exit_time: AwareDatetime | None = None
    entry_price: PositiveAmount
    exit_price: PositiveAmount | None = None
    exit_reason: Literal["horizon", "signal", "stop", "take_profit", "trail", "delisting", "liquidation"] | None = None

    @field_validator("side", mode="before")
    @classmethod
    def validate_side(cls, value):
        if isinstance(value, bool):
            raise ValueError("Trade side must be -1 or 1")
        return value

    @model_validator(mode="after")
    def validate_exit(self):
        exit_fields = (self.exit_time, self.exit_price, self.exit_reason)
        if any(value is None for value in exit_fields) and any(value is not None for value in exit_fields):
            raise ValueError("Trade exit time, price and reason must be supplied together")
        if self.exit_time is not None and self.exit_time <= self.entry_time:
            raise ValueError("Trade exit must follow its entry")
        return self


class DailyPnl(Record):
    """Fixed-stake P&L; positive funding is a receipt."""

    trade_id: str
    day: date
    gross_pnl: FiniteFloat
    funding_pnl: FiniteFloat


class CostLeg(Record):
    trade_id: str
    kind: Literal["entry", "exit"]
    time: AwareDatetime
    notional: PositiveAmount


class PositionMark(Record):
    trade_id: str
    time: AwareDatetime
    price: PositiveAmount


class SkippedEntry(Record):
    symbol: str
    time: AwareDatetime
    reason: Literal["insufficient_budget", "ineligible"]


class CoinHalfYearTotal(Record):
    symbol: str
    half_year: str
    gross_pnl: FiniteFloat
    funding_pnl: FiniteFloat
    cost_notional: FiniteFloat


class RunResult(Record):
    """UTC [start, end) snapshot; boundary marks value positions without fictional fills.

    A liquidation's daily gross P&L also loses the isolated margin the exchange keeps, so instead of reconciling with
    the trade's prices, a liquidation opened inside the report loses exactly its stake before fees.
    """

    schema_version: Literal[1] = 1
    start: date
    end: date
    daily_pnl: tuple[DailyPnl, ...]
    cost_legs: tuple[CostLeg, ...]
    trades: tuple[Trade, ...]
    eligible_coin_counts: tuple[Annotated[int, Field(ge=0, strict=True)], ...]
    boundary_marks: tuple[PositionMark, ...] = ()
    skipped_entries: tuple[SkippedEntry, ...] = ()
    flags: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_accounting(self):
        if self.start >= self.end:
            raise ValueError("Run end must be after its start")
        if len(self.eligible_coin_counts) != (self.end - self.start).days:
            raise ValueError("Eligible coin counts must cover every run day")
        trades = {trade.id: trade for trade in self.trades}
        if len(trades) != len(self.trades):
            raise ValueError("Trade IDs must be unique")
        start_time = datetime.combine(self.start, time.min, timezone.utc)
        end_time = datetime.combine(self.end, time.min, timezone.utc)
        for entry in self.skipped_entries:
            if not start_time <= entry.time < end_time:
                raise ValueError("Skipped entries must fall inside the reporting period")
        for trade in self.trades:
            if trade.entry_time >= end_time:
                raise ValueError("Trade entry must precede the reporting period's end")
            if trade.exit_time is not None and not start_time <= trade.exit_time < end_time:
                raise ValueError("Closed trade exit must fall inside the reporting period")
        marks = {(mark.trade_id, mark.time): mark.price for mark in self.boundary_marks}
        expected_marks = {(trade.id, start_time) for trade in self.trades if trade.entry_time < start_time}
        expected_marks.update((trade.id, end_time) for trade in self.trades if trade.exit_time is None)
        if len(marks) != len(self.boundary_marks) or set(marks) != expected_marks:
            raise ValueError("Boundary marks must cover exactly the carry-in and open positions")
        gross_by_trade = defaultdict(float)
        funding_by_trade = defaultdict(float)
        piece_days = defaultdict(set)
        for piece in self.daily_pnl:
            if not self.start <= piece.day < self.end:
                raise ValueError("Daily P&L must fall inside the run")
            if piece.trade_id not in trades:
                raise ValueError("Daily P&L references an unknown trade")
            if piece.day in piece_days[piece.trade_id]:
                raise ValueError("Daily P&L must be unique per trade and day")
            piece_days[piece.trade_id].add(piece.day)
            gross_by_trade[piece.trade_id] += piece.gross_pnl
            funding_by_trade[piece.trade_id] += piece.funding_pnl
        for trade in self.trades:
            first_day = max(self.start, trade.entry_time.astimezone(timezone.utc).date())
            last_day = self.end - timedelta(days=1)
            if trade.exit_time is not None:
                last_day = trade.exit_time.astimezone(timezone.utc).date()
            expected_days = {first_day + timedelta(days=offset) for offset in range((last_day - first_day).days + 1)}
            if piece_days[trade.id] != expected_days:
                raise ValueError("Daily P&L must cover exactly the trade's active days")
            if trade.exit_reason == "liquidation":
                lost = gross_by_trade[trade.id] + funding_by_trade[trade.id]
                if trade.entry_time >= start_time and not math.isclose(lost, -trade.stake, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError("A liquidation must lose its whole stake before fees")
                continue
            start_price = trade.entry_price
            if trade.entry_time < start_time:
                start_price = marks[trade.id, start_time]
            end_price = trade.exit_price
            if end_price is None:
                end_price = marks[trade.id, end_time]
            gross = trade.side * trade.stake / trade.entry_price * (end_price - start_price)
            if not math.isclose(gross_by_trade[trade.id], gross, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("Daily gross P&L disagrees with trade prices")
        legs = {(leg.trade_id, leg.kind): leg for leg in self.cost_legs}
        if len(legs) != len(self.cost_legs):
            raise ValueError("Cost legs must be unique per fill")
        expected_legs = {(trade.id, "entry") for trade in self.trades if trade.entry_time >= start_time}
        expected_legs.update((trade.id, "exit") for trade in self.trades if trade.exit_time is not None)
        if set(legs) != expected_legs:
            raise ValueError("Cost legs must cover every trade fill")
        for trade in self.trades:
            if trade.entry_time >= start_time:
                if legs[trade.id, "entry"].time != trade.entry_time:
                    raise ValueError("Cost leg times must match trade fills")
                if not math.isclose(legs[trade.id, "entry"].notional, trade.stake, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError("Entry cost notional disagrees with trade stake")
            if trade.exit_time is not None:
                if legs[trade.id, "exit"].time != trade.exit_time:
                    raise ValueError("Cost leg times must match trade fills")
                exit_notional = trade.stake * trade.exit_price / trade.entry_price
                if not math.isclose(legs[trade.id, "exit"].notional, exit_notional, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError("Exit cost notional disagrees with trade quantity and price")
        return self

    @property
    def entry_days(self) -> tuple[date, ...]:
        return tuple(sorted({trade.entry_time.astimezone(timezone.utc).date() for trade in self.trades
                             if self.start <= trade.entry_time.astimezone(timezone.utc).date() < self.end}))

    @property
    def coins_per_entry_day(self) -> tuple[int, ...]:
        coins = defaultdict(set)
        for trade in self.trades:
            coins[trade.entry_time.astimezone(timezone.utc).date()].add(trade.symbol)
        return tuple(len(coins[day]) for day in self.entry_days)

    @property
    def coin_half_year_totals(self) -> tuple[CoinHalfYearTotal, ...]:
        symbols = {trade.id: trade.symbol for trade in self.trades}
        totals = defaultdict(lambda: {"gross_pnl": 0.0, "funding_pnl": 0.0, "cost_notional": 0.0})

        def key(trade_id, day):
            return symbols[trade_id], f"{day.year}-H{1 if day.month <= 6 else 2}"

        for piece in self.daily_pnl:
            row = totals[key(piece.trade_id, piece.day)]
            row["gross_pnl"] += piece.gross_pnl
            row["funding_pnl"] += piece.funding_pnl
        for leg in self.cost_legs:
            totals[key(leg.trade_id, leg.time.astimezone(timezone.utc).date())]["cost_notional"] += leg.notional
        return tuple(CoinHalfYearTotal(symbol=symbol, half_year=half_year, **totals[symbol, half_year])
                     for symbol, half_year in sorted(totals))

    def to_json(self) -> str:
        payload = self.model_dump(mode="json")
        payload["coin_half_year_totals"] = [row.model_dump() for row in self.coin_half_year_totals]
        payload["entry_days"] = [day.isoformat() for day in self.entry_days]
        payload["coins_per_entry_day"] = list(self.coins_per_entry_day)
        return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, serialized: str) -> "RunResult":
        payload = json.loads(serialized)
        if not isinstance(payload, dict) or "coin_half_year_totals" not in payload:
            raise ValueError("Serialized result must be an object with coin half-year totals")
        totals = payload.pop("coin_half_year_totals")
        entry_days = payload.pop("entry_days", None)
        coin_counts = payload.pop("coins_per_entry_day", None)
        result = cls.model_validate(payload)
        if totals != [row.model_dump() for row in result.coin_half_year_totals]:
            raise ValueError("Coin half-year totals disagree with the accounting")
        if entry_days != [day.isoformat() for day in result.entry_days] or coin_counts != list(result.coins_per_entry_day):
            raise ValueError("Entry diagnostics disagree with the accounting")
        return result

    def daily_returns(self, fee_per_side: float) -> pd.Series:
        return self.daily_returns_at(fee_per_side)[0]

    def daily_returns_at(self, *fees_per_side: float) -> tuple[pd.Series, ...]:
        """The daily return series at each fee per side, summing the run's pieces once.

        Each day adds its pieces and then subtracts its fill fees one at a time, in record order.
        """
        if any(not math.isfinite(fee) or fee < 0 for fee in fees_per_side):
            raise ValueError("The fee per side must be finite and nonnegative")
        days = pd.date_range(self.start, self.end, inclusive="left", tz="UTC", unit="ns")
        first = self.start.toordinal()
        gains = np.zeros(len(days))
        np.add.at(gains, np.fromiter((piece.day.toordinal() - first for piece in self.daily_pnl), dtype=np.int64,
                                     count=len(self.daily_pnl)),
                  np.fromiter((piece.gross_pnl + piece.funding_pnl for piece in self.daily_pnl), dtype=float, count=len(self.daily_pnl)))
        fill_days = np.fromiter((leg.time.astimezone(timezone.utc).date().toordinal() - first for leg in self.cost_legs),
                                dtype=np.int64, count=len(self.cost_legs))
        notionals = np.fromiter((leg.notional for leg in self.cost_legs), dtype=float, count=len(self.cost_legs))
        series = []
        for fee in fees_per_side:
            returns = gains.copy()
            np.subtract.at(returns, fill_days, notionals * fee)
            series.append(pd.Series(returns, index=days, name="return"))
        return tuple(series)
