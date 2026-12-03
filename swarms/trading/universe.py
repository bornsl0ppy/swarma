from datetime import datetime, timedelta
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SymbolRecord(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    symbol: str = Field(min_length=1)
    instrument_id: str = Field(min_length=1)
    base_asset: str = Field(min_length=1)
    quote_asset: str = Field(min_length=1)
    margin_asset: str = Field(min_length=1)
    contract_type: str = Field(min_length=1)
    underlying_type: str = Field(min_length=1)
    listed_at: datetime
    delisted_at: datetime | None = None
    settlement_price: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    settlement_source: str | None = None
    multiplier: float = Field(default=1, gt=0, allow_inf_nan=False, strict=True)
    predecessor_instrument_id: str | None = None
    transition_kind: Literal['rename', 'redenomination'] | None = None
    transition_source: str | None = None
    archive_symbol: str | None = Field(default=None, min_length=1)
    final_archive_day: datetime | None = None

    @field_validator('listed_at', 'delisted_at', 'final_archive_day')
    @classmethod
    def utc_clock(cls, value):
        if value is not None and (value.tzinfo is None or value.utcoffset() != timedelta(0)):
            raise ValueError('Lifecycle timestamps must use explicit UTC')
        return value

    @model_validator(mode='after')
    def coherent_lifecycle(self):
        if self.delisted_at is not None and self.delisted_at <= self.listed_at:
            raise ValueError('Delisting must follow listing')
        if (self.settlement_price is None) != (self.settlement_source is None):
            raise ValueError('Verified settlement needs both its price and source')
        if self.settlement_price is not None and (self.delisted_at is None or not self.settlement_source.strip()):
            raise ValueError('Verified settlement needs a delisting time and source')
        transition = (self.predecessor_instrument_id, self.transition_kind, self.transition_source)
        if any(value is not None for value in transition) and not all(transition):
            raise ValueError('Transitions need a predecessor, kind and source')
        if self.archive_symbol == self.symbol:
            raise ValueError('An archive symbol names the directory of a relaunch whose own symbol differs')
        final = self.final_archive_day
        if final is not None and (final.time() != datetime.min.time() or self.delisted_at is None
                                  or self.delisted_at > final + timedelta(days=1)):
            raise ValueError('A final archive day is a UTC day by whose end the contract stopped trading')
        return self


def validate_symbol_map(symbol_map):
    """The contracts of a window. Contracts sharing an archive symbol follow each other: the first keeps the archive
    symbol as its own, so no later relaunch renames it, and each relaunch lists once its predecessor stopped and its
    archive moved to <SYMBOL>SETTLED, on the predecessor's final archive day."""
    records = tuple(item if isinstance(item, SymbolRecord) else SymbolRecord.model_validate(item) for item in symbol_map)
    if len({record.symbol for record in records}) != len(records) or len({record.instrument_id for record in records}) != len(records):
        raise ValueError('Symbols and instrument identities must be unique; a relaunch on a reused archive symbol takes '
                         'its own symbol and names the archive symbol')
    identities = {record.instrument_id: record for record in records}
    for record in records:
        if record.predecessor_instrument_id is not None:
            previous = identities.get(record.predecessor_instrument_id)
            if previous is None or previous.delisted_at is None or previous.delisted_at > record.listed_at:
                raise ValueError('A transition requires a recorded predecessor whose trading has stopped')
            if record.transition_kind == 'rename' and record.multiplier != previous.multiplier:
                raise ValueError('A rename cannot change the contract multiplier')
    directories = {}
    for record in sorted(records, key=lambda item: item.listed_at):
        directories.setdefault(record.archive_symbol or record.symbol, []).append(record)
    for directory, contracts in directories.items():
        if contracts[0].symbol != directory:
            raise ValueError(f'{directory}: the first contract on an archive symbol keeps it as its symbol')
        for earlier, later in zip(contracts, contracts[1:]):
            if earlier.final_archive_day is None or later.listed_at < max(earlier.final_archive_day, earlier.delisted_at):
                raise ValueError(f'{directory}: a relaunch on an archive symbol lists from its predecessor\'s final '
                                 'archive day, once the predecessor stopped')
    return records


def build_eligibility(klines, symbol_map, *, start, end, settings):
    records = validate_symbol_map(symbol_map)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    _utc_values([start, end], 'window')
    if start != start.normalize() or end != end.normalize() or start >= end:
        raise ValueError('Eligibility needs a positive UTC midnight window')
    for clock in ('open_time', 'close_time', 'available_at'):
        _utc_values(klines[clock], clock)
    if klines.duplicated(['symbol', 'open_time']).any():
        raise ValueError('Duplicate source bars')
    if set(klines.symbol) - {record.symbol for record in records}:
        raise ValueError('Source symbol is missing from the symbol map')
    if not ((klines.close_time - klines.open_time == pd.Timedelta(hours=1)).all()
            and klines.open_time.eq(klines.open_time.dt.floor('h')).all()
            and klines.available_at.ge(klines.close_time).all()):
        raise ValueError('Eligibility requires complete UTC hourly bars with causal availability')
    if np.isinf(klines.quote_volume).any() or klines.quote_volume.lt(0).any():
        raise ValueError('Quote volume must be finite and nonnegative, or unknown')
    days = pd.date_range(start, end, freq='D', inclusive='left')
    observations = []
    for record in records:
        bars = klines[klines.symbol == record.symbol].sort_values('open_time')
        daily = bars.groupby(bars.open_time.dt.floor('D')).agg(
            quote_volume=('quote_volume', 'sum'), count=('quote_volume', 'count'),
            available_at=('available_at', 'max'))
        daily = daily[daily['count'] == 24]
        for day in days:
            past = daily[(daily.index >= day - pd.Timedelta(days=settings.liquidity_lookback_days)) &
                         (daily.index < day) & (daily.available_at <= day)]
            age_days = (day - record.listed_at) / pd.Timedelta(days=1)
            median = past.quote_volume.median()
            eligible = (record.quote_asset == record.margin_asset == 'USDT' and record.contract_type == 'PERPETUAL'
                        and record.underlying_type == 'COIN' and (record.delisted_at is None or day < record.delisted_at)
                        and age_days >= settings.listing_age_days and len(past) == settings.liquidity_lookback_days
                        and median >= settings.min_daily_quote_volume)
            observations.append(dict(day=day, symbol=record.symbol, eligible=bool(eligible), age_days=age_days,
                                     median_daily_quote_volume=median, complete_days=len(past)))
    return pd.DataFrame(observations).sort_values(['day', 'symbol']).reset_index(drop=True)


def _utc_values(values, name):
    for value in values:
        stamp = pd.Timestamp(value)
        if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
            raise ValueError(f'{name} must use explicit UTC timestamps')


def attach_settlement_marks(funding, markbars):
    _utc_values(funding.settlement_time, 'settlement_time')
    _utc_values(markbars.open_time, 'open_time')
    if funding.duplicated(['symbol', 'settlement_time']).any() or markbars.duplicated(['symbol', 'open_time']).any():
        raise ValueError('Duplicate funding observations or mark bars')
    marks = markbars[['symbol', 'open_time', 'open']].rename(columns={'open_time': 'settlement_time', 'open': 'mark_price'})
    result = funding.merge(marks, on=['symbol', 'settlement_time'], how='left', validate='one_to_one')
    if not np.isfinite(result.mark_price).all() or not result.mark_price.gt(0).all():
        raise ValueError('Missing or invalid exact settlement mark')
    return result


def normalize_maintenance_tiers(tiers, *, currency_per_capital_unit):
    if (isinstance(currency_per_capital_unit, (bool, np.bool_)) or not isinstance(currency_per_capital_unit, Real)
            or not np.isfinite(currency_per_capital_unit) or currency_per_capital_unit <= 0):
        raise ValueError('The currency value per capital unit must be finite and positive')
    result = []
    for tier in tiers:
        if tier.get('units') != 'USDT':
            raise ValueError('Each source maintenance tier must declare USDT units')
        for key in ('notional_cap', 'rate', 'cumulative_amount'):
            value = tier.get(key)
            if key == 'notional_cap' and value is None:
                continue
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value)
                    or value < 0 or key == 'notional_cap' and value == 0 or key == 'rate' and value >= 1):
                raise ValueError(f'Invalid maintenance tier {key}')
        result.append({**tier, 'units': 'capital',
                       'notional_cap': None if tier['notional_cap'] is None else tier['notional_cap'] / currency_per_capital_unit,
                       'cumulative_amount': tier['cumulative_amount'] / currency_per_capital_unit})
    return result


def venue_preflight(required_inputs, coverage, *, venue, holdout_start, holdout_end, symbol_map, settings):
    if venue not in ('binance', 'hyperliquid') or not required_inputs:
        raise ValueError('Preflight needs a supported venue and the candidate required inputs')
    start, end = pd.Timestamp(holdout_start), pd.Timestamp(holdout_end)
    _utc_values([start, end], 'holdout')
    records = validate_symbol_map(symbol_map)
    if not records:
        raise ValueError('Preflight needs the venue listing lifecycle')
    spans = coverage.copy()
    for clock in ('start', 'end'):
        _utc_values(spans[clock], clock)
        spans[clock] = pd.to_datetime(spans[clock], utc=True)
    if not spans.end.gt(spans.start).all():
        raise ValueError('Coverage intervals must have positive duration')
    reasons = [] if start + pd.DateOffset(months=settings.holdout_months) == end else [
        f'Holdout must span {settings.holdout_months} calendar months']
    active_records = 0
    for record in sorted(records, key=lambda item: item.symbol):
        left = max(start, pd.Timestamp(record.listed_at))
        right = min(end, pd.Timestamp(record.delisted_at)) if record.delisted_at else end
        if right <= left:
            continue
        active_records += 1
        for input_name in sorted(set(required_inputs)):
            cursor = left
            for row in spans[(spans.symbol == record.symbol) & (spans.input == input_name)].sort_values('start').itertuples():
                if row.start > cursor:
                    break
                cursor = max(cursor, row.end)
            if cursor < right:
                reasons.append(f'{record.symbol}: incomplete {input_name} coverage')
    if not active_records:
        reasons.append('No contracts traded during the holdout')
    admitted = not reasons
    return dict(requested_venue=venue, admitted=admitted, selected_venue=venue if admitted else ('binance' if venue != 'binance' else None),
                fallback_requires_preflight=not admitted and venue != 'binance',
                holdout_start=start.isoformat(), holdout_end=end.isoformat(), required_inputs=sorted(set(required_inputs)),
                reasons=reasons)
