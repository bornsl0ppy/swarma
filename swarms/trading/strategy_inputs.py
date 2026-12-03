from swarms.trading.protocol_settings import ProtocolSettings

from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from numbers import Real

import numpy as np
import pandas as pd

from swarms.trading.execution import MarketData
from swarms.trading.causality import align_available


_PRICE_REDUCERS = {"open": "first", "high": "max", "low": "min", "close": "last",
                   "volume": "sum", "quote_volume": "sum", "trade_count": "sum",
                   "taker_buy_volume": "sum", "taker_buy_quote_volume": "sum"}
_METRIC_NAMES = {"open_interest": "open_interest", "top_trader_account_ratio": "top_account_ratio",
                 "top_trader_position_ratio": "top_position_ratio", "global_account_ratio": "global_account_ratio",
                 "taker_long_short_ratio": "taker_long_short_ratio"}


def _clocks(frame, fields):
    frame = frame.copy()
    for field in fields:
        if field not in frame or frame[field].isna().any() or pd.DatetimeIndex(frame[field]).tz is None:
            raise ValueError(f"{field} requires explicit timezone-aware timestamps")
        frame[field] = pd.to_datetime(frame[field], utc=True).astype("datetime64[ns, UTC]")
    if "available_at" in fields and (frame.available_at < frame[fields[-2]]).any():
        raise ValueError("Input publication cannot precede its observation")
    if frame.duplicated(["symbol", fields[0]]).any():
        raise ValueError("Input observations must be unique per symbol and observation time")
    return frame


def _epoch_hours(values):
    return values.astype("datetime64[ns, UTC]").astype("int64").astype(float).div(3.6e12).where(values.notna())


def _published(observations, observed_at):
    observations = observations.sort_values(["available_at", observed_at])
    latest = observations.groupby("symbol")[observed_at].cummax()
    return observations[observations[observed_at] >= latest].drop_duplicates(["symbol", "available_at"], keep="last")


def _known(observations, decisions, fields, observed_at, max_age):
    aligned = align_available(_published(observations, observed_at), decisions, [observed_at, *fields])
    age = aligned.decision_time - aligned[observed_at]
    aligned.loc[(age < pd.Timedelta(0)) | (age > pd.Timedelta(hours=max_age)), fields] = np.nan
    return aligned.rename(columns={"decision_time": "close_time"})


def hourly_metrics(metrics: pd.DataFrame, *, settings: ProtocolSettings) -> pd.DataFrame:
    """The metric observations a decision at a whole hour can see, with their own observation and publication times."""
    observations = _clocks(metrics, ("observed_at", "available_at"))
    floor = observations.observed_at + pd.Timedelta(seconds=settings.metrics_delay_seconds)
    observations["available_at"] = observations.available_at.where(observations.available_at >= floor, floor)
    published = _published(observations, "observed_at")
    hours = published.available_at.dt.ceil("h")
    sampled = published[~pd.DataFrame({"symbol": published.symbol, "hour": hours}).duplicated(keep="last")]
    return sampled.sort_values(["observed_at", "symbol"]).reset_index(drop=True)


def _funding_history(funding):
    publications = []
    for symbol, records in funding.groupby("symbol"):
        known = {}
        for published_at, arrivals in records.groupby("available_at", sort=True):
            for row in arrivals.to_dict("records"):
                known[row["settlement_time"]] = row
            known = {time: known[time] for time in sorted(known)[-9:]}
            ordered = [known[time] for time in sorted(known)]
            latest = ordered[-1].copy()
            latest["available_at"] = published_at
            for count in (3, 9):
                rates = [row["rate"] / row["interval_hours"] for row in ordered[-count:]]
                latest[f"funding_mean_{count}"] = np.mean(rates) if len(rates) == count and np.isfinite(rates).all() else np.nan
            publications.append(latest)
    return pd.DataFrame(publications)


def _weighted_premium(premium, inputs, clock, symbols, max_age):
    result = pd.DataFrame(np.nan, index=clock, columns=symbols)
    for symbol, records in premium.groupby("symbol"):
        if symbol not in symbols:
            continue
        records = {row.close_time: (row.close, row.available_at) for row in records.itertuples()}
        for time, settled, ending in zip(clock, inputs["settlement_time_hours"][symbol], inputs["next_funding_time_hours"][symbol]):
            if not np.isfinite(settled) or not np.isfinite(ending):
                continue
            start = pd.Timestamp(settled, unit="h", tz="UTC")
            elapsed = int((time - start) / pd.Timedelta(hours=1))
            if elapsed < 1:
                continue
            expected = [start + pd.Timedelta(hours=hour) for hour in range(1, elapsed + 1)]
            completed = [records.get(hour) for hour in expected]
            if (any(row is None or not np.isfinite(row[0]) or row[1] > time for row in completed)
                    or time - expected[-1] > pd.Timedelta(hours=max_age)):
                continue
            weights = np.arange(1, elapsed + 1)
            result.loc[time, symbol] = np.average([row[0] for row in completed], weights=weights)
    return result


def _resample_lifecycle(market, bars, duration, base_duration, columns, settings):
    execution_bars = bars
    if market.lifecycle_bars is not None and not market.lifecycle_bars.empty:
        tails = _clocks(market.lifecycle_bars, ("open_time", "close_time", "available_at"))
        if tails.symbol.duplicated().any() or not tails.available_at.ge(tails.close_time).all():
            raise ValueError("Lifecycle source segments must be unique and causally available")
        for row in tails.itertuples():
            stopped = pd.Timestamp(market.metadata.get("symbols", {}).get(row.symbol, {}).get("delisted_at"))
            if (pd.isna(stopped) or row.close_time != stopped or row.open_time != stopped.floor(base_duration)
                    or not pd.Timedelta(0) < row.close_time - row.open_time < base_duration):
                raise ValueError("Lifecycle source segment must exactly cover the final partial interval")
        floor = tails.close_time + pd.Timedelta(seconds=settings.bar_delay_seconds)
        tails["available_at"] = tails.available_at.where(tails.available_at >= floor, floor)
        execution_bars = pd.concat([bars, tails], ignore_index=True)
    result = []
    for symbol, info in market.metadata.get("symbols", {}).items():
        if not info.get("delisted_at"):
            continue
        stopped = pd.Timestamp(info["delisted_at"])
        opened = stopped.floor(duration)
        history = execution_bars[execution_bars.symbol.eq(symbol)].sort_values("open_time")
        if stopped == opened or history.empty or history.close_time.max() < stopped:
            continue
        segment = history[history.open_time.ge(opened) & history.close_time.le(stopped)]
        expected = pd.date_range(opened, stopped, freq=base_duration, inclusive="left")
        if (not pd.DatetimeIndex(segment.open_time).equals(expected) or segment.close_time.iloc[-1] != stopped
                or any(left != right for left, right in zip(segment.close_time.iloc[:-1], segment.open_time.iloc[1:]))):
            raise ValueError("Lifecycle source bars must completely cover the final interval")
        aggregated = segment.groupby("symbol").agg(columns | {"open_time": "min", "close_time": "max", "available_at": "max"})
        for field in columns:
            if not segment[field].notna().all():
                aggregated[field] = np.nan
        result.append(aggregated.reset_index())
    return pd.concat(result, ignore_index=True) if result else None


class StrategyInputs(Mapping):
    """Strategy source panels by name; each is built on first use and then kept."""

    def __init__(self, builders):
        self._builders = builders
        self._panels = {}

    def __getitem__(self, name):
        if name not in self._panels:
            self._panels.update(self._builders[name]())
        return self._panels[name]

    def __contains__(self, name):
        return name in self._builders

    def __iter__(self):
        return iter(self._builders)

    def __len__(self):
        return len(self._builders)


def prepare_inputs(market: MarketData, *, timeframe_hours: float, settings: ProtocolSettings,
                   premium: pd.DataFrame | None = None, metrics: pd.DataFrame | None = None):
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

    builders = {}

    def register(names, build):
        builders.update(dict.fromkeys(names, build))

    @cache
    def known():
        frame = resampled.copy()
        frame.loc[frame.available_at > frame.close_time, list(columns)] = np.nan
        return frame

    for column in columns:
        register([column], lambda column=column: {column: panel(known(), column)})
    returns = bars[["symbol", "open_time", "close_time", "close", "available_at", "_group"]]

    def variances():
        frame = returns.copy()
        previous = frame.groupby("symbol").shift(1)
        continuous = frame.open_time.eq(previous.close_time)
        continuous &= previous.available_at.le(frame["_group"] + duration)
        change = np.log(frame.close / previous.close).where(continuous)
        result = {}
        for name, sign in (("hourly_variance", None), ("hourly_up_variance", 1), ("hourly_down_variance", -1)):
            squares = change ** 2 if sign is None else (change ** 2).where(sign * change > 0, 0).where(change.notna())
            frame[name] = squares
            total = frame.groupby(["symbol", "_group"])[name].sum(min_count=expected).reset_index()
            total["close_time"] = total["_group"] + duration
            result[name] = panel(total, name).where(inputs["close"].notna())
        return result

    register(["hourly_variance", "hourly_up_variance", "hourly_down_variance"], variances)
    listed_hours = {}
    for symbol in symbols:
        listed = market.metadata.get("symbols", {}).get(symbol, {}).get("listed_at")
        if listed is not None:
            listed = pd.Timestamp(listed)
            if listed.tz is None:
                raise ValueError("Listing timestamps must be timezone-aware")
            listed_hours[symbol] = listed

    def listings():
        result = pd.DataFrame(np.nan, index=clock, columns=symbols)
        for symbol, listed in listed_hours.items():
            result.loc[clock >= listed, symbol] = listed.value / 3.6e12
        return {"listing_time_hours": result}

    register(["listing_time_hours"], listings)
    staleness = {"funding": settings.funding_staleness_hours,
                 "metrics": settings.metrics_staleness_hours,
                 "premium": timeframe_hours * settings.premium_staleness_bars}

    @cache
    def decisions():
        return pd.DataFrame({"symbol": np.tile(symbols, len(clock)), "decision_time": clock.repeat(len(symbols))})

    funding_fields = ["funding_rate", "interval_hours", "settlement_time_hours", "next_funding_time_hours", "funding_mean_3", "funding_mean_9"]
    settlements = None if market.funding.empty else _clocks(market.funding, ("settlement_time", "available_at"))

    def funding_panels():
        if settlements is None:
            return {field: pd.DataFrame(np.nan, index=clock, columns=symbols) for field in funding_fields}
        funding = settlements.copy()
        floor = funding.settlement_time + pd.Timedelta(minutes=settings.funding_delay_minutes) + pd.Timedelta(nanoseconds=1)
        funding["available_at"] = funding.available_at.where(funding.available_at >= floor, floor)
        funding["funding_rate"] = funding.rate
        funding["interval_hours"] = funding.get("interval_hours", np.nan)
        funding["interval_hours"] = funding.interval_hours.where(funding.interval_hours > 0)
        funding["settlement_time_hours"] = _epoch_hours(funding.settlement_time)
        funding["next_funding_time_hours"] = funding.settlement_time_hours + funding.interval_hours
        funding = _funding_history(funding)
        known_funding = _known(funding, decisions(), funding_fields, "settlement_time", staleness["funding"])
        expired = known_funding.next_funding_time_hours < _epoch_hours(known_funding.close_time)
        known_funding.loc[expired, "next_funding_time_hours"] = np.nan
        return {field: panel(known_funding, field) for field in funding_fields}

    register(funding_fields, funding_panels)
    if metrics is not None and not metrics.empty:
        observations = _clocks(metrics, ("observed_at", "available_at"))
        fields = [canonical for original, canonical in _METRIC_NAMES.items() if original in observations]

        def metric_panels():
            published = observations.copy()
            floor = published.observed_at + pd.Timedelta(seconds=settings.metrics_delay_seconds)
            published["available_at"] = published.available_at.where(published.available_at >= floor, floor)
            published = published.rename(columns=_METRIC_NAMES)
            known_metrics = _known(published, decisions(), fields, "observed_at", staleness["metrics"])
            return {field: panel(known_metrics, field) for field in fields}

        register(fields, metric_panels)
    if premium is not None and not premium.empty:
        premium_observations = _clocks(premium, ("open_time", "close_time", "available_at"))
        floor = premium_observations.close_time + pd.Timedelta(seconds=settings.bar_delay_seconds)
        premium_observations["available_at"] = premium_observations.available_at.where(premium_observations.available_at >= floor, floor)
        if (premium_observations.close_time - premium_observations.open_time).ne(pd.Timedelta(hours=1)).any():
            raise ValueError("Premium features require completed hourly source bars")

        def premium_close():
            published = premium_observations.rename(columns={"close_time": "observed_at", "close": "premium_close"})
            known_premium = _known(published, decisions(), ["premium_close"], "observed_at", staleness["premium"])
            return {"premium_close": panel(known_premium, "premium_close")}

        register(["premium_close"], premium_close)
        register(["weighted_premium"], lambda: {"weighted_premium": _weighted_premium(
            premium_observations, inputs, clock, symbols, staleness["premium"])})
    inputs = StrategyInputs(builders)
    eligibility = _clocks(market.eligibility, ("day",))
    if (not eligibility.day.eq(eligibility.day.dt.floor("D")).all()
            or any(not isinstance(value, (bool, np.bool_)) for value in eligibility.eligible)):
        raise ValueError("Eligibility requires explicit booleans on UTC days")
    universe = eligibility.pivot(index="day", columns="symbol", values="eligible")
    eligible = universe.reindex(clock.floor("D")).set_axis(clock).reindex(columns=symbols).fillna(False).astype(bool)
    eligible = eligible.rename_axis(index=None, columns=None)
    lifecycle = _resample_lifecycle(market, bars, duration, base_duration, columns, settings)
    return replace(market, klines=resampled, lifecycle_bars=lifecycle), inputs, eligible
