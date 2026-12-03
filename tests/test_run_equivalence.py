"""The engine, its daily returns and the reference portfolios against the frozen row-by-row oracles in reference_implementations.

The random markets force the paths ordinary prices seldom reach: liquidations on mark spikes and crashes, including the
depleted-collateral trigger after funding storms, delistings with verified and fallback settlement, partial lifecycle tails,
funding at bar opens and inside bars, tier schedule changes, budget pressure and every exit kind.
"""
from dataclasses import replace
from functools import cache

import numpy as np
import pandas as pd
import pytest

from swarms.trading.execution import ExecutionPolicy, ExitRule, MarketData, run
from swarms.trading.protocol_settings import ProtocolSettings
from swarms.trading.references import reference_returns
from swarms.trading.strategy_inputs import prepare_inputs
from tests.reference_implementations import daily_returns_by_writes, reference_returns_by_scan, run_by_row_maps

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")
START = pd.Timestamp("2024-01-01T00:00Z")
TIMEFRAMES = (1, 4, 24)


def tier_schedule(rng, effective_at=None):
    first_cap = float(rng.choice([.04, .08, .15]))
    caps, rates = [first_cap, first_cap * 4, None], sorted(rng.choice([.004, .006, .01, .02, .03, .05], 3, replace=False))
    tiers, previous_cap, previous_rate, previous_amount = [], 0., 0., 0.
    for cap, rate in zip(caps, rates):
        amount = previous_amount + previous_cap * (rate - previous_rate)
        tier = {"notional_cap": cap, "rate": float(rate), "cumulative_amount": amount, "units": "capital"}
        if effective_at is not None:
            tier["effective_at"] = effective_at.isoformat()
        tiers.append(tier)
        previous_cap, previous_rate, previous_amount = cap, rate, amount
    return tiers


def hourly_market(seed, *, coins=9, days=26, history_days=0, gap_rate=.0002, depleting_spikes=False):
    """Raw hourly bars, marks, funding and eligibility as a snapshot holds them, with forced rare events.

    Depleting spikes take a day's mark high to 1.9885 times its open, between the two triggers of a short opened there
    under the single 0.5% tier they come with.
    """
    rng = np.random.default_rng(seed)
    first_hour = START - pd.Timedelta(days=history_days)
    end = START + pd.Timedelta(days=days)
    late_bars = rng.random() < .2
    turbulence = rng.choice([0., .3, 1.])
    symbols, bars, marks, funding, tails, eligibility = {}, [], [], [], [], []
    for number in range(coins):
        symbol = f"C{number:02d}USDT"
        info = {"listed_at": (first_hour - pd.Timedelta(days=60)).isoformat()}
        if number % 4 == 1:
            listed = first_hour + pd.Timedelta(hours=int(rng.integers(20, 24 * 5)), minutes=int(rng.choice([0, 0, 30])))
            info["listed_at"] = listed.isoformat()
        stopped = None
        if number % 3 == 2:
            stopped = START + pd.Timedelta(hours=int(rng.integers(24 * 7, 24 * (days - 2))), minutes=int(rng.choice([0, 20, 40])))
            info["delisted_at"] = stopped.isoformat()
        opened = pd.date_range(max(first_hour, pd.Timestamp(info["listed_at"]).ceil("h")),
                               end if stopped is None else stopped.floor("h"), freq="h", inclusive="left")
        steps = rng.normal(0, .012, len(opened) + 1)
        steps[rng.random(len(steps)) < .01] += rng.choice([-.25, .25])
        prices = 50 * np.exp(np.cumsum(steps))
        open_, close = prices[:-1], prices[1:]
        spread = 1 + np.abs(rng.normal(0, .004, len(opened)))
        frame = pd.DataFrame({"symbol": symbol, "open_time": opened, "close_time": opened + pd.Timedelta(hours=1),
                              "available_at": opened + pd.Timedelta(hours=1), "open": open_, "close": close,
                              "high": np.maximum(open_, close) * spread, "low": np.minimum(open_, close) / spread,
                              "volume": rng.uniform(1, 10, len(opened)), "quote_volume": rng.uniform(1e3, 1e4, len(opened))})
        if late_bars:
            late = rng.random(len(frame)) < .001
            frame.loc[late, "available_at"] += pd.to_timedelta(rng.integers(1, 300, late.sum()), unit="min")
        bars.append(frame)
        mark_close = close * (1 + rng.normal(0, .001, len(opened)))
        mark_open = np.r_[open_[0], mark_close[:-1]]
        mark_high = np.maximum(mark_open, mark_close) * spread
        mark_low = np.minimum(mark_open, mark_close) / spread
        spikes = rng.random(len(opened)) < .003 * turbulence
        mark_high[spikes] *= rng.uniform(1.4, 3.2, spikes.sum())
        crashes = rng.random(len(opened)) < .002 * turbulence
        mark_low[crashes] *= rng.uniform(.03, .6, crashes.sum())
        gaps = rng.random(len(opened)) < gap_rate * turbulence
        mark_open[gaps] *= 2.5
        mark_high[gaps] = np.maximum(mark_high[gaps], mark_open[gaps])
        if depleting_spikes:
            day_open = pd.Series(open_, index=opened).groupby(opened.floor("D")).transform("first").to_numpy()
            spiked = (rng.random(len(opened)) < .01) & (opened.hour > 0)
            mark_high[spiked] = np.maximum(mark_high[spiked], day_open[spiked] * 1.9885)
        marks.append(frame[["symbol", "open_time", "close_time", "available_at"]].assign(
            available_at=frame.close_time, open=mark_open, high=mark_high, low=mark_low, close=mark_close))
        if stopped is not None and stopped != stopped.floor("h") and len(frame):
            tail = frame.iloc[[-1]].assign(open_time=stopped.floor("h"), close_time=stopped, available_at=stopped)
            tails.append(tail)
            marks.append(tail[["symbol", "open_time", "close_time", "available_at", "open", "high", "low", "close"]])
        if stopped is not None and rng.random() < .6:
            info.update(settlement_price=float(close[-1] * rng.uniform(.5, 1.5)), settlement_source="fixture:verified")
        settled = pd.date_range(START - pd.Timedelta(days=history_days + 1), end, freq=str(rng.choice(["4h", "8h", "8h", "24h"])))
        settled = settled[(settled > opened[0]) & (settled <= (end if stopped is None else stopped))]
        extra = opened[rng.random(len(opened)) < .01] + pd.Timedelta(minutes=30)
        settled = settled.union(extra[extra < (end if stopped is None else stopped)])
        if stopped is not None and rng.random() < .5:
            settled = settled.union(pd.DatetimeIndex([stopped]))
        rates = rng.normal(0, .0005, len(settled))
        storm = (settled >= START + pd.Timedelta(days=int(rng.integers(0, days)))) & (rng.random(len(settled)) < .5)
        rates[storm] = rng.choice([-1, 1]) * rng.uniform(.01, .05, storm.sum())
        funding.append(pd.DataFrame({"symbol": symbol, "settlement_time": settled, "available_at": settled + pd.Timedelta(minutes=1),
                                     "rate": rates, "interval_hours": 8.,
                                     "mark_price": prices[(settled - opened[0]) // pd.Timedelta(hours=1)] * rng.uniform(.98, 1.02, len(settled))}))
        days_traded = pd.date_range(opened[0].floor("D"), opened[-1].floor("D"), freq="D")
        state, flags = True, []
        for _ in days_traded:
            state = rng.random() < (.9 if state else .4)
            flags.append(state)
        eligibility.append(pd.DataFrame({"symbol": symbol, "day": days_traded, "eligible": flags}))
        symbols[symbol] = info
    tiers = tier_schedule(rng)
    if depleting_spikes:
        tiers = [{"notional_cap": None, "rate": .005, "cumulative_amount": 0.}]
    elif rng.random() < .5:
        change = START + pd.Timedelta(days=int(rng.integers(2, days - 2)), hours=int(rng.choice([0, 0, 0, 2, 9])))
        tiers += tier_schedule(rng, change)
    metadata = {"symbols": symbols, "maintenance_margin_tiers": tiers}
    if rng.random() < .5:
        metadata.update(window_sha256="0" * 64, delisting_fallback="last_mark_with_flag")
    return MarketData(klines=pd.concat(bars, ignore_index=True), mark_prices=pd.concat(marks, ignore_index=True),
                      funding=pd.concat(funding, ignore_index=True), eligibility=pd.concat(eligibility, ignore_index=True),
                      metadata=metadata, lifecycle_bars=pd.concat(tails, ignore_index=True) if tails else None)


def random_policy(rng):
    exits = []
    for kind in rng.permutation(["horizon", "signal", "stop", "take_profit", "trail"]):
        if rng.random() < .45:
            if kind == "horizon":
                exits.append(ExitRule("horizon", bars=int(rng.integers(1, 30))))
            elif kind == "signal":
                exits.append(ExitRule("signal", column="signal_exit"))
            elif kind == "trail":
                trail_kind = str(rng.choice(["chandelier", "donchian"]))
                exits.append(ExitRule("trail", multiplier=float(rng.choice([1., 2., 3.])) if trail_kind == "chandelier" else 1.,
                                      column="trail_atr" if trail_kind == "chandelier" else "trail_midline", trail_kind=trail_kind))
            else:
                unit = str(rng.choice(["fraction", "sigma", "atr"]))
                exits.append(ExitRule(str(kind), multiplier=float(rng.choice([.02, .05, .1, 1., 2.])), unit=unit,
                                      column=None if unit == "fraction" else unit))
    return ExecutionPolicy(tuple(exits), trigger=str(rng.choice(["level", "edge"])), cooldown_bars=int(rng.choice([0, 0, 1, 3])),
                           opposite=str(rng.choice(["ignore", "flip"])), rebalance=bool(rng.random() < .25))


def random_signals(market, policy, rng, *, missing_inputs=True):
    """Decisions at every known bar close, like run_strategy's, or only the nonzero ones without snapshots."""
    klines = market.klines
    known = klines.loc[klines.available_at <= klines.close_time, ["symbol", "close_time", "close"]]
    frame = known.rename(columns={"close_time": "decision_time"}).sort_values(["decision_time", "symbol"]).reset_index(drop=True)
    noise = pd.Series(rng.normal(size=len(frame))).groupby(frame.symbol.to_numpy()).transform(lambda x: x.ewm(alpha=.4).mean())
    frame["side"] = np.where(noise > .45, 1, np.where(noise < -.45, -1, 0))
    times = frame.decision_time.drop_duplicates()
    sparse_times = set(times[rng.random(len(times)) < .08])
    frame["eligible"] = rng.random(len(frame)) < np.where(frame.decision_time.isin(sparse_times), .2, .95)
    period = int(rng.integers(2, 7))
    schedule = dict(zip(times, np.arange(len(times)) % period == 0))
    frame["rebalance"] = frame.decision_time.map(schedule).astype(bool)
    frame["sigma"] = rng.uniform(.005, .08, len(frame))
    frame["atr"] = frame.close * rng.uniform(.005, .08, len(frame))
    frame["trail_atr"] = frame.close * rng.uniform(.005, .05, len(frame))
    frame["trail_midline"] = frame.close * rng.uniform(.85, 1.05, len(frame))
    frame["signal_exit"] = rng.random(len(frame)) < .08
    if missing_inputs and rng.random() < .08:
        frame.loc[rng.random(len(frame)) < .002, rng.choice(["sigma", "atr", "trail_atr", "trail_midline"])] = np.nan
    frame = frame.drop(columns="close")
    if rng.random() < .2 and not policy.rebalance:
        frame = frame.loc[frame.side.ne(0), ["symbol", "decision_time", "side", "sigma", "atr", "trail_atr", "trail_midline",
                                             "signal_exit"]]
    if rng.random() < .3:
        frame = frame.sample(frac=1, random_state=int(rng.integers(1 << 30)))
    return frame.reset_index(drop=True)


def outcome(engine, *args, **kwargs):
    try:
        result = engine(*args, **kwargs)
    except Exception as error:
        return "error", type(error).__name__, str(error)
    return "result", result.model_dump(), result.to_json()


@cache
def prepared(seed, timeframe):
    return prepare_inputs(hourly_market(seed), timeframe_hours=timeframe, settings=SETTINGS)[0]


@cache
def run_outcomes(seed, timeframe):
    rng = np.random.default_rng([seed, timeframe])
    market = prepared(seed, timeframe)
    policy = random_policy(rng)
    signals = random_signals(market, policy, rng)
    start = START + pd.Timedelta(days=int(rng.integers(0, 4)))
    end = START + pd.Timedelta(days=int(rng.integers(18, 25)))
    span = dict(start=start, end=end, policy=policy, settings=SETTINGS)
    return outcome(run_by_row_maps, market, signals, **span), outcome(run, market, signals, **span)


AMBIGUITIES = {"Unbounded collateral-sensitive liquidation", "Ambiguous intrabar funding and liquidation order",
               "Ambiguous intrabar maintenance tier change", "Mark gap through liquidation trigger"}


def assert_matches_the_row_by_row_engine(result, expected):
    """Equal outcomes, except where the frozen engine stopped at a liquidation it couldn't order inside a bar. This
    one resolves it the worst way, flagged, and goes on to a result or to a later failure the frozen engine never
    reached; a tier change inside a bar that liquidates nothing resolves nothing and leaves no flag."""
    if expected[0] == "error" and expected[2] in AMBIGUITIES:
        if result[0] == "error":
            assert result[2] not in AMBIGUITIES, result
        elif expected[2] != "Ambiguous intrabar maintenance tier change":
            assert any(flag.startswith("worst_case_liquidation:") for flag in result[1]["flags"])
        return
    assert result == expected


@pytest.mark.parametrize("seed", range(24))
@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_runs_equal_the_row_by_row_engine_on_random_pooled_markets(seed, timeframe):
    expected, result = run_outcomes(seed, timeframe)
    assert_matches_the_row_by_row_engine(result, expected)


def test_the_random_markets_reach_every_rare_path():
    reasons, flags, skips, errors, resolved = set(), set(), set(), set(), set()
    for seed in range(24):
        for timeframe in TIMEFRAMES:
            expected, result = run_outcomes(seed, timeframe)
            if expected[0] == "error":
                errors.add(expected[2].split(":")[0])
                if result[0] == "result":
                    resolved |= {flag.split(":")[1] for flag in result[1]["flags"]
                                 if flag.startswith("worst_case_liquidation:")}
                continue
            reasons |= {trade["exit_reason"] for trade in expected[1]["trades"]}
            flags |= {flag.split(":")[0] for flag in expected[1]["flags"]}
            skips |= {entry["reason"] for entry in expected[1]["skipped_entries"]}
    assert reasons >= {"horizon", "signal", "stop", "take_profit", "trail", "delisting", "liquidation"}
    assert flags == {"delisting_fallback"}
    assert skips == {"ineligible", "insufficient_budget"}
    assert {"Unbounded collateral-sensitive liquidation", "Ambiguous intrabar funding and liquidation order"} <= errors
    assert {"depleted_collateral", "funding_order"} <= {reason for found in resolved for reason in found.split("+")}


def test_every_liquidation_on_the_random_markets_loses_exactly_its_stake_before_fees():
    from swarms.trading.results import RunResult

    liquidations = 0
    for seed in range(24):
        for timeframe in TIMEFRAMES:
            for found in run_outcomes(seed, timeframe):
                if found[0] == "error":
                    continue
                result = RunResult.model_validate(found[1])
                reported = pd.Timestamp(result.start, tz="UTC")
                for trade in result.trades:
                    if trade.exit_reason == "liquidation" and trade.entry_time >= reported:
                        pnl = sum(piece.gross_pnl + piece.funding_pnl for piece in result.daily_pnl
                                  if piece.trade_id == trade.id)
                        assert pnl == pytest.approx(-trade.stake, rel=1e-9)
                        liquidations += 1
    assert liquidations >= 20


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_runs_equal_the_row_by_row_engine_on_the_fixture_window(timeframe):
    from tests.test_reference_equivalence import fixture_market

    market, _, _ = fixture_market(end="2024-02-15T00:00Z")
    market = prepare_inputs(market, timeframe_hours=timeframe, settings=SETTINGS)[0]
    rng, traded = np.random.default_rng(timeframe), 0
    for policy in (ExecutionPolicy((ExitRule("horizon", bars=max(1, 48 // timeframe)),)),
                   ExecutionPolicy((ExitRule("stop", multiplier=.05), ExitRule("trail", multiplier=2., column="trail_atr"),
                                    ExitRule("signal", column="signal_exit")), trigger="edge", opposite="flip"),
                   ExecutionPolicy((ExitRule("take_profit", multiplier=1., unit="sigma", column="sigma"),), rebalance=True)):
        signals = random_signals(market, policy, rng, missing_inputs=False)
        span = dict(start=pd.Timestamp("2024-02-01T00:00Z"), end=pd.Timestamp("2024-02-15T00:00Z"), policy=policy, settings=SETTINGS)
        expected = outcome(run_by_row_maps, market, signals, **span)
        traded += expected[0] == "result" and bool(expected[1]["trades"])
        assert_matches_the_row_by_row_engine(outcome(run, market, signals, **span), expected)
    assert traded >= 2


def defects():
    def drop_first_mark(market):
        return replace(market, mark_prices=market.mark_prices.iloc[1:])

    def gap(market):
        return replace(market, klines=market.klines.drop(market.klines.index[30]))

    def duplicate(market):
        return replace(market, klines=pd.concat([market.klines, market.klines.iloc[:1]], ignore_index=True))

    def disorder(market):
        klines = market.klines.copy()
        klines.loc[5, "low"] = klines.loc[5, "high"] * 2
        return replace(market, klines=klines)

    def naive(market):
        return replace(market, funding=market.funding.assign(available_at=market.funding.available_at.dt.tz_localize(None)))

    def uncovered_day(market):
        return replace(market, eligibility=market.eligibility.iloc[1:])

    def eligibility_object(market):
        return replace(market, eligibility=market.eligibility.assign(eligible=market.eligibility.eligible.astype(object)))

    def eligibility_number(market):
        eligibility = market.eligibility.assign(eligible=market.eligibility.eligible.astype(object))
        eligibility.loc[3, "eligible"] = 1
        return replace(market, eligibility=eligibility)

    def inside_bar_delisting(market):
        metadata = market.metadata | {"symbols": dict(market.metadata["symbols"])}
        symbol = market.klines.symbol.iloc[0]
        stop = market.klines.open_time.iloc[40] + (market.klines.close_time.iloc[40] - market.klines.open_time.iloc[40]) / 2
        metadata["symbols"][symbol] = metadata["symbols"][symbol] | {"delisted_at": stop.isoformat()}
        return replace(market, metadata=metadata)

    def shifted_tail(market):
        if market.lifecycle_bars is None:
            return gap(market)
        return replace(market, lifecycle_bars=market.lifecycle_bars.assign(open_time=market.lifecycle_bars.open_time + pd.Timedelta(minutes=1)))

    def missing_tail_mark(market):
        if market.lifecycle_bars is None:
            return drop_first_mark(market)
        tail = market.lifecycle_bars.iloc[0]
        keep = ~((market.mark_prices.symbol == tail.symbol) & (market.mark_prices.close_time > tail.open_time))
        return replace(market, mark_prices=market.mark_prices[keep])

    def unordered_tiers(market):
        tiers = [dict(tier) for tier in market.metadata["maintenance_margin_tiers"]]
        tiers[0]["rate"] = .5
        return replace(market, metadata=market.metadata | {"maintenance_margin_tiers": tiers})

    def undeclared_fallback(market):
        return replace(market, metadata=market.metadata | {"window_sha256": "1" * 64, "delisting_fallback": None})

    def unlisted_symbol(market):
        symbols = dict(market.metadata["symbols"])
        del symbols[market.klines.symbol.max()]
        return replace(market, metadata=market.metadata | {"symbols": symbols})

    def late_listing(market):
        symbols = dict(market.metadata["symbols"])
        symbol = market.klines.symbol.min()
        symbols[symbol] = symbols[symbol] | {"listed_at": "2023-01-01T00:00:00Z"}
        first = market.klines.groupby("symbol").open_time.transform("min")
        return replace(market, klines=market.klines[(market.klines.symbol != symbol) | (market.klines.open_time > first)],
                       metadata=market.metadata | {"symbols": symbols})

    def two_defects(market):
        return gap(disorder(market))

    return [drop_first_mark, gap, duplicate, disorder, naive, uncovered_day, eligibility_object, eligibility_number,
            inside_bar_delisting, shifted_tail, missing_tail_mark, unordered_tiers, undeclared_fallback, unlisted_symbol,
            late_listing, two_defects]


@pytest.mark.parametrize("defect", defects(), ids=lambda defect: defect.__name__)
@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_defective_markets_fail_like_the_row_by_row_engine(defect, timeframe):
    rng = np.random.default_rng(timeframe)
    market = defect(prepared(1, timeframe))
    policy = ExecutionPolicy((ExitRule("horizon", bars=3), ExitRule("stop", multiplier=.05)))
    signals = random_signals(prepared(1, timeframe), policy, rng)
    span = dict(start=START + pd.Timedelta(days=2), end=START + pd.Timedelta(days=20), policy=policy, settings=SETTINGS)
    assert_matches_the_row_by_row_engine(outcome(run, market, signals, **span),
                                         outcome(run_by_row_maps, market, signals, **span))


def signal_defects():
    def unavailable(signals):
        return pd.concat([signals, signals.iloc[[0]].assign(decision_time=signals.decision_time.iloc[0] + pd.Timedelta(minutes=1))],
                         ignore_index=True)

    def missing_coin(signals):
        return signals.drop(index=signals.index[len(signals) // 2])

    def invalid_eligibility(signals):
        return signals.assign(eligible=signals.eligible.astype(object).where(signals.index != len(signals) // 3, None))

    def boolean_side(signals):
        return signals.assign(side=signals.side.astype(object).where(signals.index != 7, True))

    def float_side(signals):
        return signals.assign(side=signals.side.astype(float))

    def naive_clock(signals):
        return signals.assign(decision_time=signals.decision_time.dt.tz_localize(None))

    def duplicate(signals):
        return pd.concat([signals, signals.iloc[[5]]], ignore_index=True)

    def nullable_eligibility(signals):
        return signals.assign(eligible=signals.eligible.astype("boolean"))

    def object_rebalance(signals):
        return signals.assign(rebalance=signals.rebalance.astype(object).where(signals.index != 11, 1))

    def missing_rebalance(signals):
        return signals.drop(columns="rebalance")

    return [unavailable, missing_coin, invalid_eligibility, boolean_side, float_side, naive_clock, duplicate,
            nullable_eligibility, object_rebalance, missing_rebalance]


@pytest.mark.parametrize("defect", signal_defects(), ids=lambda defect: defect.__name__)
@pytest.mark.parametrize("rebalance", [False, True])
def test_defective_signals_fail_or_run_like_the_row_by_row_engine(defect, rebalance):
    rng = np.random.default_rng(5)
    market = prepared(2, 4)
    policy = ExecutionPolicy((ExitRule("horizon", bars=3),), opposite="flip", rebalance=rebalance)
    signals = random_signals(market, ExecutionPolicy((), rebalance=True), rng)
    span = dict(start=START + pd.Timedelta(days=2), end=START + pd.Timedelta(days=20), policy=policy, settings=SETTINGS)
    assert_matches_the_row_by_row_engine(outcome(run, market, defect(signals), **span),
                                         outcome(run_by_row_maps, market, defect(signals), **span))


def test_daily_returns_equal_one_write_per_piece_and_fee():
    from swarms.trading.gates import gate_input
    from swarms.trading.results import RunResult

    checked = 0
    for seed in range(24):
        for timeframe in TIMEFRAMES:
            _, result = run_outcomes(seed, timeframe)
            if result[0] == "error":
                continue
            result = RunResult.model_validate(result[1])
            for fee in (0., SETTINGS.base_fee_per_side, SETTINGS.stress_fee_per_side, .0123):
                pd.testing.assert_series_equal(result.daily_returns(fee), daily_returns_by_writes(result, fee), check_exact=True)
            measured = gate_input(result, settings=SETTINGS)
            pd.testing.assert_series_equal(measured.daily_returns, daily_returns_by_writes(result, SETTINGS.base_fee_per_side),
                                           check_exact=True)
            pd.testing.assert_series_equal(measured.stressed_returns,
                                           daily_returns_by_writes(result, SETTINGS.stress_fee_per_side), check_exact=True)
            checked += 1
    assert checked >= 30


@cache
def reference_outcomes(seed):
    """The scanning reference's outcome, the indexed one's, and which triggers the scanning reference liquidated at."""
    from unittest import mock

    import tests.reference_implementations as oracle

    rng = np.random.default_rng([seed, 99])
    market = hourly_market(seed, coins=14, days=16, history_days=34, gap_rate=.00002 * (seed % 3 == 0), depleting_spikes=seed % 2 == 1)
    span = dict(start=START + pd.Timedelta(days=int(rng.integers(0, 3))), end=START + pd.Timedelta(days=int(rng.integers(10, 15))),
                settings=SETTINGS)
    triggers, liquidation_exit = set(), oracle.liquidation_exit

    def recorded(**arguments):
        price = liquidation_exit(**arguments)
        if price is not None:
            trade = {key: arguments[key] for key in ("side", "entry_price", "stake")}
            full = oracle._liquidation_price(trade, arguments["tiers"], arguments["stake"])
            triggers.add("full" if price == full else "depleted")
        return price

    def frame_outcome(engine):
        try:
            returns = engine(market, **span)
        except Exception as error:
            return "error", type(error).__name__, str(error)
        return "result", returns, returns.attrs

    with mock.patch.object(oracle, "liquidation_exit", recorded):
        expected = frame_outcome(reference_returns_by_scan)
    return expected, frame_outcome(reference_returns), triggers


@pytest.mark.parametrize("seed", range(10))
def test_reference_portfolios_equal_the_scanning_reference_on_forced_rare_paths(seed):
    expected, result, _ = reference_outcomes(seed)
    assert result[0] == expected[0]
    if expected[0] == "error":
        assert result == expected
        return
    pd.testing.assert_frame_equal(result[1], expected[1], check_exact=True)
    assert result[2] == expected[2]


def test_the_random_reference_markets_reach_both_liquidation_triggers_and_fallbacks():
    flags, triggers = set(), set()
    for seed in range(10):
        expected, _, liquidated = reference_outcomes(seed)
        triggers |= liquidated
        if expected[0] == "result":
            flags |= {flag.split(":")[0] for flag in expected[2]["flags"]}
    assert flags == {"delisting_fallback", "reference_liquidation"}
    assert triggers == {"full", "depleted"}
