from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from swarms.trading.execution import MarketData
from swarms.trading.protocol_settings import ProtocolSettings
from swarms.trading.strategy_inputs import prepare_inputs
from tests.reference_implementations import eager_prepare_inputs

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")


def fixture_market(end="2024-03-31T00:00Z"):
    from tests.fixture_window import load_fixture_window

    window = load_fixture_window()
    for name, frame in window.tables.items():
        clock = next(column for column in ("open_time", "settlement_time", "observed_at", "close_time") if column in frame)
        window.tables[name] = frame[frame[clock] < pd.Timestamp(end)].reset_index(drop=True)
    bars = window.tables["klines"]
    eligibility = (bars.assign(day=bars.open_time.dt.floor("D"))[["symbol", "day"]].drop_duplicates()
                   .assign(eligible=lambda frame: frame.symbol.str[-6:-4].astype(int) % 3 > 0))
    market = MarketData(bars, window.tables["mark_prices"], window.tables["funding"], eligibility, window.metadata)
    return market, window.tables["premium_index"], window.tables["metrics"]


def random_market(seed):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-03-01T00:00Z")
    hours = 24 * 6
    symbols = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]
    metadata = {"symbols": {symbol: {"listed_at": "2024-02-01T00:00:00Z"} for symbol in symbols}}
    metadata["symbols"]["BBBUSDT"]["listed_at"] = "2024-03-02T10:00:00Z"
    stopped = start + pd.Timedelta(hours=int(rng.integers(100, 130)), minutes=int(rng.choice([0, 20, 40])))
    metadata["symbols"]["DDDUSDT"]["delisted_at"] = stopped.isoformat()
    bars, funding, metrics, premium, tails = [], [], [], [], []
    for symbol in symbols:
        opened = pd.date_range(start, periods=hours, freq="h")
        if symbol == "DDDUSDT":
            opened = opened[opened < stopped.floor("h")]
        prices = 100 * np.exp(np.cumsum(rng.normal(0, .01, len(opened) + 1)))
        frame = pd.DataFrame({"symbol": symbol, "open_time": opened, "close_time": opened + pd.Timedelta(hours=1),
                              "available_at": opened + pd.Timedelta(hours=1), "open": prices[:-1], "close": prices[1:],
                              "high": np.maximum(prices[:-1], prices[1:]) * 1.01, "low": np.minimum(prices[:-1], prices[1:]) * .99,
                              "volume": rng.uniform(1, 10, len(opened)), "quote_volume": rng.uniform(100, 1000, len(opened)),
                              "trade_count": rng.integers(1, 100, len(opened)).astype(float),
                              "taker_buy_volume": rng.uniform(0, 1, len(opened)), "taker_buy_quote_volume": rng.uniform(0, 100, len(opened))})
        drop = rng.random(len(frame)) < .03
        frame = frame[~drop].copy()
        late = rng.random(len(frame)) < .05
        frame.loc[late, "available_at"] += pd.to_timedelta(rng.integers(1, 300, late.sum()), unit="min")
        frame.loc[rng.random(len(frame)) < .03, "quote_volume"] = np.nan
        bars.append(frame)
        if symbol == "DDDUSDT" and stopped != stopped.floor("h"):
            tail = frame.iloc[[-1]].copy()
            tail["open_time"], tail["close_time"], tail["available_at"] = stopped.floor("h"), stopped, stopped
            tails.append(tail)
        settled = pd.date_range(start, periods=hours // 4, freq="4h")
        intervals = rng.choice([4., 8., np.nan], len(settled), p=[.7, .25, .05])
        delays = pd.to_timedelta(rng.choice([1, 2, 600], len(settled), p=[.8, .1, .1]), unit="min")
        funding.append(pd.DataFrame({"symbol": symbol, "settlement_time": settled, "available_at": settled + delays,
                                     "rate": rng.normal(0, .0005, len(settled)), "interval_hours": intervals,
                                     "mark_price": 100.}))
        observed = pd.date_range(start, periods=hours * 12, freq="5min")
        keep = rng.random(len(observed)) > .2
        observed = observed[keep]
        metric_delays = pd.to_timedelta(rng.choice([5, 6, 90], len(observed), p=[.85, .1, .05]), unit="min")
        metrics.append(pd.DataFrame({"symbol": symbol, "observed_at": observed, "available_at": observed + metric_delays,
                                     "open_interest": rng.uniform(1, 2, len(observed)),
                                     "top_trader_account_ratio": rng.uniform(.5, 2, len(observed)),
                                     "taker_long_short_ratio": rng.uniform(.5, 2, len(observed))}))
        premium.append(frame[["symbol", "open_time", "close_time", "available_at"]].assign(close=rng.normal(0, .001, len(frame))))
    days = pd.date_range(start, periods=hours // 24, freq="D")
    eligibility = pd.DataFrame([{"symbol": symbol, "day": day, "eligible": bool(rng.random() < .7)}
                                for day in days for symbol in symbols])
    klines = pd.concat(bars, ignore_index=True)
    market = MarketData(klines, klines[["symbol", "open_time", "close_time", "available_at", "open", "high", "low", "close"]].copy(),
                        pd.concat(funding, ignore_index=True), eligibility, metadata,
                        pd.concat(tails, ignore_index=True) if tails else None)
    return market, pd.concat(premium, ignore_index=True), pd.concat(metrics, ignore_index=True)


def assert_same_preparation(market, premium, metrics, timeframe):
    reference_market, reference, reference_eligible = eager_prepare_inputs(
        market, timeframe_hours=timeframe, settings=SETTINGS, premium=premium, metrics=metrics)
    lazy_market, lazy, lazy_eligible = prepare_inputs(
        market, timeframe_hours=timeframe, settings=SETTINGS, premium=premium, metrics=metrics)
    assert list(lazy) == list(reference)
    for name in reversed(list(reference)):
        pd.testing.assert_frame_equal(lazy[name], reference[name], check_exact=True)
    pd.testing.assert_frame_equal(lazy_eligible, reference_eligible, check_exact=True)
    pd.testing.assert_frame_equal(lazy_market.klines, reference_market.klines, check_exact=True)
    if reference_market.lifecycle_bars is None:
        assert lazy_market.lifecycle_bars is None
    else:
        pd.testing.assert_frame_equal(lazy_market.lifecycle_bars, reference_market.lifecycle_bars, check_exact=True)


@pytest.mark.parametrize("timeframe", [1, 4, 24])
def test_lazy_source_panels_equal_the_eager_reference_on_the_fixture_window(timeframe):
    assert_same_preparation(*fixture_market(end="2024-02-10T00:00Z"), timeframe)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("timeframe", [1, 4, 24])
def test_lazy_source_panels_equal_the_eager_reference_on_random_markets(seed, timeframe):
    assert_same_preparation(*random_market(seed), timeframe)


def test_lazy_source_panels_without_optional_tables_equal_the_eager_reference():
    market, _, _ = random_market(11)
    assert_same_preparation(replace(market, funding=market.funding.iloc[:0]), None, None, 4)


def test_unrequested_source_panels_are_never_built(monkeypatch):
    import swarms.trading.strategy_inputs as strategy_inputs

    def forbidden(*args, **kwargs):
        raise AssertionError("funding history built for a price-only request")

    monkeypatch.setattr(strategy_inputs, "_funding_history", forbidden)
    monkeypatch.setattr(strategy_inputs, "_known", forbidden)
    market, premium, metrics = random_market(3)
    _, inputs, _ = prepare_inputs(market, timeframe_hours=4, settings=SETTINGS, premium=premium, metrics=metrics)
    assert {"funding_rate", "open_interest", "weighted_premium"} <= set(inputs)
    assert inputs["close"].notna().any().any()
    assert inputs["hourly_variance"].notna().any().any()


def irregular_metrics(seed, hours=72):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-03-01T00:00Z")
    frames = []
    for symbol in ("AAAUSDT", "BBBUSDT"):
        observed = pd.date_range(start, periods=hours * 12, freq="5min")
        observed = observed[rng.random(len(observed)) > .3]
        delay = pd.to_timedelta(rng.choice([0, 300, 301, 3600, 7200], len(observed), p=[.1, .6, .1, .1, .1]), unit="s")
        frames.append(pd.DataFrame({"symbol": symbol, "observed_at": observed, "available_at": observed + delay,
                                    "open_interest": rng.uniform(1, 2, len(observed)),
                                    "open_interest_value": rng.uniform(1, 2, len(observed)),
                                    "global_account_ratio": rng.uniform(.5, 2, len(observed))}))
    return pd.concat(frames, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("staleness", [0, 1.5, 6])
def test_hourly_metric_rows_give_every_decision_the_five_minute_value(seed, staleness):
    from swarms.trading.strategy_inputs import hourly_metrics

    settings = ProtocolSettings.model_validate(SETTINGS.model_dump() | {"metrics_staleness_hours": staleness})
    market, _, _ = random_market(seed)
    metrics = irregular_metrics(seed)
    hourly = hourly_metrics(metrics, settings=settings)
    assert len(hourly) < len(metrics) / 4
    assert not hourly.duplicated(["symbol", "observed_at"]).any()
    assert hourly.available_at.ge(hourly.observed_at + pd.Timedelta(seconds=settings.metrics_delay_seconds)).all()
    assert set(map(tuple, hourly[["symbol", "observed_at"]].to_numpy())) <= set(map(tuple, metrics[["symbol", "observed_at"]].to_numpy()))
    for timeframe in (1, 4, 24):
        _, five_minute, _ = prepare_inputs(market, timeframe_hours=timeframe, settings=settings, metrics=metrics)
        _, sampled, _ = prepare_inputs(market, timeframe_hours=timeframe, settings=settings, metrics=hourly)
        for name in ("open_interest", "global_account_ratio"):
            assert five_minute[name].notna().any().any() == bool(staleness)
            pd.testing.assert_frame_equal(sampled[name], five_minute[name], check_exact=True)


@pytest.mark.parametrize("stage", ["exploration", "confirmation"])
def test_built_snapshots_store_hourly_metric_rows_that_decide_like_five_minute_rows(tmp_path, stage):
    from swarms.trading.confirmation_data import ConfirmationData
    from swarms.trading.exploration_data import ExplorationData
    from swarms.trading.window_builder import build_window
    from tests.test_build_window import ArchiveFixture, window

    class VaryingMetrics(ArchiveFixture):
        def read(self, symbol, kind, start, end, **options):
            frame = super().read(symbol, kind, start, end, **options)
            if kind == "metrics":
                frame["open_interest"] = (frame.observed_at - pd.Timestamp("2024-01-01T00:00Z")) // pd.Timedelta(minutes=5) % 97 + 1.
            return frame

    definition, source = window(tmp_path), VaryingMetrics()
    built = {name: build_window(tmp_path / name, definition, source, stage=name, source_root=tmp_path)
             for name in ("exploration", "confirmation")[:1 + (stage == "confirmation")]}
    search = ExplorationData(tmp_path / "exploration", expected_sha256=built["exploration"].sha256, source_root=tmp_path)
    if stage == "exploration":
        stored, (market, inputs, _) = search.table("metrics"), search.prepare(timeframe_hours=1)
        start, end = definition.search_start, definition.holdout_start
    else:
        sealed = ConfirmationData(tmp_path / "confirmation", expected_sha256=built["confirmation"].sha256, source_root=tmp_path)
        stored = sealed.history("metrics", exploration=search, end=definition.cutoff)
        market, inputs, _ = sealed.prepare(timeframe_hours=1, exploration=search, end=definition.cutoff)
        start, end = definition.search_start, definition.cutoff
    assert stored.groupby(["symbol", stored.observed_at.dt.floor("h")]).size().max() == 1
    five_minute = VaryingMetrics().read("AAAUSDT", "metrics", pd.Timestamp(start), pd.Timestamp(end), settings=definition.settings)
    _, reference, _ = prepare_inputs(market, timeframe_hours=1, settings=definition.settings, metrics=five_minute)
    assert inputs["open_interest"].nunique().iloc[0] > 50
    pd.testing.assert_frame_equal(inputs["open_interest"], reference["open_interest"], check_exact=True)


class RandomSpec:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.nodes, self.floats = [], ["$close", "$quote_volume", "$volume"]

    def add(self, block, inputs, **params):
        name = f"n{len(self.nodes)}"
        self.nodes.append({"id": name, "block": block, "inputs": inputs, "params": params})
        return name

    def choice(self, options):
        return options[int(self.rng.integers(len(options)))]

    def number(self, depth):
        if depth == 0 or self.rng.random() < .25:
            return self.choice(self.floats)
        kind = self.choice(["pct", "ema", "ts_z", "cs_rank", "cs_z", "cs_mean", "coin", "spread", "breadth"])
        if kind in ("pct", "ema", "ts_z"):
            name = self.add(kind, {"x": self.number(depth - 1)}, hours=self.choice([2, 4] if kind == "ts_z" else [1, 2, 4]))
        elif kind in ("cs_rank", "cs_z", "cs_mean"):
            name = self.add(kind, {"x": self.number(depth - 1)})
        elif kind == "coin":
            name = self.add("coin", {"x": self.number(depth - 1)}, symbol="BTCUSDT")
        elif kind == "spread":
            name = self.add("spread", {"a": self.number(depth - 1), "b": self.number(depth - 1)})
        else:
            name = self.add("breadth", {"cond": self.condition(depth - 1)})
        self.floats.append(name)
        return name

    def condition(self, depth):
        kind = self.choice(["gt", "top", "not", "and", "persist"] if depth else ["gt", "top"])
        if kind == "gt":
            return self.add(self.choice(["gt", "lt"]), {"x": self.number(depth)}, threshold=self.choice([-.01, 0, .01, .5, 2, 90]))
        if kind == "top":
            return self.add(self.choice(["top", "bottom"]), {"x": self.number(depth)},
                            quantile=self.choice([.2, .3, .5]), min_count=self.choice([1, 2]))
        if kind == "not":
            return self.add("not", {"cond": self.condition(depth - 1)})
        if kind == "persist":
            return self.add("persist", {"cond": self.condition(depth - 1)}, count=2)
        return self.add(self.choice(["and", "or"]), {"a": self.condition(depth - 1), "b": self.condition(depth - 1)})

    def spec(self):
        score = self.add("spread", {"a": self.number(2), "b": self.choice(["$close", "$quote_volume"])})
        quantile = self.choice([.2, .3, .4])
        long = self.add("top", {"x": score}, quantile=quantile, min_count=1)
        short = self.add("bottom", {"x": score}, quantile=quantile, min_count=1)
        spec = {"timeframe_hours": 1, "input_sets": ["P"], "long": long, "short": short,
                "exits": [{"kind": "horizon", "hours": self.choice([2, 4])}]}
        if self.rng.random() < .6:
            spec["universe_filter"] = self.condition(2)
        if self.rng.random() < .5:
            spec["exits"].append({"kind": "signal", "input": self.condition(1)})
        if self.rng.random() < .3:
            spec["rebalance"] = self.add("every", {"x": "$close"}, hours=4, phase_hours=self.choice([0, 1]))
        return spec | {"nodes": self.nodes}


def random_panels(seed):
    rng = np.random.default_rng(seed)
    clock = pd.date_range("2024-01-01T01:00Z", periods=72, freq="h")
    symbols = ["AAAUSDT", "BBBUSDT", "BTCUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"]
    shape = (len(clock), len(symbols))
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .02, shape), axis=0)), index=clock, columns=symbols)
    panels = {"close": close.mask(rng.random(shape) < .05),
              "quote_volume": pd.DataFrame(rng.uniform(1, 3, shape), index=clock, columns=symbols).mask(rng.random(shape) < .05),
              "volume": pd.DataFrame(rng.choice([1., 2., 3.], shape), index=clock, columns=symbols)}
    eligible = pd.DataFrame(rng.random(shape) < .75, index=clock, columns=symbols)
    return panels, eligible


@pytest.mark.parametrize("seed", range(60))
def test_single_pass_strategy_evaluation_equals_the_three_pass_reference(seed):
    from swarms.trading.strategy import compile_spec, evaluate_strategy
    from tests.reference_implementations import evaluate_strategy_in_three_passes

    compiled = compile_spec(RandomSpec(seed).spec())
    panels, eligible = random_panels(seed)
    try:
        expected = evaluate_strategy_in_three_passes(compiled, panels, eligible)
    except ValueError as error:
        with pytest.raises(ValueError, match=str(error)):
            evaluate_strategy(compiled, panels, eligible)
        return
    pd.testing.assert_frame_equal(evaluate_strategy(compiled, panels, eligible), expected, check_exact=True)


@pytest.mark.parametrize("seed", range(3))
def test_reference_portfolios_equal_the_scanning_reference_on_random_markets(seed):
    from swarms.trading.references import reference_returns
    from tests.reference_implementations import reference_returns_by_scan

    rng = np.random.default_rng(seed)
    market, _, _ = fixture_market()
    if seed:
        shift = pd.to_timedelta(rng.choice([0, 0, 30, 90], len(market.funding)), unit="min")
        funding = market.funding.assign(settlement_time=market.funding.settlement_time + shift,
                                        available_at=market.funding.available_at + shift, rate=rng.normal(0, .001, len(shift)))
        market = replace(market, funding=funding.drop_duplicates(["symbol", "settlement_time"]))
    start = pd.Timestamp("2024-02-01T00:00Z") + pd.Timedelta(days=int(rng.integers(0, 30)))
    span = dict(start=start, end=start + pd.Timedelta(days=8), settings=SETTINGS)
    expected = reference_returns_by_scan(market, **span)
    result = reference_returns(market, **span)
    pd.testing.assert_frame_equal(result, expected, check_exact=True)
    assert result.attrs == expected.attrs and result.abs().sum().gt(0).all()
