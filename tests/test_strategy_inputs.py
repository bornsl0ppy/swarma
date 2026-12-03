from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from swarms.trading.execution import MarketData
from swarms.trading.strategy_inputs import prepare_inputs


def market(periods=12, symbols=("A", "BTCUSDT")):
    opened = pd.date_range("2024-01-01", periods=periods, freq="h", tz="UTC")
    bars = pd.concat([pd.DataFrame({
        "symbol": symbol, "open_time": opened, "close_time": opened + pd.Timedelta(hours=1),
        "available_at": opened + pd.Timedelta(hours=1), "open": np.arange(periods) + 100.,
        "high": np.arange(periods) + 102., "low": np.arange(periods) + 99.,
        "close": np.arange(periods) + 101., "volume": 1., "quote_volume": 100.,
        "trade_count": 10, "taker_buy_volume": .6, "taker_buy_quote_volume": 60.,
        "future_truth": 99.,
    }) for symbol in symbols], ignore_index=True)
    return MarketData(
        klines=bars, mark_prices=bars.copy(),
        funding=pd.DataFrame(columns=["symbol", "settlement_time", "available_at", "rate", "interval_hours", "mark_price"]),
        eligibility=pd.DataFrame([{"symbol": symbol, "day": day, "eligible": symbol != "BTCUSDT"}
                                  for day in pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
                                  for symbol in symbols]),
        metadata={"symbols": {symbol: {"listed_at": "2023-01-01T00:00:00Z"} for symbol in symbols}},
    )


@pytest.mark.parametrize("timeframe_hours", [4, 24])
@pytest.mark.parametrize("stop_clock", ["15:00", "15:30"])
def test_resampled_lifecycle_tail_combines_complete_source_bars_without_becoming_a_signal_bar(timeframe_hours, stop_clock):
    from swarms.trading.execution import run
    from tests.test_execution import signals

    source = market(periods=48, symbols=("A",))
    stop = pd.Timestamp(f"2024-01-02T{stop_clock}Z")
    last_full_close = stop.floor("h")
    bars = source.klines[source.klines.close_time <= last_full_close].copy()
    lifecycle = None
    marks = source.mark_prices[source.mark_prices.close_time <= last_full_close].copy()
    if stop != last_full_close:
        lifecycle = source.klines[source.klines.open_time == last_full_close].copy()
        lifecycle["close_time"] = stop
        lifecycle["available_at"] = stop
        minute = pd.date_range(last_full_close, stop, freq="min", inclusive="left")
        fine_marks = pd.DataFrame({"symbol": "A", "open_time": minute,
                                  "close_time": minute + pd.Timedelta(minutes=1),
                                  "available_at": minute + pd.Timedelta(minutes=1),
                                  "open": 139., "high": 141., "low": 138., "close": 140.})
        marks = pd.concat([marks, fine_marks], ignore_index=True)
    source.metadata["symbols"]["A"].update(delisted_at=stop.isoformat(), settlement_price=140., settlement_source="fixture")
    source.metadata["maintenance_margin_tiers"] = [{"notional_cap": None, "rate": .005, "cumulative_amount": 0.}]
    source = replace(source, klines=bars, mark_prices=marks, lifecycle_bars=lifecycle)
    resampled, inputs, _ = prepare_inputs(source, timeframe_hours=timeframe_hours, settings=SETTINGS)
    tail = resampled.lifecycle_bars.iloc[0]
    assert tail.open_time == stop.floor(f"{timeframe_hours}h")
    assert tail.close_time == stop
    source_count = (last_full_close - tail.open_time) / pd.Timedelta(hours=1) + (stop_clock == "15:30")
    assert tail.quote_volume == source_count * 100
    assert stop not in inputs["close"].index
    result = run(resampled, signals(("A", "2024-01-02T00:00Z", 1)), start="2024-01-01", end="2024-01-03",
                 horizon=100, settings=SETTINGS)
    assert result.trades[0].exit_time == stop
    assert result.trades[0].exit_reason == "delisting"
    if lifecycle is not None:
        changed_tail = lifecycle.copy()
        changed_tail["quote_volume"] *= 10
        _, changed_inputs, _ = prepare_inputs(replace(source, lifecycle_bars=changed_tail),
                                               timeframe_hours=timeframe_hours, settings=SETTINGS)
        for name in inputs:
            pd.testing.assert_frame_equal(inputs[name], changed_inputs[name])
    missing = bars[bars.open_time != last_full_close - pd.Timedelta(hours=2)]
    with pytest.raises(ValueError, match="Lifecycle source bars"):
        prepare_inputs(replace(source, klines=missing), timeframe_hours=timeframe_hours, settings=SETTINGS)


def test_complete_utc_bars_sum_flows_and_retain_ineligible_market_context():
    source = market(periods=10)
    resampled, inputs, eligible = prepare_inputs(source, timeframe_hours=4, settings=SETTINGS)
    assert inputs["close"].index.tolist() == [pd.Timestamp("2024-01-01T04:00Z"), pd.Timestamp("2024-01-01T08:00Z")]
    assert inputs["close"].A.tolist() == [104, 108]
    assert inputs["quote_volume"].A.tolist() == [400, 400]
    assert inputs["high"].A.tolist() == [105, 109]
    assert inputs["open"].A.tolist() == [100, 104]
    assert len(resampled.klines) == 4
    assert resampled.mark_prices.equals(source.mark_prices)
    assert eligible.A.all() and not eligible.BTCUSDT.any()
    assert inputs["close"].BTCUSDT.notna().all()
    assert "future_truth" not in inputs
    assert inputs["listing_time_hours"].A.iloc[0] == pd.Timestamp("2023-01-01T00:00Z").value / 3.6e12


def test_missing_or_late_source_bars_are_unavailable_on_the_regular_decision_clock():
    source = market()
    bars = source.klines.drop(source.klines[(source.klines.symbol == "A") & (source.klines.open_time.dt.hour == 5)].index).copy()
    bars.loc[(bars.symbol == "A") & (bars.open_time.dt.hour == 3), "available_at"] += pd.Timedelta(minutes=1)
    resampled, inputs, _ = prepare_inputs(replace(source, klines=bars), timeframe_hours=4, settings=SETTINGS)
    assert inputs["close"].A.isna().tolist() == [True, True, False]
    late = resampled.klines[(resampled.klines.symbol == "A") & (resampled.klines.open_time.dt.hour == 0)].iloc[0]
    assert late.available_at == pd.Timestamp("2024-01-01T04:01Z")
    assert inputs["close"].BTCUSDT.notna().all()


@pytest.mark.parametrize("defect", ["duplicate", "shifted", "mixed_duration", "early_publication", "naive_clock"])
def test_ambiguous_raw_bar_clocks_are_rejected(defect):
    source = market()
    bars = source.klines.copy()
    if defect == "duplicate":
        bars = pd.concat([bars, bars.iloc[[0]]])
    elif defect == "shifted":
        for field in ("open_time", "close_time", "available_at"):
            bars[field] += pd.Timedelta(minutes=30)
    elif defect == "mixed_duration":
        bars.loc[0, "close_time"] += pd.Timedelta(minutes=1)
    elif defect == "early_publication":
        bars.loc[0, "available_at"] = bars.loc[0, "open_time"]
    else:
        bars["available_at"] = bars.available_at.dt.tz_localize(None)
    with pytest.raises(ValueError):
        prepare_inputs(replace(source, klines=bars), timeframe_hours=4, settings=SETTINGS)


def test_realized_variance_adds_hourly_squared_returns_inside_each_decision_bar():
    source = market(periods=8, symbols=("A",))
    bars = source.klines.copy()
    bars["close"] = [100, 110, 99, 108.9, 119.79, 107.811, 118.5921, 106.73289]
    _, inputs, _ = prepare_inputs(replace(source, klines=bars), timeframe_hours=4, settings=SETTINGS)
    assert pd.isna(inputs["hourly_variance"].iloc[0, 0])
    assert inputs["hourly_variance"].iloc[1, 0] == pytest.approx(2 * np.log(1.1) ** 2 + 2 * np.log(.9) ** 2)
    assert inputs["hourly_up_variance"].iloc[1, 0] == pytest.approx(2 * np.log(1.1) ** 2)
    assert inputs["hourly_down_variance"].iloc[1, 0] == pytest.approx(2 * np.log(.9) ** 2)


def test_funding_publication_buffer_and_age_are_measured_without_future_intervals():
    source = market(periods=12, symbols=("A",))
    funding = pd.DataFrame({"symbol": ["A", "A"],
                            "settlement_time": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T04:00Z"]),
                            "available_at": pd.to_datetime(["2024-01-01T00:01Z", "2024-01-01T05:00Z"]),
                            "rate": [.008, .004], "interval_hours": [8, 1], "mark_price": [100, 100]})
    _, inputs, _ = prepare_inputs(replace(source, funding=funding), timeframe_hours=1,
                                  settings=ProtocolSettings.model_validate(SETTINGS.model_dump() | {"funding_staleness_hours": 6}))
    assert inputs["interval_hours"].A.iloc[:4].eq(8).all()
    assert inputs["interval_hours"].A.iloc[4:10].eq(1).all()
    assert inputs["interval_hours"].A.iloc[10:].isna().all()
    assert inputs["next_funding_time_hours"].A.iloc[4] == pd.Timestamp("2024-01-01T05:00Z").value / 3.6e12
    assert inputs["next_funding_time_hours"].A.iloc[5:].isna().all()
    funding.loc[1, "interval_hours"] = 4
    _, changed, _ = prepare_inputs(replace(source, funding=funding), timeframe_hours=1, settings=SETTINGS)
    pd.testing.assert_frame_equal(inputs["interval_hours"].iloc[:4], changed["interval_hours"].iloc[:4])


def test_funding_requires_strictly_after_five_minute_buffer_and_rejects_shorter_delays():
    source = market(periods=3, symbols=("A",))
    funding = pd.DataFrame({"symbol": ["A"], "settlement_time": pd.to_datetime(["2024-01-01T00:55Z"]),
                            "available_at": pd.to_datetime(["2024-01-01T00:56Z"]),
                            "rate": [.008], "interval_hours": [8], "mark_price": [100]})
    source = replace(source, funding=funding)
    _, inputs, _ = prepare_inputs(source, timeframe_hours=1, settings=SETTINGS)
    assert pd.isna(inputs["funding_rate"].A.iloc[0])
    assert inputs["funding_rate"].A.iloc[1] == .008
    with pytest.raises(ValueError, match="funding_delay_minutes"):
        prepare_inputs(source, timeframe_hours=1, settings=ProtocolSettings.model_validate(SETTINGS.model_dump() | {"funding_delay_minutes": 1}))


def test_funding_means_count_settlements_and_missing_intervals_stay_unavailable():
    source = market(periods=20, symbols=("A",))
    settled = pd.date_range("2024-01-01", periods=10, freq="2h", tz="UTC")
    funding = pd.DataFrame({"symbol": "A", "settlement_time": settled,
                            "available_at": settled + pd.Timedelta(minutes=1),
                            "rate": np.arange(1, 11) * .001, "interval_hours": 2., "mark_price": 100.})
    _, inputs, _ = prepare_inputs(replace(source, funding=funding), timeframe_hours=1, settings=SETTINGS)
    assert inputs["funding_mean_3"].A.iloc[:4].isna().all()
    assert inputs["funding_mean_3"].A.iloc[4:6].eq(.001).all()
    assert inputs["funding_mean_9"].A.iloc[16] == pytest.approx(.0025)
    funding.loc[2, "interval_hours"] = np.nan
    _, changed, _ = prepare_inputs(replace(source, funding=funding), timeframe_hours=1, settings=SETTINGS)
    assert changed["funding_mean_3"].A.iloc[4:10].isna().all()


def test_metrics_align_explicit_publication_and_bound_age_by_snapshot_time():
    source = market(periods=4, symbols=("A",))
    metrics = pd.DataFrame({"symbol": ["A", "A"],
                            "observed_at": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T02:00Z"]),
                            "available_at": pd.to_datetime(["2024-01-01T00:05Z", "2024-01-01T03:05Z"]),
                            "open_interest": [100, 500], "top_trader_account_ratio": [1.1, 2.],
                            "top_trader_position_ratio": [1.2, 3.], "global_account_ratio": [1.3, 4.],
                            "taker_long_short_ratio": [1.4, 5.], "secret_future": [99, 99]})
    _, inputs, _ = prepare_inputs(source, timeframe_hours=1, metrics=metrics, settings=SETTINGS)
    np.testing.assert_allclose(inputs["open_interest"].A, [100, np.nan, np.nan, np.nan], equal_nan=True)
    assert inputs["top_account_ratio"].A.iloc[0] == 1.1
    assert inputs["top_position_ratio"].A.iloc[0] == 1.2
    assert "secret_future" not in inputs
    _, longer, _ = prepare_inputs(source, timeframe_hours=1, metrics=metrics, settings=ProtocolSettings.model_validate(SETTINGS.model_dump() | {"metrics_staleness_hours": 2}))
    assert longer["open_interest"].A.iloc[3] == 500


def test_running_premium_weights_only_completed_known_hours_of_the_known_interval():
    source = market(periods=10, symbols=("A",))
    funding = pd.DataFrame({"symbol": ["A", "A"],
                            "settlement_time": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T08:00Z"]),
                            "available_at": pd.to_datetime(["2024-01-01T00:01Z", "2024-01-01T08:01Z"]),
                            "rate": [.008, .004], "interval_hours": [8, 4], "mark_price": [100, 100]})
    premium = source.klines[["symbol", "open_time", "close_time", "available_at"]].copy()
    premium["close"] = np.arange(1, 11) * .001
    _, inputs, _ = prepare_inputs(replace(source, funding=funding), timeframe_hours=1, premium=premium, settings=SETTINGS)
    assert inputs["weighted_premium"].A.iloc[2] == pytest.approx((.001 + 2 * .002 + 3 * .003) / 6)
    assert inputs["weighted_premium"].A.iloc[8] == pytest.approx(.009)
    premium.loc[3:, "close"] = 99.
    funding.loc[1, "interval_hours"] = 1
    _, changed, _ = prepare_inputs(replace(source, funding=funding), timeframe_hours=1, premium=premium, settings=SETTINGS)
    pd.testing.assert_frame_equal(inputs["weighted_premium"].iloc[:3], changed["weighted_premium"].iloc[:3])
    premium.loc[1, "available_at"] = pd.Timestamp("2024-01-01T03:05Z")
    _, delayed, _ = prepare_inputs(replace(source, funding=funding), timeframe_hours=1, premium=premium, settings=SETTINGS)
    assert delayed["weighted_premium"].A.iloc[1:3].isna().all()


def test_missing_premium_bars_read_as_unknown_never_as_zero_or_older_than_the_staleness_limit():
    source = market(periods=10, symbols=("A",))
    funding = pd.DataFrame({"symbol": ["A", "A"],
                            "settlement_time": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T08:00Z"]),
                            "available_at": pd.to_datetime(["2024-01-01T00:01Z", "2024-01-01T08:01Z"]),
                            "rate": [.008, .004], "interval_hours": [8, 4], "mark_price": [100, 100]})
    premium = source.klines[["symbol", "open_time", "close_time", "available_at"]].copy()
    premium["close"] = np.arange(1, 11) * .001
    premium = premium[~premium.close_time.isin(pd.to_datetime(["2024-01-01T03:00Z", "2024-01-01T04:00Z"]))]
    _, inputs, _ = prepare_inputs(replace(source, funding=funding), timeframe_hours=1, premium=premium, settings=SETTINGS)
    np.testing.assert_allclose(inputs["premium_close"].A, [.001, .002, .002, np.nan, .005, .006, .007, .008, .009, .01])
    np.testing.assert_allclose(inputs["weighted_premium"].A, [.001, (.001 + 2 * .002) / 3, *[np.nan] * 6, .009, (.009 + 2 * .01) / 3])


def test_missing_field_values_are_not_summed_or_last_value_filled_during_resampling():
    source = market(periods=8, symbols=("A",))
    bars = source.klines.copy()
    bars.loc[1, "quote_volume"] = np.nan
    bars.loc[3, "close"] = np.nan
    _, inputs, _ = prepare_inputs(replace(source, klines=bars), timeframe_hours=4, settings=SETTINGS)
    assert pd.isna(inputs["quote_volume"].A.iloc[0])
    assert pd.isna(inputs["close"].A.iloc[0])
    assert inputs["quote_volume"].A.iloc[1] == 400


def test_hourly_variance_does_not_read_an_unpublished_previous_close():
    source = market(periods=8, symbols=("A",))
    bars = source.klines.copy()
    bars.loc[3, "available_at"] = pd.Timestamp("2024-01-01T09:00Z")
    _, inputs, _ = prepare_inputs(replace(source, klines=bars), timeframe_hours=4, settings=SETTINGS)
    assert inputs["hourly_variance"].A.isna().all()


@pytest.mark.parametrize("duration", ["15min", "4h"])
def test_raw_price_bars_must_be_hourly(duration):
    source = market(periods=8, symbols=("A",))
    bars = source.klines.copy()
    bars["open_time"] = pd.date_range("2024-01-01", periods=8, freq=duration, tz="UTC")
    bars["close_time"] = bars.open_time + pd.Timedelta(duration)
    bars["available_at"] = bars.close_time
    with pytest.raises(ValueError, match="hourly"):
        prepare_inputs(replace(source, klines=bars), timeframe_hours=24, settings=SETTINGS)


@pytest.mark.parametrize("table", ["metrics", "premium", "funding"])
def test_observations_cannot_claim_publication_before_their_own_observation(table):
    source = market(periods=3, symbols=("A",))
    rows = pd.DataFrame({"symbol": ["A"], "available_at": pd.to_datetime(["2024-01-01T00:00Z"])})
    options = {}
    if table == "metrics":
        rows["observed_at"] = pd.Timestamp("2024-01-01T01:00Z")
        rows["open_interest"] = 100.
        options["metrics"] = rows
    elif table == "premium":
        rows["open_time"] = pd.Timestamp("2024-01-01T00:00Z")
        rows["close_time"] = pd.Timestamp("2024-01-01T01:00Z")
        rows["close"] = .001
        options["premium"] = rows
    else:
        rows["settlement_time"] = pd.Timestamp("2024-01-01T01:00Z")
        rows["rate"], rows["interval_hours"] = .001, 8
        source = replace(source, funding=rows)
    with pytest.raises(ValueError, match="publication"):
        prepare_inputs(source, timeframe_hours=1, **options, settings=SETTINGS)


def test_missing_or_future_listing_metadata_stays_unavailable():
    source = market(periods=4)
    source.metadata["symbols"]["A"] = {}
    source.metadata["symbols"]["BTCUSDT"]["listed_at"] = "2024-01-01T03:00:00Z"
    _, inputs, _ = prepare_inputs(source, timeframe_hours=1, settings=SETTINGS)
    assert inputs["listing_time_hours"].A.isna().all()
    assert inputs["listing_time_hours"].BTCUSDT.iloc[:2].isna().all()
    assert inputs["listing_time_hours"].BTCUSDT.iloc[2:].notna().all()


@pytest.mark.parametrize("staleness", [{"funding": np.inf}, {"metrics": -1}, {"unknown": 1}, {"funding": True}])
def test_protocol_settings_require_explicit_finite_named_staleness_limits(staleness):
    with pytest.raises(ValueError, match="staleness"):
        ProtocolSettings.model_validate(SETTINGS.model_dump() | {f"{name}_staleness_hours": value for name, value in staleness.items()})


@pytest.mark.parametrize("timeframe", [True, False, .25, .5, 3, np.inf, np.nan])
def test_adapter_rejects_unsupported_or_non_numeric_timeframes(timeframe):
    with pytest.raises(ValueError, match="timeframe"):
        prepare_inputs(market(), timeframe_hours=timeframe, settings=SETTINGS)


def test_eligibility_requires_explicit_booleans_instead_of_truthy_strings():
    source = market()
    rows = source.eligibility.copy()
    rows["eligible"] = "false"
    with pytest.raises(ValueError, match="Eligibility"):
        prepare_inputs(replace(source, eligibility=rows), timeframe_hours=1, settings=SETTINGS)


def test_late_older_snapshot_does_not_replace_a_newer_already_known_snapshot():
    metrics = pd.DataFrame({"symbol": ["A", "A"],
                            "observed_at": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T02:00Z"]),
                            "available_at": pd.to_datetime(["2024-01-01T03:30Z", "2024-01-01T02:05Z"]),
                            "open_interest": [100., 200.]})
    _, inputs, _ = prepare_inputs(market(periods=4, symbols=("A",)), timeframe_hours=1,
                                  metrics=metrics, settings=ProtocolSettings.model_validate(SETTINGS.model_dump() | {"metrics_staleness_hours": 4}))
    assert inputs["open_interest"].A.iloc[2:].tolist() == [200, 200]


@pytest.mark.parametrize("table", ["funding", "metrics", "premium"])
def test_duplicate_observations_are_rejected_even_with_different_publication_times(table):
    source = market(periods=4, symbols=("A",))
    rows = pd.DataFrame({"symbol": ["A", "A"],
                         "available_at": pd.to_datetime(["2024-01-01T02:05Z", "2024-01-01T03:05Z"])})
    options = {}
    if table == "funding":
        rows["settlement_time"], rows["rate"], rows["interval_hours"] = pd.Timestamp("2024-01-01T02:00Z"), .001, 8
        source = replace(source, funding=rows)
    elif table == "metrics":
        rows["observed_at"], rows["open_interest"] = pd.Timestamp("2024-01-01T02:00Z"), 100.
        options["metrics"] = rows
    else:
        rows["open_time"], rows["close_time"], rows["close"] = pd.Timestamp("2024-01-01T01:00Z"), pd.Timestamp("2024-01-01T02:00Z"), .001
        options["premium"] = rows
    with pytest.raises(ValueError, match="unique"):
        prepare_inputs(source, timeframe_hours=1, **options, settings=SETTINGS)


def test_all_adapter_sources_pass_future_perturbation_and_availability_truncation():
    from swarms.trading.causality import assert_causal

    source = market(periods=24, symbols=("A",))
    settled = pd.date_range("2024-01-01", periods=4, freq="8h", tz="UTC")
    published = settled + pd.to_timedelta([10, 570, 10, 10], unit="min")
    funding = pd.DataFrame({"symbol": "A", "settlement_time": settled, "available_at": published,
                            "rate": [.001, .002, .003, .004], "interval_hours": 8., "mark_price": 100.}).sort_values("available_at")
    premium = source.klines[["symbol", "open_time", "close_time", "available_at"]].copy()
    premium["close"] = np.arange(24) * .001
    metrics = source.klines[["symbol", "close_time", "available_at"]].rename(columns={"close_time": "observed_at"})
    metrics["available_at"] += pd.Timedelta(minutes=5)
    metrics["open_interest"] = np.arange(24) + 100.
    raw = {"klines": source.klines.set_index("close_time", drop=False),
           "funding": funding.set_index("available_at", drop=False),
           "premium": premium.set_index("close_time", drop=False),
           "metrics": metrics.set_index("available_at", drop=False)}

    def evaluate(values):
        values = {name: frame.reset_index(drop=True) for name, frame in values.items()}
        _, panels, _ = prepare_inputs(replace(source, klines=values["klines"], funding=values["funding"]),
                                      timeframe_hours=1, premium=values["premium"], metrics=values["metrics"], settings=SETTINGS)
        return pd.concat(panels, axis=1)

    assert_causal(evaluate, raw)


def test_complete_committed_fixture_supplies_only_canonical_causal_strategy_sources():
    from tests.fixture_window import load_fixture_window
    from swarms.trading.strategy import SOURCE_SETS

    window = load_fixture_window()
    bars, metadata = window.tables["klines"], window.metadata
    volume = bars.groupby([bars.open_time.dt.floor("D"), "symbol"]).quote_volume.sum().unstack()
    prior = volume.rolling(30).median().shift(1)
    eligibility = pd.DataFrame([
        {"day": day, "symbol": symbol,
         "eligible": bool(prior.at[day, symbol] >= 10_000_000 and
                          pd.Timestamp(info["listed_at"]) <= day - pd.Timedelta(days=30) and
                          (not info["delisted_at"] or day < pd.Timestamp(info["delisted_at"]))) }
        for day in prior.index for symbol, info in metadata["symbols"].items()
    ])
    source = MarketData(bars, window.tables["mark_prices"], window.tables["funding"], eligibility, metadata)
    resampled, inputs, eligible = prepare_inputs(source, timeframe_hours=4,
                                                premium=window.tables["premium_index"], metrics=window.tables["metrics"], settings=SETTINGS)
    assert eligible.shape == (540, 42)
    assert set(inputs) <= set(SOURCE_SETS)
    assert all(frame.index.equals(eligible.index) and frame.columns.equals(eligible.columns) for frame in inputs.values())
    assert all(not np.isinf(frame.to_numpy()).any() for frame in inputs.values())
    assert inputs["weighted_premium"].notna().sum().min() > 100
    assert inputs["funding_mean_9"].notna().sum().min() > 100
    assert resampled.mark_prices.equals(source.mark_prices)
    from swarms.trading.strategy import run_strategy
    from swarms.trading.results import RunResult

    spec = {"timeframe_hours": 4, "input_sets": ["P", "F"],
            "nodes": [
                {"id": "forecast", "block": "predicted_funding",
                 "inputs": {"weighted_premium": "$weighted_premium", "interval_hours": "$interval_hours"}},
                {"id": "event", "block": "gt", "inputs": {"x": "forecast"}, "params": {"threshold": 0}},
            ], "long": "event", "entry": {"trigger": "edge"},
            "exits": [{"kind": "horizon", "hours": 24}]}
    result = run_strategy(resampled, spec, inputs, eligible,
                          start=pd.Timestamp(metadata["scoring_start"]).date(), end=pd.Timestamp(metadata["end"]).date(), settings=SETTINGS)
    assert result.entry_days
    assert len(result.entry_days) == len(result.coins_per_entry_day)
    assert max(result.coins_per_entry_day) > 1
    assert len(result.daily_returns(.0005)) == 60
    assert RunResult.from_json(result.to_json()) == result
    assert metadata["cases"]["illiquid"] not in {trade.symbol for trade in result.trades}


def test_pandas_evaluates_large_arrays_with_numexpr_as_window_1_was_built():
    """Window-scale source panels pass through it, and its x ** 2 differs from numpy's in the last bit on some values."""
    import numexpr

    values = np.random.default_rng(0).normal(0, .01, 1_000_001)
    assert np.array_equal((pd.Series(values) ** 2).to_numpy(), numexpr.evaluate("a ** b", local_dict={"a": values, "b": 2}))
