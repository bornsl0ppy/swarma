import numpy as np
import pandas as pd
import pytest

from swarms.trading.block_features import building_blocks


def panel(values, *, hours=1):
    return pd.DataFrame({"A": values}, index=pd.date_range("2024-01-01", periods=len(values), freq=f"{hours}h", tz="UTC"))


def evaluate(name, inputs, *, timeframe_hours=1, **parameters):
    block = next(block for block in building_blocks() if block.name == name)
    params = {name: parameter.default for name, parameter in block.parameters.items()} | parameters
    eligible = pd.DataFrame(True, index=next(iter(inputs.values())).index, columns=next(iter(inputs.values())).columns)
    return block.evaluate(inputs, params, eligible, timeframe_hours)


def test_donchian_position_uses_completed_highs_and_lows_and_requires_a_full_window():
    inputs = {"high": panel([11, 13, 12, 14, 14]), "low": panel([9, 10, 10, 11, 11]),
              "close": panel([10, 12, 11, 13, 14])}
    actual = evaluate("donchian_pos", inputs, hours=4)
    assert actual.iloc[:3].isna().all().all()
    assert actual.iloc[3, 0] == pytest.approx(.8)
    assert actual.iloc[4, 0] == pytest.approx(1.)


def test_distance_to_high_reads_highs_and_converts_hours_to_decision_bars():
    actual = evaluate("hmom", {"high": panel([12, 16, 15], hours=4),
                               "close": panel([10, 12, 14], hours=4)},
                      timeframe_hours=4, hours=8)
    assert pd.isna(actual.iloc[0, 0])
    assert actual.iloc[1, 0] == pytest.approx(np.log(12 / 16))
    assert actual.iloc[2, 0] == pytest.approx(np.log(14 / 16))


def test_efficiency_ratio_needs_an_unbroken_window_of_price_changes():
    actual = evaluate("efficiency_ratio", {"close": panel([10, 11, 10, 12, 13, np.nan, 14, 15, 16, 17, 18])}, hours=4)
    assert actual.iloc[4, 0] == pytest.approx(3 / 5)
    assert actual.iloc[5:10].isna().all().all()
    assert actual.iloc[10, 0] == 1


def test_amihud_is_log_of_mean_absolute_return_per_quote_volume():
    actual = evaluate("amihud", {"returns": panel([.1, -.2, .3, -.4, .1]),
                                 "quote_volume": panel([10, 10, 10, 10, 0])}, hours=4)
    assert actual.iloc[3, 0] == pytest.approx(np.log(.025))
    assert pd.isna(actual.iloc[4, 0])


def test_taker_imbalance_uses_log_ratio_of_sums_and_rejects_impossible_volume():
    actual = evaluate("taker_imbalance", {"taker_buy_quote_volume": panel([1, 6, 2, 7, 20]),
                                          "quote_volume": panel([2, 8, 3, 10, 10])}, hours=4)
    assert actual.iloc[3, 0] == pytest.approx(np.log(16 / 7))
    assert pd.isna(actual.iloc[4, 0])


@pytest.mark.parametrize("name,port", [("amihud", "quote_volume"), ("taker_imbalance", "quote_volume"),
                                       ("taker_imbalance", "taker_buy_quote_volume")])
def test_an_unknown_trade_flow_leaves_every_window_that_holds_it_unknown(name, port):
    data = {"returns": panel([.1, -.2, .3, -.4, .1, .2, -.1, .3]), "quote_volume": panel([10.] * 8),
            "taker_buy_quote_volume": panel([6.] * 8)}
    data[port].iloc[3, 0] = np.nan
    block = next(block for block in building_blocks() if block.name == name)
    actual = evaluate(name, {key: data[key] for key in block.inputs}, hours=4)
    assert actual.iloc[3:7].isna().all().all()
    assert actual.iloc[7].notna().all()


def test_realized_variance_sums_preaggregated_hourly_squares_without_resquaring():
    actual = evaluate("realized_var", {"x": panel([.01, .02, .03, np.nan, .04, .05], hours=4)},
                      timeframe_hours=4, hours=8)
    np.testing.assert_allclose(actual.A, [np.nan, .03, .05, np.nan, np.nan, .09], equal_nan=True)


def test_atr_seeds_wilder_mean_from_full_true_ranges_and_resets_after_missing_bars():
    inputs = {"high": panel([11, 13, 13, 15] + [15] * 13 + [np.nan] + [15] * 18),
              "low": panel([9, 10, 9, 10] + [10] * 13 + [np.nan] + [10] * 18),
              "close": panel([10, 12, 11, 14] + [12] * 13 + [np.nan] + [12] * 18)}
    actual = evaluate("atr", inputs, hours=4)
    assert actual.iloc[:15].isna().all().all()
    seeded = (2 + 3 + 4 + 5) / 4
    expected = 5 + (seeded - 5) * (.75 ** 12)
    assert actual.iloc[15, 0] == pytest.approx(expected)
    assert actual.iloc[17:33].isna().all().all()
    assert actual.iloc[33, 0] == pytest.approx(5)


def test_rsi_uses_wilder_gains_losses_and_defines_flat_and_one_sided_series():
    close = panel([10, 12, 11, 13, 12, 14, 13, 15, 14])
    actual = evaluate("rsi", {"close": close}, hours=2)
    assert actual.iloc[:8].isna().all().all()
    gain, loss = 1., .5
    for change in [2, -1, 2, -1, 2, -1]:
        gain = (gain + max(change, 0)) / 2
        loss = (loss + max(-change, 0)) / 2
    assert actual.iloc[8, 0] == pytest.approx(100 * gain / (gain + loss))
    assert evaluate("rsi", {"close": panel([10] * 9)}, hours=2).iloc[-1, 0] == 50
    assert evaluate("rsi", {"close": panel(range(10, 19))}, hours=2).iloc[-1, 0] == 100
    assert evaluate("rsi", {"close": panel(range(19, 10, -1))}, hours=2).iloc[-1, 0] == 0


@pytest.mark.parametrize("kind,variance", [
    ("parkinson", .2 ** 2 / (4 * np.log(2))),
    ("garman_klass", .5 * .2 ** 2 - (2 * np.log(2) - 1) * .05 ** 2),
    ("rogers_satchell", .1 * (.1 - .05) + (-.1) * (-.1 - .05)),
])
def test_range_volatility_returns_per_bar_volatility_from_complete_ohlc(kind, variance):
    inputs = {name: panel([100 * np.exp(value)] * 4) for name, value in
              {"open": 0., "high": .1, "low": -.1, "close": .05}.items()}
    actual = evaluate("range_vol", inputs, kind=kind, hours=4)
    assert actual.iloc[:3].isna().all().all()
    assert actual.iloc[3, 0] == pytest.approx(np.sqrt(variance))


def test_yang_zhang_uses_opening_jumps_and_centered_sample_variances():
    opened = np.array([100, 105, 103, 108, 110.])
    closed = np.array([102, 104, 107, 109, 112.])
    inputs = {"open": panel(opened), "close": panel(closed),
              "high": panel(np.maximum(opened, closed) + 1),
              "low": panel(np.minimum(opened, closed) - 1)}
    actual = evaluate("range_vol", inputs, kind="yang_zhang", hours=4)
    opening = np.log(opened[1:] / closed[:-1])
    change = np.log(closed[1:] / opened[1:])
    upper = np.log(inputs["high"].A.to_numpy()[1:] / opened[1:])
    lower = np.log(inputs["low"].A.to_numpy()[1:] / opened[1:])
    rogers_satchell = np.mean(upper * (upper - change) + lower * (lower - change))
    weight = .34 / (1.34 + 5 / 3)
    expected = np.var(opening, ddof=1) + weight * np.var(change, ddof=1) + (1 - weight) * rogers_satchell
    assert actual.iloc[:4].isna().all().all()
    assert actual.iloc[4, 0] == pytest.approx(np.sqrt(expected))


def test_max_return_averages_largest_daily_returns_in_the_declared_window():
    actual = evaluate("max_return", {"x": panel([-.2, .1, .3, -.1, .5, .2, .4], hours=24)},
                      timeframe_hours=24, hours=168, count=3)
    assert actual.iloc[:6].isna().all().all()
    assert actual.iloc[6, 0] == pytest.approx(.4)
    block = next(block for block in building_blocks() if block.name == "max_return")
    assert block.timeframes == (24,)


def test_skew_uses_full_daily_window_and_adjusted_fisher_sample_skewness():
    values = np.array([-.1, .2, .3, .4])
    actual = evaluate("skew", {"x": panel(values, hours=24)}, timeframe_hours=24, hours=96)
    centered = values - values.mean()
    expected = 4 / (3 * 2) * np.sum((centered / values.std(ddof=1)) ** 3)
    assert actual.iloc[:3].isna().all().all()
    assert actual.iloc[3, 0] == pytest.approx(expected)


def test_funding_per_hour_never_infers_a_missing_interval():
    actual = evaluate("per_hour", {"funding": panel([.008, .008, .008, .008]),
                                  "interval_hours": panel([8, 4, 1, np.nan])})
    np.testing.assert_allclose(actual.A, [.001, .002, .008, np.nan], equal_nan=True)


def test_predicted_funding_uses_fixed_clamp_and_reports_per_hour():
    actual = evaluate("predicted_funding", {"weighted_premium": panel([0., .001, -.001, .001]),
                                           "interval_hours": panel([8, 4, 1, np.nan])})
    np.testing.assert_allclose(actual.A, [.0001 / 8, .0005 / 8, -.0005 / 8, np.nan], equal_nan=True)


def test_clock_features_use_utc_decision_closes_and_causally_known_schedule():
    clock = panel([1, 1, 1, 1])
    clock.index = pd.date_range("2024-01-07T23:00:00Z", periods=4, freq="h")
    epoch_hours = clock.index.as_unit("ns").asi8 / 3.6e12
    next_settlement = clock.copy()
    next_settlement["A"] = [epoch_hours[0] + 1, epoch_hours[1], epoch_hours[2] - 1, np.nan]
    assert evaluate("hour_of_day", {"x": clock}).A.tolist() == [23, 0, 1, 2]
    assert evaluate("day_of_week", {"x": clock}).A.tolist() == [6, 0, 0, 0]
    remaining = evaluate("hours_to_funding", {"next_funding_time_hours": next_settlement})
    np.testing.assert_allclose(remaining.A, [1, 0, np.nan, np.nan], equal_nan=True)
    listing = clock.copy()
    listing["A"] = epoch_hours - 30 * 24
    assert evaluate("perp_age", {"listing_time_hours": listing}).A.eq(30).all()


def test_declared_feature_input_gaps_invalidate_the_full_window():
    inputs = {"high": panel([12.] * 8), "low": panel([8.] * 8), "close": panel([10., 10., 10., np.nan, 10., 10., 10., 10.])}
    actual = evaluate("donchian_pos", inputs, hours=4)
    assert actual.iloc[3:7].isna().all().all()
    assert actual.iloc[7, 0] == .5


def test_feature_registry_publishes_defaults_history_and_duration_warmup():
    for block in building_blocks():
        assert block.references, block.name
        assert all(reference.title and reference.url and reference.sample_period for reference in block.references)
        assert all(parameter.default in parameter.grid for parameter in block.parameters.values())
    blocks = {block.name: block for block in building_blocks()}
    assert blocks["donchian_pos"].warmup({"hours": 24}, 4) == 5
    assert blocks["atr"].warmup({"hours": 24}, 4) == 23
    assert blocks["rsi"].warmup({"hours": 24}, 4) == 24
    assert blocks["range_vol"].warmup({"hours": 24, "kind": "yang_zhang"}, 4) == 6


def test_yang_zhang_rejects_one_bar_during_spec_warmup_validation():
    block = next(block for block in building_blocks() if block.name == "range_vol")
    with pytest.raises(ValueError, match="two decision bars"):
        block.warmup({"hours": 24, "kind": "yang_zhang"}, 24)
