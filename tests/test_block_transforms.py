import numpy as np
import pandas as pd
import pytest

from swarms.trading.block_transforms import building_blocks


def panel(values, columns=None):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    return pd.DataFrame(values, index=pd.date_range('2024-01-01', periods=len(values), freq='h', tz='UTC'),
                        columns=columns or [f'C{i}' for i in range(values.shape[1])])


def evaluate(name, inputs, *, eligible=None, timeframe_hours=1, **parameters):
    block = next(block for block in building_blocks() if block.name == name)
    params = {name: spec.default for name, spec in block.parameters.items()} | parameters
    if eligible is None:
        eligible = pd.DataFrame(True, index=next(iter(inputs.values())).index,
                                columns=next(iter(inputs.values())).columns)
    return block.evaluate(inputs, params, eligible, timeframe_hours)


def test_lag_and_changes_do_not_fill_missing_prices():
    values = panel([1, 2, np.nan, 8, 16])
    np.testing.assert_allclose(evaluate('lag', {'x': values}, hours=1).C0, [np.nan, 1, 2, np.nan, 8], equal_nan=True)
    np.testing.assert_allclose(evaluate('diff', {'x': values}, hours=1).C0, [np.nan, 1, np.nan, np.nan, 8], equal_nan=True)
    np.testing.assert_allclose(evaluate('pct', {'x': values}, hours=1).C0, [np.nan, 1, np.nan, np.nan, 1], equal_nan=True)
    np.testing.assert_allclose(evaluate('logret', {'x': values}, hours=1).C0, [np.nan, np.log(2), np.nan, np.nan, np.log(2)], equal_nan=True)


def test_ratios_require_nonzero_denominators_and_complete_sum_windows():
    a, b = panel([2, 4, np.nan, 8]), panel([1, 0, 2, 4])
    np.testing.assert_allclose(evaluate('ratio', {'a': a, 'b': b}).C0, [2, np.nan, np.nan, 2], equal_nan=True)
    np.testing.assert_allclose(evaluate('spread', {'a': a, 'b': b}).C0, [1, 4, np.nan, 4], equal_nan=True)
    np.testing.assert_allclose(evaluate('sum_ratio', {'a': a, 'b': b}, hours=2).C0, [np.nan, 6, np.nan, np.nan], equal_nan=True)


@pytest.mark.parametrize('reducer,expected', [('mean', 3), ('median', 3), ('sum', 9), ('std', 2),
                                              ('min', 1), ('max', 5), ('quantile', 1.8)])
def test_rolling_reducers_use_the_full_gapped_window(reducer, expected):
    values = panel([1, 3, 5, 99, np.nan, 100])
    result = evaluate('roll', {'x': values}, hours=3, gap_hours=1, reducer=reducer, quantile=.2)
    assert result.C0.iloc[:3].isna().all()
    assert result.C0.iloc[3] == pytest.approx(expected)
    assert pd.isna(result.C0.iloc[5])


@pytest.mark.parametrize('name,alpha', [('ema', 2 / 3), ('rma', .5)])
def test_recursive_smoothers_reset_after_missing_and_require_four_spans(name, alpha):
    values = panel([1, 2, 3, 4, 5, 6, 7, 8, np.nan, 100, 100, 100, 100, 100, 100, 100, 100])
    result = evaluate(name, {'x': values}, hours=2).C0
    expected = 1
    for value in range(2, 9):
        expected = alpha * value + (1 - alpha) * expected
    assert result.iloc[:7].isna().all()
    assert result.iloc[7] == pytest.approx(expected)
    assert result.iloc[8:16].isna().all()
    assert result.iloc[16] == 100
    block = next(block for block in building_blocks() if block.name == name)
    assert block.warmup({'hours': 2}, 1) == 7


def test_weighted_and_hull_averages_weight_recent_observations():
    values = panel([1, 2, 3, 4, 5, 6])
    weighted = evaluate('wma', {'x': values}, hours=3).C0
    np.testing.assert_allclose(weighted, [np.nan, np.nan, 14/6, 20/6, 26/6, 32/6], equal_nan=True)
    hull = evaluate('hma', {'x': values}, hours=4).C0
    assert hull.iloc[:4].isna().all()
    assert hull.iloc[4] == pytest.approx(5)
    assert hull.iloc[5] == pytest.approx(6)


def test_time_series_normalization_excludes_gapped_current_values_and_counts_strict_ties():
    values = panel([1, 3, 5, 5, 99])
    normalized = evaluate('ts_z', {'x': values}, hours=3, gap_hours=1).C0
    assert normalized.iloc[3] == pytest.approx(1)
    percentiles = evaluate('ts_pct', {'x': values}, hours=3).C0
    assert percentiles.iloc[:3].isna().all()
    assert percentiles.iloc[3] == pytest.approx(2/3)
    assert percentiles.iloc[4] == 1
    assert evaluate('ts_z', {'x': panel([1, 1, 1, 1])}, hours=3).C0.isna().all()


def test_time_series_residuals_freeze_prior_window_exposure_before_current_shock():
    y = panel([1, 2, 3, 10, 4])
    x = panel([5, 7, 9, 28, 11])
    residual = evaluate('ts_resid', {'x': x, 'y': y}, hours=3).C0
    alpha = evaluate('resid', {'x': x, 'y': y}, hours=3).C0
    assert residual.iloc[:3].isna().all()
    assert residual.iloc[3] == pytest.approx(5)
    assert alpha.iloc[3] == pytest.approx(8)
    assert evaluate('resid', {'x': x, 'y': panel([1] * 5)}, hours=3).C0.isna().all()


def test_cross_sectional_transforms_mask_ineligible_coins_and_average_ties():
    values = panel([[1, 3, 3, 100]])
    eligible = pd.DataFrame([[True, True, True, False]], index=values.index, columns=values.columns)
    np.testing.assert_allclose(evaluate('cs_rank', {'x': values}, eligible=eligible).iloc[0], [1/3, 2.5/3, 2.5/3, np.nan], equal_nan=True)
    np.testing.assert_allclose(evaluate('cs_demean', {'x': values}, eligible=eligible).iloc[0], [-4/3, 2/3, 2/3, np.nan], equal_nan=True)
    np.testing.assert_allclose(evaluate('cs_z', {'x': values}, eligible=eligible).iloc[0], np.array([-4/3, 2/3, 2/3, np.nan])/np.sqrt(4/3), equal_nan=True)
    np.testing.assert_allclose(evaluate('cs_winsor', {'x': values}, eligible=eligible, quantile=.2).iloc[0], [1.8, 3, 3, np.nan], equal_nan=True)


def test_cross_sectional_residual_fits_only_eligible_paired_values():
    y, x = panel([[1, 2, 3, 100], [1, 1, 1, 1]]), panel([[6, 5, 10, 1000], [1, 2, 3, 4]])
    eligible = pd.DataFrame([[True, True, True, False]] * 2, index=x.index, columns=x.columns)
    result = evaluate('cs_resid', {'x': x, 'y': y}, eligible=eligible)
    np.testing.assert_allclose(result.iloc[0], [1, -2, 1, np.nan], equal_nan=True)
    assert result.iloc[1].isna().all()


def test_seasonal_baseline_reads_only_complete_prior_matching_phases():
    values = panel([1, 10, 3, 30, 100, 1000, 99, 999])
    result = evaluate('seasonal_base', {'x': values}, period_hours=2, count=2).C0
    np.testing.assert_allclose(result, [np.nan, np.nan, np.nan, np.nan, 2, 20, 51.5, 515], equal_nan=True)


@pytest.mark.parametrize('name,expected', [('abs', [2, 0, 3, np.nan]), ('sign', [-1, 0, 1, np.nan]),
                                          ('negate', [2, 0, -3, np.nan]), ('log1p', [np.nan, 0, np.log(4), np.nan]),
                                          ('clip', [-1, 0, 1, np.nan])])
def test_scalar_transforms_preserve_unavailable_values_and_log_domain(name, expected):
    values = panel([-2, 0, 3, np.nan])
    np.testing.assert_allclose(evaluate(name, {'x': values}).C0, expected, equal_nan=True)


def test_market_reducers_use_only_present_eligible_values_and_count_empty_universe_as_zero():
    values = panel([[1, 3, 100], [1, np.nan, 100], [1, 3, 100]], ['BTCUSDT', 'ETHUSDT', 'ALT'])
    eligible = pd.DataFrame([[True, True, False], [True, True, False], [False, False, False]], index=values.index, columns=values.columns)
    for name, expected in [('cs_mean', [2, 1, np.nan]), ('cs_median', [2, 1, np.nan]),
                           ('cs_std', [np.sqrt(2), np.nan, np.nan]), ('count', [2, 1, 0]),
                           ('coin', [1, 1, 1])]:
        np.testing.assert_allclose(evaluate(name, {'x': values}, eligible=eligible), expected, equal_nan=True)
    conditions = values.gt(1).astype('boolean').where(values.notna())
    np.testing.assert_allclose(evaluate('breadth', {'cond': conditions}, eligible=eligible), [.5, 0, np.nan], equal_nan=True)


@pytest.mark.parametrize('name,expected', [('gt', [False, False, True]), ('ge', [False, True, True]),
                                          ('lt', [True, False, False]), ('le', [True, True, False])])
def test_scalar_comparisons_preserve_missing_and_exact_boundaries(name, expected):
    values = panel([-1, 0, 1, np.nan])
    result = evaluate(name, {'x': values}, threshold=0).C0
    assert result.iloc[:3].tolist() == expected
    assert pd.isna(result.iloc[3])
    assert str(result.dtype) == 'boolean'


@pytest.mark.parametrize('name,expected', [('above', [False, False, True]), ('at_least', [False, True, True]),
                                          ('below', [True, False, False]), ('at_most', [True, True, False])])
def test_pairwise_comparisons_preserve_both_missing_operands(name, expected):
    a, b = panel([-1, 0, 1, np.nan, 1]), panel([0, 0, 0, 0, np.nan])
    result = evaluate(name, {'a': a, 'b': b}).C0
    assert result.iloc[:3].tolist() == expected
    assert result.iloc[3:].isna().all()


def test_interval_and_crossing_conditions_require_observed_prior_values():
    a, b = panel([-1, 0, 1, 1, -1, np.nan, 1]), panel([0] * 7)
    between = evaluate('between', {'x': a}, lower=0, upper=1).C0
    assert between.iloc[:5].tolist() == [False, True, True, True, False]
    assert pd.isna(between.iloc[5])
    above = evaluate('crosses_above', {'a': a, 'b': b}).C0
    below = evaluate('crosses_below', {'a': a, 'b': b}).C0
    assert above.iloc[1:5].tolist() == [False, True, False, False]
    assert below.iloc[1:5].tolist() == [False, False, False, True]
    assert above.iloc[[0, 5, 6]].isna().all()


def test_rank_conditions_select_named_tail_with_minimum_count_and_no_arbitrary_tie_break():
    values = panel([[1, 2, 3, 4, 5], [1, 1, 1, 1, 1], [1, 2, 3, np.nan, np.nan]])
    top = evaluate('top', {'x': values}, quantile=.2, min_count=1)
    bottom = evaluate('bottom', {'x': values}, quantile=.2, min_count=1)
    assert top.iloc[0].tolist() == [False, False, False, False, True]
    assert bottom.iloc[0].tolist() == [True, False, False, False, False]
    assert not top.iloc[1].any() and not bottom.iloc[1].any()
    assert not evaluate('top', {'x': values}, quantile=.2, min_count=2).fillna(False).to_numpy().any()
    assert bottom.iloc[2, :3].tolist() == [False, False, False]
    assert bottom.iloc[2, 3:].isna().all()


def test_boolean_combinators_decide_with_an_unknown_side_only_when_the_other_side_settles_it():
    a = panel([1, 1, 0, np.nan, np.nan]).astype('boolean')
    b = panel([1, 0, 0, 1, 0]).astype('boolean')
    def shown(values):
        return [None if pd.isna(value) else bool(value) for value in values]

    assert shown(evaluate('and', {'a': a, 'b': b}).C0) == [True, False, False, None, False]
    assert shown(evaluate('or', {'a': a, 'b': b}).C0) == [True, True, False, True, None]
    assert evaluate('not', {'cond': a}).C0.iloc[:3].tolist() == [False, False, True]
    for name, inputs in [('not', {'cond': a}), ('regime', {'cond': a})]:
        assert pd.isna(evaluate(name, inputs).C0.iloc[-1])
    persistent = evaluate('persist', {'cond': a}, count=2).C0
    assert pd.isna(persistent.iloc[0]) and pd.isna(persistent.iloc[-1])
    assert persistent.iloc[1:3].tolist() == [True, False]


def test_calendar_conditions_use_utc_wall_clock_and_stable_epoch_anchored_phases():
    values = panel(np.ones((168, 2)))
    hourly = evaluate('hour_in', {'x': values}, hours=(0, 12))
    assert hourly.C0[hourly.C0].index.hour.tolist() == [0, 12] * 7
    weekdays = evaluate('weekday_in', {'x': values}, weekdays=(0, 1, 2, 3, 4))
    assert weekdays.C0.groupby(values.index.dayofweek).all().tolist() == [True, True, True, True, True, False, False]
    scheduled = evaluate('every', {'x': values}, hours=24, phase_hours=8)
    assert scheduled.C0[scheduled.C0].index.hour.tolist() == [8] * 7
    shifted = values.copy()
    shifted.index = shifted.index.tz_convert('Europe/Prague')
    pd.testing.assert_frame_equal(evaluate('hour_in', {'x': shifted}, hours=(0, 12)).set_axis(values.index), hourly)


@pytest.mark.parametrize('name', ['lag', 'pct', 'sum_ratio', 'roll', 'ema', 'rma', 'wma', 'hma',
                                'ts_z', 'ts_pct', 'ts_resid', 'resid', 'seasonal_base', 'crosses_above', 'persist'])
def test_declared_warmup_matches_first_usable_observation(name):
    block = next(block for block in building_blocks() if block.name == name)
    values = panel(np.random.default_rng(615).lognormal(size=(800, 2)))
    inputs = {name: values.gt(1).astype('boolean') if kind == 'bool' else values for name, kind in block.inputs.items()}
    parameters = {name: spec.default for name, spec in block.parameters.items()}
    result = evaluate(block.name, inputs)
    first_usable = np.flatnonzero(result.notna().any(axis=1))[0]
    assert block.warmup(parameters, 1) == first_usable


def test_named_market_coin_remains_context_when_it_is_outside_trading_universe():
    values = panel([[10, 20], [np.nan, 30]], ['BTCUSDT', 'ALT'])
    eligible = pd.DataFrame([[False, True]] * 2, index=values.index, columns=values.columns)
    np.testing.assert_allclose(evaluate('coin', {'x': values}, eligible=eligible), [10, np.nan], equal_nan=True)


def test_wilder_average_uses_a_simple_mean_seed_after_each_gap():
    segment = [1, 3, 8, 4, 9, 5, 2, 7, 6, 10, 3, 12]
    values = panel([*segment, np.nan, *segment])
    result = evaluate('rma', {'x': values}, hours=3).C0
    expected = 4
    for value in segment[3:]:
        expected += (value - expected) / 3
    assert result.iloc[:11].isna().all()
    assert result.iloc[11] == pytest.approx(expected)
    assert result.iloc[12:24].isna().all()
    assert result.iloc[24] == pytest.approx(expected)


def test_rank_tail_allows_a_wider_hysteresis_exit_condition():
    values = panel([np.arange(10)])
    block = next(block for block in building_blocks() if block.name == 'top')
    assert .6 in block.parameters['quantile'].grid
    assert evaluate('top', {'x': values}, quantile=.6, min_count=2).iloc[0].tolist() == [False] * 4 + [True] * 6


def test_flat_rank_rows_have_no_tails_and_boundary_ties_use_average_rank():
    values = panel([[1, 1, 1, 1, 1], [1, 2, 3, 3, 3]])
    for name in ('top', 'bottom'):
        assert not evaluate(name, {'x': values}, quantile=.5, min_count=1).iloc[0].any()
    assert evaluate('top', {'x': values}, quantile=.2, min_count=1).iloc[1].tolist() == [False] * 5
    assert evaluate('bottom', {'x': values}, quantile=.2, min_count=1).iloc[1].tolist() == [True, False, False, False, False]


def test_scalar_offset_preserves_subtraction_rounding_and_missing_values():
    values = panel([.55, 1, np.nan])
    result = evaluate('offset', {'x': values}, value=.5).C0
    assert result.iloc[0] == .55 - .5
    assert result.iloc[0] > .05
    assert result.iloc[1] == .5
    assert pd.isna(result.iloc[2])


def test_where_takes_a_where_the_condition_holds_and_b_where_it_does_not():
    cond = panel([1, 0, np.nan, 1]).astype('boolean')
    a, b = panel([1, 2, 3, np.nan]), panel([10, 20, 30, 40])
    np.testing.assert_allclose(evaluate('where', {'cond': cond, 'a': a, 'b': b}).C0, [1, 20, np.nan, np.nan],
                               equal_nan=True)


def test_mask_keeps_x_where_the_condition_holds_and_leaves_every_other_value_missing():
    x, cond = panel([1, 2, 3, np.nan]), panel([1, 0, np.nan, 1]).astype('boolean')
    np.testing.assert_allclose(evaluate('mask', {'x': x, 'cond': cond}).C0, [1, np.nan, np.nan, np.nan], equal_nan=True)


def test_multiply_and_add_combine_two_series_and_stay_missing_when_either_is():
    a, b = panel([2, 0, np.nan, 3]), panel([4, np.nan, 1, -1])
    np.testing.assert_allclose(evaluate('multiply', {'a': a, 'b': b}).C0, [8, np.nan, np.nan, -3], equal_nan=True)
    np.testing.assert_allclose(evaluate('add', {'a': a, 'b': b}).C0, [6, np.nan, np.nan, 2], equal_nan=True)


def test_constant_gives_its_value_for_every_coin_on_every_bar():
    eligible = pd.DataFrame(True, index=panel([0, 0, 0]).index, columns=['C0', 'C1'])
    result = evaluate('constant', {}, eligible=eligible, value=.5)
    assert result.shape == (3, 2) and result.eq(.5).all().all()


def test_latch_holds_the_latest_set_or_reset_within_its_hours_and_is_missing_without_one():
    set_ = panel([[0, 1], [1, 0], [0, np.nan], [0, 0], [0, 0], [0, 0], [1, 0], [1, 0], [0, 0]]).astype('boolean')
    reset = panel([[0, 0], [0, 0], [0, 0], [1, 0], [0, 0], [0, 0], [0, 0], [1, 0], [0, 0]]).astype('boolean')
    latched = evaluate('latch', {'set': set_, 'reset': reset}, hours=3)

    def shown(values):
        return [None if pd.isna(value) else bool(value) for value in values]

    assert shown(latched.C0) == [None, True, True, False, False, False, True, False, False]
    assert shown(latched.C1) == [True, True, None, None, None, None, None, None, None]


@pytest.mark.parametrize('name,inputs,params', [
    ('latch', ('set', 'reset'), {'hours': 5}),
    ('event_reduce', ('x', 'cond'), {'hours': 5, 'reducer': 'sum'}),
])
def test_a_stateful_block_reads_the_same_whatever_history_precedes_its_warmup(name, inputs, params):
    random = np.random.default_rng(5)
    series = {port: random.random(60) > .8 for port in inputs}
    if 'x' in series:
        series['x'] = random.normal(0, 1, 60)
    block = next(block for block in building_blocks() if block.name == name)
    warmup = block.warmup(params, 1)

    def evaluated(start):
        frames = {port: panel(values[start:]) for port, values in series.items()}
        frames = {port: frame if port == 'x' else frame.astype('boolean') for port, frame in frames.items()}
        return evaluate(name, frames, **params).C0.iloc[warmup:].astype(float).to_numpy()

    np.testing.assert_array_equal(evaluated(0)[20:], evaluated(20), strict=False)


def test_event_reduce_reduces_x_from_each_onset_for_its_hours_and_starts_over_at_the_next():
    cond = panel([[0, 1], [1, 1], [1, 1], [0, 1], [1, 1], [np.nan, 1], [1, 1], [0, 1]]).astype('boolean')
    x = panel([[5, 1], [1, np.nan], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8]])
    summed = evaluate('event_reduce', {'x': x, 'cond': cond}, hours=3, reducer='sum')
    np.testing.assert_allclose(summed.C0, [np.nan, 1, 3, 6, 4, np.nan, 6, 13], equal_nan=True)
    np.testing.assert_allclose(summed.C1, [1, np.nan, np.nan] + [np.nan] * 5, equal_nan=True)
    first = evaluate('event_reduce', {'x': x, 'cond': cond}, hours=3, reducer='first')
    np.testing.assert_allclose(first.C0, [np.nan, 1, 1, 1, 4, np.nan, 6, 6], equal_nan=True)
    np.testing.assert_allclose(first.C1, [1] + [np.nan] * 7, equal_nan=True)


def test_cs_wmean_weights_the_coins_taking_part_and_leaves_out_coins_without_a_positive_weight():
    x = panel([[1, 3, 100, 5], [2, 4, 6, 8]], ['A', 'B', 'C', 'D'])
    w = panel([[1, 3, 0, 1], [np.nan, np.nan, -1, 0]], ['A', 'B', 'C', 'D'])
    eligible = pd.DataFrame([[True, True, True, False], [True] * 4], index=x.index, columns=x.columns)
    np.testing.assert_allclose(evaluate('cs_wmean', {'x': x, 'w': w}, eligible=eligible), [2.5, np.nan], equal_nan=True)


def test_ts_pair_stat_fits_the_pair_over_the_window_ending_gap_bars_before_t():
    y, x = panel([1, 2, 4, 3, 5, 7]), panel([3, 5, 9, 7, 11, 15])
    np.testing.assert_allclose(evaluate('ts_pair_stat', {'x': x, 'y': y}, hours=3).C0, [np.nan, np.nan, 2, 2, 2, 2],
                               equal_nan=True)
    np.testing.assert_allclose(evaluate('ts_pair_stat', {'x': x, 'y': y}, hours=3, gap_hours=1).C0,
                               [np.nan, np.nan, np.nan, 2, 2, 2], equal_nan=True)
    np.testing.assert_allclose(evaluate('ts_pair_stat', {'x': -x, 'y': y}, hours=3, statistic='correlation').C0,
                               [np.nan, np.nan, -1, -1, -1, -1], equal_nan=True)
    holed = evaluate('ts_pair_stat', {'x': x, 'y': panel([1, 2, 4, np.nan, 5, 7])}, hours=3).C0
    assert holed.iloc[2] == pytest.approx(2) and holed.iloc[3:].isna().all()
    assert evaluate('ts_pair_stat', {'x': x, 'y': y}, hours=2).C0.isna().all()


def test_top_and_bottom_count_from_their_own_ends_so_they_pick_as_many_coins_each():
    seven = panel([[1, 2, 3, 4, 5, 6, 7]])
    assert evaluate('top', {'x': seven}, quantile=.2, min_count=1).iloc[0].tolist() == [False] * 6 + [True]
    assert evaluate('bottom', {'x': seven}, quantile=.2, min_count=1).iloc[0].tolist() == [True] + [False] * 6
    five = panel([[1, 2, 3, 4, 5]])
    assert evaluate('top', {'x': five}, quantile=.8, min_count=1).iloc[0].tolist() == [False] + [True] * 4


def test_fill_forward_carries_the_last_value_at_most_its_hours_and_never_reads_ahead():
    values = panel([[np.nan, 1], [2, np.nan], [np.nan, np.nan], [np.nan, np.nan], [np.nan, 5], [3, np.nan]])
    filled = evaluate('fill_forward', {'x': values}, hours=3)
    np.testing.assert_allclose(filled.C0, [np.nan, 2, 2, 2, np.nan, 3], equal_nan=True)
    np.testing.assert_allclose(filled.C1, [1, 1, 1, np.nan, 5, 5], equal_nan=True)
    outside = pd.DataFrame(True, index=values.index, columns=values.columns)
    outside.iloc[2, 0] = False
    np.testing.assert_allclose(evaluate('fill_forward', {'x': values}, eligible=outside, hours=3).C0,
                               [np.nan, 2, np.nan, np.nan, np.nan, 3], equal_nan=True)


def test_ts_pair_stat_beta_needs_only_y_to_vary_while_correlation_needs_both():
    flat, y = panel([2, 2, 2, 2]), panel([1, 3, 2, 5])
    np.testing.assert_allclose(evaluate('ts_pair_stat', {'x': flat, 'y': y}, hours=3).C0, [np.nan, np.nan, 0, 0],
                               equal_nan=True)
    assert evaluate('ts_pair_stat', {'x': flat, 'y': y}, hours=3, statistic='correlation').C0.isna().all()


def picks(frame):
    return [[None if pd.isna(value) else bool(value) for value in row] for row in frame.to_numpy(dtype=object)]


def every_bar(values):
    return pd.DataFrame(True, index=values.index, columns=values.columns).astype('boolean')


def test_buffered_select_enters_at_its_entry_share_and_holds_inside_its_exit_share_moving_only_when_told():
    values = panel([[1, 2, 3, 4, 5], [1, 2, 3, 5, 4], [1, 2, 5, 4, 3], [5, 4, 3, 2, 1], [5, 4, 3, 2, 1]])
    when = every_bar(values)
    when.iloc[3] = False
    picked = evaluate('buffered_select', {'x': values, 'when': when}, enter_quantile=.2, exit_quantile=.4,
                      min_count=1)
    assert picks(picked) == [[False, False, False, False, True],
                             [False, False, False, True, True],
                             [False, False, True, True, False],
                             [False, False, True, True, False],
                             [True, False, False, False, False]]
    pd.testing.assert_frame_equal(evaluate('buffered_select', {'x': -values, 'when': when}, side='bottom',
                                           enter_quantile=.2, exit_quantile=.4, min_count=1), picked)


def test_buffered_select_holds_a_tie_by_its_average_rank_and_drops_every_hold_on_a_flat_bar():
    values = panel([[1, 2, 3, 4, 5], [1, 2, 3, 3, 3], [1, 1, 1, 1, 1], [1, 2, 3, 3, 3]])
    picked = evaluate('buffered_select', {'x': values, 'when': every_bar(values)}, enter_quantile=.2,
                      exit_quantile=.4, min_count=1)
    assert picks(picked) == [[False, False, False, False, True],
                             [False, False, False, False, True],
                             [False] * 5,
                             [False] * 5]


def test_buffered_select_counts_its_holds_toward_min_count_and_a_coin_leaving_loses_its_hold():
    values = panel([list(range(10)), [0, 1, 2, 3, 4, 5, 6, 9, 8, 7], [0, 1, 2, 3, 4, 5, 6, 9, 8, 7],
                    [0, 1, 2, 3, 4, 5, 6, 9, 8, 7]])
    eligible = pd.DataFrame(True, index=values.index, columns=values.columns)
    eligible.iloc[1:, :4] = False
    eligible.iloc[2, 9] = False
    picked = evaluate('buffered_select', {'x': values, 'when': every_bar(values)}, eligible=eligible,
                      enter_quantile=.3, exit_quantile=.5, min_count=3)
    assert picks(picked) == [[False] * 7 + [True] * 3,
                             [None] * 4 + [False] * 3 + [True] * 3,
                             [None] * 4 + [False] * 5 + [None],
                             [None] * 4 + [False] * 6]
    assert not evaluate('top', {'x': values}, eligible=eligible, quantile=.3, min_count=3).iloc[1].any()


@pytest.mark.parametrize('side', ['top', 'bottom'])
@pytest.mark.parametrize('quantile,min_count', [(.05, 1), (.2, 2), (.3, 5), (.5, 1)])
def test_buffered_select_with_equal_cut_offs_moving_every_bar_picks_exactly_as_top_and_bottom(side, quantile,
                                                                                             min_count):
    random = np.random.default_rng(11)
    values = panel(random.normal(size=(300, 12)).round(1))
    values = values.mask(random.random(values.shape) < .1)
    eligible = pd.DataFrame(random.random(values.shape) > .2, index=values.index, columns=values.columns)
    eligible &= values.notna()
    buffered = evaluate('buffered_select', {'x': values, 'when': every_bar(values)}, eligible=eligible, side=side,
                        enter_quantile=quantile, exit_quantile=quantile, min_count=min_count)
    pd.testing.assert_frame_equal(buffered, evaluate(side, {'x': values}, eligible=eligible, quantile=quantile,
                                                     min_count=min_count))


def test_buffered_select_depends_on_where_its_history_starts_only_through_a_coin_held_between_its_cut_offs():
    values = panel([[1, 2, 3, 4, 5], [1, 2, 3, 5, 4], [1, 2, 3, 5, 4], [5, 4, 3, 2, 1], [5, 4, 3, 2, 1]])

    def picked(start):
        later = values.iloc[start:]
        return picks(evaluate('buffered_select', {'x': later, 'when': every_bar(later)}, enter_quantile=.2,
                              exit_quantile=.4, min_count=1))

    assert [row[4] for row in picked(0)[1:3]] == [True, True]
    assert [row[4] for row in picked(1)[:2]] == [False, False]
    assert picked(0)[3:] == picked(1)[2:]


def test_buffered_select_clears_the_whole_pick_on_a_short_or_flat_bar_whatever_when_says_for_each_coin():
    values = panel([list(range(10)), [9, 1, 2, 3, 4, 5, 6, 7, 8, 0], [9, 1, 2, 3, 4, 5, 6, 7, 8, 0], [1] * 10])
    when = every_bar(values)
    when.iloc[1, :9] = False
    when.iloc[3, 1:] = False
    picked = evaluate('buffered_select', {'x': values, 'when': when}, enter_quantile=.2, exit_quantile=.4,
                      min_count=2)
    assert picks(picked) == [[False] * 8 + [True] * 2,
                             [False] * 10,
                             [True] + [False] * 7 + [True, False],
                             [False] * 10]
