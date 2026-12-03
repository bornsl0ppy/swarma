from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

from datetime import date

import numpy as np
import pandas as pd
import pytest

from swarms.trading.execution import MarketData, run
from tests.test_execution import market, signals


def execute(inputs, policy):
    data = MarketData(**{key: inputs[key] for key in ('klines', 'mark_prices', 'funding', 'eligibility', 'metadata')})
    return run(data, inputs['signals'], start=inputs['start'], end=inputs['end'], policy=policy, settings=SETTINGS)


def test_horizon_policy_preserves_next_open_fills_and_existing_no_same_open_reentry():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(np.r_[100, 100, 110, 120, np.full(45, 120)])
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1), ('AAA', '2024-01-01T03:00Z', 1))
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=2),)))
    trade, = result.trades
    assert (trade.entry_price, trade.exit_price, trade.exit_reason) == (100, 120, 'horizon')
    assert trade.exit_time == pd.Timestamp('2024-01-01T03:00Z')


def test_stop_checks_close_and_fills_next_open_with_entry_sigma_frozen():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    prices = np.full(49, 100.)
    prices[2:] = 95
    prices[3:] = 89
    inputs = market(prices)
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1),
                                ('AAA', '2024-01-01T02:00Z', 0),
                                ('AAA', '2024-01-01T03:00Z', 0))
    inputs['signals']['sigma'] = [.1, .01, .9]
    inputs['mark_prices'].loc[inputs['mark_prices'].open_time == pd.Timestamp('2024-01-01T01:00Z'), 'low'] = 80
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('stop', multiplier=1, unit='sigma'),)))
    trade, = result.trades
    assert trade.exit_time == pd.Timestamp('2024-01-01T03:00Z')
    assert (trade.entry_price, trade.exit_price, trade.exit_reason) == (100, 89, 'stop')


@pytest.mark.parametrize('kind,unit,side,close,expected', [
    ('stop', 'fraction', 1, 89, 'stop'), ('stop', 'atr', -1, 111, 'stop'),
    ('take_profit', 'sigma', 1, 111, 'take_profit'), ('take_profit', 'fraction', -1, 89, 'take_profit'),
    ('take_profit', 'atr', 1, 111, 'take_profit'),
])
def test_price_exits_use_frozen_units_mirror_shorts_and_precede_horizon(kind, unit, side, close, expected):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(np.r_[100, 100, np.full(47, close)])
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', side))
    inputs['signals']['sigma'] = .1
    inputs['signals']['atr'] = 10.
    multiplier = .1 if unit == 'fraction' else 1
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=1), ExitRule(kind, multiplier=multiplier, unit=unit))))
    trade, = result.trades
    assert trade.exit_time == pd.Timestamp('2024-01-01T02:00Z')
    assert trade.exit_reason == expected


def test_signal_exit_uses_the_named_current_condition_and_precedes_horizon():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1), ('AAA', '2024-01-01T02:00Z', 0), ('AAA', '2024-01-01T03:00Z', 0))
    inputs['signals']['signal_exit'] = [False, False, True]
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=2), ExitRule('signal', column='signal_exit'))))
    trade, = result.trades
    assert trade.exit_time == pd.Timestamp('2024-01-01T03:00Z')
    assert trade.exit_reason == 'signal'


@pytest.mark.parametrize('side,first_close,second_close,extreme', [(1, 119, 109, 120), (-1, 81, 91, 80)])
@pytest.mark.parametrize('trail_kind', ['chandelier', 'donchian'])
def test_trailing_level_ratchets_and_precedes_signal_exit(side, first_close, second_close, extreme, trail_kind):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(np.r_[100, 100, first_close, np.full(46, second_close)])
    bar = inputs['klines'].open_time == pd.Timestamp('2024-01-01T01:00Z')
    inputs['klines'].loc[bar, 'high' if side == 1 else 'low'] = extreme
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', side), ('AAA', '2024-01-01T02:00Z', 0), ('AAA', '2024-01-01T03:00Z', 0))
    inputs['signals']['trail_atr'] = [5., 5., 20.]
    inputs['signals']['trail_midline'] = [100., 100 + side * 10, 100 - side * 20]
    inputs['signals']['signal_exit'] = [False, False, True]
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('signal'), ExitRule('trail', multiplier=2, trail_kind=trail_kind))))
    trade, = result.trades
    assert trade.exit_time == pd.Timestamp('2024-01-01T03:00Z')
    assert trade.exit_reason == 'trail'


@pytest.mark.parametrize('opposite,expected', [('ignore', [(1, 1)]), ('flip', [(1, 1), (-1, 2)])])
def test_opposite_signal_can_flip_at_the_same_open_without_pyramiding(opposite, expected):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1), ('AAA', '2024-01-01T02:00Z', -1), ('AAA', '2024-01-01T03:00Z', -1))
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=10),), opposite=opposite))
    assert [(trade.side, trade.entry_time.hour) for trade in result.trades] == expected
    if opposite == 'flip':
        assert result.trades[0].exit_time == result.trades[1].entry_time
        assert result.trades[0].exit_reason == 'signal'


@pytest.mark.parametrize('guard,expected', [({'cooldown_bars': 1}, [(1, 1), (-1, 3)]), ({'trigger': 'edge'}, [(1, 1), (-1, 5)])])
def test_cooldown_and_edge_hold_back_a_flips_replacement_entry(guard, expected):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(*(('AAA', f'2024-01-01T{hour:02}:00Z', side) for hour, side in enumerate((1, -1, -1, 0, -1), 1)))
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=10),), opposite='flip', **guard))
    assert [(trade.side, trade.entry_time.hour) for trade in result.trades] == expected
    assert (result.trades[0].exit_reason, result.trades[0].exit_time.hour) == ('signal', 2)



def test_a_gap_liquidation_at_a_flips_open_opens_no_replacement():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', -1), ('AAA', '2024-01-01T02:00Z', 1))
    inputs['mark_prices'].loc[inputs['mark_prices'].open_time == pd.Timestamp('2024-01-01T02:00Z'), ['open', 'high']] = 210
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=10),), opposite='flip'))
    assert [(trade.side, trade.exit_reason) for trade in result.trades] == [(-1, 'liquidation')]
    assert result.flags == ('worst_case_liquidation:gap:AAA:2024-01-01T02:00:00+00:00',)

def test_weekly_rebalance_retains_selected_holdings_and_replaces_dropped_or_changed_sides():
    from swarms.trading.execution import ExecutionPolicy

    inputs = market(symbols=('AAA', 'BBB', 'CCC'), periods=24 * 22)
    start = pd.Timestamp('2024-01-01T00:00Z')
    rows = []
    for hour, sides, scheduled in ((1, (1, -1, 0), True), (25, (0, 0, 1), False),
                                   (169, (1, 0, 1), True), (337, (-1, 0, 1), True)):
        rows.extend({'symbol': symbol, 'decision_time': start + pd.Timedelta(hours=hour),
                     'side': side, 'rebalance': scheduled} for symbol, side in zip(('AAA', 'BBB', 'CCC'), sides))
    inputs['signals'] = pd.DataFrame(rows)
    result = execute(inputs, ExecutionPolicy(exits=(), rebalance=True))
    assert [(trade.symbol, trade.side, int((pd.Timestamp(trade.entry_time) - start).total_seconds() / 3600))
            for trade in result.trades] == [('AAA', 1, 1), ('BBB', -1, 1), ('CCC', 1, 169), ('AAA', -1, 337)]
    assert result.trades[0].exit_time == result.trades[3].entry_time
    assert result.trades[1].exit_time == result.trades[2].entry_time
    assert result.trades[2].exit_time is None
    assert len(result.cost_legs) == 6


@pytest.mark.parametrize('eligibility_source', ['base', 'decision'])
def test_rebalance_keeps_ineligible_holdings_until_their_horizon(eligibility_source):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(symbols=('AAA', 'BBB', 'CCC'))
    inputs['signals'] = signals(
        ('AAA', '2024-01-01T01:00Z', 1), ('BBB', '2024-01-01T01:00Z', 0), ('CCC', '2024-01-01T01:00Z', 0),
        ('AAA', '2024-01-02T00:00Z', 0), ('BBB', '2024-01-02T00:00Z', 1), ('CCC', '2024-01-02T00:00Z', 0),
    )
    inputs['signals']['rebalance'] = True
    if eligibility_source == 'base':
        universe = inputs['eligibility']
        universe.loc[(universe.symbol == 'AAA') & (universe.day == pd.Timestamp('2024-01-02T00:00Z')), 'eligible'] = False
    else:
        inputs['signals']['eligible'] = [True, True, True, False, True, True]
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=30),), rebalance=True))
    first, second = result.trades
    assert (first.symbol, first.exit_time, first.exit_reason) == (
        'AAA', pd.Timestamp('2024-01-02T07:00Z'), 'horizon',
    )
    assert (second.symbol, second.entry_time, second.stake) == ('BBB', pd.Timestamp('2024-01-02T00:00Z'), .5)


@pytest.mark.parametrize('cooldown,expected', [(0, [1, 3, 5]), (2, [1, 4])])
def test_cooldown_waits_for_complete_bars_after_the_exit(cooldown, expected):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(*(('AAA', f'2024-01-01T{hour:02}:00Z', 1) for hour in range(1, 7)))
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=1),), cooldown_bars=cooldown))
    assert [trade.entry_time.hour for trade in result.trades] == expected


def test_edge_requires_an_observed_false_after_each_exit_before_another_true():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(*(('AAA', f'2024-01-01T{hour:02}:00Z', side)
                                  for hour, side in enumerate((1, 1, 1, 0, 1, 0, 1, 0, 1), 1)))
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=1),), trigger='edge'))
    assert [trade.entry_time.hour for trade in result.trades] == [1, 5, 9]


def test_unavailable_zero_does_not_rearm_edge_but_an_observed_false_does():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(*(('AAA', f'2024-01-01T{hour:02}:00Z', side)
                                  for hour, side in enumerate((1, 1, 0, 1, 0, 1), 1)))
    inputs['signals']['eligible'] = [True, True, False, True, True, True]
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=1),), trigger='edge'))
    assert [trade.entry_time.hour for trade in result.trades] == [1, 6]


def test_an_edge_during_cooldown_is_consumed_until_another_false_to_true_transition():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(*(('AAA', f'2024-01-01T{hour:02}:00Z', side)
                                  for hour, side in enumerate((1, 1, 0, 1, 1, 1, 0, 1), 1)))
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=1),), trigger='edge', cooldown_bars=3))
    assert [trade.entry_time.hour for trade in result.trades] == [1, 8]


@pytest.mark.parametrize('unit,value', [('sigma', None), ('sigma', np.nan), ('sigma', np.inf), ('sigma', -1), ('atr', None), ('atr', True)])
def test_price_exits_reject_missing_or_invalid_entry_snapshots(unit, value):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1))
    if value is not None:
        inputs['signals'][unit] = value
    with pytest.raises(ValueError, match=unit):
        execute(inputs, ExecutionPolicy(exits=(ExitRule('stop', unit=unit),)))


@pytest.mark.parametrize('kind,column,value', [
    ('signal', 'signal_exit', None), ('signal', 'signal_exit', np.nan), ('signal', 'signal_exit', 1),
    ('trail', 'trail_atr', None), ('trail', 'trail_atr', np.nan), ('trail', 'trail_atr', -1),
    ('trail', 'trail_midline', None), ('trail', 'trail_midline', np.inf),
])
def test_active_exits_fail_closed_when_current_decision_inputs_are_unavailable(kind, column, value):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1), ('AAA', '2024-01-01T02:00Z', 0))
    if value is not None:
        inputs['signals'][column] = [False if kind == 'signal' else 1., value]
    rule = ExitRule(kind, column=column, trail_kind='donchian' if column == 'trail_midline' else 'chandelier')
    with pytest.raises(ValueError, match=column):
        execute(inputs, ExecutionPolicy(exits=(rule,)))


@pytest.mark.parametrize('rule', [
    {'kind': 'bogus'}, {'kind': 'horizon'}, {'kind': 'horizon', 'bars': True},
    {'kind': 'horizon', 'bars': 1.5}, {'kind': 'horizon', 'bars': 0},
    {'kind': 'stop', 'unit': 'money'}, {'kind': 'stop', 'multiplier': np.nan},
    {'kind': 'stop', 'multiplier': -1}, {'kind': 'stop', 'multiplier': True},
    {'kind': 'trail', 'trail_kind': 'future'}, {'kind': 'signal', 'column': '_hidden'},
    {'kind': 'signal', 'column': ''}, {'kind': 'stop', 'bars': 1},
])
def test_exit_rules_reject_undefined_or_invalid_semantics(rule):
    from swarms.trading.execution import ExitRule

    with pytest.raises(ValueError):
        ExitRule(**rule)


@pytest.mark.parametrize('fields', [
    {'trigger': 'maybe'}, {'cooldown_bars': -1}, {'cooldown_bars': True}, {'cooldown_bars': .5},
    {'opposite': 'both'}, {'rebalance': 'yes'}, {'exits': []}, {'exits': ('horizon',)},
])
def test_execution_policy_rejects_undefined_or_mutable_semantics(fields):
    from swarms.trading.execution import ExecutionPolicy

    with pytest.raises(ValueError):
        ExecutionPolicy(**({'exits': ()} | fields))


def test_execution_policy_rejects_two_rules_of_the_same_kind():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    with pytest.raises(ValueError, match='duplicate'):
        ExecutionPolicy(exits=(ExitRule('signal', column='first'), ExitRule('signal', column='second')))


def test_policy_and_legacy_horizon_cannot_be_supplied_together():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    data = MarketData(**{key: inputs[key] for key in ('klines', 'mark_prices', 'funding', 'eligibility', 'metadata')})
    with pytest.raises(ValueError, match='exactly one'):
        run(data, inputs['signals'], start=inputs['start'], end=inputs['end'], horizon=1,
            policy=ExecutionPolicy(exits=(ExitRule('horizon', bars=2),)), settings=SETTINGS)


@pytest.mark.parametrize('base_excludes_third,stake', [(False, .5), (True, 1.)])
def test_decision_eligibility_counts_all_available_members_and_only_narrows_the_base_universe(base_excludes_third, stake):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(symbols=('AAA', 'BBB', 'CCC'))
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1), ('BBB', '2024-01-01T01:00Z', 1), ('CCC', '2024-01-01T01:00Z', 0))
    inputs['signals']['eligible'] = [True, False, True]
    if base_excludes_third:
        inputs['eligibility'].loc[inputs['eligibility'].symbol == 'CCC', 'eligible'] = False
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=1),)))
    trade, = result.trades
    assert trade.symbol == 'AAA'
    assert trade.stake == stake
    assert [(skip.symbol, skip.reason) for skip in result.skipped_entries] == [('BBB', 'ineligible')]
    assert result.eligible_coin_counts == ((2, 2) if base_excludes_third else (3, 3))


@pytest.mark.parametrize('change', ['missing_coin', 'nonboolean'])
def test_decision_eligibility_requires_a_complete_boolean_snapshot(change):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(symbols=('AAA', 'BBB'))
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1), ('BBB', '2024-01-01T01:00Z', 0))
    inputs['signals']['eligible'] = [True, True]
    if change == 'missing_coin':
        inputs['signals'] = inputs['signals'].iloc[:1]
    else:
        inputs['signals']['eligible'] = [True, np.nan]
    with pytest.raises(ValueError, match='eligib'):
        execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=1),)))


@pytest.mark.parametrize('value', [None, 1, np.nan])
def test_rebalance_requires_boolean_schedule_decisions(value):
    from swarms.trading.execution import ExecutionPolicy

    inputs = market()
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1))
    if value is not None:
        inputs['signals']['rebalance'] = value
    with pytest.raises(ValueError, match='rebalance'):
        execute(inputs, ExecutionPolicy(exits=(), rebalance=True))


@pytest.mark.parametrize('close,expected', [(89, 'stop'), (111, 'take_profit')])
def test_risk_exit_priority_beats_trail_signal_horizon_and_same_open_replacement(close, expected):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(np.r_[100, 100, np.full(47, close)])
    inputs['klines'].loc[inputs['klines'].open_time == pd.Timestamp('2024-01-01T01:00Z'), 'high'] = 130.
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1), ('AAA', '2024-01-01T02:00Z', -1))
    inputs['signals']['rebalance'] = True
    inputs['signals']['signal_exit'] = [False, True]
    inputs['signals']['trail_atr'] = 10.
    policy = ExecutionPolicy(exits=(ExitRule('horizon', bars=1), ExitRule('signal'), ExitRule('trail'),
                                    ExitRule('take_profit', multiplier=.1), ExitRule('stop', multiplier=.1)),
                             opposite='flip', rebalance=True)
    result = execute(inputs, policy)
    trade, = result.trades
    assert trade.exit_reason == expected
    assert trade.exit_time == pd.Timestamp('2024-01-01T02:00Z')


def test_signal_exit_fills_the_next_open_after_a_traded_price_gap():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(np.r_[100, 100, 89, np.full(46, 80)])
    for table in ('klines', 'mark_prices'):
        selected = inputs[table].open_time == pd.Timestamp('2024-01-01T02:00Z')
        inputs[table].loc[selected, ['open', 'high', 'low']] = 80.
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1))
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('stop', multiplier=.1),)))
    trade, = result.trades
    assert trade.exit_price == 80.
    assert result.daily_returns(0).sum() == pytest.approx(-.2)


def test_liquidation_happens_before_the_next_scheduled_close_exit():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['mark_prices'].loc[inputs['mark_prices'].open_time == pd.Timestamp('2024-01-01T01:00Z'), 'high'] = 205
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', -1), ('AAA', '2024-01-01T02:00Z', 0))
    inputs['signals']['signal_exit'] = [False, True]
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('signal'),)))
    trade, = result.trades
    assert trade.exit_reason == 'liquidation'
    assert trade.exit_time < pd.Timestamp('2024-01-01T02:00Z')


@pytest.mark.parametrize('bars_from_stop', [0, 1])
def test_delisting_settlement_precedes_a_same_open_strategy_exit(bars_from_stop):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    stop = pd.Timestamp('2024-01-02T00:00Z')
    for table in ('klines', 'mark_prices'):
        inputs[table] = inputs[table][inputs[table].close_time <= stop + pd.Timedelta(hours=bars_from_stop)]
    inputs['metadata']['symbols']['AAA'] = {'delisted_at': stop.isoformat(), 'settlement_price': 75,
                                             'settlement_source': 'synthetic_verified_record'}
    inputs['signals'] = signals(('AAA', '2024-01-01T23:00Z', 1), ('AAA', '2024-01-02T00:00Z', 0))
    inputs['signals']['signal_exit'] = [False, True]
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('signal'),)))
    trade, = result.trades
    assert trade.exit_reason == 'delisting'
    assert trade.exit_price == 75.


def test_entry_day_diagnostics_exclude_carry_in_positions_from_prior_reporting_periods():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(periods=72, symbols=('AAA', 'BBB'))
    inputs['start'] = date(2024, 1, 2)
    inputs['signals'] = signals(('AAA', '2024-01-01T23:00Z', 1), ('BBB', '2024-01-02T01:00Z', -1))
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=48),)))
    assert result.entry_days == (date(2024, 1, 2),)
    assert result.coins_per_entry_day == (1,)
    assert type(result).from_json(result.to_json()) == result


def test_rebalance_schedule_also_gates_opposite_signal_flips():
    from swarms.trading.execution import ExecutionPolicy

    inputs = market()
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1), ('AAA', '2024-01-01T02:00Z', -1), ('AAA', '2024-01-01T03:00Z', -1))
    inputs['signals']['rebalance'] = [True, False, True]
    result = execute(inputs, ExecutionPolicy(exits=(), opposite='flip', rebalance=True))
    assert [trade.entry_time.hour for trade in result.trades] == [1, 3]
    assert result.trades[0].exit_time == result.trades[1].entry_time


def test_rebalance_rejects_an_incomplete_selection_snapshot_instead_of_retaining_an_omitted_coin():
    from swarms.trading.execution import ExecutionPolicy

    inputs = market(symbols=('AAA', 'BBB'))
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1), ('BBB', '2024-01-01T01:00Z', 1),
                                ('AAA', '2024-01-01T02:00Z', 1))
    inputs['signals']['rebalance'] = True
    with pytest.raises(ValueError, match='rebalance.*every available coin'):
        execute(inputs, ExecutionPolicy(exits=(), rebalance=True))


@pytest.mark.parametrize('kind,close', [('stop', 89), ('stop', 95), ('take_profit', 111), ('take_profit', 105)])
def test_held_price_exit_cannot_read_a_close_published_after_the_decision(kind, close):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(np.r_[100, 100, np.full(47, close)])
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1))
    delayed = inputs['klines'].close_time == pd.Timestamp('2024-01-01T02:00Z')
    inputs['klines'].loc[delayed, 'available_at'] = pd.Timestamp('2024-01-01T02:05Z')
    with pytest.raises(ValueError, match='Exit decision bar is not available'):
        execute(inputs, ExecutionPolicy(exits=(ExitRule(kind, multiplier=.1),)))


def test_horizon_exit_needs_no_unpublished_close_to_make_its_time_decision():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(np.r_[100, 100, np.full(47, 89)])
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1))
    delayed = inputs['klines'].close_time == pd.Timestamp('2024-01-01T02:00Z')
    inputs['klines'].loc[delayed, 'available_at'] = pd.Timestamp('2024-01-01T02:05Z')
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('horizon', bars=1),)))
    trade, = result.trades
    assert trade.exit_time == pd.Timestamp('2024-01-01T02:00Z')
    assert trade.exit_reason == 'horizon'
    assert trade.exit_price == 89


def test_a_stop_and_take_profit_due_on_the_same_close_resolve_to_the_stop():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market()
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1))
    inputs['signals']['atr'] = 0.
    result = execute(inputs, ExecutionPolicy(exits=(ExitRule('take_profit', unit='atr'), ExitRule('stop', unit='atr'))))
    assert result.trades[0].exit_reason == 'stop'


@pytest.mark.parametrize('kind,close', [('stop', 50.), ('take_profit', 150.)])
def test_price_exits_trigger_on_a_close_exactly_at_their_distance(kind, close):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    inputs = market(np.r_[100, 100, np.full(47, close)])
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', 1))
    trade, = execute(inputs, ExecutionPolicy(exits=(ExitRule(kind, multiplier=.5),))).trades
    assert (trade.exit_time, trade.exit_reason) == (pd.Timestamp('2024-01-01T02:00Z'), kind)


@pytest.mark.parametrize('side', [1, -1])
def test_a_chandelier_trail_starts_from_the_bar_extreme_and_exits_when_touched(side):
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    close = 100 + side * 15
    inputs = market(np.r_[100, 100, np.full(47, close)])
    bar = inputs['klines'].open_time == pd.Timestamp('2024-01-01T01:00Z')
    inputs['klines'].loc[bar, 'high' if side == 1 else 'low'] = 100 + side * 20
    inputs['signals'] = signals(('AAA', '2024-01-01T01:00Z', side), ('AAA', '2024-01-01T02:00Z', 0))
    inputs['signals']['trail_atr'] = 5.
    trade, = execute(inputs, ExecutionPolicy(exits=(ExitRule('trail', multiplier=1),))).trades
    assert (trade.exit_time, trade.exit_reason) == (pd.Timestamp('2024-01-01T02:00Z'), 'trail')
