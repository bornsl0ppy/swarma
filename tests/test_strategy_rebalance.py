from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

from datetime import date

import numpy as np
import pandas as pd

from swarms.trading.execution import MarketData
from swarms.trading.strategy import StrategySpec, run_strategy
from tests.test_execution import market


def ranked_exit_case():
    tables = market(periods=96, symbols=('AAA', 'BBB', 'CCC', 'DDD', 'EEE'))
    universe = tables['eligibility']
    universe.loc[(universe.symbol == 'AAA') & (universe.day >= pd.Timestamp('2024-01-02T00:00Z')), 'eligible'] = False
    data = MarketData(**{key: tables[key] for key in ('klines', 'mark_prices', 'funding', 'eligibility', 'metadata')})
    close = data.klines.pivot(index='close_time', columns='symbol', values='close')
    volume = pd.DataFrame(np.tile([500., 400., 300., 200., 100.], (len(close), 1)),
                          index=close.index, columns=close.columns)
    eligible = universe.pivot(index='day', columns='symbol', values='eligible').reindex(close.index.floor('D')).set_axis(close.index).fillna(False)
    spec = {
        'timeframe_hours': 1, 'input_sets': ['P'],
        'nodes': [
            {'id': 'selected', 'block': 'top', 'inputs': {'x': '$quote_volume'},
             'params': {'quantile': .3, 'min_count': 1}},
            {'id': 'retained', 'block': 'top', 'inputs': {'x': '$quote_volume'},
             'params': {'quantile': .5, 'min_count': 1}},
            {'id': 'dropped', 'block': 'not', 'inputs': {'cond': 'retained'}},
        ], 'long': 'selected',
        'exits': [{'kind': 'signal', 'input': 'dropped'}, {'kind': 'horizon', 'hours': 48}],
    }
    return data, {'close': close, 'quote_volume': volume}, eligible, spec


def test_rank_exit_waits_outside_eligible_universe_and_horizon_still_closes():
    data, panels, eligible, spec = ranked_exit_case()
    result = run_strategy(data, spec, panels, eligible, start=date(2024, 1, 1), end=date(2024, 1, 5), settings=SETTINGS)
    trade, = [trade for trade in result.trades if trade.symbol == 'AAA']
    assert trade.entry_time == pd.Timestamp('2024-01-01T01:00Z')
    assert trade.exit_time == pd.Timestamp('2024-01-03T01:00Z')
    assert trade.exit_reason == 'horizon'


def test_weekly_rank_spec_retains_selected_holdings_and_replaces_dropped_coins_at_the_same_open():
    inputs = market(start='2023-12-31', periods=24 * 22, symbols=('AAA', 'BBB', 'CCC', 'DDD'))
    bars = inputs['klines']
    close = bars.pivot(index='close_time', columns='symbol', values='close')
    volume = pd.DataFrame(np.tile([400., 300., 200., 100.], (len(close), 1)),
                          index=close.index, columns=close.columns)
    volume.loc[volume.index >= pd.Timestamp('2024-01-03T00:00Z')] = [400., 100., 200., 300.]
    volume.loc[volume.index >= pd.Timestamp('2024-01-08T00:00Z')] = [400., 100., 300., 200.]
    volume.loc[volume.index >= pd.Timestamp('2024-01-15T00:00Z')] = [100., 200., 400., 300.]
    data = MarketData(**{key: inputs[key] for key in ('klines', 'mark_prices', 'funding', 'eligibility', 'metadata')})
    spec = StrategySpec.model_validate({
        'timeframe_hours': 1,
        'input_sets': ['P'],
        'nodes': [
            {'id': 'selected', 'block': 'top', 'inputs': {'x': '$quote_volume'},
             'params': {'quantile': .5, 'min_count': 2}},
            {'id': 'weekly', 'block': 'every', 'inputs': {'x': '$close'},
             'params': {'hours': 168, 'phase_hours': 96}},
        ],
        'long': 'selected',
        'rebalance': 'weekly',
    })
    restored = StrategySpec.model_validate_json(spec.model_dump_json())
    result = run_strategy(data, restored, {'close': close, 'quote_volume': volume}, close.notna(),
                          start=date(2024, 1, 1), end=date(2024, 1, 22), settings=SETTINGS)

    assert [(trade.symbol, trade.side, trade.entry_time.date()) for trade in result.trades] == [
        ('AAA', 1, date(2024, 1, 1)), ('BBB', 1, date(2024, 1, 1)),
        ('CCC', 1, date(2024, 1, 8)), ('DDD', 1, date(2024, 1, 15)),
    ]
    assert result.trades[1].exit_time == result.trades[2].entry_time
    assert result.trades[0].exit_time == result.trades[3].entry_time
    assert all(trade.entry_time.hour == 0 for trade in result.trades)
    assert [trade.exit_reason for trade in result.trades] == ['signal', 'signal', None, None]
    assert all(trade.stake == .25 for trade in result.trades)
    assert len(result.cost_legs) == 6
    assert result.entry_days == (date(2024, 1, 1), date(2024, 1, 8), date(2024, 1, 15))
    assert result.coins_per_entry_day == (2, 1, 1)


def test_weekly_rank_rebalance_retains_an_ineligible_holding_and_adds_the_new_selection():
    inputs = market(start='2023-12-31', periods=24 * 15, symbols=('AAA', 'BBB', 'CCC', 'DDD', 'EEE'))
    universe = inputs['eligibility']
    universe.loc[(universe.symbol == 'AAA') & (universe.day >= pd.Timestamp('2024-01-08T00:00Z')), 'eligible'] = False
    data = MarketData(**{key: inputs[key] for key in ('klines', 'mark_prices', 'funding', 'eligibility', 'metadata')})
    close = data.klines.pivot(index='close_time', columns='symbol', values='close')
    volume = pd.DataFrame(np.tile([500., 400., 300., 200., 100.], (len(close), 1)),
                          index=close.index, columns=close.columns)
    eligible = universe.pivot(index='day', columns='symbol', values='eligible').reindex(close.index.floor('D')).set_axis(close.index).fillna(False)
    spec = {
        'timeframe_hours': 1, 'input_sets': ['P'],
        'nodes': [
            {'id': 'selected', 'block': 'top', 'inputs': {'x': '$quote_volume'},
             'params': {'quantile': .3, 'min_count': 1}},
            {'id': 'weekly', 'block': 'every', 'inputs': {'x': '$close'},
             'params': {'hours': 168, 'phase_hours': 96}},
        ], 'long': 'selected', 'rebalance': 'weekly',
    }
    result = run_strategy(data, spec, {'close': close, 'quote_volume': volume}, eligible,
                          start=date(2024, 1, 1), end=date(2024, 1, 15), settings=SETTINGS)
    assert [(trade.symbol, trade.entry_time.date(), trade.stake) for trade in result.trades] == [
        ('AAA', date(2024, 1, 1), .2), ('BBB', date(2024, 1, 8), .25),
    ]
    assert all(trade.exit_time is None for trade in result.trades)
    assert len(result.cost_legs) == 2


def test_a_single_coin_run_reads_every_coin_and_trades_only_its_own():
    tables = market(periods=48, symbols=('AAA', 'BTCUSDT', 'ETHUSDT'))
    data = MarketData(**{key: tables[key] for key in ('klines', 'mark_prices', 'funding', 'eligibility', 'metadata')})
    close = data.klines.pivot(index='close_time', columns='symbol', values='close')
    volume = pd.DataFrame(np.tile([500., 400., 300.], (len(close), 1)), index=close.index, columns=close.columns)
    eligible = tables['eligibility'].pivot(index='day', columns='symbol', values='eligible') \
        .reindex(close.index.floor('D')).set_axis(close.index).fillna(False)
    spec = {'timeframe_hours': 1, 'input_sets': ['P'],
            'nodes': [{'id': 'rank', 'block': 'cs_rank', 'inputs': {'x': '$quote_volume'}},
                      {'id': 'btc', 'block': 'coin', 'inputs': {'x': '$close'}},
                      {'id': 'not_largest', 'block': 'lt', 'inputs': {'x': 'rank'}, 'params': {'threshold': .9}},
                      {'id': 'btc_priced', 'block': 'gt', 'inputs': {'x': 'btc'}, 'params': {'threshold': 0}},
                      {'id': 'entry', 'block': 'and', 'inputs': {'a': 'not_largest', 'b': 'btc_priced'}}],
            'long': 'entry', 'exits': [{'kind': 'horizon', 'hours': 4}]}
    result = run_strategy(data, spec, {'close': close, 'quote_volume': volume}, eligible, start=date(2024, 1, 1),
                          end=date(2024, 1, 3), settings=SETTINGS, symbol='ETHUSDT')
    assert result.trades and {trade.symbol for trade in result.trades} == {'ETHUSDT'}


def test_a_coin_a_single_coin_run_does_not_trade_cannot_fail_it_with_overlapping_signals():
    tables = market(periods=48, symbols=('AAA', 'BBB'))
    data = MarketData(**{key: tables[key] for key in ('klines', 'mark_prices', 'funding', 'eligibility', 'metadata')})
    close = data.klines.pivot(index='close_time', columns='symbol', values='close')
    level = pd.DataFrame([[100., 40.]] * len(close), index=close.index, columns=close.columns)
    eligible = tables['eligibility'].pivot(index='day', columns='symbol', values='eligible') \
        .reindex(close.index.floor('D')).set_axis(close.index).fillna(False)
    spec = {'timeframe_hours': 1, 'input_sets': ['P'],
            'nodes': [{'id': 'up', 'block': 'gt', 'inputs': {'x': '$quote_volume'}, 'params': {'threshold': 30}},
                      {'id': 'down', 'block': 'lt', 'inputs': {'x': '$quote_volume'}, 'params': {'threshold': 50}}],
            'long': 'up', 'short': 'down', 'exits': [{'kind': 'horizon', 'hours': 4}]}
    result = run_strategy(data, spec, {'close': close, 'quote_volume': level}, eligible, start=date(2024, 1, 1),
                          end=date(2024, 1, 3), settings=SETTINGS, symbol='AAA')
    assert result.trades and {trade.symbol for trade in result.trades} == {'AAA'}
