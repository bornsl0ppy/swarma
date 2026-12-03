from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swarms.trading.strategy import compile_spec, evaluate_strategy
from swarms.trading.strategy_examples import legacy_spec
from tests.legacy_signals import FADE, SIGNAL_FN


def synthetic_bars(*, timeframe_hours=1, count=1200):
    duration = pd.Timedelta(hours=timeframe_hours)
    opened = pd.date_range('2024-01-01', periods=count, freq=duration, tz='UTC')
    prices = 100 * np.exp(np.r_[0, np.cumsum(np.random.default_rng(912).normal(0, .012, count))])
    return pd.DataFrame({'symbol': 'AAA', 'open_time': opened, 'close_time': opened + duration,
                         'available_at': opened + duration, 'open': prices[:-1], 'close': prices[1:],
                         'high': np.maximum(prices[:-1], prices[1:]) * 1.001,
                         'low': np.minimum(prices[:-1], prices[1:]) * .999})


def panels(bars):
    inputs = {name: bars.pivot(index='close_time', columns='symbol', values=name)
              for name in ('open', 'high', 'low', 'close')}
    eligible = pd.DataFrame(True, index=inputs['close'].index, columns=inputs['close'].columns)
    return inputs, eligible


def test_momentum_spec_executes_composed_price_change_and_threshold_conditions():
    bars = synthetic_bars()
    inputs, eligible = panels(bars)
    spec = legacy_spec('momentum', 24, 6, .015)
    compiled = compile_spec(spec)
    decisions = evaluate_strategy(compiled, inputs, eligible)
    returns = bars.close.pct_change(24).to_numpy()
    expected = np.where(returns > .015, 1, np.where(returns < -.015, -1, 0))
    np.testing.assert_array_equal(decisions.side, expected)
    assert compiled.warmup_bars == 24
    assert spec.exits[0].hours == 6


@pytest.mark.parametrize('strategy_type', ['momentum', 'mean_reversion', 'trend_following', 'breakout'])
def test_four_legacy_specs_match_frozen_signal_sides_after_declared_warmup(strategy_type):
    bars = synthetic_bars()
    inputs, eligible = panels(bars)
    spec = legacy_spec(strategy_type, 24, 6, .015)
    compiled = compile_spec(spec)
    signal = SIGNAL_FN[strategy_type](bars, 24).to_numpy()
    expected = np.where(signal > .015, 1, np.where(signal < -.015, -1, 0))
    if strategy_type in FADE:
        expected *= -1
    expected[:compiled.warmup_bars] = 0
    decisions = evaluate_strategy(compiled, inputs, eligible)
    np.testing.assert_array_equal(decisions.side, expected)
    assert (decisions.side == 1).any() and (decisions.side == -1).any()


@pytest.mark.parametrize('strategy_type,lookback,horizon,threshold', [
    ('invented', 24, 6, .015), ('momentum', True, 6, .015), ('momentum', 24, False, .015),
    ('momentum', 24.5, 6, .015), ('momentum', 24, 1.5, .015), ('momentum', 24, 6, -.01),
])
def test_legacy_spec_rejects_unknown_strategy_or_ambiguous_bar_counts(strategy_type, lookback, horizon, threshold):
    with pytest.raises(ValueError):
        legacy_spec(strategy_type, lookback, horizon, threshold)


def legacy_configs():
    return json.loads((Path(__file__).parent / 'fixtures' / 'legacy_configs.json').read_text())


@pytest.mark.parametrize('config', legacy_configs())
def test_hourly_and_slower_declared_configurations_compile_and_match_signal_sides(config):
    hours = pd.Timedelta(config['timeframe'].replace('d', 'D')) / pd.Timedelta(hours=1)
    params = config['params']
    if hours < 1:
        with pytest.raises(ValueError, match='timeframe_hours'):
            legacy_spec(config['strategy_type'], **params, timeframe_hours=hours)
        return
    spec = legacy_spec(config['strategy_type'], **params, timeframe_hours=hours)
    compiled = compile_spec(spec.model_dump_json())
    bars = synthetic_bars(timeframe_hours=hours)
    inputs, eligible = panels(bars)
    signal = SIGNAL_FN[config['strategy_type']](bars, params['lookback']).to_numpy()
    expected = np.where(signal > params['threshold'], 1, np.where(signal < -params['threshold'], -1, 0))
    if config['strategy_type'] in FADE:
        expected *= -1
    expected[:compiled.warmup_bars] = 0
    np.testing.assert_array_equal(evaluate_strategy(compiled, inputs, eligible).side, expected)
    assert compiled.spec == spec
    assert len(bars) > compiled.warmup_bars + params['horizon']


def test_weekly_momentum_example_names_return_operand_and_long_high_short_low_direction():
    from swarms.trading.strategy_examples import weekly_momentum_spec

    spec = weekly_momentum_spec()
    clock = pd.date_range('2024-01-01', periods=40, freq='D', tz='UTC')
    rates = np.linspace(-.01, .01, 10)
    close = pd.DataFrame(100 * (1 + rates)[None, :] ** np.arange(40)[:, None], index=clock,
                         columns=[f'C{i}' for i in range(10)])
    eligible = pd.DataFrame(True, index=clock, columns=close.columns)
    decisions = evaluate_strategy(spec, {'close': close}, eligible)
    assert decisions.tail(10).side.tolist() == [-1, -1, 0, 0, 0, 0, 0, 0, 1, 1]
    schedule = next(node for node in spec.nodes if node.id == spec.rebalance)
    assert schedule.block == 'every'
    assert schedule.params == {'hours': 168, 'phase_hours': 96}
    assert not spec.exits


def test_downside_shock_example_uses_prior_scale_and_declares_entry_sigma_stop():
    from swarms.trading.strategy_examples import downside_shock_spec

    spec = downside_shock_spec()
    clock = pd.date_range('2024-01-01', periods=150, freq='4h', tz='UTC')
    changes = np.tile([.01, -.01], 75)
    changes[120] = -.1
    close = pd.DataFrame({'AAA': 100 * np.exp(changes.cumsum())}, index=clock)
    eligible = pd.DataFrame(True, index=clock, columns=close.columns)
    decisions = evaluate_strategy(spec, {'close': close}, eligible)
    assert decisions.loc[decisions.side.eq(1), 'decision_time'].tolist() == [clock[120]]
    assert not decisions.side.eq(-1).any()
    stop = next(exit for exit in spec.exits if exit.kind == 'stop')
    assert stop.unit == 'sigma' and stop.multiplier == 3 and stop.input == 'prior_scale'
    assert next(exit for exit in spec.exits if exit.kind == 'horizon').hours == 12
    assert spec.entry.trigger == 'edge'


@pytest.mark.parametrize('lookback,horizon,threshold', [(7, 6, .015), (24, 7, .015), (24, 6, .012345)])
def test_legacy_examples_cannot_bypass_the_fixed_parameter_grids(lookback, horizon, threshold):
    with pytest.raises(ValueError, match='grid'):
        compile_spec(legacy_spec('momentum', lookback, horizon, threshold))


def test_legacy_breakout_preserves_subtraction_rounding_at_the_exact_shifted_threshold():
    bars = synthetic_bars(count=48)
    bars['close'], bars['high'], bars['low'] = 55., 100., 0.
    inputs, eligible = panels(bars)
    spec = legacy_spec('breakout', 24, 6, .05)
    compiled = compile_spec(spec)
    signal = SIGNAL_FN['breakout'](bars, 24).to_numpy()
    expected = np.where(signal > .05, 1, np.where(signal < -.05, -1, 0))
    expected[:compiled.warmup_bars] = 0
    assert expected[-1] == 1
    np.testing.assert_array_equal(evaluate_strategy(compiled, inputs, eligible).side, expected)


def market_data(bars):
    from swarms.trading.execution import MarketData

    days = pd.date_range(bars.open_time.min().floor('D'), bars.close_time.max().floor('D'), tz='UTC')
    return MarketData(
        klines=bars, mark_prices=bars.copy(),
        funding=pd.DataFrame(columns=['symbol', 'settlement_time', 'available_at', 'rate', 'mark_price']),
        eligibility=pd.DataFrame({'symbol': 'AAA', 'day': days, 'eligible': True}),
        metadata={'symbols': {'AAA': {}},
                  'maintenance_margin_tiers': [{'notional_cap': None, 'rate': .005, 'cumulative_amount': 0}]},
    )


@pytest.mark.parametrize('timeframe_hours', [1, 4, 24])
@pytest.mark.parametrize('strategy_type', ['momentum', 'mean_reversion', 'trend_following', 'breakout'])
def test_legacy_specs_match_oracle_trade_timing_sides_fills_and_gross_returns(strategy_type, timeframe_hours):
    from swarms.trading.strategy import run_strategy

    bars = synthetic_bars(timeframe_hours=timeframe_hours, count=480)
    inputs, eligible = panels(bars)
    lookback, horizon = (20 if timeframe_hours == 24 else 24), 5
    compiled = compile_spec(legacy_spec(strategy_type, lookback, horizon, .015, timeframe_hours=timeframe_hours))
    result = run_strategy(market_data(bars), compiled, inputs, eligible,
                          start=bars.open_time.min().date(), end=bars.close_time.max().date(), settings=SETTINGS)
    raw_signal = SIGNAL_FN[strategy_type](bars, lookback).to_numpy(copy=True)
    raw_signal[:compiled.warmup_bars] = np.nan
    sides = np.where(raw_signal > .015, 1, np.where(raw_signal < -.015, -1, 0))
    if strategy_type in FADE:
        sides *= -1
    expected, earliest = [], 0
    for signal_index in np.flatnonzero(sides):
        if signal_index < earliest:
            continue
        entry_index, exit_index = signal_index + 1, signal_index + 1 + horizon
        if exit_index >= len(bars):
            break
        expected.append((bars.open_time.iloc[entry_index], bars.open_time.iloc[exit_index],
                         int(sides[signal_index]), bars.open.iloc[entry_index], bars.open.iloc[exit_index]))
        earliest = exit_index
    closed = [trade for trade in result.trades if trade.exit_time is not None]
    assert expected
    assert [(trade.entry_time, trade.exit_time, trade.side, trade.entry_price, trade.exit_price)
            for trade in closed] == expected
    gross = defaultdict(float)
    for piece in result.daily_pnl:
        gross[piece.trade_id] += piece.gross_pnl
    assert [gross[trade.id] for trade in closed] == pytest.approx(
        [side * (exit_price / entry_price - 1) for *_, side, entry_price, exit_price in expected], abs=1e-12)
    assert all(trade.exit_reason == 'horizon' for trade in closed)
