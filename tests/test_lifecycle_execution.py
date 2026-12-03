from dataclasses import replace

import pandas as pd
import pytest

from swarms.trading.execution import MarketData, run
from tests.test_execution import SETTINGS, market, signals


def lifecycle_market(start='2022-05-12'):
    inputs = market(symbols=('LUNAUSDT',), start=start, periods=48)
    stop = pd.Timestamp('2022-05-12T15:30:00Z')
    last_open = stop.floor('h')
    inputs['klines'] = inputs['klines'][inputs['klines'].close_time <= last_open]
    inputs['mark_prices'] = inputs['mark_prices'][inputs['mark_prices'].close_time <= last_open]
    lifecycle = pd.DataFrame(dict(symbol=['LUNAUSDT'], open_time=[last_open], close_time=[stop],
                                  available_at=[stop], open=[100.], high=[110.], low=[95.], close=[110.]))
    minute = pd.date_range(last_open, stop, freq='min', inclusive='left')
    marks = pd.DataFrame(dict(symbol='LUNAUSDT', open_time=minute,
                             close_time=minute + pd.Timedelta(minutes=1), available_at=minute + pd.Timedelta(minutes=1),
                             open=100., high=110., low=95., close=110.))
    inputs['mark_prices'] = pd.concat([inputs['mark_prices'], marks], ignore_index=True)
    inputs['metadata']['symbols']['LUNAUSDT'] = dict(delisted_at=stop.isoformat(), settlement_price=90.,
                                                    settlement_source='synthetic:settlement-price')
    data = MarketData(**{key: inputs[key] for key in ('klines', 'mark_prices', 'funding', 'eligibility', 'metadata')},
                      lifecycle_bars=lifecycle)
    return data


def test_true_luna_stop_uses_partial_execution_segment_without_inventing_a_decision_close():
    data = lifecycle_market()
    result = run(data, signals(('LUNAUSDT', '2022-05-12T15:00:00Z', 1)), start='2022-05-12', end='2022-05-13',
                 horizon=100, settings=SETTINGS)
    trade, = result.trades
    assert trade.entry_time == pd.Timestamp('2022-05-12T15:00:00Z')
    assert trade.exit_time == pd.Timestamp('2022-05-12T15:30:00Z')
    assert trade.exit_reason == 'delisting' and trade.exit_price == 90
    assert result.daily_returns(0).tolist() == pytest.approx([-.1])
    with pytest.raises(ValueError, match='decision bar'):
        run(data, signals(('LUNAUSDT', '2022-05-12T15:30:00Z', 1)), start='2022-05-12', end='2022-05-13',
            horizon=100, settings=SETTINGS)


@pytest.mark.parametrize('defect', ['negative_price', 'late_open', 'wrong_stop', 'duplicate', 'unknown_symbol', 'naive_availability'])
def test_lifecycle_segments_must_match_the_exact_validated_contract_tail(defect):
    data = lifecycle_market()
    tail = data.lifecycle_bars.copy()
    if defect == 'negative_price':
        tail.loc[0, 'open'] = -1
    elif defect == 'late_open':
        tail.loc[0, 'open_time'] += pd.Timedelta(minutes=1)
    elif defect == 'wrong_stop':
        tail.loc[0, 'close_time'] -= pd.Timedelta(minutes=1)
    elif defect == 'duplicate':
        tail = pd.concat([tail, tail])
    elif defect == 'unknown_symbol':
        tail.loc[0, 'symbol'] = 'UNKNOWN'
    else:
        tail['available_at'] = tail.available_at.dt.tz_localize(None)
    with pytest.raises(ValueError):
        run(replace(data, lifecycle_bars=tail), signals(('LUNAUSDT', '2022-05-12T14:00:00Z', 1)),
            start='2022-05-12', end='2022-05-13', horizon=100, settings=SETTINGS)


def test_horizon_due_at_the_tail_open_fills_before_delisting():
    data = lifecycle_market()
    data.lifecycle_bars.loc[0, ['open', 'high', 'close']] = 120.
    result = run(data, signals(('LUNAUSDT', '2022-05-12T14:00:00Z', 1)),
                 start='2022-05-12', end='2022-05-13', horizon=1, settings=SETTINGS)
    trade, = result.trades
    assert trade.exit_time == pd.Timestamp('2022-05-12T15:00:00Z')
    assert (trade.exit_reason, trade.exit_price) == ('horizon', 120)


def test_stop_from_last_completed_bar_fills_at_partial_open():
    from swarms.trading.execution import ExecutionPolicy, ExitRule

    data = lifecycle_market()
    data.klines.loc[data.klines.open_time == pd.Timestamp('2022-05-12T14:00:00Z'), ['close', 'low']] = 80.
    data.lifecycle_bars.loc[0, ['open', 'low']] = 75.
    result = run(data, signals(('LUNAUSDT', '2022-05-12T14:00:00Z', 1)), start='2022-05-12', end='2022-05-13',
                 policy=ExecutionPolicy((ExitRule('stop', multiplier=.1),)), settings=SETTINGS)
    trade, = result.trades
    assert trade.exit_time == pd.Timestamp('2022-05-12T15:00:00Z')
    assert (trade.exit_reason, trade.exit_price) == ('stop', 75)


def test_short_tail_liquidation_precedes_verified_delisting():
    data = lifecycle_market()
    data.mark_prices.loc[data.mark_prices.open_time >= pd.Timestamp('2022-05-12T15:00:00Z'), 'high'] = 210.
    result = run(data, signals(('LUNAUSDT', '2022-05-12T14:00:00Z', -1)),
                 start='2022-05-12', end='2022-05-13', horizon=100, settings=SETTINGS)
    trade, = result.trades
    assert trade.exit_reason == 'liquidation'
    assert trade.exit_time < pd.Timestamp('2022-05-12T15:30:00Z')
    assert trade.exit_price == pytest.approx(200 / 1.005)


@pytest.mark.parametrize('defect', ['missing_price_tail', 'missing_mark_tail', 'interior_mark_gap', 'unresolved_hourly_mark'])
def test_missing_partial_execution_or_mark_coverage_invalidates_the_read(defect):
    data = lifecycle_market()
    if defect == 'missing_price_tail':
        data = replace(data, lifecycle_bars=None)
    elif defect == 'missing_mark_tail':
        data = replace(data, mark_prices=data.mark_prices[data.mark_prices.close_time <= pd.Timestamp('2022-05-12T15:00:00Z')])
    elif defect == 'interior_mark_gap':
        data = replace(data, mark_prices=data.mark_prices[data.mark_prices.open_time != pd.Timestamp('2022-05-12T15:15:00Z')])
    else:
        data = replace(data, mark_prices=data.mark_prices[data.mark_prices.open_time < pd.Timestamp('2022-05-12T15:01:00Z')].copy())
        data.mark_prices.loc[data.mark_prices.open_time == pd.Timestamp('2022-05-12T15:00:00Z'), ['close_time', 'available_at']] = pd.Timestamp('2022-05-12T16:00:00Z')
    with pytest.raises(ValueError):
        run(data, signals(('LUNAUSDT', '2022-05-12T14:00:00Z', 1)),
            start='2022-05-12', end='2022-05-13', horizon=100, settings=SETTINGS)


def test_partial_settlement_keeps_carry_in_mark_and_charges_interim_funding():
    data = lifecycle_market(start='2022-05-11')
    settled = pd.Timestamp('2022-05-12T15:15:00Z')
    funding = pd.DataFrame(dict(symbol=['LUNAUSDT'], settlement_time=[settled], available_at=[settled], rate=[.01], mark_price=[120.]))
    result = run(replace(data, funding=funding), signals(('LUNAUSDT', '2022-05-11T23:00:00Z', 1)),
                 start='2022-05-12', end='2022-05-13', horizon=100, settings=SETTINGS)
    assert [(mark.time, mark.price) for mark in result.boundary_marks] == [(pd.Timestamp('2022-05-12T00:00:00Z'), 100)]
    assert result.daily_returns(0).tolist() == pytest.approx([-.112])


def test_unverified_tail_settlement_uses_the_last_complete_mark_and_flags_the_read():
    data = lifecycle_market()
    del data.metadata['symbols']['LUNAUSDT']['settlement_source']
    data.metadata['delisting_fallback'] = 'last_mark_with_flag'
    result = run(data, signals(('LUNAUSDT', '2022-05-12T14:00:00Z', 1)),
                 start='2022-05-12', end='2022-05-13', horizon=100, settings=SETTINGS)
    assert result.trades[0].exit_price == 110
    assert result.flags == ('delisting_fallback:LUNAUSDT',)


def test_engine_rejects_tier_caps_still_labelled_in_venue_currency():
    data = lifecycle_market()
    data.metadata['maintenance_margin_tiers'][0]['units'] = 'USDT'
    with pytest.raises(ValueError, match='capital'):
        run(data, signals(('LUNAUSDT', '2022-05-12T14:00:00Z', 1)),
            start='2022-05-12', end='2022-05-13', horizon=100, settings=SETTINGS)


def test_intrabar_delisting_does_not_double_charge_another_coins_funding():
    data = lifecycle_market()
    other = market(symbols=('OTHERUSDT',), start='2022-05-12', periods=24)
    data.metadata['symbols']['OTHERUSDT'] = {}
    clock = pd.Timestamp('2022-05-12T15:30:00Z')
    combined = replace(data, klines=pd.concat([data.klines, other['klines']], ignore_index=True),
                       mark_prices=pd.concat([data.mark_prices, other['mark_prices']], ignore_index=True),
                       eligibility=pd.concat([data.eligibility, other['eligibility']], ignore_index=True),
                       funding=pd.DataFrame(dict(symbol=['OTHERUSDT'], settlement_time=[clock],
                                                 available_at=[clock], rate=[.01], mark_price=[100.])))
    result = run(combined, signals(('LUNAUSDT', '2022-05-12T14:00:00Z', 1), ('OTHERUSDT', '2022-05-12T14:00:00Z', 1)),
                 start='2022-05-12', end='2022-05-13', horizon=100, settings=SETTINGS)
    assert sum(piece.funding_pnl for piece in result.daily_pnl) == pytest.approx(-.005)


def test_manifest_backed_execution_requires_the_frozen_fallback_declaration():
    data = lifecycle_market()
    data.metadata['window_sha256'] = '1' * 64
    del data.metadata['symbols']['LUNAUSDT']['settlement_source']
    args = dict(start='2022-05-12', end='2022-05-13', horizon=100, settings=SETTINGS)
    decision = signals(('LUNAUSDT', '2022-05-12T14:00:00Z', 1))
    with pytest.raises(ValueError, match='fallback'):
        run(data, decision, **args)
    data.metadata['delisting_fallback'] = 'last_mark_with_flag'
    assert run(data, decision, **args).flags == ('delisting_fallback:LUNAUSDT',)


@pytest.mark.parametrize('timeframe_hours', [1, 4, 24])
def test_off_grid_listing_requires_history_from_its_first_complete_strategy_bar(timeframe_hours):
    inputs = market(symbols=('NEWUSDT',), start='2024-01-01', periods=96)
    listed = pd.Timestamp('2024-01-01T12:30:00Z')
    first_open = listed.ceil(pd.Timedelta(hours=timeframe_hours))
    inputs['klines'] = inputs['klines'][inputs['klines'].open_time >= first_open].iloc[::timeframe_hours].copy()
    inputs['klines']['close_time'] = inputs['klines'].open_time + pd.Timedelta(hours=timeframe_hours)
    inputs['klines']['available_at'] = inputs['klines'].close_time
    inputs['mark_prices'] = inputs['mark_prices'][inputs['mark_prices'].open_time >= first_open]
    inputs['eligibility']['eligible'] = False
    inputs['metadata']['symbols']['NEWUSDT'] = {'listed_at': listed.isoformat()}
    data = MarketData(**{key: inputs[key] for key in ('klines', 'mark_prices', 'funding', 'eligibility', 'metadata')})
    args = dict(start='2024-01-01', end='2024-01-05', horizon=1, settings=SETTINGS)
    result = run(data, inputs['signals'], **args)
    assert not result.trades
    assert result.daily_returns(0).tolist() == [0.] * 4
    with pytest.raises(ValueError, match='cover the reporting period'):
        run(replace(data, klines=data.klines.iloc[1:]), inputs['signals'], **args)
    with pytest.raises(ValueError, match='gap'):
        run(replace(data, klines=data.klines.drop(data.klines.index[1])), inputs['signals'], **args)


def test_a_lifecycle_segment_cannot_bridge_a_missing_final_complete_bar():
    data = lifecycle_market()
    klines = data.klines[data.klines.open_time < data.klines.open_time.max()]
    with pytest.raises(ValueError, match='Lifecycle segment'):
        run(replace(data, klines=klines), signals(('LUNAUSDT', '2022-05-12T10:00:00Z', 1)),
            start='2022-05-12', end='2022-05-13', horizon=100, settings=SETTINGS)
