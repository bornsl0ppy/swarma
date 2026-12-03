import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


SETTINGS = SimpleNamespace(listing_age_days=30, liquidity_lookback_days=30,
                           min_daily_quote_volume=10_000_000, holdout_months=12)


def symbol_record(symbol='AAAUSDT', **changes):
    return dict(symbol=symbol, instrument_id=symbol + '-2024', base_asset=symbol[:-4],
                quote_asset='USDT', margin_asset='USDT', contract_type='PERPETUAL',
                underlying_type='COIN', listed_at='2024-01-01T00:00:00Z', **changes)


def hourly_volumes(symbol='AAAUSDT', start='2024-01-01', days=34):
    opened = pd.date_range(start, periods=days * 24, freq='h', tz='UTC')
    return pd.DataFrame(dict(symbol=symbol, open_time=opened, close_time=opened + pd.Timedelta(hours=1),
                             available_at=opened + pd.Timedelta(hours=1), quote_volume=500_000.))


def test_eligibility_uses_previous_thirty_complete_days_and_listing_age():
    from swarms.trading.universe import build_eligibility

    bars = hourly_volumes()
    result = build_eligibility(bars, [symbol_record()], start='2024-01-30T00:00:00Z',
                               end='2024-02-02T00:00:00Z', settings=SETTINGS)
    assert result.eligible.tolist() == [False, True, True]
    assert result.complete_days.tolist() == [29, 30, 30]
    assert result.iloc[1].median_daily_quote_volume == 12_000_000


def test_liquidity_floor_applies_to_the_median_prior_day_not_the_mean_or_peak():
    from swarms.trading.universe import build_eligibility

    spike, steady = hourly_volumes('SPIKEUSDT'), hourly_volumes('STEADYUSDT')
    spike['quote_volume'] = np.where(spike.open_time < pd.Timestamp('2024-01-02T00:00Z'), 20_000_000., 200_000.)
    steady['quote_volume'] = np.where(steady.open_time < pd.Timestamp('2024-01-15T00:00Z'), 40_000., 500_000.)
    result = build_eligibility(pd.concat([spike, steady]), [symbol_record('SPIKEUSDT'), symbol_record('STEADYUSDT')],
                               start='2024-01-31T00:00:00Z', end='2024-02-01T00:00:00Z', settings=SETTINGS)
    rows = result.set_index('symbol')
    assert rows.median_daily_quote_volume.to_dict() == {'SPIKEUSDT': 4_800_000, 'STEADYUSDT': 12_000_000}
    assert rows.eligible.to_dict() == {'SPIKEUSDT': False, 'STEADYUSDT': True}


def test_daily_universe_keeps_delisted_coins_until_stop_and_excludes_other_contract_types():
    from swarms.trading.universe import build_eligibility

    records = [symbol_record(delisted_at='2024-01-31T04:00:00Z'), symbol_record('STOCKUSDT')]
    records[1]['underlying_type'] = 'STOCK'
    result = build_eligibility(pd.concat([hourly_volumes(), hourly_volumes('STOCKUSDT')]), records,
                               start='2024-01-31T00:00:00Z', end='2024-02-03T00:00:00Z', settings=SETTINGS)
    assert result[result.symbol == 'AAAUSDT'].eligible.tolist() == [True, False, False]
    assert not result[result.symbol == 'STOCKUSDT'].eligible.any()


@pytest.mark.parametrize('change', [
    {'listed_at': '2024-01-01'}, {'listed_at': '2024-01-01T00:00:00+01:00'},
    {'delisted_at': '2023-12-01T00:00:00Z'}, {'delisted_at': '2024-01-01T00:00:00Z'}, {'settlement_price': 12},
    {'delisted_at': '2024-02-01T00:00:00Z', 'settlement_price': 12, 'settlement_source': '  '},
    {'settlement_source': 'https://example.test/settlement'}, {'multiplier': True},
    {'predecessor_instrument_id': 'OLD-2020'},
])
def test_symbol_records_reject_ambiguous_clocks_settlements_and_transitions(change):
    from swarms.trading.universe import SymbolRecord

    record = symbol_record()
    record.update(change)
    with pytest.raises(ValueError):
        SymbolRecord.model_validate(record)


@pytest.mark.parametrize('defect', ['duplicate', 'bad_hour', 'two_hour_bar', 'off_grid', 'early_publication',
                                    'negative_volume', 'infinite_volume', 'unknown_symbol', 'naive_clock'])
def test_eligibility_rejects_unusable_source_observations(defect):
    from swarms.trading.universe import build_eligibility

    bars = hourly_volumes()
    if defect == 'duplicate':
        bars = pd.concat([bars, bars.iloc[[0]]])
    elif defect == 'bad_hour':
        bars.loc[0, 'close_time'] += pd.Timedelta(minutes=1)
    elif defect == 'two_hour_bar':
        bars.loc[0, 'close_time'] += pd.Timedelta(hours=1)
        bars.loc[0, 'available_at'] = bars.loc[0, 'close_time']
    elif defect == 'off_grid':
        for clock in ('open_time', 'close_time', 'available_at'):
            bars[clock] += pd.Timedelta(minutes=30)
    elif defect == 'early_publication':
        bars.loc[0, 'available_at'] -= pd.Timedelta(minutes=30)
    elif defect == 'negative_volume':
        bars.loc[0, 'quote_volume'] = -1
    elif defect == 'infinite_volume':
        bars.loc[0, 'quote_volume'] = np.inf
    elif defect == 'unknown_symbol':
        bars.loc[0, 'symbol'] = 'UNKNOWN'
    else:
        bars['available_at'] = bars.available_at.dt.tz_localize(None)
    with pytest.raises(ValueError):
        build_eligibility(bars, [symbol_record()], start='2024-01-31T00:00:00Z',
                          end='2024-02-01T00:00:00Z', settings=SETTINGS)


def test_future_volume_does_not_change_prior_eligibility_and_gaps_or_late_history_never_fill():
    from swarms.trading.universe import build_eligibility

    bars = hourly_volumes()
    args = dict(start='2024-01-31T00:00:00Z', end='2024-02-03T00:00:00Z', settings=SETTINGS)
    baseline = build_eligibility(bars, [symbol_record()], **args)
    future = bars.copy()
    future.loc[future.open_time >= pd.Timestamp('2024-02-01T00:00:00Z'), 'quote_volume'] = 0
    changed = build_eligibility(future, [symbol_record()], **args)
    pd.testing.assert_frame_equal(baseline.iloc[:2], changed.iloc[:2])
    missing = build_eligibility(bars.drop(index=100), [symbol_record()], **args)
    assert not missing.eligible.any()
    late = bars.copy()
    late.loc[100, 'available_at'] = pd.Timestamp('2024-02-04T00:00:00Z')
    assert not build_eligibility(late, [symbol_record()], **args).eligible.any()


def test_an_unknown_hourly_quote_volume_leaves_its_day_incomplete_instead_of_counting_as_zero():
    from swarms.trading.universe import build_eligibility

    bars = hourly_volumes()
    args = dict(start='2024-01-31T00:00:00Z', end='2024-02-03T00:00:00Z', settings=SETTINGS)
    assert build_eligibility(bars, [symbol_record()], **args).eligible.tolist() == [True, True, True]
    bars.loc[100, 'quote_volume'] = np.nan
    result = build_eligibility(bars, [symbol_record()], **args)
    assert result.complete_days.tolist() == [29, 29, 29]
    assert not result.eligible.any()


def test_redenominations_keep_separate_histories_and_require_a_valid_predecessor():
    from swarms.trading.universe import build_eligibility, validate_symbol_map

    old = symbol_record(delisted_at='2024-01-31T00:00:00Z')
    new = symbol_record('1000AAAUSDT', multiplier=1000, predecessor_instrument_id=old['instrument_id'],
                        transition_kind='redenomination', transition_source='synthetic:test')
    new['listed_at'] = old['delisted_at']
    records = validate_symbol_map([old, new])
    bars = pd.concat([hourly_volumes(days=30), hourly_volumes('1000AAAUSDT', start='2024-01-31', days=3)])
    result = build_eligibility(bars, records, start='2024-01-31T00:00:00Z',
                               end='2024-02-02T00:00:00Z', settings=SETTINGS)
    assert not result.eligible.any()
    assert result[result.symbol == '1000AAAUSDT'].complete_days.tolist() == [0, 1]
    with pytest.raises(ValueError, match='predecessor'):
        validate_symbol_map([new])
    with pytest.raises(ValueError, match='unique'):
        validate_symbol_map([old, old])


def test_funding_notional_uses_exact_settlement_mark_open_never_the_future_close():
    from swarms.trading.universe import attach_settlement_marks

    settlement = pd.Timestamp('2024-01-01T08:00:00Z')
    funding = pd.DataFrame(dict(symbol=['AAAUSDT'], settlement_time=[settlement],
                                available_at=[settlement], rate=[.001], interval_hours=[8]))
    marks = pd.DataFrame(dict(symbol=['AAAUSDT', 'AAAUSDT'],
                             open_time=[settlement - pd.Timedelta(hours=1), settlement],
                             open=[90., 100.], close=[99., 200.]))
    result = attach_settlement_marks(funding, marks)
    assert result.mark_price.tolist() == [100]
    marks.loc[1, 'close'] = 999
    pd.testing.assert_frame_equal(result, attach_settlement_marks(funding, marks))
    with pytest.raises(ValueError, match='settlement mark'):
        attach_settlement_marks(funding, marks.iloc[:1])
    with pytest.raises(ValueError, match='Duplicate'):
        attach_settlement_marks(funding, pd.concat([marks, marks.iloc[[1]]]))
    marks.loc[1, 'open'] = np.inf
    with pytest.raises(ValueError, match='settlement mark'):
        attach_settlement_marks(funding, marks)


def test_maintenance_currency_amounts_are_normalized_once_and_rates_do_not_change():
    from swarms.trading.universe import normalize_maintenance_tiers

    tiers = [dict(notional_cap=50_000., rate=.004, cumulative_amount=0., units='USDT'),
             dict(notional_cap=None, rate=.005, cumulative_amount=50., units='USDT')]
    normalized = normalize_maintenance_tiers(tiers, currency_per_capital_unit=100_000)
    assert normalized == [dict(notional_cap=.5, rate=.004, cumulative_amount=0., units='capital'),
                          dict(notional_cap=None, rate=.005, cumulative_amount=.0005, units='capital')]
    assert tiers[0]['notional_cap'] == 50_000
    with pytest.raises(ValueError, match='USDT'):
        normalize_maintenance_tiers(normalized, currency_per_capital_unit=100_000)


@pytest.mark.parametrize('units', [None, 'USD', 'capital'])
def test_maintenance_normalization_rejects_missing_mixed_and_unknown_currency_units(units):
    from swarms.trading.universe import normalize_maintenance_tiers

    tiers = [dict(notional_cap=50_000, rate=.004, cumulative_amount=0, units='USDT'),
             dict(notional_cap=None, rate=.005, cumulative_amount=50, units=units)]
    with pytest.raises(ValueError, match='USDT'):
        normalize_maintenance_tiers(tiers, currency_per_capital_unit=100_000)


@pytest.mark.parametrize('conversion', [0, -1, True, float('nan'), float('inf')])
def test_maintenance_normalization_requires_a_positive_finite_capital_value(conversion):
    from swarms.trading.universe import normalize_maintenance_tiers

    with pytest.raises(ValueError, match='capital'):
        normalize_maintenance_tiers([dict(notional_cap=None, rate=.004, cumulative_amount=0, units='USDT')],
                                    currency_per_capital_unit=conversion)


def test_venue_preflight_requires_every_input_for_the_full_holdout_and_records_binance_fallback():
    from swarms.trading.universe import venue_preflight

    coverage = pd.DataFrame([
        dict(input='close', symbol='AAAUSDT', start='2024-06-01T00:00:00Z', end='2025-01-01T00:00:00Z'),
        dict(input='funding_rate', symbol='AAAUSDT', start='2024-01-01T00:00:00Z', end='2025-01-01T00:00:00Z'),
    ])
    result = venue_preflight(('close', 'funding_rate', 'open_interest'), coverage, venue='hyperliquid',
                             holdout_start='2024-01-01T00:00:00Z', holdout_end='2025-01-01T00:00:00Z',
                             symbol_map=[symbol_record()], settings=SETTINGS)
    assert not result['admitted']
    assert result['selected_venue'] == 'binance'
    assert result['fallback_requires_preflight']
    assert result['reasons'] == ['AAAUSDT: incomplete close coverage', 'AAAUSDT: incomplete open_interest coverage']
    coverage.loc[0, 'start'] = '2024-01-01T00:00:00Z'
    accepted = venue_preflight(('close', 'funding_rate'), coverage, venue='hyperliquid',
                               holdout_start='2024-01-01T00:00:00Z', holdout_end='2025-01-01T00:00:00Z',
                               symbol_map=[symbol_record()], settings=SETTINGS)
    assert accepted['admitted'] and accepted['selected_venue'] == 'hyperliquid'


def test_preflight_rejects_a_short_holdout_even_when_supplied_tables_cover_it():
    from swarms.trading.universe import venue_preflight

    coverage = pd.DataFrame([dict(input='close', symbol='AAAUSDT', start='2024-06-01T00:00:00Z', end='2025-01-01T00:00:00Z')])
    result = venue_preflight(('close',), coverage, venue='binance',
                             holdout_start='2024-06-01T00:00:00Z', holdout_end='2025-01-01T00:00:00Z',
                             symbol_map=[symbol_record()], settings=SETTINGS)
    assert not result['admitted'] and result['selected_venue'] is None
    assert result['reasons'] == ['Holdout must span 12 calendar months']


def test_preflight_honors_listing_lifecycles_and_detects_internal_coverage_gaps():
    from swarms.trading.universe import venue_preflight

    record = symbol_record(delisted_at='2024-11-14T04:00:00Z')
    record['listed_at'] = '2024-04-15T00:00:00Z'
    coverage = pd.DataFrame([
        dict(input='close', symbol='AAAUSDT', start=record['listed_at'], end='2024-08-01T00:00:00Z'),
        dict(input='close', symbol='AAAUSDT', start='2024-08-01T00:00:00Z', end=record['delisted_at']),
    ])
    args = dict(venue='binance', holdout_start='2024-01-01T00:00:00Z', holdout_end='2025-01-01T00:00:00Z',
                symbol_map=[record], settings=SETTINGS)
    assert venue_preflight(('close',), coverage, **args)['admitted']
    coverage.loc[1, 'start'] = '2024-08-01T01:00:00Z'
    assert not venue_preflight(('close',), coverage, **args)['admitted']


@pytest.mark.parametrize('defect', ['empty_inputs', 'empty_lifecycle', 'backwards_span', 'unknown_venue'])
def test_preflight_cannot_admit_an_undefined_read(defect):
    from swarms.trading.universe import venue_preflight

    coverage = pd.DataFrame([dict(input='close', symbol='AAAUSDT', start='2024-01-01T00:00:00Z', end='2025-01-01T00:00:00Z')])
    inputs, records, venue = ('close',), [symbol_record()], 'binance'
    if defect == 'empty_inputs':
        inputs = ()
    elif defect == 'empty_lifecycle':
        records = []
    elif defect == 'backwards_span':
        coverage.loc[0, 'end'] = '2023-01-01T00:00:00Z'
    else:
        venue = 'unknown'
    with pytest.raises(ValueError):
        venue_preflight(inputs, coverage, venue=venue, holdout_start='2024-01-01T00:00:00Z',
                        holdout_end='2025-01-01T00:00:00Z', symbol_map=records, settings=SETTINGS)


@pytest.mark.parametrize('symbol', ['LUNAUSDT', 'FTTUSDT'])
def test_historical_luna_and_ftt_are_eligible_before_their_verified_delistings(symbol):
    from swarms.trading.universe import build_eligibility

    fixture = json.loads(Path('tests/fixtures/symbol_history.json').read_text())
    record = next(item for item in fixture['records'] if item['symbol'] == symbol)
    stopped = pd.Timestamp(record['delisted_at']).normalize()
    bars = hourly_volumes(symbol, start=stopped - pd.Timedelta(days=31), days=31)
    result = build_eligibility(bars, [record], start=stopped - pd.Timedelta(days=1),
                               end=stopped + pd.Timedelta(days=2), settings=SETTINGS)
    assert result.eligible.tolist() == [True, True, False]
    assert fixture['provenance'][symbol]['delisted_at'].startswith('https://www.binance.com/')


@pytest.mark.parametrize('start,end', [('2024-01-31', '2024-02-01'),
                                     ('2024-01-31T01:00:00Z', '2024-02-01T00:00:00Z'),
                                     ('2024-02-01T00:00:00Z', '2024-01-31T00:00:00Z')])
def test_eligibility_requires_a_positive_utc_midnight_window(start, end):
    from swarms.trading.universe import build_eligibility

    with pytest.raises(ValueError, match='UTC|window'):
        build_eligibility(hourly_volumes(), [symbol_record()], start=start, end=end, settings=SETTINGS)


@pytest.mark.parametrize('field,value', [('notional_cap', -1), ('notional_cap', 0), ('notional_cap', True),
                                        ('cumulative_amount', -1), ('rate', 1), ('rate', float('nan'))])
def test_normalization_rejects_invalid_tier_economics(field, value):
    from swarms.trading.universe import normalize_maintenance_tiers

    tier = dict(notional_cap=None, rate=.004, cumulative_amount=0, units='USDT')
    tier[field] = value
    with pytest.raises(ValueError, match='tier'):
        normalize_maintenance_tiers([tier], currency_per_capital_unit=100_000)


def test_preflight_cannot_pass_when_all_contracts_list_after_the_holdout():
    from swarms.trading.universe import venue_preflight

    record = symbol_record()
    record['listed_at'] = '2026-01-01T00:00:00Z'
    result = venue_preflight(('close',), pd.DataFrame(columns=['input', 'symbol', 'start', 'end']), venue='binance',
                             holdout_start='2024-01-01T00:00:00Z', holdout_end='2025-01-01T00:00:00Z',
                             symbol_map=[record], settings=SETTINGS)
    assert not result['admitted'] and result['selected_venue'] is None
    assert result['reasons'] == ['No contracts traded during the holdout']


def test_symbol_maps_keep_one_identity_per_contract_and_renames_keep_their_multiplier():
    from swarms.trading.universe import validate_symbol_map

    with pytest.raises(ValueError, match='unique'):
        validate_symbol_map([symbol_record(), symbol_record('BBBUSDT') | {'instrument_id': 'AAAUSDT-2024'}])
    old = symbol_record(delisted_at='2024-01-31T00:00:00Z')
    renamed = symbol_record('NEWUSDT', predecessor_instrument_id=old['instrument_id'], transition_kind='rename',
                            transition_source='synthetic:test')
    renamed['listed_at'] = old['delisted_at']
    assert len(validate_symbol_map([old, renamed])) == 2
    with pytest.raises(ValueError, match='multiplier'):
        validate_symbol_map([old, renamed | {'multiplier': 1000}])
    with pytest.raises(ValueError, match='predecessor'):
        validate_symbol_map([old, renamed | {'listed_at': '2024-01-30T23:00:00Z'}])


def relaunched_pair():
    """AAAUSDT stops trading on March 1; Binance relaunches the coin under its symbol on April 10, the day it archives
    the earlier contract's final day under AAAUSDTSETTLED."""
    earlier = symbol_record(delisted_at='2024-03-01T09:00:00Z', final_archive_day='2024-04-10T00:00:00Z')
    relaunch = symbol_record('AAAUSDT-20240410', archive_symbol='AAAUSDT') | {'instrument_id': 'AAAUSDT-20240410',
                                                                            'listed_at': '2024-04-11T00:00:00Z'}
    return earlier, relaunch


def test_a_relaunch_on_a_reused_archive_symbol_is_its_own_instrument_and_the_first_contract_keeps_the_symbol():
    from swarms.trading.universe import validate_symbol_map

    earlier, relaunch = relaunched_pair()
    records = {record.symbol: record for record in validate_symbol_map([relaunch, earlier])}
    assert records['AAAUSDT'].instrument_id != records['AAAUSDT-20240410'].instrument_id
    assert records['AAAUSDT-20240410'].archive_symbol == 'AAAUSDT'
    assert records['AAAUSDT'].final_archive_day == pd.Timestamp('2024-04-10T00:00:00Z')
    assert len(validate_symbol_map([earlier])) == 1
    assert len(validate_symbol_map([earlier, relaunch | {'listed_at': '2024-04-10T00:00:00Z'}])) == 2


@pytest.mark.parametrize('defect', ['listed_before_the_final_day', 'listed_while_the_earlier_trades', 'no_final_day',
                                    'relaunch_takes_the_symbol', 'shared_symbol'])
def test_contracts_on_one_archive_symbol_follow_each_other_and_only_a_relaunch_is_renamed(defect):
    from swarms.trading.universe import validate_symbol_map

    earlier, relaunch = relaunched_pair()
    if defect == 'listed_before_the_final_day':
        relaunch['listed_at'] = '2024-04-09T00:00:00Z'
    elif defect == 'listed_while_the_earlier_trades':
        earlier.update(delisted_at='2024-04-10T09:00:00Z')
        relaunch['listed_at'] = '2024-04-10T00:00:00Z'
    elif defect == 'no_final_day':
        del earlier['final_archive_day']
    elif defect == 'relaunch_takes_the_symbol':
        earlier.update(symbol='AAAUSDT-20230101', archive_symbol='AAAUSDT')
        relaunch.update(symbol='AAAUSDT', archive_symbol=None)
    else:
        relaunch.update(symbol='AAAUSDT', archive_symbol=None)
    with pytest.raises(ValueError, match='archive symbol|unique'):
        validate_symbol_map([earlier, relaunch])


@pytest.mark.parametrize('change', [
    {'archive_symbol': 'AAAUSDT'}, {'archive_symbol': ''}, {'final_archive_day': '2024-04-10T00:00:00Z'},
    {'delisted_at': '2024-03-01T09:00:00Z', 'final_archive_day': '2024-04-10T06:00:00Z'},
    {'delisted_at': '2024-03-01T09:00:00Z', 'final_archive_day': '2024-04-10T00:00:00+01:00'},
    {'delisted_at': '2024-04-11T09:00:00Z', 'final_archive_day': '2024-04-10T00:00:00Z'},
])
def test_archive_fields_name_another_directory_and_a_utc_final_day_by_whose_end_the_contract_stopped(change):
    from swarms.trading.universe import SymbolRecord

    with pytest.raises(ValueError):
        SymbolRecord.model_validate(symbol_record() | change)


def test_the_liquidity_floor_includes_a_median_exactly_at_the_floor():
    from swarms.trading.universe import build_eligibility

    at_floor = SimpleNamespace(**(vars(SETTINGS) | {'min_daily_quote_volume': 12_000_000}))
    result = build_eligibility(hourly_volumes(), [symbol_record()], start='2024-01-31T00:00:00Z',
                               end='2024-02-01T00:00:00Z', settings=at_floor)
    assert result.median_daily_quote_volume.tolist() == [12_000_000]
    assert result.eligible.tolist() == [True]


@pytest.mark.parametrize('change', [{'contract_type': 'CURRENT_QUARTER'}, {'margin_asset': 'BTC'}, {'quote_asset': 'USDC'}])
def test_only_usdt_margined_coin_perpetuals_become_eligible(change):
    from swarms.trading.universe import build_eligibility

    result = build_eligibility(hourly_volumes(), [symbol_record() | change],
                               start='2024-01-31T00:00:00Z', end='2024-02-01T00:00:00Z', settings=SETTINGS)
    assert result.eligible.tolist() == [False]


def test_preflight_merges_overlapping_spans_and_ignores_contracts_without_holdout_trading():
    from swarms.trading.universe import venue_preflight

    args = dict(venue='binance', holdout_start='2024-01-01T00:00:00Z', holdout_end='2025-01-01T00:00:00Z', settings=SETTINGS)
    coverage = pd.DataFrame([
        dict(input='close', symbol='AAAUSDT', start='2024-01-01T00:00:00Z', end='2024-10-01T00:00:00Z'),
        dict(input='close', symbol='AAAUSDT', start='2024-02-01T00:00:00Z', end='2024-03-01T00:00:00Z'),
        dict(input='close', symbol='AAAUSDT', start='2024-09-01T00:00:00Z', end='2025-01-01T00:00:00Z'),
    ])
    assert venue_preflight(('close',), coverage, symbol_map=[symbol_record()], **args)['admitted']
    stopped = symbol_record(delisted_at='2024-01-01T00:00:00Z')
    stopped['listed_at'] = '2023-01-01T00:00:00Z'
    result = venue_preflight(('close',), coverage, symbol_map=[stopped], **args)
    assert result['reasons'] == ['No contracts traded during the holdout']
