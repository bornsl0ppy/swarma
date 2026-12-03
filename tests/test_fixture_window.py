import numpy as np
import pandas as pd
import pytest

from tests.fixture_window import FixtureWindow, generate_fixture_window, load_fixture_window, write_fixture_window


@pytest.fixture(scope='module')
def window():
    return load_fixture_window()


def test_serialized_window_has_warmup_and_varied_liquid_universe(window):
    bars = window.tables['klines']
    metadata = window.metadata

    assert len(metadata['symbols']) == 42
    assert metadata['synthetic'] is True
    assert metadata['scoring_start'] == '2024-01-31T00:00:00+00:00'
    assert bars['symbol'].nunique() == 42
    assert bars['close_time'].max().isoformat() == metadata['end']
    assert bars.groupby('close_time')['symbol'].nunique().min() >= 38
    assert bars['close_time'].min() - bars['open_time'].min() == np.timedelta64(1, 'h')
    daily_quote = bars.groupby(['symbol', bars['open_time'].dt.floor('D')])['quote_volume'].sum()
    liquid_counts = daily_quote.ge(10_000_000).groupby(level=1).sum()
    assert liquid_counts.min() >= 37
    trailing_quote = daily_quote.unstack('symbol').rolling(30).median().shift(1)
    scored_dates = trailing_quote.loc[metadata['scoring_start']:]
    assert len(scored_dates) == 60
    for day, quote in scored_dates.iterrows():
        eligible = [symbol for symbol, details in metadata['symbols'].items()
                    if pd.Timestamp(details['listed_at']) <= day - pd.Timedelta(days=30)
                    and (details['delisted_at'] is None or day < pd.Timestamp(details['delisted_at']))
                    and quote[symbol] >= 10_000_000]
        assert len(eligible) >= 9
    factors = window.tables['factors'][['market_log_return', 'momentum_log_return']]
    assert np.linalg.matrix_rank(factors.to_numpy()) == 2
    assert factors.std().gt(0).all()


def test_hourly_inputs_have_availability_clocks_and_distinct_mark_prices(window):
    for name in ['klines', 'mark_prices', 'premium_index']:
        frame = window.tables[name]
        assert frame['available_at'].equals(frame['close_time'])
        assert frame['close_time'].sub(frame['open_time']).eq(pd.Timedelta(hours=1)).all()
        assert frame['high'].ge(frame[['open', 'close']].max(axis=1)).all()
        assert frame['low'].le(frame[['open', 'close']].min(axis=1)).all()
        assert np.isfinite(frame.select_dtypes('number').to_numpy()).all()
        if name != 'premium_index':
            assert frame[['open', 'high', 'low', 'close']].gt(0).all().all()
    marks = window.tables['mark_prices']
    bars = window.tables['klines']
    assert marks[['symbol', 'close_time']].equals(bars[['symbol', 'close_time']])
    assert marks['close'].ne(bars['close']).all()
    metrics = window.tables['metrics']
    assert metrics['available_at'].sub(metrics['observed_at']).eq(pd.Timedelta(minutes=5)).all()
    assert metrics['open_interest'].gt(0).all()


def test_lifecycle_cases_preserve_listing_and_explicit_delisting_settlement(window):
    cases = window.metadata['cases']
    bars = window.tables['klines']
    late = window.metadata['symbols'][cases['late_listing']]
    late_bars = bars[bars['symbol'].eq(cases['late_listing'])]
    assert late_bars['open_time'].min() == pd.Timestamp(late['listed_at'])
    delisted = window.metadata['symbols'][cases['delisted']]
    delisted_bars = bars[bars['symbol'].eq(cases['delisted'])]
    assert delisted_bars['close_time'].max() == pd.Timestamp(delisted['delisted_at'])
    assert pd.Timestamp(delisted['delisting_announced_at']) < pd.Timestamp(delisted['delisted_at'])
    assert delisted['settlement_price'] > 0
    assert delisted['settlement_price'] != delisted_bars.iloc[-1]['close']
    illiquid = bars[bars['symbol'].eq(cases['illiquid'])]
    assert illiquid.groupby(illiquid['open_time'].dt.floor('D'))['quote_volume'].sum().lt(10_000_000).all()


def test_a_relaunch_trades_its_own_bars_on_its_predecessors_archive_symbol_from_that_contracts_final_archive_day(window):
    cases, symbols, bars = window.metadata['cases'], window.metadata['symbols'], window.tables['klines']
    earlier, relaunch = symbols[cases['relaunched']], symbols[cases['relaunch']]
    assert relaunch['archive_symbol'] == cases['relaunched'] and 'archive_symbol' not in earlier
    stopped, final_day, listed = (pd.Timestamp(earlier['delisted_at']), pd.Timestamp(earlier['final_archive_day']),
                                  pd.Timestamp(relaunch['listed_at']))
    assert stopped < final_day == listed == pd.Timestamp('2024-03-04T00:00Z')
    assert bars[bars.symbol.eq(cases['relaunched'])].close_time.max() == stopped
    assert bars[bars.symbol.eq(cases['relaunch'])].open_time.min() == listed
    daily_quote = bars[bars.symbol.eq(cases['relaunched'])].groupby(bars.open_time.dt.floor('D')).quote_volume.sum()
    assert daily_quote.lt(10_000_000).all()


def test_funding_records_interval_and_delayed_publication_at_settlement_mark(window):
    funding = window.tables['funding']
    assert funding['available_at'].sub(funding['settlement_time']).eq(pd.Timedelta(minutes=1)).all()
    assert funding['rate'].min() < 0 < funding['rate'].max()
    changing = funding[funding['symbol'].eq(window.metadata['cases']['funding_interval_change'])]
    assert set(changing['interval_hours']) == {1, 4, 8}
    elapsed_hours = changing['settlement_time'].diff().dt.total_seconds() / 3600
    np.testing.assert_array_equal(elapsed_hours.iloc[1:], changing['interval_hours'].iloc[1:])
    marks = window.tables['mark_prices'].set_index(['symbol', 'close_time'])['close']
    settlements = pd.MultiIndex.from_frame(funding[['symbol', 'settlement_time']])
    np.testing.assert_allclose(funding['mark_price'], marks.reindex(settlements), rtol=0, atol=0)


def test_planted_edge_signal_is_known_before_target_bar_opens(window):
    symbol = window.metadata['cases']['planted_edge']
    specification = window.metadata['planted_edge']
    bars = window.tables['klines'].query('symbol == @symbol').reset_index(drop=True)
    premium = window.tables['premium_index'].query('symbol == @symbol').reset_index(drop=True)
    lag = specification['signal_lag_bars']
    signal = np.sign(premium['close'].shift(lag)).iloc[lag:]
    assert premium['available_at'].shift(lag).iloc[lag:].lt(bars['open_time'].iloc[lag:]).all()
    factors = window.tables['factors']
    loadings = window.metadata['symbols'][symbol]
    log_return = np.log(bars['close'] / bars['open'])
    controlled = (log_return - loadings['market_loading'] * factors['market_log_return']
                  - loadings['momentum_loading'] * factors['momentum_log_return'])
    np.testing.assert_allclose(controlled.iloc[lag:], signal * specification['alpha_log_return'],
                               rtol=0, atol=2e-9)
    assert window.metadata['truth_tables'] == ['factors']
    assert 'factors' not in window.metadata['tradable_input_tables']


def test_committed_window_matches_deterministic_generator(window):
    generated = generate_fixture_window()
    assert generated.metadata == window.metadata
    assert generated.tables.keys() == window.tables.keys()
    for name, frame in generated.tables.items():
        pd.testing.assert_frame_equal(window.tables[name], frame, check_exact=False,
                                      check_dtype=False, rtol=5e-9, atol=5e-12)


def test_window_roundtrip_preserves_tables_with_canonical_archive_order(window, tmp_path):
    sample = FixtureWindow(window.metadata, {name: frame.head(12) for name, frame in window.tables.items()})
    first = tmp_path / 'first.zip'
    write_fixture_window(sample, first)
    loaded = load_fixture_window(first)
    assert loaded.metadata == sample.metadata
    for name, frame in sample.tables.items():
        pd.testing.assert_frame_equal(loaded.tables[name], frame, check_exact=False,
                                      check_dtype=False, rtol=5e-9, atol=5e-12)
    reordered = FixtureWindow(sample.metadata, dict(reversed(list(sample.tables.items()))))
    second = tmp_path / 'second.zip'
    write_fixture_window(reordered, second)
    assert first.read_bytes() == second.read_bytes()
