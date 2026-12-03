import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


FIXTURE_PATH = Path(__file__).parent / 'fixtures' / 'research_window.zip'
RELAUNCHED, RELAUNCH = 'SYN040USDT', 'SYN040USDT-20240304'


@dataclass
class FixtureWindow:
    metadata: dict
    tables: dict[str, pd.DataFrame]


def load_fixture_window(path=FIXTURE_PATH):
    with zipfile.ZipFile(path) as archive:
        metadata = json.loads(archive.read('metadata.json'))
        tables = {}
        for name, clocks in metadata['table_clocks'].items():
            frame = pd.read_csv(io.BytesIO(archive.read(f'{name}.csv')))
            for clock in clocks:
                frame[clock] = pd.to_datetime(frame[clock], utc=True)
            tables[name] = frame
    return FixtureWindow(metadata, tables)


def generate_fixture_window():
    rng = np.random.default_rng(20261009)
    start = pd.Timestamp('2024-01-01T00:00:00Z')
    end = start + pd.Timedelta(days=90)
    close_time = pd.date_range(start + pd.Timedelta(hours=1), end, freq='1h')
    hour = np.arange(len(close_time))
    market = rng.normal(0.00001, 0.0015, len(hour))
    momentum = 0.000035 + 0.00025 * np.sin(hour / 120) + rng.normal(0, 0.0003, len(hour))
    edge_signal = np.repeat(rng.choice([-1, 1], size=len(hour) // 6), 6)
    edge_alpha = 0.0012 * np.r_[np.ones(2), edge_signal[:-2]]
    factors = pd.DataFrame({
        'close_time': close_time,
        'available_at': close_time,
        'market_log_return': market,
        'momentum_log_return': momentum,
        'edge_signal_at_close': edge_signal,
        'edge_alpha_log_return': edge_alpha,
    })
    symbols = {}
    bars = []
    marks = []
    premiums = []
    metrics = []
    funding = []
    for number in range(42):
        symbol = RELAUNCH if number == 41 else f'SYN{number:03d}USDT'
        listed_at = start + pd.Timedelta(days={39: 40, 41: 63}.get(number, -60))
        delisted_at = {37: start + pd.Timedelta(days=75), 40: start + pd.Timedelta(days=61, hours=9)}.get(number)
        market_loading = 0.7 + 0.6 * number / 39
        momentum_loading = (number - 19.5) / 19.5
        noise = rng.normal(0, 0.00025, len(hour))
        if number == 3:
            noise = edge_alpha
        returns = market_loading * market + momentum_loading * momentum + noise
        close = (20 + 5 * number) * np.exp(np.cumsum(returns))
        opened = np.r_[20 + 5 * number, close[:-1]]
        quote_volume = (10_000 if number in (38, 40) else 800_000 + number * 10_000) * (
            1 + 0.1 * np.sin(hour / 12 + number))
        volume = quote_volume / ((opened + close) / 2)
        taker_fraction = 0.5 + 0.05 * np.sin(hour / 9 + number)
        frame = pd.DataFrame({
            'symbol': symbol,
            'open_time': close_time - pd.Timedelta(hours=1),
            'close_time': close_time,
            'available_at': close_time,
            'open': opened,
            'high': np.maximum(opened, close) * 1.001,
            'low': np.minimum(opened, close) * 0.999,
            'close': close,
            'volume': volume,
            'quote_volume': quote_volume,
            'trade_count': 300 + number * 10 + hour % 31,
            'taker_buy_volume': volume * taker_fraction,
            'taker_buy_quote_volume': quote_volume * taker_fraction,
        })
        active = frame['open_time'].ge(listed_at)
        if delisted_at is not None:
            active &= frame['close_time'].le(delisted_at)
        bars.append(frame[active])
        mark_close = close * (1.0005 + 0.00015 * np.sin(hour / 25 + number))
        mark_open = np.r_[opened[0] * 1.0005, mark_close[:-1]]
        mark_frame = frame[['symbol', 'open_time', 'close_time', 'available_at']].copy()
        mark_frame['open'] = mark_open
        mark_frame['high'] = np.maximum(mark_open, mark_close) * 1.0012
        mark_frame['low'] = np.minimum(mark_open, mark_close) * 0.9988
        mark_frame['close'] = mark_close
        marks.append(mark_frame[active])
        premium_close = 0.0004 * np.sin(hour / 11 + number)
        if number == 3:
            premium_close = 0.001 * edge_signal
        premium_open = np.r_[0, premium_close[:-1]]
        premium_frame = frame[['symbol', 'open_time', 'close_time', 'available_at']].copy()
        premium_frame['open'] = premium_open
        premium_frame['high'] = np.maximum(premium_open, premium_close) + 0.0001
        premium_frame['low'] = np.minimum(premium_open, premium_close) - 0.0001
        premium_frame['close'] = premium_close
        premiums.append(premium_frame[active])
        open_interest = (2_000_000 + number * 50_000) * (1 + 0.1 * np.sin(hour / 70 + number))
        metric_frame = pd.DataFrame({
            'symbol': symbol,
            'observed_at': close_time,
            'available_at': close_time + pd.Timedelta(minutes=5),
            'open_interest': open_interest,
            'open_interest_value': open_interest * mark_close,
            'top_trader_account_ratio': np.exp(0.1 * np.sin(hour / 37 + number)),
            'top_trader_position_ratio': np.exp(0.15 * np.sin(hour / 61 + number)),
            'global_account_ratio': np.exp(0.08 * np.sin(hour / 49 + number)),
            'taker_long_short_ratio': taker_fraction / (1 - taker_fraction),
        })
        metrics.append(metric_frame[active])
        interval_hours = np.full(len(hour), 8)
        if number == 4:
            interval_hours[hour + 1 > 50 * 24] = 4
            interval_hours[hour + 1 > 70 * 24] = 1
        settled = (hour + 1) % interval_hours == 0
        funding_frame = pd.DataFrame({
            'symbol': symbol,
            'settlement_time': close_time,
            'available_at': close_time + pd.Timedelta(minutes=1),
            'rate': (0.00002 * np.sin(hour / 53 + number) + 0.000002) * interval_hours / 8,
            'interval_hours': interval_hours,
            'mark_price': mark_close,
        })
        funding.append(funding_frame[active & settled])
        symbols[symbol] = {
            'listed_at': listed_at.isoformat(),
            'delisted_at': delisted_at.isoformat() if delisted_at is not None else None,
            'market_loading': market_loading,
            'momentum_loading': momentum_loading,
        }
        if delisted_at is not None:
            symbols[symbol].update({
                'delisting_announced_at': (delisted_at - pd.Timedelta(days=7)).isoformat(),
                'settlement_price': float(mark_frame.loc[active, 'close'].iloc[-1] * 1.002),
                'settlement_source': 'synthetic_delivery_notice',
            })
        if symbol == RELAUNCHED:
            symbols[symbol]['final_archive_day'] = (start + pd.Timedelta(days=63)).isoformat()
        if symbol == RELAUNCH:
            symbols[symbol]['archive_symbol'] = RELAUNCHED
    metadata = {
        'schema_version': 1,
        'synthetic': True,
        'seed': 20261009,
        'start': start.isoformat(),
        'scoring_start': (start + pd.Timedelta(days=30)).isoformat(),
        'end': end.isoformat(),
        'cases': {
            'late_listing': 'SYN039USDT',
            'delisted': 'SYN037USDT',
            'illiquid': 'SYN038USDT',
            'planted_edge': 'SYN003USDT',
            'funding_interval_change': 'SYN004USDT',
            'relaunched': RELAUNCHED,
            'relaunch': RELAUNCH,
        },
        'maintenance_margin_tiers': [
            {'notional_cap': 50_000, 'rate': 0.005, 'cumulative_amount': 0},
            {'notional_cap': None, 'rate': 0.01, 'cumulative_amount': 250},
        ],
        'planted_edge': {
            'input': 'premium_index.close',
            'signal': 'sign',
            'signal_lag_bars': 2,
            'alpha_log_return': 0.0012,
            'initial_signal': 1,
        },
        'tradable_input_tables': ['klines', 'mark_prices', 'premium_index', 'metrics', 'funding'],
        'truth_tables': ['factors'],
        'factor_description': 'Synthetic generator log-return factors; these are not G1 reference portfolios.',
        'clock_convention': 'UTC; hourly bars cover [open_time, close_time), labelled by close_time.',
        'symbols': symbols,
        'table_clocks': {
            'klines': ['open_time', 'close_time', 'available_at'],
            'mark_prices': ['open_time', 'close_time', 'available_at'],
            'premium_index': ['open_time', 'close_time', 'available_at'],
            'metrics': ['observed_at', 'available_at'],
            'funding': ['settlement_time', 'available_at'],
            'factors': ['close_time', 'available_at'],
        },
    }
    return FixtureWindow(metadata, {
        'klines': pd.concat(bars, ignore_index=True),
        'mark_prices': pd.concat(marks, ignore_index=True),
        'premium_index': pd.concat(premiums, ignore_index=True),
        'metrics': pd.concat(metrics, ignore_index=True),
        'funding': pd.concat(funding, ignore_index=True),
        'factors': factors,
    })


def write_fixture_window(window, path=FIXTURE_PATH):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        entries = {'metadata.json': json.dumps(window.metadata, indent=2, sort_keys=True) + '\n'}
        entries.update({f'{name}.csv': frame.to_csv(index=False, float_format='%.10g')
                        for name, frame in window.tables.items()})
        for name, content in sorted(entries.items()):
            info = zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content, compresslevel=9)


if __name__ == '__main__':
    write_fixture_window(generate_fixture_window())
