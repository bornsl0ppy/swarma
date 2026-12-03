from numbers import Integral, Real
import math

from swarms.trading.strategy import StrategySpec


def legacy_spec(strategy_type, lookback, horizon, threshold, *, timeframe_hours=1):
    if strategy_type not in ('momentum', 'mean_reversion', 'trend_following', 'breakout'):
        raise ValueError('Unknown legacy strategy')
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 1 for value in (lookback, horizon)):
        raise ValueError('Lookback and horizon must be positive whole bar counts')
    if isinstance(threshold, bool) or not isinstance(threshold, Real) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError('Entry threshold must be finite and nonnegative')
    hours = lookback * timeframe_hours
    offset = 0
    if strategy_type == 'trend_following':
        nodes = [
            {'id': 'fast', 'block': 'ema', 'inputs': {'x': '$close'},
             'params': {'hours': max(1, lookback // 4) * timeframe_hours}},
            {'id': 'slow', 'block': 'ema', 'inputs': {'x': '$close'}, 'params': {'hours': hours}},
            {'id': 'score', 'block': 'ratio', 'inputs': {'a': 'fast', 'b': 'slow'}},
        ]
        offset = 1
    elif strategy_type == 'breakout':
        nodes = [{'id': 'score', 'block': 'donchian_pos',
                  'inputs': {'high': '$high', 'low': '$low', 'close': '$close'}, 'params': {'hours': hours}}]
        offset = .5
    else:
        nodes = [{'id': 'score', 'block': 'pct', 'inputs': {'x': '$close'}, 'params': {'hours': hours}}]
    if offset:
        nodes[-1]['id'] = 'uncentered'
        nodes.append({'id': 'score', 'block': 'offset', 'inputs': {'x': 'uncentered'}, 'params': {'value': offset}})
    nodes.extend([
        {'id': 'above', 'block': 'gt', 'inputs': {'x': 'score'}, 'params': {'threshold': threshold}},
        {'id': 'below', 'block': 'lt', 'inputs': {'x': 'score'}, 'params': {'threshold': -threshold}},
    ])
    long, short = ('below', 'above') if strategy_type == 'mean_reversion' else ('above', 'below')
    return StrategySpec(timeframe_hours=timeframe_hours, input_sets=('P',), nodes=nodes,
                        long=long, short=short,
                        exits=({'kind': 'horizon', 'hours': horizon * timeframe_hours},))


def weekly_momentum_spec():
    return StrategySpec(
        timeframe_hours=24, input_sets=('P',),
        nodes=(
            {'id': 'return_30d', 'block': 'pct', 'inputs': {'x': '$close'}, 'params': {'hours': 720}},
            {'id': 'highest_returns', 'block': 'top', 'inputs': {'x': 'return_30d'},
             'params': {'quantile': .2, 'min_count': 2}},
            {'id': 'lowest_returns', 'block': 'bottom', 'inputs': {'x': 'return_30d'},
             'params': {'quantile': .2, 'min_count': 2}},
            {'id': 'monday', 'block': 'every', 'inputs': {'x': '$close'},
             'params': {'hours': 168, 'phase_hours': 96}},
        ),
        long='highest_returns', short='lowest_returns', rebalance='monday',
    )


def downside_shock_spec():
    return StrategySpec(
        timeframe_hours=4, input_sets=('P',),
        nodes=(
            {'id': 'return_4h', 'block': 'logret', 'inputs': {'x': '$close'}, 'params': {'hours': 4}},
            {'id': 'prior_scale', 'block': 'roll', 'inputs': {'x': 'return_4h'},
             'params': {'hours': 400, 'gap_hours': 4, 'reducer': 'std'}},
            {'id': 'shock', 'block': 'ratio', 'inputs': {'a': 'return_4h', 'b': 'prior_scale'}},
            {'id': 'downside', 'block': 'le', 'inputs': {'x': 'shock'}, 'params': {'threshold': -3.5}},
        ),
        long='downside', entry={'trigger': 'edge'},
        exits=({'kind': 'stop', 'unit': 'sigma', 'multiplier': 3, 'input': 'prior_scale'},
               {'kind': 'horizon', 'hours': 12}),
    )
