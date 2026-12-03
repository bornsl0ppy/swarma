import numpy as np
import pandas as pd

from swarms.trading.blocks import (
    Block, Parameter, Reference, DURATION_HOURS, THRESHOLDS, QUANTILES, COUNTS,
    duration_bars,
)


_REFERENCE = (Reference('Strategy language mathematical definitions',
                        'plans/building-block-inventory.md#52-transforms-float---float',
                        'Not applicable: mathematical definition'),)

_MOVED_BETWEEN = 'and in a strategy also when x is missing on any bar between them. Warmup L bars.'
DEFINITIONS = {
    'above': 'True when a[t] > b[t], false otherwise. Missing when a or b is missing.',
    'at_least': 'True when a[t] ≥ b[t], false otherwise. Missing when a or b is missing.',
    'at_most': 'True when a[t] ≤ b[t], false otherwise. Missing when a or b is missing.',
    'below': 'True when a[t] < b[t], false otherwise. Missing when a or b is missing.',
    'between': 'True when lower ≤ x[t] ≤ upper, both ends included, false otherwise; lower must not exceed upper. '
               'Missing when x is missing.',
    'gt': 'True when x[t] > threshold, false otherwise. Missing when x is missing.',
    'ge': 'True when x[t] ≥ threshold, false otherwise. Missing when x is missing.',
    'lt': 'True when x[t] < threshold, false otherwise. Missing when x is missing.',
    'le': 'True when x[t] ≤ threshold, false otherwise. Missing when x is missing.',
    'crosses_above': 'True on the bar where a moves above b: a[t] > b[t] and a[t-1] ≤ b[t-1]. Missing unless a and b '
                     'are present at t-1 and t. Warmup 1 bar.',
    'crosses_below': 'True on the bar where a moves below b: a[t] < b[t] and a[t-1] ≥ b[t-1]. Missing unless a and b '
                     'are present at t-1 and t. Warmup 1 bar.',
    'top': 'Across coins taking part: true where x[t] ranks within the quantile share counted from the largest (rank/n '
           'with ties averaged, at most quantile), so floor(quantile × n) coins with distinct values, as bottom picks; '
           'all false on a bar where fewer than min_count are picked or all x are equal. Missing for coins not taking '
           'part.',
    'bottom': 'Across coins taking part: true where x[t] ranks within the quantile share counted from the smallest '
              '(rank/n with ties averaged, at most quantile), so floor(quantile × n) coins with distinct values, as top '
              'picks; all false on a bar where fewer than min_count are picked or all x are equal. Missing for coins '
              'not taking part.',
    'and': 'True when a[t] and b[t] are both true; false when either is false, even if the other is unknown; unknown '
           'otherwise. Missing when either input is missing for a reason other than unknown.',
    'or': 'True when a[t] or b[t] is true, even if the other is unknown; false when both are false; unknown otherwise. '
          'Missing when either input is missing for a reason other than unknown.',
    'not': 'True when cond[t] is false, false when it is true; missing stays missing and unknown stays unknown.',
    'persist': 'True when cond is true on each of the count bars t-count+1..t, false when all are present and any is '
               'false. Missing when cond is missing on any of them. Warmup count - 1 bars.',
    'regime': 'Returns cond[t] unchanged, so it adds nothing: a market condition already reaches every coin, and '
              'and(entry, condition) is what gates entries.',
    'hour_in': 'True when the UTC hour of the bar close is among hours, which here lists clock hours. '
               '4h bars close only at 0, 4, ..., 20 and daily bars at 0, so other hours never fire there. Missing where '
               'x is missing.',
    'weekday_in': 'True when the UTC weekday of the bar close (Monday 0 to Sunday 6) is among weekdays. A daily bar '
                  'closes at 00:00 of the next day, so [0] picks the bar that traded on Sunday. Missing where x is '
                  'missing.',
    'every': 'True at bars whose UTC close time minus phase_hours is a whole multiple of hours counted from 1970-01-01 '
             '00:00 UTC, a Thursday: hours 168 fires on Thursdays at 00:00 with phase 0 and on Mondays with phase 96. '
             'phase_hours must be below hours. For rebalance schedules. Missing where x is missing.',
    'abs': 'abs(x[t]). Missing when x is missing.',
    'sign': '-1, 0 or 1 by the sign of x[t]. Missing when x is missing.',
    'log1p': 'ln(1 + x[t]). Missing when x is missing or x ≤ -1.',
    'negate': '-x[t]. Missing when x is missing.',
    'clip': 'x[t] limited to [lower, upper]; lower must not exceed upper. Missing when x is missing.',
    'offset': 'x[t] - value, such as offset(donchian_pos, 0.5) to centre a feature at 0. Missing when x is missing.',
    'ratio': 'a[t] / b[t]. Missing when a or b is missing or b = 0.',
    'spread': 'a[t] - b[t]. Missing when a or b is missing.',
    'sum_ratio': 'Σ a / Σ b over bars t-L+1..t, bar t included, a ratio of sums. Missing if any a or b in the window is '
                 'missing or Σ b = 0. Warmup L - 1 bars.',
    'lag': 'x[t-L], the value L bars earlier. Missing when x[t-L] is missing, and in a strategy also when x is missing '
           'on any bar t-L+1..t. Warmup L bars.',
    'diff': f'x[t] - x[t-L], in the units of x. Missing when either is missing, {_MOVED_BETWEEN}',
    'logret': f'ln(x[t] / x[t-L]). Missing when either is missing or the ratio is ≤ 0, {_MOVED_BETWEEN}',
    'pct': f'x[t] / x[t-L] - 1, a fraction where 0.01 is 1%. Missing when either is missing or x[t-L] = 0, '
           f'{_MOVED_BETWEEN}',
    'roll': 'The reducer (mean, median, sum, std, min, max or quantile) of x over the L bars ending g bars before t, so '
            'it includes t when g = 0. std is the sample std; quantile interpolates linearly and is read only when '
            'reducer is quantile. Missing if any value in the window is missing. Warmup L - 1 + g bars.',
    'ema': 'Exponential average y[t] = α x[t] + (1 - α) y[t-1] with α = 2/(L + 1), restarted after any missing x. '
           'Warmup 4L - 1 bars, so ema over 720 hours gives nothing for its first 120 days.',
    'rma': 'Wilder average y[t] = y[t-1] + (x[t] - y[t-1]) / L, seeded with the mean of the first L values and '
           'restarted after any missing x; slower than ema at the same hours. Warmup 4L - 1 bars.',
    'wma': 'Σ i × x[t-L+i] / Σ i for i = 1..L, so bar t weighs most. Missing if any x in bars t-L+1..t is missing. '
           'Warmup L - 1 bars.',
    'hma': 'Hull average: wma over round(√L) bars of 2 × wma(x, floor(L/2)) - wma(x, L); less lag than wma, and it can '
           'overshoot. Missing if any x in the last L + round(√L) - 1 bars is missing. Warmup L + round(√L) - 2 bars.',
    'ts_z': '(x[t] - mean) / sample std of x over the L bars ending g bars before t, which include x[t] when g = 0 and '
            'then bound abs(z) by (L - 1)/√L, 4.69 at L = 24. Missing if any value used is missing or the std is 0; '
            'one bar never gives a value. Warmup L - 1 + g bars.',
    'ts_pct': 'Share of the previous L values x[t-L..t-1] strictly below x[t], in [0, 1]. Missing if any of the L + 1 '
              'values is missing. Warmup L bars.',
    'ts_resid': 'x[t] - (α + β y[t]), with α and β from an OLS of x on y over bars t-L..t-1, bar t excluded: an '
                'out-of-sample residual. Missing if any x or y in t-L..t is missing or y is flat there; one bar never '
                'gives a value. Warmup L bars.',
    'resid': 'x[t] - β y[t], with β the slope of an OLS with intercept of x on y over bars t-L..t-1, bar t excluded; '
             'unlike ts_resid it keeps the intercept. Missing if any x or y in t-L..t is missing or y is flat there; one '
             'bar never gives a value. Warmup L bars.',
    'seasonal_base': 'Median of x[t-p], x[t-2p], ..., x[t-count × p], with p = period_hours in bars and bar t '
                     'excluded: a baseline for the same hour of day or week. Missing if any of those is missing. Warmup '
                     'count × p bars.',
    'cs_mean': 'Mean of x[t] over the coins taking part, copied to every coin; cs_mean of logret of $close is the '
               'equal-weight market return. Missing when no coin takes part.',
    'cs_median': 'Median of x[t] over the coins taking part, copied to every coin. Missing when no coin takes part.',
    'cs_std': 'Sample standard deviation of x[t] over the coins taking part, copied to every coin: the cross-sectional '
              'dispersion. Missing with fewer than 2 coins.',
    'breadth': 'Share of the coins taking part whose cond[t] is true, in [0, 1], copied to every coin. Missing when no '
               'coin takes part.',
    'count': 'Number of coins taking part at t, copied to every coin, 0 when none; only whether x is present matters.',
    'coin': 'x[t] of the named coin, BTCUSDT or ETHUSDT, copied to every coin whether or not that coin is eligible or '
            'passes the universe filter. All missing when the named coin is absent from the data.',
    'cs_rank': 'Percentile rank of x[t] among the coins taking part: rank/n ascending with ties averaged, in (0, 1], '
               'where the largest x gets 1. Missing for coins not taking part.',
    'cs_z': '(x[t] - mean) / sample std of x[t] over the coins taking part. Missing for coins not taking part, and on '
            'bars with fewer than 2 coins or all x equal.',
    'cs_demean': 'x[t] minus the mean of x[t] over the coins taking part, so it sums to 0 across them. Missing for '
                 'coins not taking part.',
    'cs_winsor': 'x[t] clipped to the quantile and 1 - quantile cross-sectional quantiles of x[t] over the coins taking '
                 'part. Missing for coins not taking part.',
    'cs_resid': 'Residual of an OLS with intercept of x on y across the coins taking part at t: (x - mean x) - '
                'β(y - mean y). Missing for other coins and when all y are equal.',
    'where': 'a[t] where cond[t] is true and b[t] where it is false, such as switching between two signals by regime. '
             'Missing when cond or the chosen side is missing; in a strategy both sides need values, so leave coins out '
             'with mask.',
    'mask': 'x[t] where cond[t] is true, missing where it is false, which leaves coins out of across coins blocks: '
            'cs_mean of mask(returns, liquid) is the market return of the liquid coins. Missing when x or cond is '
            'missing.',
    'add': 'a[t] + b[t]; with multiply and constant it sums weighted votes, such as 0.5 × sign(fast) + 0.3 × '
           'sign(slow). Missing when a or b is missing.',
    'multiply': 'a[t] × b[t], such as a weight from constant times a signal, or the interaction of two signals. '
                'Missing when a or b is missing.',
    'constant': 'value on every bar for every coin, with no inputs: a weight for multiply, or a fixed level to '
                'compare with.',
    'latch': 'On after a bar where set is true and off after one where reset is true, reset winning when both '
             'are: the latest of those within bars t-L+1..t, such as a regime from breadth above 0.7 until it falls '
             'below 0.3. Missing without one in those bars or after a missing input in them. Warmup L - 1 bars.',
    'event_reduce': 'From each onset s, a bar where cond turns true, the reducer (sum, mean, min, max or first) of '
                    'x[s..t] for the L bars t = s..s+L-1, such as the return since a BTC shock; a new onset starts '
                    'over. Missing outside an event, once x was missing in it, or after a missing cond ends it. '
                    'Warmup L bars.',
    'cs_wmean': 'Mean of x[t] weighted by w[t] over the coins taking part, copied to every coin, such as a market '
                'return weighted by lagged quote volume. Coins whose w is missing or ≤ 0 are left out. Missing when '
                'none is left.',
    'ts_pair_stat': 'Over the L bars ending g bars before t, which include t when g = 0: beta is the OLS slope of x '
                    'on y, Cov(x, y) / Var(y), and correlation their Pearson correlation; a positive gap fits before a '
                    'shock. Missing unless all L pairs are present and L ≥ 3, and unless y varies, for correlation x '
                    'too. Warmup L - 1 + g bars.',
    'fill_forward': 'x[t] where present, otherwise the latest present x among bars t-L+1..t-1, so a value stands in '
                    'for at most L - 1 missing bars after it, such as a positioning snapshot the archive lacks; hours '
                    'go up to 48. Missing when x is missing on all L bars t-L+1..t, and never carried across a bar '
                    'where x is out of scope, such as a coin outside the universe filter.',
    'buffered_select': 'Across coins taking part, a pick that enters at one rank share and holds inside a wider one. '
                       'On a bar where when is true, a coin is picked when x[t] ranks within enter_quantile of the '
                       'chosen side, counted from the largest for top and from the smallest for bottom (rank/n with '
                       'ties averaged, as top and bottom), or when it was picked before and still ranks within '
                       'exit_quantile, which is at least enter_quantile; every coin is false on such a bar, whatever '
                       'when says for it, when fewer than min_count are picked or all x are equal. On other bars a '
                       'coin keeps its pick, so wire when to the rebalance schedule. A coin loses its pick when it '
                       'stops taking part, such as when x is missing; exits and stops never end it. With equal shares '
                       'and when true on every bar it picks as top or bottom. No warmup, and a pick can depend on any '
                       'earlier bar. Missing for coins not taking part.',
}


def _block(name, evaluate, *, inputs=None, parameters=None, warmup=None,
           category='transform', shape='per_coin', output_type='float', parameter_problem=None):
    return Block(name=name, category=category, shape=shape, inputs={'x': 'float'} if inputs is None else inputs,
                 parameters=parameters or {}, output_type=output_type, input_sets=frozenset(),
                 warmup=warmup or (lambda params, timeframe: 0), evaluate=evaluate,
                 references=_REFERENCE, known_exposure=(), definition=DEFINITIONS[name],
                 parameter_problem=parameter_problem)


def _window_of_at_least(bars):
    return lambda params, timeframe: (f'needs at least {bars} bars to give a value'
                                      if _lookback(params, timeframe) < bars else None)


def _hours_a_bar_closes_at(params, timeframe):
    return f'lists an hour a {timeframe}h bar never closes at' if any(hour % timeframe for hour in params['hours']) else None


def _duration(default=24):
    return Parameter('duration', DURATION_HOURS, default)


def _lookback(params, timeframe):
    return duration_bars(params['hours'], timeframe)


def _change(inputs, params, eligible, timeframe, *, kind):
    values = inputs['x']
    previous = values.shift(_lookback(params, timeframe))
    if kind == 'lag':
        return previous
    if kind == 'diff':
        return values - previous
    ratio = values / previous.replace(0, np.nan)
    return np.log(ratio.where(ratio > 0)) if kind == 'logret' else ratio - 1


def building_blocks() -> list[Block]:
    from functools import partial

    blocks = [_block(name, partial(_change, kind=name), parameters={'hours': _duration()},
                   warmup=_lookback) for name in ('lag', 'diff', 'logret', 'pct')]

    for name in ('ratio', 'spread', 'sum_ratio', 'add', 'multiply'):
        blocks.append(_block(name, partial(_binary, kind=name), inputs={'a': 'float', 'b': 'float'},
                             parameters={'hours': _duration()} if name == 'sum_ratio' else {},
                             warmup=(lambda p, t: _lookback(p, t) - 1) if name == 'sum_ratio' else None))
    blocks.append(_block('roll', _roll, parameters={
        'hours': _duration(), 'gap_hours': Parameter('duration', (0, *DURATION_HOURS), 0),
        'reducer': Parameter('choice', ('mean', 'median', 'sum', 'std', 'min', 'max', 'quantile'), 'mean'),
        'quantile': Parameter('quantile', QUANTILES, .5, only_when=('reducer', 'quantile'))},
        warmup=lambda p, t: _lookback(p, t) - 1 + duration_bars(p['gap_hours'], t),
        parameter_problem=lambda p, t: _window_of_at_least(2)(p, t) if p['reducer'] == 'std' else None))
    for name in ('ema', 'rma'):
        blocks.append(_block(name, partial(_recursive, kind=name), parameters={'hours': _duration()},
                             warmup=lambda p, t: 4 * _lookback(p, t) - 1))
    blocks.append(_block('wma', lambda i, p, e, t: _wma(i['x'], _lookback(p, t)),
                         parameters={'hours': _duration()}, warmup=lambda p, t: _lookback(p, t) - 1))
    blocks.append(_block('hma', _hma, parameters={'hours': _duration()},
                         warmup=lambda p, t: _lookback(p, t) + round(np.sqrt(_lookback(p, t))) - 2))
    blocks.append(_block('ts_z', _ts_z, parameters={'hours': _duration(),
                         'gap_hours': Parameter('duration', (0, *DURATION_HOURS), 0)},
                         warmup=lambda p, t: _lookback(p, t) - 1 + duration_bars(p['gap_hours'], t),
                         parameter_problem=_window_of_at_least(2)))
    blocks.append(_block('ts_pct', _ts_pct, parameters={'hours': _duration()}, warmup=_lookback))
    for name in ('ts_resid', 'resid'):
        blocks.append(_block(name, partial(_ts_resid, intercept=name == 'ts_resid'),
                             inputs={'x': 'float', 'y': 'float'}, parameters={'hours': _duration()},
                             warmup=_lookback, parameter_problem=_window_of_at_least(2)))
    for name in ('cs_rank', 'cs_demean', 'cs_z', 'cs_winsor'):
        blocks.append(_block(name, partial(_cross_section, kind=name), shape='cross_sectional',
                             parameters={'quantile': Parameter('quantile', tuple(q for q in QUANTILES if q < .5), .05)}
                             if name == 'cs_winsor' else {}))
    blocks.append(_block('cs_resid', _cs_resid, inputs={'x': 'float', 'y': 'float'}, shape='cross_sectional'))
    blocks.append(_block('seasonal_base', _seasonal,
                         parameters={'period_hours': _duration(168), 'count': Parameter('count', COUNTS, 4)},
                         warmup=lambda p, t: duration_bars(p['period_hours'], t) * p['count']))
    for name in ('abs', 'sign', 'negate', 'log1p', 'clip'):
        blocks.append(_block(name, partial(_scalar, kind=name), parameters={
            'lower': Parameter('threshold', THRESHOLDS, -1), 'upper': Parameter('threshold', THRESHOLDS, 1)}
            if name == 'clip' else {}))
    for name in ('cs_mean', 'cs_median', 'cs_std', 'breadth', 'count', 'coin'):
        blocks.append(_block(name, partial(_market, kind=name), shape='market',
            inputs={'cond': 'bool'} if name == 'breadth' else {'x': 'float'},
            parameters={'symbol': Parameter('choice', ('BTCUSDT', 'ETHUSDT'), 'BTCUSDT')} if name == 'coin' else {}))
    for name in ('gt', 'ge', 'lt', 'le'):
        blocks.append(_block(name, partial(_compare, kind=name), category='condition', output_type='bool',
                             parameters={'threshold': Parameter('threshold', THRESHOLDS, 0)}))
    for name, kind in (('above', 'gt'), ('at_least', 'ge'), ('below', 'lt'), ('at_most', 'le')):
        blocks.append(_block(name, partial(_pair_compare, kind=kind), inputs={'a': 'float', 'b': 'float'},
                             category='condition', output_type='bool'))
    blocks.append(_block('between', _between, category='condition', output_type='bool',
                         parameters={'lower': Parameter('threshold', THRESHOLDS, -1),
                                     'upper': Parameter('threshold', THRESHOLDS, 1)}))
    for name in ('crosses_above', 'crosses_below'):
        blocks.append(_block(name, partial(_crosses, above=name == 'crosses_above'),
                             inputs={'a': 'float', 'b': 'float'}, category='condition', output_type='bool',
                             warmup=lambda p, t: 1))
    for name in ('top', 'bottom'):
        blocks.append(_block(name, partial(_tail, top=name == 'top'), shape='cross_sectional',
                             category='condition', output_type='bool', parameters={
                                 'quantile': Parameter('quantile', QUANTILES, .2),
                                 'min_count': Parameter('count', COUNTS, 2)}))
    for name in ('and', 'or', 'not', 'persist', 'regime'):
        blocks.append(_block(name, partial(_boolean, kind=name), category='condition', output_type='bool',
            inputs={'a': 'bool', 'b': 'bool'} if name in ('and', 'or') else {'cond': 'bool'},
            parameters={'count': Parameter('count', COUNTS, 2)} if name == 'persist' else {},
            warmup=(lambda p, t: p['count'] - 1) if name == 'persist' else None))
    calendars = {
        'hour_in': {'hours': Parameter('choice', tuple((h,) for h in range(24)) + ((0, 8, 16), (0, 12)), (0,))},
        'weekday_in': {'weekdays': Parameter('choice', tuple((d,) for d in range(7)) + ((0, 1, 2, 3, 4), (5, 6)), (0,))},
        'every': {'hours': _duration(168), 'phase_hours': Parameter('duration', (0, *DURATION_HOURS), 0)},
    }
    for name, parameters in calendars.items():
        blocks.append(_block(name, partial(_calendar, kind=name), category='condition', output_type='bool',
                             parameters=parameters, parameter_problem={
                                 'hour_in': _hours_a_bar_closes_at,
                                 'every': lambda p, t: 'phase_hours must be below hours'
                                 if p['phase_hours'] >= p['hours'] else None}.get(name)))
    blocks.append(_block('offset', lambda i, p, e, t: i['x'] - p['value'],
                         parameters={'value': Parameter('threshold', THRESHOLDS, 0)}))
    blocks.append(_block('constant', lambda i, p, e, t: pd.DataFrame(float(p['value']), index=e.index, columns=e.columns),
                         inputs={}, parameters={'value': Parameter('threshold', THRESHOLDS, 1)}))
    blocks.append(_block('where', _where, inputs={'cond': 'bool', 'a': 'float', 'b': 'float'}))
    blocks.append(_block('mask', lambda i, p, e, t: i['x'].where(i['cond'].astype('boolean').fillna(False).astype(bool)),
                         inputs={'x': 'float', 'cond': 'bool'}))
    blocks.append(_block('latch', _latch, inputs={'set': 'bool', 'reset': 'bool'}, category='condition',
                         output_type='bool', parameters={'hours': _duration(720)},
                         warmup=lambda p, t: _lookback(p, t) - 1, parameter_problem=_window_of_at_least(2)))
    blocks.append(_block('event_reduce', _event_reduce, inputs={'x': 'float', 'cond': 'bool'}, parameters={
        'hours': _duration(), 'reducer': Parameter('choice', ('sum', 'mean', 'min', 'max', 'first'), 'sum')},
        warmup=_lookback))
    blocks.append(_block('cs_wmean', _weighted_mean, inputs={'x': 'float', 'w': 'float'}, shape='market'))
    blocks.append(_block('ts_pair_stat', _pair_statistic, inputs={'x': 'float', 'y': 'float'}, parameters={
        'hours': _duration(720), 'gap_hours': Parameter('duration', (0, *DURATION_HOURS), 0),
        'statistic': Parameter('choice', ('beta', 'correlation'), 'beta')},
        warmup=lambda p, t: _lookback(p, t) - 1 + duration_bars(p['gap_hours'], t),
        parameter_problem=_window_of_at_least(3)))
    blocks.append(_block('fill_forward', _fill_forward, parameters={
        'hours': Parameter('duration', tuple(hours for hours in DURATION_HOURS if hours <= 48), 24)},
        parameter_problem=lambda p, t: 'needs at least 2 bars to carry a value forward' if _lookback(p, t) < 2
        else None))
    shares = tuple(q for q in QUANTILES if q <= .5)
    blocks.append(_block('buffered_select', _buffered_select, inputs={'x': 'float', 'when': 'bool'},
                         shape='cross_sectional', category='condition', output_type='bool', parameters={
                             'side': Parameter('choice', ('top', 'bottom'), 'top'),
                             'enter_quantile': Parameter('quantile', shares, .2),
                             'exit_quantile': Parameter('quantile', shares, .4),
                             'min_count': Parameter('count', COUNTS, 2)},
                         parameter_problem=lambda p, t: 'needs exit_quantile at least enter_quantile'
                         if p['exit_quantile'] < p['enter_quantile'] else None))
    return blocks


def _buffered_select(inputs, params, eligible, timeframe):
    values = inputs['x'].where(eligible)
    ranks = values.rank(axis=1, method='average', pct=True, ascending=params['side'] == 'bottom').to_numpy()
    entering, staying = ranks <= params['enter_quantile'], ranks <= params['exit_quantile']
    flat = values.nunique(axis=1).le(1).to_numpy()
    taking_part = values.notna().to_numpy()
    moving = inputs['when'].astype('boolean').fillna(False).to_numpy(dtype=bool) & taking_part
    picked = np.zeros(values.shape, dtype=bool)
    held = np.zeros(values.shape[1], dtype=bool)
    for bar in range(len(values)):
        held &= taking_part[bar]
        if moving[bar].any():
            held = np.where(moving[bar], entering[bar] | (held & staying[bar]), held)
            if flat[bar] or held.sum() < params['min_count']:
                held[:] = False
        picked[bar] = held
    return pd.DataFrame(picked, index=values.index, columns=values.columns).astype('boolean').where(values.notna())


def _fill_forward(inputs, params, eligible, timeframe):
    # The evaluator passes where x applies as eligible, so a value never carries into or across a bar outside it.
    values = inputs['x']
    position = pd.DataFrame(np.repeat(np.arange(len(values))[:, None], values.shape[1], axis=1),
                            index=values.index, columns=values.columns)
    last_present = position.where(values.notna()).ffill()
    last_outside = position.where(~eligible).ffill()
    fresh = (position - last_present).lt(_lookback(params, timeframe)) & ~last_outside.ge(last_present)
    return values.ffill().where(values.notna() | (fresh & eligible))


def _event_reduce(inputs, params, eligible, timeframe):
    values, cond = inputs['x'], inputs['cond'].astype('boolean')
    known, on = cond.notna(), cond.fillna(False).astype(bool)
    onset = on & ~(on.shift(1, fill_value=False) & known.shift(1, fill_value=False))
    position = pd.DataFrame(np.repeat(np.arange(len(values))[:, None], values.shape[1], axis=1),
                            index=values.index, columns=values.columns)
    start = position.where(onset).ffill()
    ended = position.where(~known).ffill() >= start
    active = start.notna() & (position - start < _lookback(params, timeframe)) & ~ended
    output = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    for column in values:
        events = onset[column].cumsum()
        series = values[column]
        grouped = series.groupby(events)
        holes = series.isna().groupby(events).cumsum() > 0
        reduced = {'sum': grouped.cumsum, 'min': grouped.cummin, 'max': grouped.cummax,
                   'mean': lambda: grouped.cumsum() / (grouped.cumcount() + 1),
                   'first': lambda: series.where(onset[column]).groupby(events).ffill()}[params['reducer']]()
        output[column] = reduced.where(active[column] & ~holes)
    return output


def _weighted_mean(inputs, params, eligible, timeframe):
    values, weights = inputs['x'].where(eligible), inputs['w'].where(eligible)
    weights = weights.where((weights > 0) & values.notna())
    return (values * weights).sum(axis=1, min_count=1) / weights.sum(axis=1, min_count=1)


def _pair_statistic(inputs, params, eligible, timeframe):
    window, gap = _lookback(params, timeframe), duration_bars(params['gap_hours'], timeframe)
    x, y = inputs['x'].shift(gap), inputs['y'].shift(gap)
    if window < 3:
        return x * np.nan
    paired = x.notna() & y.notna()
    x, y = x.where(paired), y.where(paired)
    covariance = x.rolling(window).cov(y)
    if params['statistic'] == 'beta':
        return covariance / y.rolling(window).var().replace(0, np.nan)
    return covariance / (x.rolling(window).std() * y.rolling(window).std()).replace(0, np.nan)


def _latch(inputs, params, eligible, timeframe):
    switched_on, switched_off = inputs['set'].astype('boolean'), inputs['reset'].astype('boolean')
    missing = switched_on.isna() | switched_off.isna()
    events = pd.DataFrame(np.nan, index=switched_on.index, columns=switched_on.columns)
    events = events.mask(switched_on.fillna(False).astype(bool), 1.).mask(switched_off.fillna(False).astype(bool), 0.)
    state = events.mask(missing, -1.).ffill(limit=_lookback(params, timeframe) - 1)
    return state.eq(1.).astype('boolean').where(state.isin([0., 1.]))


def _where(inputs, params, eligible, timeframe):
    cond = inputs['cond'].astype('boolean')
    return inputs['a'].where(cond.fillna(False).astype(bool), inputs['b']).where(cond.notna())


def _binary(inputs, params, eligible, timeframe, *, kind):
    a, b = inputs['a'], inputs['b']
    if kind == 'spread':
        return a - b
    if kind == 'add':
        return a + b
    if kind == 'multiply':
        return a * b
    if kind == 'sum_ratio':
        window = _lookback(params, timeframe)
        a, b = a.rolling(window).sum(), b.rolling(window).sum()
    return a / b.replace(0, np.nan)


def _roll(inputs, params, eligible, timeframe):
    rolling = inputs['x'].shift(duration_bars(params['gap_hours'], timeframe)).rolling(_lookback(params, timeframe))
    return rolling.quantile(params['quantile']) if params['reducer'] == 'quantile' else getattr(rolling, params['reducer'])()


def _recursive(inputs, params, eligible, timeframe, *, kind):
    span = _lookback(params, timeframe)
    alpha = 2 / (span + 1) if kind == 'ema' else 1 / span
    values = inputs['x']
    output = pd.DataFrame(np.nan, index=values.index, columns=values.columns)
    for column in values:
        series = values[column]
        groups = series.isna().cumsum()
        for _, segment in series[series.notna()].groupby(groups):
            minimum = 4 * span
            if kind == 'rma':
                seeded = segment.copy()
                seeded.iloc[:span - 1] = np.nan
                if len(segment) >= span:
                    seeded.iloc[span - 1] = segment.iloc[:span].mean()
                segment = seeded
                minimum = 3 * span + 1
            output.loc[segment.index, column] = segment.ewm(alpha=alpha, adjust=False, min_periods=minimum).mean()
    return output


def _wma(values, window):
    weights = np.arange(1, window + 1)
    return values.rolling(window).apply(lambda sample: np.dot(sample, weights) / weights.sum(), raw=True)


def _hma(inputs, params, eligible, timeframe):
    window = _lookback(params, timeframe)
    return _wma(2 * _wma(inputs['x'], max(1, window // 2)) - _wma(inputs['x'], window), round(np.sqrt(window)))


def _ts_z(inputs, params, eligible, timeframe):
    history = inputs['x'].shift(duration_bars(params['gap_hours'], timeframe)).rolling(_lookback(params, timeframe))
    return (inputs['x'] - history.mean()) / history.std().replace(0, np.nan)


def _ts_pct(inputs, params, eligible, timeframe):
    return inputs['x'].rolling(_lookback(params, timeframe) + 1).apply(
        lambda sample: np.mean(sample[:-1] < sample[-1]), raw=True)


def _ts_resid(inputs, params, eligible, timeframe, *, intercept):
    x, y = inputs['x'], inputs['y']
    window = _lookback(params, timeframe)
    available = x.notna() & y.notna()
    previous_x, previous_y = x.where(available).shift(1), y.where(available).shift(1)
    history_x, history_y = previous_x.rolling(window), previous_y.rolling(window)
    beta = history_x.cov(previous_y) / history_y.var().replace(0, np.nan)
    output = x - beta * y
    if intercept:
        output -= history_x.mean() - beta * history_y.mean()
    return output


def _cross_section(inputs, params, eligible, timeframe, *, kind):
    values = inputs['x'].where(eligible)
    if kind == 'cs_rank':
        return values.rank(axis=1, method='average', pct=True)
    if kind == 'cs_winsor':
        q = params['quantile']
        return values.clip(lower=values.quantile(q, axis=1), upper=values.quantile(1 - q, axis=1), axis=0)
    demeaned = values.sub(values.mean(axis=1), axis=0)
    return demeaned.div(values.std(axis=1).replace(0, np.nan), axis=0) if kind == 'cs_z' else demeaned


def _cs_resid(inputs, params, eligible, timeframe):
    available = eligible & inputs['x'].notna() & inputs['y'].notna()
    x, y = inputs['x'].where(available), inputs['y'].where(available)
    x_centered, y_centered = x.sub(x.mean(axis=1), axis=0), y.sub(y.mean(axis=1), axis=0)
    beta = (x_centered * y_centered).sum(axis=1) / y_centered.pow(2).sum(axis=1).replace(0, np.nan)
    return x_centered - y_centered.mul(beta, axis=0)


def _seasonal(inputs, params, eligible, timeframe):
    period = duration_bars(params['period_hours'], timeframe)
    samples = np.stack([inputs['x'].shift(period * offset).to_numpy() for offset in range(1, params['count'] + 1)])
    return pd.DataFrame(np.median(samples, axis=0), index=inputs['x'].index, columns=inputs['x'].columns)


def _scalar(inputs, params, eligible, timeframe, *, kind):
    values = inputs['x']
    if kind == 'clip':
        return values.clip(lower=params['lower'], upper=params['upper'])
    if kind == 'log1p':
        return np.log1p(values.where(values > -1))
    return {'abs': np.abs, 'sign': np.sign, 'negate': np.negative}[kind](values)


def _market(inputs, params, eligible, timeframe, *, kind):
    values = next(iter(inputs.values()))
    if kind == 'coin':
        symbol = params['symbol']
        return values[symbol].rename(None) if symbol in values else pd.Series(np.nan, index=values.index)
    values = values.where(eligible)
    if kind == 'count':
        return values.notna().sum(axis=1).astype(float)
    method = 'mean' if kind == 'breadth' else kind.removeprefix('cs_')
    return getattr(values, method)(axis=1).astype(float)


def _compare(inputs, params, eligible, timeframe, *, kind):
    values = inputs['x']
    return getattr(values, kind)(params['threshold']).astype('boolean').where(values.notna())


def _pair_compare(inputs, params, eligible, timeframe, *, kind):
    a, b = inputs['a'], inputs['b']
    return getattr(a, kind)(b).astype('boolean').where(a.notna() & b.notna())


def _between(inputs, params, eligible, timeframe):
    values = inputs['x']
    return (values.ge(params['lower']) & values.le(params['upper'])).astype('boolean').where(values.notna())


def _crosses(inputs, params, eligible, timeframe, *, above):
    a, b = inputs['a'], inputs['b']
    available = a.notna() & b.notna() & a.shift(1).notna() & b.shift(1).notna()
    values = (a.gt(b) & a.shift(1).le(b.shift(1))) if above else (a.lt(b) & a.shift(1).ge(b.shift(1)))
    return values.astype('boolean').where(available)


def _tail(inputs, params, eligible, timeframe, *, top):
    values = inputs['x'].where(eligible)
    selected = values.rank(axis=1, method='average', pct=True, ascending=not top).le(params['quantile'])
    selected.loc[(selected.sum(axis=1) < params['min_count']) | values.nunique(axis=1).le(1), :] = False
    return selected.astype('boolean').where(values.notna())


def _boolean(inputs, params, eligible, timeframe, *, kind):
    if kind in ('and', 'or'):
        a, b = inputs['a'].astype('boolean'), inputs['b'].astype('boolean')
        return (a & b) if kind == 'and' else (a | b)
    values = inputs['cond'].astype('boolean')
    if kind == 'persist':
        persistent = values.astype(float).rolling(params['count']).min()
        return persistent.eq(1).astype('boolean').where(persistent.notna())
    return ~values if kind == 'not' else values.copy()


def _calendar(inputs, params, eligible, timeframe, *, kind):
    values = inputs['x']
    clock = values.index.tz_convert('UTC')
    if kind == 'hour_in':
        selected = clock.hour.isin(params['hours'])
    elif kind == 'weekday_in':
        selected = clock.dayofweek.isin(params['weekdays'])
    else:
        period = pd.Timedelta(hours=params['hours'])
        offset = pd.Timedelta(hours=params['phase_hours'])
        selected = ((clock - pd.Timestamp('1970-01-01', tz='UTC') - offset) % period) == pd.Timedelta(0)
    return pd.DataFrame(np.broadcast_to(np.asarray(selected)[:, None], values.shape),
                        index=values.index, columns=values.columns, dtype='boolean')
