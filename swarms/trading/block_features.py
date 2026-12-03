from functools import partial

import numpy as np
import pandas as pd

from swarms.trading.blocks import Block, DURATION_HOURS, Parameter, Reference, duration_bars


_INVENTORY = (Reference("Strategy language feature definitions",
                        "plans/building-block-inventory.md#52-transforms-float---float",
                        "Not applicable: mathematical definition"),)

DEFINITIONS = {
    "amihud": "ln of the mean over bars t-L+1..t of abs(returns) / quote_volume, the log price impact per unit of quote "
              "volume; higher means less liquid. Wire returns from a node such as logret of $close. Missing if any input "
              "in the window is missing, a quote_volume is ≤ 0 or the mean is 0. Warmup L - 1 bars.",
    "atr": "Wilder average (weight 1/L) of the true range max(high - low, abs(high - close[t-1]), abs(low - close[t-1])), "
           "seeded with the mean of the first L ranges, in price units: divide by close to compare coins. A missing price "
           "restarts it. Warmup 4L - 1 bars.",
    "day_of_week": "UTC weekday of the bar's close time, Monday 0 to Sunday 6, the same for every coin. A daily bar "
                   "closes at 00:00 of the next day, so it reports the day after the bar traded. Missing where x is "
                   "missing.",
    "donchian_pos": "(close[t] - lowest low) / (highest high - lowest low) over bars t-L+1..t, bar t included, in "
                    "[0, 1]; offset 0.5 centres it at 0. Missing if any input in the window is missing or the range is "
                    "0. Warmup L - 1 bars.",
    "efficiency_ratio": "abs(close[t] - close[t-L]) / Σ abs(close[i] - close[i-1]) over i = t-L+1..t, in [0, 1]: 1 is a "
                        "straight move, near 0 is chop, with no direction. One bar gives only 1. Missing if any close in "
                        "t-L..t is missing or the path is 0. Warmup L bars.",
    "hmom": "ln(close[t] / highest high over bars t-L+1..t), bar t included: the log distance below the rolling high, 0 "
            "when closing at the high. Missing if any input in the window is missing. Warmup L - 1 bars.",
    "hour_of_day": "UTC hour of the bar's close time, 0 to 23, the same for every coin: the 1h bar from 00:00 to 01:00 "
                   "gives 1, 4h bars give 0, 4, ..., 20 and daily bars always 0. Missing where x is missing.",
    "hours_to_funding": "Hours from the bar's close until the coin's next known funding settlement, ≥ 0; wire "
                        "$next_funding_time_hours. It is 0 on the bar closing at a settlement. Missing when the input "
                        "is missing or that time has passed.",
    "max_return": "Mean of the count largest x over bars t-L+1..t, bar t included, over 7 or 30 days; daily timeframe "
                  "only. Feed daily returns such as pct of $close over 24 hours. Missing if any x in the window is "
                  "missing. Warmup L - 1 bars.",
    "per_hour": "funding[t] / interval_hours[t], the last published settlement's rate per hour; wire $funding_rate and "
                "$interval_hours ($funding_mean_3 and $funding_mean_9 are per hour already). Missing when either is "
                "missing or interval_hours ≤ 0.",
    "perp_age": "Days since the perpetual listed, (bar close in epoch hours - listing_time_hours[t]) / 24, in days "
                "although its input is in hours; wire $listing_time_hours. Missing before listing or when the input "
                "is missing.",
    "predicted_funding": "Predicted funding of the running interval per hour, (P + clamp(0.0001 - P, -0.0005, 0.0005)) "
                         "/ 8 with P = weighted_premium[t]; Binance scales an N-hour interval's rate by N/8, so the "
                         "hourly value divides by 8 for every interval. Missing when P or interval_hours is missing or "
                         "interval_hours ≤ 0.",
    "range_vol": "Per-bar log volatility: √ of the mean over bars t-L+1..t of the range variance kind selects "
                 "(parkinson, garman_klass, rogers_satchell); yang_zhang adds the open-gap and open-to-close variances "
                 "and needs L ≥ 2. Missing if any price used is missing or ≤ 0. Warmup L - 1 bars, L for yang_zhang.",
    "realized_var": "Σ x over bars t-L+1..t, bar t included, without squaring: feed $hourly_variance, "
                    "$hourly_up_variance or $hourly_down_variance for the variance over the last hours. Missing if any x "
                    "in the window is missing or negative. Warmup L - 1 bars.",
    "rsi": "100 × U / (U + D), with U and D the Wilder averages (weight 1/L) of close-to-close gains and losses, 50 when "
           "both are 0, in [0, 100]. A missing close restarts it. Warmup 4L bars.",
    "skew": "Bias-adjusted sample skewness of x over bars t-L+1..t, bar t included, 0 for a flat window; daily timeframe "
            "only, at least 72 hours. Feed daily returns. Missing if any x in the window is missing. Warmup L - 1 bars.",
    "taker_imbalance": "ln(Σ taker buy quote volume / Σ taker sell quote volume) over bars t-L+1..t: 0 is balanced, "
                       "above 0 is net taker buying; wire $taker_buy_quote_volume and $quote_volume. Missing if any bar "
                       "in the window is missing or inconsistent, or a sum is 0. Warmup L - 1 bars.",
}


def _window(params, timeframe_hours):
    return duration_bars(params["hours"], timeframe_hours)


def _donchian(inputs, params, eligible, timeframe_hours):
    window = _window(params, timeframe_hours)
    high = inputs["high"].rolling(window).max()
    low = inputs["low"].rolling(window).min()
    return (inputs["close"] - low) / (high - low).replace(0, np.nan)


def _hmom(inputs, params, eligible, timeframe_hours):
    high = inputs["high"].rolling(_window(params, timeframe_hours)).max()
    return np.log(inputs["close"].where(inputs["close"] > 0) / high.where(high > 0))


def _efficiency_ratio(inputs, params, eligible, timeframe_hours):
    window = _window(params, timeframe_hours)
    close = inputs["close"]
    path = close.diff().abs().rolling(window).sum()
    return close.diff(window).abs() / path.replace(0, np.nan)


def _amihud(inputs, params, eligible, timeframe_hours):
    volume = inputs["quote_volume"].where(inputs["quote_volume"] > 0)
    average = (inputs["returns"].abs() / volume).rolling(_window(params, timeframe_hours)).mean()
    return np.log(average.where(average > 0))


def _taker_imbalance(inputs, params, eligible, timeframe_hours):
    window = _window(params, timeframe_hours)
    buy, total = inputs["taker_buy_quote_volume"], inputs["quote_volume"]
    valid = (buy >= 0) & (total >= buy)
    bought = buy.where(valid).rolling(window).sum()
    sold = (total - buy).where(valid).rolling(window).sum()
    return np.log(bought.where(bought > 0) / sold.where(sold > 0))


def _realized_var(inputs, params, eligible, timeframe_hours):
    return inputs["x"].where(inputs["x"] >= 0).rolling(_window(params, timeframe_hours)).sum()


def _wilder(values, window):
    source = values.to_numpy(dtype=float)
    result = np.full(source.shape, np.nan)
    for column in range(source.shape[1]):
        count = 0
        total = 0.
        average = np.nan
        for position, value in enumerate(source[:, column]):
            if not np.isfinite(value):
                count = 0
                total = 0.
                average = np.nan
                continue
            count += 1
            if count <= window:
                total += value
            if count == window:
                average = total / window
            elif count > window:
                average += (value - average) / window
            if count >= 4 * window:
                result[position, column] = average
    return pd.DataFrame(result, index=values.index, columns=values.columns)


def _atr(inputs, params, eligible, timeframe_hours):
    high, low, close = (inputs[key] for key in ("high", "low", "close"))
    previous = close.shift(1)
    ranges = np.fmax(high - low, np.fmax((high - previous).abs(), (low - previous).abs()))
    ranges = ranges.where(high.notna() & low.notna() & close.notna())
    return _wilder(ranges, _window(params, timeframe_hours))


def _rsi(inputs, params, eligible, timeframe_hours):
    change = inputs["close"].diff()
    window = _window(params, timeframe_hours)
    gain = _wilder(change.clip(lower=0), window)
    loss = _wilder((-change).clip(lower=0), window)
    total = gain + loss
    return (100 * gain / total.replace(0, np.nan)).mask(total.eq(0), 50)


def _range_vol(inputs, params, eligible, timeframe_hours):
    opened, high, low, close = (inputs[key].where(inputs[key] > 0) for key in ("open", "high", "low", "close"))
    window = _window(params, timeframe_hours)
    upper, lower, change = np.log(high / opened), np.log(low / opened), np.log(close / opened)
    kind = params["kind"]
    if kind == "parkinson":
        variance = (upper - lower) ** 2 / (4 * np.log(2))
    elif kind == "garman_klass":
        variance = .5 * (upper - lower) ** 2 - (2 * np.log(2) - 1) * change ** 2
    else:
        variance = upper * (upper - change) + lower * (lower - change)
    variance = variance.rolling(window).mean()
    if kind == "yang_zhang":
        if window < 2:
            raise ValueError("Yang-Zhang requires at least two decision bars")
        weight = .34 / (1.34 + (window + 1) / (window - 1))
        opening = np.log(opened / close.shift(1))
        variance = opening.rolling(window).var() + weight * change.rolling(window).var() + (1 - weight) * variance
    return np.sqrt(variance.clip(lower=0))


def _range_warmup(params, timeframe_hours):
    window = _window(params, timeframe_hours)
    if params["kind"] == "yang_zhang" and window < 2:
        raise ValueError("Yang-Zhang requires at least two decision bars")
    return window - (params["kind"] != "yang_zhang")


def _max_return(inputs, params, eligible, timeframe_hours):
    count = params["count"]
    window = _window(params, timeframe_hours)
    if timeframe_hours != 24 or count > window:
        raise ValueError("MAX requires daily returns and at least count days")
    return inputs["x"].rolling(window).apply(lambda values: np.sort(values)[-count:].mean(), raw=True)


def _skew(inputs, params, eligible, timeframe_hours):
    if timeframe_hours != 24 or _window(params, timeframe_hours) < 3:
        raise ValueError("Skew requires at least three daily returns")
    return inputs["x"].rolling(_window(params, timeframe_hours)).skew()


def _per_hour(inputs, params, eligible, timeframe_hours):
    return inputs["funding"] / inputs["interval_hours"].where(inputs["interval_hours"] > 0)


def _predicted_funding(inputs, params, eligible, timeframe_hours):
    premium = inputs["weighted_premium"]
    prediction = (premium + (.0001 - premium).clip(-.0005, .0005)) / 8
    return prediction.where(inputs["interval_hours"] > 0)


def _clock(inputs, params, eligible, timeframe_hours, *, kind):
    values = next(iter(inputs.values()))
    clock = values.index.tz_convert("UTC")
    if kind in ("hour_of_day", "day_of_week"):
        data = clock.hour if kind == "hour_of_day" else clock.dayofweek
        return pd.DataFrame(np.repeat(np.asarray(data)[:, None], len(values.columns), axis=1),
                            index=values.index, columns=values.columns, dtype=float)
    epoch_hours = pd.Series(clock.as_unit("ns").asi8 / 3.6e12, index=values.index)
    elapsed = values.rsub(epoch_hours, axis=0)
    result = -elapsed if kind == "hours_to_funding" else elapsed / 24
    return result.where(result >= 0)


def _feature(name, inputs, evaluate, *, exposure=(), references=(), warmup=None, parameters=None,
             timeframes=(1, 4, 24), input_sets=frozenset({"P"}), parameter_problem=None):
    def complete_inputs(values, params, eligible, timeframe_hours):
        present = np.isfinite(next(iter(values.values())))
        for value in values.values():
            present &= np.isfinite(value)
        result = evaluate({key: value.where(present) for key, value in values.items()},
                          params, eligible, timeframe_hours)
        return result.where(np.isfinite(result))

    return Block(
        name=name, category="feature", shape="per_coin", inputs={port: "float" for port in inputs},
        parameters=parameters if parameters is not None else {"hours": Parameter("duration", DURATION_HOURS, 24)},
        output_type="float", input_sets=input_sets,
        warmup=warmup or (lambda params, hours: _window(params, hours) - 1),
        evaluate=complete_inputs, references=references or _INVENTORY, known_exposure=exposure, timeframes=timeframes,
        definition=DEFINITIONS[name], parameter_problem=parameter_problem,
    )


def building_blocks() -> list[Block]:
    return [
        _feature("donchian_pos", ("high", "low", "close"), _donchian,
                 exposure=("momentum-like",)),
        _feature("hmom", ("high", "close"), _hmom, exposure=("momentum-like",),
                 references=(Reference("Ficura 2023 distance to high", "https://quantitative.cz/wp-content/uploads/2023/09/impact_of_size_and_volume_on_cryptocurrency_momentum_and_reversal.pdf", "Jun 2017 - Dec 2022"),)),
        _feature("efficiency_ratio", ("close",), _efficiency_ratio, warmup=_window,
                 parameter_problem=lambda params, hours: "needs at least 2 bars to give a value"
                 if _window(params, hours) < 2 else None),
        _feature("amihud", ("returns", "quote_volume"), _amihud),
        _feature("taker_imbalance", ("taker_buy_quote_volume", "quote_volume"), _taker_imbalance,
                 references=(Reference("Anastasopoulos et al. 2024 order flow", "https://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2025-Greece/papers/OrderFlowpaper.pdf", "Jan 2018 - Jun 2022"),)),
        _feature("realized_var", ("x",), _realized_var),
        _feature("atr", ("high", "low", "close"), _atr,
                 warmup=lambda params, hours: 4 * _window(params, hours) - 1),
        _feature("rsi", ("close",), _rsi, exposure=("momentum-like",),
                 warmup=lambda params, hours: 4 * _window(params, hours)),
        _feature("range_vol", ("open", "high", "low", "close"), _range_vol,
                 parameters={"hours": Parameter("duration", DURATION_HOURS, 24),
                             "kind": Parameter("choice", ("parkinson", "garman_klass", "rogers_satchell", "yang_zhang"), "parkinson")},
                 warmup=_range_warmup,
                 parameter_problem=lambda params, hours: "needs at least 2 bars for yang_zhang"
                 if params["kind"] == "yang_zhang" and _window(params, hours) < 2 else None,
                 references=(Reference("Yang and Zhang 2000 volatility estimators", "https://doi.org/10.1086/209650", "Methodological; empirical dates not specified in inventory"),)),
        _feature("max_return", ("x",), _max_return, timeframes=(24,), exposure=("beta", "momentum-like"),
                 parameter_problem=lambda params, hours: "count must not exceed the bars of its window"
                 if params["count"] > _window(params, hours) else None,
                 parameters={"hours": Parameter("duration", (168, 720), 168), "count": Parameter("count", (1, 2, 3, 4, 5), 1)},
                 references=(Reference("Li et al. 2021 MAX momentum", "https://centaur.reading.ac.uk/99101/1/MAX%20Momentum.R1.pdf", "Jan 2014 - Jun 2020"),)),
        _feature("skew", ("x",), _skew, timeframes=(24,),
                 parameters={"hours": Parameter("duration", tuple(hours for hours in DURATION_HOURS if hours >= 72 and hours % 24 == 0), 2160)}),
        _feature("per_hour", ("funding", "interval_hours"), _per_hour, parameters={},
                 warmup=lambda params, hours: 0, input_sets=frozenset({"F"}), exposure=("carry",)),
        _feature("predicted_funding", ("weighted_premium", "interval_hours"), _predicted_funding,
                 parameters={}, warmup=lambda params, hours: 0, input_sets=frozenset({"F"}), exposure=("carry",)),
        *[_feature(name, (port,), partial(_clock, kind=name), parameters={}, warmup=lambda params, hours: 0,
                   input_sets=frozenset({"F"}) if name == "hours_to_funding" else frozenset({"P"}))
          for name, port in (("hour_of_day", "x"), ("day_of_week", "x"),
                             ("hours_to_funding", "next_funding_time_hours"), ("perp_age", "listing_time_hours"))],
    ]
