"""The legacy engine's signals, frozen after phase 7 deleted the engine.

The legacy strategy specs must keep reproducing these sides, so the arithmetic stays as it was.
"""
import numpy as np
import pandas as pd


def price_change(bars: pd.DataFrame, lookback: int) -> pd.Series:
    return bars["close"].pct_change(lookback)


def ema_ratio(bars: pd.DataFrame, lookback: int) -> pd.Series:
    fast = max(1, lookback // 4)
    ema_fast = bars["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = bars["close"].ewm(span=lookback, adjust=False).mean()
    return ema_fast / ema_slow - 1


def donchian_position(bars: pd.DataFrame, lookback: int) -> pd.Series:
    high_max = bars["high"].rolling(lookback, min_periods=lookback).max()
    low_min = bars["low"].rolling(lookback, min_periods=lookback).min()
    position = (bars["close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    return position - 0.5


SIGNAL_FN = {
    "momentum": price_change,
    "mean_reversion": price_change,
    "trend_following": ema_ratio,
    "breakout": donchian_position,
}

FADE = {"mean_reversion"}
