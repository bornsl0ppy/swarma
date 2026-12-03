import numpy as np
import pandas as pd

from swarms.trading.strategy import evaluate_strategy


def test_rank_uses_common_hypothesis_membership_before_entry_conditions():
    spec = {
        "timeframe_hours": 1,
        "input_sets": ["P", "F"],
        "nodes": [
            {"id": "leaders", "block": "top", "inputs": {"x": "$close"},
             "params": {"quantile": .5, "min_count": 1}},
            {"id": "positive_funding", "block": "gt", "inputs": {"x": "$funding_rate"},
             "params": {"threshold": 0}},
            {"id": "entry", "block": "and", "inputs": {"a": "leaders", "b": "positive_funding"}},
        ],
        "long": "entry",
        "exits": [{"kind": "horizon", "hours": 24}],
    }
    clock = pd.date_range("2024-01-01T01:00Z", periods=2, freq="h")
    close = pd.DataFrame([[3., 2., 1.]] * 2, index=clock, columns=list("ABC"))
    funding = pd.DataFrame([[np.nan, 1., 1.], [1., 1., 1.]], index=clock, columns=close.columns)

    decisions = evaluate_strategy(spec, {"close": close, "funding_rate": funding}, close.notna())
    sides = decisions.pivot(index="decision_time", columns="symbol", values="side")
    membership = decisions.pivot(index="decision_time", columns="symbol", values="eligible")

    assert sides.to_numpy().tolist() == [[0, 1, 0], [1, 0, 0]]
    assert membership.to_numpy().tolist() == [[False, True, True], [True, True, True]]


def test_rank_excludes_coins_until_independent_atr_exit_history_is_complete():
    spec = {
        "timeframe_hours": 1,
        "input_sets": ["P"],
        "nodes": [
            {"id": "leaders", "block": "top", "inputs": {"x": "$close"},
             "params": {"quantile": .5, "min_count": 1}},
            {"id": "entry_atr", "block": "atr", "inputs": {"high": "$high", "low": "$low", "close": "$close"},
             "params": {"hours": 1}},
        ],
        "long": "leaders",
        "exits": [{"kind": "horizon", "hours": 24},
                  {"kind": "stop", "unit": "atr", "input": "entry_atr", "multiplier": 3}],
    }
    clock = pd.date_range("2024-01-01T01:00Z", periods=10, freq="h")
    close = pd.DataFrame([[3., 2., 1.]] * 10, index=clock, columns=list("ABC"))
    high, low = close + .5, close - .5
    high.loc[clock[[0, 5]], "A"] = np.nan

    decisions = evaluate_strategy(spec, {"close": close, "high": high, "low": low}, close.notna())
    sides = decisions.pivot(index="decision_time", columns="symbol", values="side")
    membership = decisions.pivot(index="decision_time", columns="symbol", values="eligible")

    assert sides.to_numpy().tolist() == [[0, 0, 0]] * 3 + [[0, 1, 0], [1, 0, 0]] + [[0, 1, 0]] * 4 + [[1, 0, 0]]
    assert membership.to_numpy().tolist() == [[False] * 3] * 3 + [[False, True, True], [True] * 3] + [[False, True, True]] * 4 + [[True] * 3]


def test_a_masked_coin_is_left_out_of_a_cross_sectional_mean_but_still_trades_on_it():
    spec = {
        "timeframe_hours": 1,
        "input_sets": ["P"],
        "nodes": [
            {"id": "liquid", "block": "gt", "inputs": {"x": "$quote_volume"}, "params": {"threshold": 50}},
            {"id": "liquid_close", "block": "mask", "inputs": {"x": "$close", "cond": "liquid"}},
            {"id": "market", "block": "cs_mean", "inputs": {"x": "liquid_close"}},
            {"id": "excess", "block": "spread", "inputs": {"a": "$close", "b": "market"}},
            {"id": "entry", "block": "gt", "inputs": {"x": "excess"}, "params": {"threshold": 0}},
        ],
        "long": "entry",
        "exits": [{"kind": "horizon", "hours": 24}],
    }
    clock = pd.date_range("2024-01-01T01:00Z", periods=2, freq="h")
    close = pd.DataFrame([[1., 2., 100.]] * 2, index=clock, columns=list("ABC"))
    volume = pd.DataFrame([[100., 100., 1.]] * 2, index=clock, columns=close.columns)

    decisions = evaluate_strategy(spec, {"close": close, "quote_volume": volume}, close.notna())
    sides = decisions.pivot(index="decision_time", columns="symbol", values="side")

    assert sides.to_numpy().tolist() == [[0, 1, 1]] * 2
