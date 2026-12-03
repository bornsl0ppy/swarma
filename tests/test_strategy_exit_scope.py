from swarms.trading.protocol_settings import ProtocolSettings

SETTINGS = ProtocolSettings.load("plans/protocol-settings.json")

from datetime import date

import numpy as np
import pandas as pd
import pytest

from swarms.trading.execution import MarketData
from swarms.trading.strategy import evaluate_strategy, run_strategy
from tests.test_execution import market


def ranked_market(*, price_exit=False, drop_membership=True):
    prices = np.full(49, 100.)
    if price_exit:
        prices[24:] = 80
    raw = market(prices, symbols=("AAA", "BBB", "CCC", "DDD"))
    close = raw["klines"].pivot(index="close_time", columns="symbol", values="close")
    volume = pd.DataFrame(np.tile([4., 3., 2., 1.], (len(close), 1)),
                          index=close.index, columns=close.columns)
    eligible = pd.DataFrame(True, index=close.index, columns=close.columns)
    if drop_membership:
        eligible.loc[eligible.index >= pd.Timestamp("2024-01-02T00:00Z"), "AAA"] = False
        rows = raw["eligibility"]
        rows.loc[(rows.day == pd.Timestamp("2024-01-02T00:00Z")) & (rows.symbol == "AAA"), "eligible"] = False
    data = MarketData(**{key: raw[key] for key in (
        "klines", "mark_prices", "funding", "eligibility", "metadata",
    )})
    spec = {
        "timeframe_hours": 1,
        "input_sets": ["P"],
        "nodes": [
            {"id": "entry", "block": "top", "inputs": {"x": "$quote_volume"},
             "params": {"quantile": .4, "min_count": 1}},
            {"id": "retained", "block": "top", "inputs": {"x": "$quote_volume"},
             "params": {"quantile": .7, "min_count": 1}},
            {"id": "rank_exit", "block": "not", "inputs": {"cond": "retained"}},
        ],
        "long": "entry",
        "exits": [{"kind": "signal", "input": "rank_exit"}],
    }
    return data, spec, {"close": close, "quote_volume": volume}, eligible


def run_spec(data, spec, inputs, eligible):
    return run_strategy(data, spec, inputs, eligible,
                        start=date(2024, 1, 1), end=date(2024, 1, 3), settings=SETTINGS)


def test_price_exit_still_fires_when_rank_exit_is_outside_its_universe():
    data, spec, inputs, eligible = ranked_market(price_exit=True)
    spec["nodes"].extend([
        {"id": "price_exit", "block": "lt", "inputs": {"x": "$close"},
         "params": {"threshold": 90}},
        {"id": "exit", "block": "or", "inputs": {"a": "rank_exit", "b": "price_exit"}},
    ])
    spec["exits"][0]["input"] = "exit"

    result = run_spec(data, spec, inputs, eligible)

    trade, = [trade for trade in result.trades if trade.symbol == "AAA"]
    assert trade.entry_time == pd.Timestamp("2024-01-01T01:00Z")
    assert trade.exit_time == pd.Timestamp("2024-01-02T00:00Z")
    assert trade.exit_reason == "signal"
    assert trade.exit_price == 80


def test_negated_rank_exit_defers_when_the_universe_filter_drops_a_held_coin():
    data, spec, inputs, eligible = ranked_market(drop_membership=False)
    inputs["volume"] = pd.DataFrame(1., index=eligible.index, columns=eligible.columns)
    inputs["volume"].loc[inputs["volume"].index >= pd.Timestamp("2024-01-02T00:00Z"), "AAA"] = 2
    spec["nodes"].append({
        "id": "universe", "block": "lt", "inputs": {"x": "$volume"},
        "params": {"threshold": 2},
    })
    spec["universe_filter"] = "universe"

    decisions = evaluate_strategy(spec, inputs, eligible)
    result = run_spec(data, spec, inputs, eligible)

    excluded = decisions[(decisions.symbol == "AAA") & (
        decisions.decision_time >= pd.Timestamp("2024-01-02T00:00Z"))]
    assert not excluded.eligible.any()
    assert excluded.signal_exit.eq(False).all()
    trade, = [trade for trade in result.trades if trade.symbol == "AAA"]
    assert trade.exit_time is None


@pytest.mark.parametrize("price_condition", [False, True])
def test_missing_rank_data_inside_the_universe_invalidates_a_held_position(price_condition):
    data, spec, inputs, eligible = ranked_market(price_exit=price_condition, drop_membership=False)
    inputs["quote_volume"].loc[pd.Timestamp("2024-01-02T00:00Z"), "AAA"] = np.nan
    if price_condition:
        spec["nodes"].extend([
            {"id": "price_exit", "block": "lt", "inputs": {"x": "$close"},
             "params": {"threshold": 90}},
            {"id": "exit", "block": "or", "inputs": {"a": "rank_exit", "b": "price_exit"}},
        ])
        spec["exits"][0]["input"] = "exit"

    with pytest.raises(ValueError, match="Missing or invalid signal_exit"):
        run_spec(data, spec, inputs, eligible)


def test_market_reducer_over_ranks_can_exit_a_coin_outside_the_universe():
    data, spec, inputs, eligible = ranked_market()
    spec["nodes"] = spec["nodes"][:1] + [
        {"id": "rank", "block": "cs_rank", "inputs": {"x": "$quote_volume"}},
        {"id": "count", "block": "count", "inputs": {"x": "rank"}},
        {"id": "market_exit", "block": "lt", "inputs": {"x": "count"},
         "params": {"threshold": 4}},
    ]
    spec["exits"][0]["input"] = "market_exit"

    result = run_spec(data, spec, inputs, eligible)

    trade, = [trade for trade in result.trades if trade.symbol == "AAA"]
    assert trade.exit_time == pd.Timestamp("2024-01-02T00:00Z")
    assert trade.exit_reason == "signal"
