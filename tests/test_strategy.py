import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from swarms.trading.strategy import StrategySpec


def minimal_spec():
    return {
        "timeframe_hours": 1,
        "input_sets": ["P"],
        "nodes": [{"id": "entry", "block": "gt", "inputs": {"x": "$close"},
                   "params": {"threshold": 1}}],
        "long": "entry",
        "exits": [{"kind": "horizon", "hours": 24}],
    }


def test_strategy_cannot_choose_its_own_position_size():
    data = minimal_spec()
    data["weight"] = .5
    with pytest.raises(ValidationError, match="weight"):
        StrategySpec.model_validate(data)


def test_numeric_feature_cannot_be_used_as_an_entry_condition():
    from swarms.trading.strategy import compile_spec

    data = minimal_spec()
    data["nodes"] = [{"id": "entry", "block": "pct", "inputs": {"x": "$close"},
                      "params": {"hours": 24}}]
    with pytest.raises(ValueError, match="bool"):
        compile_spec(data)


def test_json_spec_produces_sides_and_preserves_unavailable_inputs():
    from swarms.trading.strategy import compile_spec, evaluate_strategy

    spec = StrategySpec.model_validate(minimal_spec())
    restored = StrategySpec.model_validate_json(spec.model_dump_json())
    clock = pd.date_range("2024-01-01T01:00Z", periods=4, freq="h")
    close = pd.DataFrame({"A": [2., np.nan, 2., .5], "B": [2., 2., .5, 2.]}, index=clock)
    eligible = pd.DataFrame(True, index=clock, columns=close.columns)
    decisions = evaluate_strategy(compile_spec(restored), {"close": close}, eligible)
    a = decisions[decisions.symbol == "A"]
    assert a.side.tolist() == [1, 0, 1, 0]
    assert a.eligible.tolist() == [True, False, True, True]
    assert set(decisions.side) <= {-1, 0, 1}
    assert len(decisions) == 8


@pytest.mark.parametrize("params", [{"threshold": .12345}, {"threshold": True},
                                    {"threshold": float("nan")}, {"typo": 1}])
def test_compiler_rejects_values_outside_declared_parameter_grids(params):
    from swarms.trading.strategy import compile_spec

    data = minimal_spec()
    data["nodes"][0]["params"] = params
    with pytest.raises(ValueError, match="parameter|grid"):
        compile_spec(data)


@pytest.mark.parametrize("change,match", [
    ({"long": None}, "entry"),
    ({"exits": []}, "exit|rebalance"),
    ({"input_sets": []}, "Input set"),
    ({"entry": {"cooldown_hours": .5}}, "grid"),
    ({"timeframe_hours": 4, "entry": {"cooldown_hours": 2}}, "whole number"),
    ({"exits": [{"kind": "horizon", "hours": 0}]}, "grid"),
    ({"exits": [{"kind": "stop", "multiplier": .12345}]}, "grid"),
    ({"exits": [{"kind": "stop", "unit": "atr"}]}, "input"),
    ({"exits": [{"kind": "signal", "input": "$close"}]}, "bool"),
    ({"exits": [{"kind": "horizon", "hours": 24}] * 2}, "Duplicate"),
])
def test_invalid_strategy_policies_fail_before_evaluation(change, match):
    from swarms.trading.strategy import compile_spec

    data = minimal_spec() | change
    with pytest.raises(ValueError, match=match):
        compile_spec(data)


def test_dead_nodes_are_rejected_and_exit_dependencies_are_compiled():
    from swarms.trading.strategy import compile_spec

    data = minimal_spec()
    data["nodes"].append({"id": "scale", "block": "roll", "inputs": {"x": "$close"},
                          "params": {"hours": 4, "reducer": "std"}})
    with pytest.raises(ValueError, match="Unused"):
        compile_spec(data)
    data["exits"].append({"kind": "stop", "unit": "sigma", "input": "scale", "multiplier": 3})
    compiled = compile_spec(data)
    assert compiled.warmup_bars == 3
    assert compiled.policy.exits[-1].unit == "sigma"


def test_conflicting_frozen_snapshot_sources_are_rejected():
    from swarms.trading.strategy import compile_spec

    data = minimal_spec()
    data["exits"] = [{"kind": "stop", "unit": "sigma", "input": "$close"},
                     {"kind": "take_profit", "unit": "sigma", "input": "$high"}]
    with pytest.raises(ValueError, match="same frozen"):
        compile_spec(data)


@pytest.mark.parametrize("node,match", [
    ({"block": "every", "params": {"hours": 24, "phase_hours": 24}}, "phase"),
    ({"block": "between", "params": {"lower": 1, "upper": -1}}, "lower"),
    ({"block": "gt", "inputs": {"a": "$close"}}, "ports"),
    ({"block": "gt", "inputs": {"x": "entry"}}, "cycle"),
    ({"block": "gt", "inputs": {"x": "absent"}}, "Unknown node"),
])
def test_graph_and_cross_parameter_validation(node, match):
    from swarms.trading.strategy import compile_spec

    data = minimal_spec()
    data["nodes"][0] = {"id": "entry", "inputs": {"x": "$close"}, "params": {}} | node
    with pytest.raises(ValueError, match=match):
        compile_spec(data)


def test_cross_sectional_selection_uses_the_filtered_universe():
    from swarms.trading.strategy import evaluate_strategy

    data = minimal_spec()
    data["nodes"] = [
        {"id": "universe", "block": "lt", "inputs": {"x": "$close"}, "params": {"threshold": 90}},
        {"id": "entry", "block": "top", "inputs": {"x": "$close"},
         "params": {"quantile": .5, "min_count": 1}},
    ]
    data["universe_filter"] = "universe"
    clock = pd.date_range("2024-01-01T01:00Z", periods=3, freq="h")
    close = pd.DataFrame([[100, 95, 50, 10]] * 3, index=clock, columns=list("ABCD"))
    decisions = evaluate_strategy(data, {"close": close}, close.notna())
    assert decisions.groupby("symbol").side.first().to_dict() == {"A": 0, "B": 0, "C": 1, "D": 0}
    assert decisions.groupby("symbol").eligible.first().to_dict() == {"A": False, "B": False, "C": True, "D": True}


def test_intermediate_infinite_values_remain_unavailable_to_conditions():
    from swarms.trading.strategy import evaluate_strategy

    data = minimal_spec()
    data["nodes"].insert(0, {"id": "ratio", "block": "ratio", "inputs": {"a": "$close", "b": "$volume"}})
    data["nodes"][1]["inputs"]["x"] = "ratio"
    clock = pd.date_range("2024-01-01T01:00Z", periods=2, freq="h")
    close = pd.DataFrame({"A": [1e300, 2]}, index=clock)
    volume = pd.DataFrame({"A": [1e-300, 1]}, index=clock)
    decisions = evaluate_strategy(data, {"close": close, "volume": volume}, close.notna())
    assert decisions.side.tolist() == [0, 1]


def test_fill_forward_carries_a_missing_input_through_the_strategy_for_its_hours_only():
    from swarms.trading.strategy import evaluate_strategy

    data = minimal_spec()
    data["nodes"].insert(0, {"id": "filled", "block": "fill_forward", "inputs": {"x": "$volume"}, "params": {"hours": 3}})
    data["nodes"][1]["inputs"]["x"] = "filled"
    clock = pd.date_range("2024-01-01T01:00Z", periods=6, freq="h")
    close = pd.DataFrame({"A": [1.] * 6}, index=clock)
    volume = pd.DataFrame({"A": [2., np.nan, np.nan, np.nan, 2., np.nan]}, index=clock)
    decisions = evaluate_strategy(data, {"close": close, "volume": volume}, close.notna())
    assert decisions.side.tolist() == [1, 1, 1, 0, 1, 1]



def test_fill_forward_carries_nothing_across_bars_its_input_is_out_of_scope():
    from swarms.trading.strategy import evaluate_strategy

    data = minimal_spec() | {"universe_filter": "universe", "exits": [{"kind": "signal", "input": "leave"},
                                                                    {"kind": "horizon", "hours": 24}]}
    data["nodes"] = [{"id": "universe", "block": "lt", "inputs": {"x": "$close"}, "params": {"threshold": 90}},
                     {"id": "rank", "block": "cs_rank", "inputs": {"x": "$close"}},
                     {"id": "filled", "block": "fill_forward", "inputs": {"x": "rank"}, "params": {"hours": 3}},
                     {"id": "leave", "block": "gt", "inputs": {"x": "filled"}, "params": {"threshold": .5}},
                     {"id": "entry", "block": "gt", "inputs": {"x": "$close"}, "params": {"threshold": 1}}]
    clock = pd.date_range("2024-01-01T01:00Z", periods=4, freq="h")
    close = pd.DataFrame({"A": [80., 95, 95, 80], "B": [50.] * 4, "C": [10.] * 4}, index=clock)
    decisions = evaluate_strategy(data, {"close": close}, close.notna())
    assert decisions[decisions.symbol == "A"].signal_exit.tolist() == [True, False, False, True]


def test_fill_forward_keeps_a_held_coins_present_exit_input_when_it_loses_eligibility():
    from swarms.trading.strategy import evaluate_strategy

    data = minimal_spec() | {"exits": [{"kind": "signal", "input": "below"}, {"kind": "horizon", "hours": 24}]}
    data["nodes"] += [{"id": "filled", "block": "fill_forward", "inputs": {"x": "$close"}, "params": {"hours": 3}},
                      {"id": "below", "block": "lt", "inputs": {"x": "filled"}, "params": {"threshold": 90}}]
    clock = pd.date_range("2024-01-01T01:00Z", periods=3, freq="h")
    close = pd.DataFrame({"A": [100., 80, np.nan]}, index=clock)
    eligible = pd.DataFrame({"A": [True, False, False]}, index=clock)
    decisions = evaluate_strategy(data, {"close": close}, eligible)
    assert decisions.signal_exit.tolist() == [False, True, True]

def test_exit_inputs_are_exposed_without_masking_held_position_data():
    from swarms.trading.strategy import evaluate_strategy

    data = minimal_spec()
    data["exits"] = [{"kind": "signal", "input": "entry"},
                     {"kind": "stop", "unit": "sigma", "input": "$close", "multiplier": 3}]
    data["rebalance"] = "entry"
    clock = pd.date_range("2024-01-01T01:00Z", periods=2, freq="h")
    close = pd.DataFrame({"A": [2., .5]}, index=clock)
    eligible = pd.DataFrame({"A": [True, False]}, index=clock)
    decisions = evaluate_strategy(data, {"close": close}, eligible)
    assert decisions.signal_exit.tolist() == [True, False]
    assert decisions.sigma.tolist() == [2., .5]
    assert decisions.rebalance.tolist() == [True, False]


def test_composed_warmup_recovers_only_after_complete_history_and_is_causal():
    from swarms.trading.causality import assert_causal
    from swarms.trading.strategy import compile_spec, evaluate_strategy

    data = minimal_spec()
    data["nodes"] = [
        {"id": "change", "block": "pct", "inputs": {"x": "$close"}, "params": {"hours": 1}},
        {"id": "mean", "block": "roll", "inputs": {"x": "change"},
         "params": {"hours": 4, "gap_hours": 1}},
        {"id": "entry", "block": "top", "inputs": {"x": "mean"},
         "params": {"quantile": .5, "min_count": 1}},
    ]
    compiled = compile_spec(data)
    assert compiled.warmup_bars == 5
    clock = pd.date_range("2024-01-01T01:00Z", periods=48, freq="h")
    close = pd.DataFrame(np.exp(np.arange(48)[:, None] * np.array([.01, .02, .03])),
                         index=clock, columns=list("ABC"))
    close.loc[clock[12], "A"] = np.nan
    membership = pd.DataFrame(1., index=clock, columns=close.columns)

    def evaluate(panels):
        result = evaluate_strategy(compiled, {"close": panels["close"]}, panels["membership"].gt(.5))
        return result.pivot(index="decision_time", columns="symbol", values=["side", "eligible"])

    result = evaluate({"close": close, "membership": membership})
    assert not result.eligible.iloc[:5].any().any()
    assert not result.eligible.A.iloc[12:18].any()
    assert result.eligible.A.iloc[18]
    assert result.side.iloc[5:].abs().sum().sum() > 0
    assert_causal(evaluate, {"close": close, "membership": membership})


def test_market_history_is_available_during_entry_warmup():
    from swarms.trading.strategy import compile_spec, evaluate_strategy

    data = minimal_spec()
    data["nodes"] = [
        {"id": "market", "block": "cs_mean", "inputs": {"x": "$close"}},
        {"id": "history", "block": "roll", "inputs": {"x": "market"}, "params": {"hours": 4}},
        {"id": "entry", "block": "gt", "inputs": {"x": "history"}, "params": {"threshold": 1}},
    ]
    clock = pd.date_range("2024-01-01T01:00Z", periods=10, freq="h")
    close = pd.DataFrame({"A": [2.] * 10, "B": [4.] * 10}, index=clock)
    compiled = compile_spec(data)
    assert compiled.warmup_bars == 3
    decisions = evaluate_strategy(compiled, {"close": close}, close.notna())
    assert decisions[decisions.symbol == "A"].side.tolist() == [0] * 3 + [1] * 7


def test_named_market_context_does_not_require_unused_target_coin_data():
    from swarms.trading.strategy import evaluate_strategy

    data = minimal_spec()
    data["input_sets"] = ["P", "X"]
    data["nodes"].insert(0, {"id": "btc", "block": "coin", "inputs": {"x": "$open_interest"}})
    data["nodes"][1]["inputs"]["x"] = "btc"
    clock = pd.date_range("2024-01-01T01:00Z", periods=3, freq="h")
    interest = pd.DataFrame({"BTCUSDT": [2., 2., 2.], "ALT": [np.nan] * 3}, index=clock)
    eligible = pd.DataFrame({"BTCUSDT": [False] * 3, "ALT": [True] * 3}, index=clock)
    decisions = evaluate_strategy(data, {"open_interest": interest}, eligible)
    assert decisions[decisions.symbol == "ALT"].side.tolist() == [1, 1, 1]


def test_unavailable_computed_exit_input_prevents_entry():
    from swarms.trading.strategy import evaluate_strategy

    data = minimal_spec()
    data["nodes"].append({"id": "scale", "block": "ratio", "inputs": {"a": "$close", "b": "$volume"}})
    data["exits"].append({"kind": "stop", "unit": "sigma", "input": "scale"})
    clock = pd.date_range("2024-01-01T01:00Z", periods=3, freq="h")
    close = pd.DataFrame({"A": [2., 2., 2.]}, index=clock)
    volume = pd.DataFrame({"A": [0., 1., 1.]}, index=clock)
    decisions = evaluate_strategy(data, {"close": close, "volume": volume}, close.notna())
    assert decisions.side.tolist() == [0, 1, 1]
    assert decisions.eligible.tolist() == [False, True, True]


def test_calendar_choices_do_not_accept_booleans_as_hour_numbers():
    from swarms.trading.strategy import compile_spec

    data = minimal_spec()
    data["nodes"][0] = {"id": "entry", "block": "hour_in", "inputs": {"x": "$close"},
                        "params": {"hours": [True]}}
    with pytest.raises(ValueError, match="grid"):
        compile_spec(data)
    data["nodes"][0]["params"]["hours"] = [1]
    compile_spec(data)


def test_compiled_graph_cannot_change_validated_parameters_or_ports():
    from swarms.trading.strategy import compile_spec

    compiled = compile_spec(minimal_spec())
    with pytest.raises(TypeError):
        compiled.nodes[0].params["threshold"] = .12345
    with pytest.raises(TypeError):
        compiled.nodes[0].inputs["x"] = "$funding_rate"


def test_universe_filtered_rank_combinators_and_scoped_exits_are_causal():
    from swarms.trading.causality import assert_causal
    from swarms.trading.strategy import compile_spec, evaluate_strategy

    compiled = compile_spec({
        "timeframe_hours": 1, "input_sets": ["P"],
        "nodes": [
            {"id": "liquid", "block": "gt", "inputs": {"x": "$volume"}, "params": {"threshold": 1}},
            {"id": "leaders", "block": "top", "inputs": {"x": "$close"}, "params": {"quantile": .5, "min_count": 1}},
            {"id": "rich", "block": "gt", "inputs": {"x": "$close"}, "params": {"threshold": 90}},
            {"id": "entry", "block": "and", "inputs": {"a": "leaders", "b": "rich"}},
            {"id": "rank", "block": "cs_rank", "inputs": {"x": "$close"}},
            {"id": "smooth_rank", "block": "roll", "inputs": {"x": "rank"}, "params": {"hours": 4}},
            {"id": "weak", "block": "lt", "inputs": {"x": "smooth_rank"}, "params": {"threshold": .3}},
            {"id": "cheap", "block": "lt", "inputs": {"x": "$close"}, "params": {"threshold": 90}},
            {"id": "exit", "block": "or", "inputs": {"a": "weak", "b": "cheap"}},
        ],
        "long": "entry", "universe_filter": "liquid",
        "exits": [{"kind": "signal", "input": "exit"}, {"kind": "horizon", "hours": 24}],
    })
    random = np.random.default_rng(44)
    clock = pd.date_range("2024-01-01T01:00Z", periods=120, freq="h")
    coins = list("ABCDE")
    close = pd.DataFrame(100 * np.exp(random.normal(0, .02, (120, 5)).cumsum(axis=0)), index=clock, columns=coins)
    close = close.mask(random.random(close.shape) < .03)
    volume = pd.DataFrame(random.uniform(.6, 2.5, (120, 5)), index=clock, columns=coins)
    volume.iloc[:4] = 2.
    volume.iloc[2, 0] = .5
    membership = pd.DataFrame(random.random((120, 5)) < .9, index=clock, columns=coins).astype(float)

    def evaluate(panels):
        decisions = evaluate_strategy(compiled, {"close": panels["close"], "volume": panels["volume"]},
                                      panels["membership"].gt(.5))
        decisions["signal_exit"] = decisions.signal_exit.map({True: 1., False: 0.}).astype(float)
        decisions["eligible"] = decisions.eligible.astype(float)
        return decisions.pivot(index="decision_time", columns="symbol", values=["side", "eligible", "signal_exit"])

    result = evaluate({"close": close, "volume": volume, "membership": membership})
    assert result.side.gt(0).sum().sum() > 10
    assert result.signal_exit.eq(0).sum().sum() > 10 and result.signal_exit.isna().sum().sum() > 10
    assert_causal(evaluate, {"close": close, "volume": volume, "membership": membership})


def test_nothing_a_planner_can_choose_offers_a_sub_hour_option():
    from swarms.trading.blocks import DURATION_HOURS, registry

    assert StrategySpec.model_json_schema()["properties"]["timeframe_hours"]["enum"] == [1, 4, 24]
    assert all(hours >= 1 and float(hours).is_integer() for hours in DURATION_HOURS)
    for block in registry().values():
        assert set(block.timeframes) <= {1, 4, 24}, block.name
        for name, parameter in block.parameters.items():
            if parameter.kind == "duration":
                assert all(float(hours).is_integer() for hours in parameter.grid), (block.name, name)


def test_a_constant_node_with_no_inputs_weights_a_signal_inside_a_strategy():
    from swarms.trading.strategy import evaluate_strategy

    spec = {
        "timeframe_hours": 1,
        "input_sets": ["P"],
        "nodes": [
            {"id": "weight", "block": "constant", "inputs": {}, "params": {"value": -1}},
            {"id": "flipped", "block": "multiply", "inputs": {"a": "$close", "b": "weight"}},
            {"id": "entry", "block": "gt", "inputs": {"x": "flipped"}, "params": {"threshold": -2}},
        ],
        "long": "entry",
        "exits": [{"kind": "horizon", "hours": 24}],
    }
    clock = pd.date_range("2024-01-01T01:00Z", periods=2, freq="h")
    close = pd.DataFrame([[1., 3.]] * 2, index=clock, columns=list("AB"))

    decisions = evaluate_strategy(spec, {"close": close}, close.notna())
    sides = decisions.pivot(index="decision_time", columns="symbol", values="side")

    assert sides.to_numpy().tolist() == [[1, 0]] * 2


def one_feature_spec(block, inputs, params, timeframe=24):
    return {"timeframe_hours": timeframe, "input_sets": ["P"],
            "nodes": [{"id": "feature", "block": block, "inputs": inputs, "params": params},
                      {"id": "entry", "block": "gt", "inputs": {"x": "feature"}, "params": {"threshold": 0}}],
            "long": "entry", "exits": [{"kind": "horizon", "hours": 24}]}


@pytest.mark.parametrize("block,inputs,params", [
    ("ts_z", {"x": "$close"}, {"hours": 24}),
    ("roll", {"x": "$close"}, {"hours": 24, "reducer": "std"}),
    ("ts_resid", {"x": "$close", "y": "$open"}, {"hours": 24}),
    ("resid", {"x": "$close", "y": "$open"}, {"hours": 24}),
    ("efficiency_ratio", {"close": "$close"}, {"hours": 24}),
    ("ts_pair_stat", {"x": "$close", "y": "$open"}, {"hours": 48}),
], ids=lambda value: value if isinstance(value, str) else None)
def test_a_window_too_short_to_give_a_value_on_the_timeframe_fails_before_evaluation(block, inputs, params):
    from swarms.trading.strategy import compile_spec

    with pytest.raises(ValueError, match=f"{block} needs at least"):
        compile_spec(one_feature_spec(block, inputs, params))
    compile_spec(one_feature_spec(block, inputs, params | {"hours": 72}))


def test_fill_forward_carries_at_most_48_hours_and_needs_two_bars_of_the_timeframe():
    from swarms.trading.block_transforms import building_blocks
    from swarms.trading.strategy import compile_spec

    block = next(block for block in building_blocks() if block.name == "fill_forward")
    assert max(block.parameters["hours"].grid) == 48
    with pytest.raises(ValueError, match="fill_forward needs at least 2 bars"):
        compile_spec(one_feature_spec("fill_forward", {"x": "$close"}, {"hours": 24}))
    compile_spec(one_feature_spec("fill_forward", {"x": "$close"}, {"hours": 48}))


@pytest.mark.parametrize("timeframe,hours,closes", [(4, [1], False), (24, [8], False), (24, [0, 12], False),
                                                    (4, [0, 8, 16], True), (24, [0], True), (1, [5], True)])
def test_an_hour_a_bar_of_the_timeframe_never_closes_at_fails_before_evaluation(timeframe, hours, closes):
    from swarms.trading.strategy import compile_spec

    spec = {"timeframe_hours": timeframe, "input_sets": ["P"],
            "nodes": [{"id": "entry", "block": "hour_in", "inputs": {"x": "$close"}, "params": {"hours": hours}}],
            "long": "entry", "exits": [{"kind": "horizon", "hours": 24}]}
    if closes:
        compile_spec(spec)
    else:
        with pytest.raises(ValueError, match="never closes"):
            compile_spec(spec)


def buffered_spec(params, hours=2):
    return {"timeframe_hours": 1, "input_sets": ["P"],
            "nodes": [{"id": "schedule", "block": "every", "inputs": {"x": "$close"}, "params": {"hours": hours}},
                      {"id": "pick", "block": "buffered_select", "inputs": {"x": "$close", "when": "schedule"},
                       "params": params}],
            "long": "pick", "rebalance": "schedule"}


@pytest.mark.parametrize("params,problem", [
    ({"enter_quantile": .3, "exit_quantile": .2}, " needs exit_quantile at least enter_quantile"),
    ({"enter_quantile": .2, "exit_quantile": .6}, ".exit_quantile must use its declared parameter grid"),
])
def test_buffered_select_keeps_its_exit_share_between_its_entry_share_and_one_half(params, problem):
    from swarms.trading.strategy import compile_spec

    with pytest.raises(ValueError, match=f"buffered_select{problem}"):
        compile_spec(buffered_spec(params))
    compile_spec(buffered_spec({"enter_quantile": .2, "exit_quantile": .5}))
    compile_spec(buffered_spec({"enter_quantile": .4, "exit_quantile": .4}))


def test_buffered_select_wired_to_the_rebalance_schedule_moves_its_pick_only_on_rebalance_bars():
    from swarms.trading.strategy import evaluate_strategy

    clock = pd.date_range("2024-01-01T01:00Z", periods=5, freq="h")
    close = pd.DataFrame([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [5, 4, 3, 2, 1], [5, 4, 3, 2, 1]],
                         index=clock, columns=list("ABCDE"), dtype=float)
    eligible = close.notna()
    eligible.loc[clock[4], "A"] = False
    decisions = evaluate_strategy(buffered_spec({"enter_quantile": .2, "exit_quantile": .4, "min_count": 1}),
                                  {"close": close}, eligible)
    sides = decisions.pivot(index="decision_time", columns="symbol", values="side")
    assert sides.to_numpy().tolist() == [[0, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0],
                                         [0, 0, 0, 0, 0]]
    assert decisions.groupby("decision_time").rebalance.first().tolist() == [False, True, False, True, False]
