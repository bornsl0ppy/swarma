"""The answers each loop step accepts: strict schemas that both CLIs take, and the checks beyond them (5.6)."""
from hashlib import sha256
import json
import tomllib

import pytest

from swarms.trading.loop.answers import (ANSWERS, Draft, ModelError, Plan, check_draft, hypothesis_bank,
                                         planned_runs, schema_sha256, schema_text, strategy_spec, strategy_structure,
                                         strict_schema)
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.neighbourhood import SIZES
from swarms.trading.strategy import StrategySpec
from tests.checkouts import ROOT
from tests.loop_harness import DRAFT, PROPOSAL, momentum_spec, variation

SERVED = ({"id": "2212.06888", "version": 6, "submitted": "2024-08-21"},)
WINDOW_COINS = frozenset({"BTCUSDT", "ETHUSDT"})
STRICT_REFUSES = {"$ref", "$defs", "default", "title", "minLength", "maxLength"}
LOOKBACK, HORIZON, COOLDOWN = "nodes.ret.hours", "exits.horizon.hours", "entry.cooldown_hours"
GRID_PARAMETERS = ("nodes.ret.hours", "nodes.range.hours", "nodes.up.threshold", "entry.cooldown_hours",
                   "exits.horizon.hours", "exits.stop.multiplier", "exits.take_profit.multiplier",
                   "exits.trail.multiplier")


def strict_nodes(node, path="answer"):
    yield path, node
    for name, child in node.get("properties", {}).items():
        yield from strict_nodes(child, f"{path}.{name}")
    if "items" in node:
        yield from strict_nodes(node["items"], f"{path}[]")
    for index, option in enumerate(node.get("anyOf", ())):
        yield from strict_nodes(option, f"{path}|{index}")


def bank(coins=()):
    return hypothesis_bank(Draft.model_validate(DRAFT | {"hypotheses": [
        DRAFT["hypotheses"][0] | {"coins": list(coins)}, DRAFT["hypotheses"][1]]}))


def plan(centre, varied=(LOOKBACK,), size=5, hypothesis="h1", proposal=None):
    return Plan.model_validate({"hypothesis": hypothesis, "centre": centre, "varied": list(varied), "size": size,
                                "proposal": proposal, "end_campaign": None})


def runs(answer, coins=(), input_sets=("P",), timeframes=(24,)):
    return planned_runs(answer, bank=bank(coins), input_sets=list(input_sets), timeframes=list(timeframes))


def in_language(spec):
    return StrategySpec.model_validate(spec).model_dump(mode="json")


def setting(spec, path):
    """The value a spec in the language's own form sets at a grid parameter's path."""
    section, *place = path.split(".")
    if section == "nodes":
        return next(node for node in spec["nodes"] if node["id"] == place[0])["params"][place[1]]
    if section == "entry":
        return spec["entry"][place[0]]
    return next(exit for exit in spec["exits"] if exit["kind"] == place[0])[place[1]]


def without(spec, path):
    """The spec with its value at a grid parameter's path left out."""
    copied = json.loads(json.dumps(spec))
    section, *place = path.split(".")
    if section == "nodes":
        del next(node for node in copied["nodes"] if node["id"] == place[0])["params"][place[1]]
    elif section == "entry":
        del copied["entry"][place[0]]
    else:
        del next(exit for exit in copied["exits"] if exit["kind"] == place[0])[place[1]]
    return copied


def every_kind_of_grid_parameter():
    """A daily strategy with a grid parameter of every kind: node parameters set or left at their default, the entry
    cooldown, the horizon's hours, a stop's fraction, a take-profit's multiple of an ATR and a chandelier trail's."""
    return {"timeframe_hours": 24, "input_sets": ["P"],
            "nodes": [{"id": "ret", "block": "pct", "inputs": {"x": "$close"}, "params": {"hours": 72}},
                      {"id": "range", "block": "atr", "inputs": {"high": "$high", "low": "$low", "close": "$close"}},
                      {"id": "rank", "block": "cs_rank", "inputs": {"x": "ret"}},
                      {"id": "up", "block": "gt", "inputs": {"x": "rank"}, "params": {"threshold": 0.8}}],
            "long": "up", "entry": {"trigger": "level", "cooldown_hours": 48, "opposite": "ignore"},
            "exits": [{"kind": "horizon", "hours": 72}, {"kind": "stop", "multiplier": 0.05},
                      {"kind": "take_profit", "multiplier": 2, "unit": "atr", "input": "range"},
                      {"kind": "trail", "multiplier": 3, "input": "range"}]}


def test_the_installed_schemas_are_the_strict_schemas_the_runtime_answers_generate():
    from swarms.trading.code_versions import HOST_ARTIFACTS

    roles = tomllib.loads((ROOT / "host" / "roles.toml").read_text())["roles"]
    assert {role["schema"] for role in roles.values()} == {f"/etc/schwarma/schemas/{kind}.json" for kind in ANSWERS}
    for name, role in roles.items():
        assert role["schema"] == f"/etc/schwarma/schemas/{name.split('.')[1]}.json"
    for kind, answer in ANSWERS.items():
        installed = ROOT / "host" / "schemas" / f"{kind}.json"
        assert f"host/schemas/{kind}.json" in HOST_ARTIFACTS
        assert installed.read_text() == schema_text(answer)
        assert json.loads(installed.read_text()) == strict_schema(answer)
        assert schema_sha256(answer) == sha256(installed.read_bytes()).hexdigest()


@pytest.mark.parametrize("kind", sorted(ANSWERS))
def test_every_schema_is_strict_with_every_property_required_closed_objects_and_nullable_fields(kind):
    schema = strict_schema(ANSWERS[kind])
    assert schema["type"] == "object" and "anyOf" not in schema
    for path, node in strict_nodes(schema):
        assert not STRICT_REFUSES & set(node), path
        if node.get("type") == "object" or "properties" in node:
            assert node["additionalProperties"] is False and node["required"] == list(node["properties"]), path
    nullable = {path for path, node in strict_nodes(schema) if {"type": "null"} in node.get("anyOf", ())}
    expected = {"drafter": set(), "reporter": set(),
                "planner": {*(f"answer.{name}" for name in
                              ("hypothesis", "centre", "varied", "size", "proposal", "end_campaign")),
                            *(f"answer.centre|0.{name}" for name in
                              ("symbol", "long", "short", "universe_filter", "rebalance")),
                            "answer.centre|0.exits[].hours", "answer.centre|0.exits[].input"}}[kind]
    assert nullable == expected


def centre_schema():
    return strict_schema(Plan)["properties"]["centre"]["anyOf"][0]


def test_the_planner_names_a_hypothesis_a_centre_one_or_two_varied_parameters_and_a_batch_size_of_5_or_9():
    planner = strict_schema(Plan)
    assert list(planner["properties"]) == ["hypothesis", "centre", "varied", "size", "proposal", "end_campaign"]
    varied = planner["properties"]["varied"]["anyOf"][0]
    assert (varied["type"], varied["items"]["type"], varied["minItems"], varied["maxItems"]) == ("array", "string", 1, 2)
    assert planner["properties"]["size"]["anyOf"][0] == {"enum": list(SIZES), "type": "integer"}
    assert list(SIZES) == [5, 9]


def test_the_campaign_timeframes_and_input_sets_come_from_the_loop_settings():
    drafter = strict_schema(Draft)["properties"]
    centre = centre_schema()["properties"]
    assert drafter["timeframes"]["items"]["enum"] == list(LOOP_SETTINGS.timeframes) == [1, 4, 24]
    assert drafter["input_sets"]["items"]["enum"] == list(LOOP_SETTINGS.input_sets) == ["P", "F", "X"]
    assert centre["timeframe_hours"]["enum"] == list(LOOP_SETTINGS.timeframes)
    assert centre["input_sets"]["items"]["enum"] == list(LOOP_SETTINGS.input_sets)


@pytest.mark.parametrize("change,error", [
    ({"input_sets": ["F"]}, "P once"), ({"input_sets": ["P", "P"]}, "P once"), ({"timeframes": [4, 4]}, "once"),
    ({"hypotheses": [DRAFT["hypotheses"][0], DRAFT["hypotheses"][0] | {"expected": "other"}]}, "own mechanism"),
    ({"hypotheses": [DRAFT["hypotheses"][0] | {"papers": [{"id": "2212.06888", "version": 7}]}]}, "2212.06888v7"),
    ({"hypotheses": [DRAFT["hypotheses"][0] | {"papers": [{"id": "2402.03953", "version": 1}]}]}, "did not serve"),
    ({"hypotheses": [DRAFT["hypotheses"][0] | {"coins": ["BTCUSDT", "BTCUSDT"]}]}, "coin twice"),
    ({"hypotheses": [DRAFT["hypotheses"][0] | {"coins": ["NOPEUSDT"]}]}, "NOPEUSDT, which no day of the campaign"),
], ids=["no-prices", "repeated-set", "repeated-timeframe", "repeated-mechanism", "later-version", "unserved-paper",
        "repeated-coin", "unlisted-coin"])
def test_a_draft_must_be_coherent_and_cite_only_the_paper_versions_its_call_was_served(change, error):
    with pytest.raises(ModelError, match=error):
        check_draft(Draft.model_validate(DRAFT | change), SERVED, coins=WINDOW_COINS)


def test_a_draft_citing_served_versions_fixes_a_bank_with_immutable_ids():
    draft = Draft.model_validate(DRAFT | {"hypotheses": [
        DRAFT["hypotheses"][0] | {"papers": [{"id": "2212.06888", "version": 6}], "coins": ["BTCUSDT"]}]})
    check_draft(draft, SERVED, coins=WINDOW_COINS)
    assert hypothesis_bank(draft) == [{"id": "h1", "mechanism": "persistent drift", "expected": "steady gains",
                                       "disproof": "no drift", "papers": [{"id": "2212.06888", "version": 6}],
                                       "coins": ["BTCUSDT"]}]


def test_one_varied_parameter_fills_five_trials_with_the_centre_then_steps_of_one_and_two_each_way():
    declared = runs(plan(variation(momentum_spec(72, horizon=48, cooldown=24))))
    assert [run.spec for run in declared] == [in_language(momentum_spec(hours, horizon=48, cooldown=24))
                                              for hours in (72, 24, 48, 96, 120)]
    assert [run.symbol for run in declared] == [None] * 5


@pytest.mark.parametrize("size,trials", [
    (5, [(72, 48), (48, 48), (96, 48), (72, 24), (72, 72)]),
    (9, [(72, 48), (48, 48), (96, 48), (72, 24), (72, 72), (48, 24), (48, 72), (96, 24), (96, 72)]),
])
def test_two_varied_parameters_take_one_step_each_way_on_each_and_nine_trials_add_the_four_diagonal_steps(size, trials):
    declared = runs(plan(variation(momentum_spec(72, horizon=48)), [LOOKBACK, HORIZON], size))
    assert [run.spec for run in declared] == [in_language(momentum_spec(hours, horizon=horizon))
                                              for hours, horizon in trials]


@pytest.mark.parametrize("centre,varied,size,trials", [
    (momentum_spec(24), [LOOKBACK], 5, [(24,), (48,), (72,), (96,), (120,)]),
    (momentum_spec(48), [LOOKBACK], 5, [(48,), (24,), (72,), (96,), (120,)]),
    (momentum_spec(8760), [LOOKBACK], 5, [(8760,), (1320,), (1440,), (2160,), (4320,)]),
    (momentum_spec(72, horizon=24, cooldown=0), [COOLDOWN, HORIZON], 9,
     [(0, 24), (24, 24), (48, 24), (0, 48), (0, 72), (24, 48), (24, 72), (48, 48), (48, 72)]),
], ids=["one-at-the-start", "one-next-to-the-start", "one-at-the-end", "two-at-the-start"])
def test_at_a_grid_edge_a_missing_step_becomes_the_next_unused_step_on_the_other_side(centre, varied, size, trials):
    declared = runs(plan(variation(centre), varied, size))
    assert [tuple(setting(run.spec, name) for name in varied) for run in declared] == trials


@pytest.mark.parametrize("name,values", [
    ("nodes.ret.hours", [72, 24, 48, 96, 120]), ("nodes.range.hours", [24, 48, 72, 96, 120]),
    ("nodes.up.threshold", [0.8, 0.5, 0.7, 0.9, 0.95]), ("entry.cooldown_hours", [48, 0, 24, 72, 96]),
    ("exits.horizon.hours", [72, 24, 48, 96, 120]), ("exits.stop.multiplier", [0.05, 0.03, 0.035, 0.1, 0.2]),
    ("exits.take_profit.multiplier", [2, 1, 1.5, 2.5, 3]), ("exits.trail.multiplier", [3, 2, 2.5, 3.5, 4]),
], ids=["node-parameter", "default-node-parameter", "threshold", "cooldown", "horizon", "fraction-stop",
        "atr-take-profit", "chandelier-trail"])
def test_every_declared_grid_parameter_can_be_varied_and_nothing_else_moves(name, values):
    declared = runs(plan(variation(every_kind_of_grid_parameter()), [name]))
    assert [setting(run.spec, name) for run in declared] == values
    assert len({json.dumps(without(run.spec, name), sort_keys=True) for run in declared}) == 1


def test_a_duration_grid_holds_only_the_values_of_whole_bars_on_the_centres_timeframe():
    declared = runs(plan(variation(momentum_spec(24, horizon=8, timeframe=4)), [HORIZON]), timeframes=(4,))
    assert [setting(run.spec, HORIZON) for run in declared] == [8, 4, 12, 16, 20]


@pytest.mark.parametrize("centre,name,parameters", [
    (every_kind_of_grid_parameter(), "nodes.ret.lookback", GRID_PARAMETERS),
    (every_kind_of_grid_parameter(), "nodes.rank.hours", GRID_PARAMETERS),
    (every_kind_of_grid_parameter(), "exits.horizon.multiplier", GRID_PARAMETERS),
    (every_kind_of_grid_parameter(), "hours", GRID_PARAMETERS),
    (momentum_spec(72) | {"exits": [{"kind": "signal", "input": "up"}]}, "exits.signal.multiplier",
     ("nodes.ret.hours", "nodes.up.threshold", "entry.cooldown_hours")),
    (every_kind_of_grid_parameter() | {"exits": [{"kind": "trail", "trail_kind": "donchian", "input": "range"}]},
     "exits.trail.multiplier", GRID_PARAMETERS[:4]),
], ids=["unknown-parameter", "parameterless-block", "horizon-multiplier", "bare-name", "signal-exit", "donchian-trail"])
def test_a_varied_name_that_is_not_a_grid_parameter_of_the_centre_is_a_model_error(centre, name, parameters):
    with pytest.raises(ModelError) as refused:
        runs(plan(variation(centre), [name]))
    assert str(refused.value) == (f"{name} is not a grid parameter of the centre; its grid parameters are "
                                  f"{', '.join(parameters)}")


def test_a_batch_of_nine_trials_that_varies_one_parameter_is_a_model_error():
    with pytest.raises(ModelError, match="A batch of 9 trials varies two parameters"):
        runs(plan(variation(momentum_spec(72)), [LOOKBACK], 9))


def volatility_ranking(kind):
    return {"timeframe_hours": 24, "input_sets": ["P"],
            "nodes": [{"id": "vol", "block": "range_vol",
                       "inputs": {"open": "$open", "high": "$high", "low": "$low", "close": "$close"},
                       "params": {"kind": kind}},
                      {"id": "rank", "block": "cs_rank", "inputs": {"x": "vol"}},
                      {"id": "up", "block": "gt", "inputs": {"x": "rank"}, "params": {"threshold": 0.8}}],
            "long": "up", "exits": [{"kind": "horizon", "hours": 48}]}


@pytest.mark.parametrize("centre,varied,error", [
    (momentum_spec(72), [LOOKBACK, LOOKBACK], "A parameter is varied once"),
    (volatility_ranking("garman_klass"), ["nodes.vol.kind"],
     "nodes.vol.kind's grid of 3 values cannot keep 5 unique trials around its centre"),
], ids=["named-twice", "grid-too-small"])
def test_a_plan_whose_batch_would_repeat_a_trial_is_a_model_error(centre, varied, error):
    with pytest.raises(ModelError, match=error):
        runs(plan(variation(centre), varied))


def test_a_batch_steps_over_the_values_its_node_refuses_with_its_other_values():
    band = {"timeframe_hours": 24, "input_sets": ["P"],
            "nodes": [{"id": "ret", "block": "pct", "inputs": {"x": "$close"}, "params": {"hours": 72}},
                      {"id": "rank", "block": "cs_rank", "inputs": {"x": "ret"}},
                      {"id": "band", "block": "between", "inputs": {"x": "rank"},
                       "params": {"lower": 0.9, "upper": 0.95}}],
            "long": "band", "exits": [{"kind": "horizon", "hours": 48}]}
    trials = runs(plan(variation(band), ["nodes.band.upper"]))
    uppers = [next(node for node in trial.spec["nodes"] if node["id"] == "band")["params"]["upper"] for trial in trials]
    assert sorted(uppers) == [0.9, 0.95, 1, 2, 2.5]


def test_a_plan_naming_a_hypothesis_outside_the_bank_is_refused():
    with pytest.raises(ModelError, match="h9 is not an id of the campaign's hypothesis bank"):
        runs(plan(variation(momentum_spec(72)), hypothesis="h9"))


def changed(spec, **changes):
    edited = json.loads(json.dumps(spec))
    for path, value in changes.items():
        target = edited
        *parents, last = path.split("__")
        for part in parents:
            target = target[int(part)] if part.isdigit() else target[part]
        target[int(last) if last.isdigit() else last] = value
    return variation(edited)


@pytest.mark.parametrize("centre,error", [
    (lambda: variation(momentum_spec(100)),
     "The centre does not compile: Duration must contain a whole number of decision bars"),
    (lambda: changed(momentum_spec(72), nodes__0__block="no_such_block"),
     "The centre does not compile: Unknown building block no_such_block"),
    (lambda: variation(momentum_spec(72, timeframe=4)), "The centre decides on 4h bars; the campaign declared 24h"),
    (lambda: changed(momentum_spec(72), input_sets=["P", "F"]),
     "The centre reads input sets P, F; the campaign declared P"),
], ids=["off-grid", "unknown-block", "undeclared-timeframe", "undeclared-input-set"])
def test_a_centre_must_compile_on_the_campaigns_timeframes_and_input_sets(centre, error):
    with pytest.raises(ModelError, match=error):
        runs(plan(centre()))


@pytest.mark.parametrize("field", ["entry__cooldown_hours", "exits__0__hours", "exits__0__multiplier",
                                   "nodes__0__params__hours"])
@pytest.mark.parametrize("number", [1e20, -1e20, float("inf"), float("nan")], ids=["huge", "huge-negative", "infinite",
                                                                                  "not-a-number"])
def test_a_number_no_grid_holds_is_a_model_error_however_large(field, number):
    spec = momentum_spec(120)
    if field == "nodes__0__params__hours":
        spec["nodes"][0]["params"]["hours"] = number
        centre = variation(spec)
    else:
        centre = changed(spec, **{field: number})
    with pytest.raises(ModelError, match="The centre does not compile"):
        runs(plan(centre))


def renamed(spec, names):
    """The spec with its node ids renamed, its references followed."""
    return json.loads(json.dumps(spec).replace('"ret"', f'"{names[0]}"').replace('"rank"', f'"{names[1]}"').replace(
        '"up"', f'"{names[2]}"'))


def test_a_strategy_structure_is_one_digest_whatever_its_node_ids_order_or_grid_values():
    spec = momentum_spec(24)
    assert strategy_structure(spec, None) == strategy_structure(renamed(momentum_spec(48, horizon=72), ("a", "b", "c")),
                                                                 None)
    assert strategy_structure(spec, None) == strategy_structure(spec | {"nodes": spec["nodes"][::-1]}, None)
    for other, symbol in ((momentum_spec(24, condition="ge"), None), (spec, "BTCUSDT"),
                          (spec | {"entry": spec["entry"] | {"trigger": "edge"}}, None),
                          (momentum_spec(24, timeframe=4), None)):
        assert strategy_structure(other, symbol) != strategy_structure(spec, None)


def test_a_strategy_structure_declared_under_one_hypothesis_is_refused_under_another_whatever_its_node_ids():
    declared = {strategy_structure(momentum_spec(24), None): (1, "h1")}
    copied = plan(variation(renamed(momentum_spec(72, horizon=48), ("a", "b", "c"))), ["nodes.a.hours"],
                  hypothesis="h2")
    with pytest.raises(ModelError, match="Batch 1 declared this strategy structure under h1; a structure is tested "
                                         "under one hypothesis, so h2 needs a structure of its own"):
        planned_runs(copied, bank=bank(), input_sets=["P"], timeframes=[24], declared=declared)
    assert len(planned_runs(copied.model_copy(update={"hypothesis": "h1"}), bank=bank(), input_sets=["P"],
                            timeframes=[24], declared=declared)) == 5
    own = plan(variation(momentum_spec(72, condition="ge")), hypothesis="h2")
    assert len(planned_runs(own, bank=bank(), input_sets=["P"], timeframes=[24], declared=declared)) == 5


def test_a_single_coin_run_needs_a_hypothesis_that_declares_the_coin_and_every_trial_runs_on_it():
    on_btc = plan(variation(momentum_spec(72), symbol="BTCUSDT"))
    with pytest.raises(ModelError, match="no coin-specific mechanism"):
        runs(on_btc)
    with pytest.raises(ModelError, match="no coin-specific mechanism"):
        runs(on_btc, coins=["ETHUSDT"])
    assert [run.symbol for run in runs(on_btc, coins=["BTCUSDT", "ETHUSDT"])] == ["BTCUSDT"] * 5
    assert [run.symbol for run in runs(plan(variation(momentum_spec(72))), coins=["BTCUSDT"])] == [None] * 5


def test_a_centre_naming_a_port_or_a_parameter_twice_is_refused():
    repeated = variation(momentum_spec(72))
    repeated["nodes"][0]["params"].append({"name": "hours", "value": 48})
    with pytest.raises(ValueError, match="twice"):
        strategy_spec(plan(repeated).centre)
    with pytest.raises(ModelError, match="The centre does not compile: Node ret names a port or a parameter twice"):
        runs(plan(repeated))


def test_a_plan_keeps_its_optional_block_proposal_and_bounds_its_varied_parameters_and_size():
    proposal = {"name": "funding_skew", "measure": "skew", "mechanism": "unwinds", "inputs": ["funding_rate"],
                "code_sketch": "skew(funding)"}
    assert plan(variation(momentum_spec(72)), proposal=proposal).proposal.model_dump(mode="json") == proposal
    for varied, size in (([], 5), ([LOOKBACK, HORIZON, COOLDOWN], 9), ([LOOKBACK], 7), ([LOOKBACK, HORIZON], 10)):
        with pytest.raises(ValueError):
            plan(variation(momentum_spec(72)), varied, size)


def test_every_length_limit_strict_mode_drops_is_stated_in_its_field_description():
    hypothesis = strict_schema(Draft)["properties"]["hypotheses"]["items"]["properties"]
    proposal = strict_schema(Plan)["properties"]["proposal"]["anyOf"][0]["properties"]
    for field, limit in [(strict_schema(Draft)["properties"]["theme"], 300), (hypothesis["mechanism"], 1500),
                         (proposal["name"], 100), (proposal["code_sketch"], 8000),
                         (strict_schema(ANSWERS["reporter"])["properties"]["text"], 3000)]:
        assert "maxLength" not in field and f"1 to {limit} characters." in field["description"]
    paper = hypothesis["papers"]["items"]["properties"]["id"]
    assert "minLength" not in paper and "At least 1 character." in paper["description"]


def test_the_planner_sees_the_graph_limits_the_compiler_enforces():
    centre = centre_schema()["properties"]
    assert centre["nodes"]["maxItems"] == 64
    node = centre["nodes"]["items"]["properties"]
    assert "lowercase letter" in node["id"]["description"] and "unique" in node["id"]["description"]
    assert "once" in node["inputs"]["description"] and "once" in node["params"]["description"]


def smoothed_momentum(reducer):
    spec = momentum_spec(72)
    nodes = spec["nodes"]
    smooth = {"id": "smooth", "block": "roll", "inputs": {"x": "ret"}, "params": {"hours": 72, "reducer": reducer}}
    return spec | {"nodes": [nodes[0], smooth, {**nodes[1], "inputs": {"x": "smooth"}}, nodes[2]]}


def test_a_parameter_its_block_ignores_at_the_centre_is_no_grid_parameter():
    with pytest.raises(ModelError, match="nodes.smooth.quantile is not a grid parameter of the centre"):
        runs(plan(variation(smoothed_momentum("mean")), ["nodes.smooth.quantile"]))
    assert len(runs(plan(variation(smoothed_momentum("quantile")), ["nodes.smooth.quantile"]))) == 5


def z_scored_momentum(hours):
    spec = momentum_spec(72)
    nodes = spec["nodes"]
    z = {"id": "z", "block": "ts_z", "inputs": {"x": "ret"}, "params": {"hours": hours}}
    return spec | {"nodes": [nodes[0], z, {**nodes[1], "inputs": {"x": "z"}}, nodes[2]]}


def test_a_varied_window_steps_only_through_values_its_block_gives_a_value_with():
    trials = runs(plan(variation(z_scored_momentum(72)), ["nodes.z.hours"]))
    windows = [next(node for node in trial.spec["nodes"] if node["id"] == "z")["params"]["hours"] for trial in trials]
    assert sorted(windows) == [48, 72, 96, 120, 168]


def with_copied_node_names(spec):
    names = {node["id"]: f"{node['id']}_copy" for node in spec["nodes"]}
    nodes = [node | {"id": names[node["id"]],
                     "inputs": {port: names.get(source, source) for port, source in node["inputs"].items()}}
             for node in spec["nodes"]]
    return spec | {"nodes": nodes, "long": names[spec["long"]]}


def test_a_batch_whose_every_trial_repeats_a_trial_of_the_window_is_a_model_error_whatever_its_node_names():
    from swarms.trading.loop.answers import strategy_digest

    window = {strategy_digest(run.spec, run.symbol): "batch 6 of campaign 2" for run in runs(plan(variation(momentum_spec(72))))}
    with pytest.raises(ModelError, match="repeats a trial this window already ran, first in batch 6 of campaign 2"):
        planned_runs(plan(variation(with_copied_node_names(momentum_spec(72))), ["nodes.ret_copy.hours"]), bank=bank(()),
                     input_sets=["P"], timeframes=[24], repeats=window)
    assert len(planned_runs(plan(variation(momentum_spec(72)), [HORIZON]), bank=bank(()), input_sets=["P"],
                            timeframes=[24], repeats=window)) == 5


def test_a_plan_either_plans_a_batch_or_ends_the_campaign_with_every_batch_field_null():
    from pydantic import ValidationError

    stop = {"hypothesis": None, "centre": None, "varied": None, "size": None, "proposal": None, "end_campaign": "done"}
    assert Plan.model_validate(stop).end_campaign == "done"
    for mixed in ({"hypothesis": "h1"}, {"size": 5}, {"proposal": PROPOSAL}):
        with pytest.raises(ValidationError, match="every batch field null"):
            Plan.model_validate(stop | mixed)


def test_a_batch_design_names_only_the_parameters_its_trials_moved():
    from swarms.trading.loop.answers import varied_values

    trials = runs(plan(variation(smoothed_momentum("quantile")), ["nodes.smooth.reducer"]))
    assert list(varied_values([trial.spec for trial in trials])) == ["nodes.smooth.reducer"]


def test_a_parameter_its_block_ignores_leaves_a_strategys_digest_unchanged():
    from swarms.trading.loop.answers import strategy_digest

    base = smoothed_momentum("mean")
    ignored = json.loads(json.dumps(base))
    ignored["nodes"][1]["params"]["quantile"] = .9
    assert strategy_digest(in_language(base), None) == strategy_digest(in_language(ignored), None)
