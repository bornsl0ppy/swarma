"""What each loop step accepts from a model (5.6): the answer models, the strict schemas both CLIs enforce, and the
checks an answer must pass beyond its schema.

The schemas are installed as host artifacts (host/schemas/), one per role kind, so the narrative shares the reporter's
schema with the batch review. Strict mode wants every property required, no additional properties at any level and
nullable fields instead of optional ones; string lengths are checked here instead, where a model gets the error back,
and each dropped limit is restated in its field's description.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from swarms.trading.blocks import DURATION_HOURS, MULTIPLIERS, THRESHOLDS
from swarms.trading.loop.settings import LOOP_SETTINGS
from swarms.trading.neighbourhood import SIZES, neighbourhood
from swarms.trading.store import RunDeclaration
from swarms.trading.strategy import MAX_NODES, StrategySpec, admissible, compile_spec

InputSet = Literal[LOOP_SETTINGS.input_sets]
Timeframe = Literal[LOOP_SETTINGS.timeframes]
BatchSize = Literal[SIZES]
STRICT_DROPS = frozenset({"title", "default", "minLength", "maxLength"})
LARGEST_EXACT_INTEGER = 2 ** 53
COOLDOWN_HOURS = (0, *DURATION_HOURS)
FRACTION_MULTIPLIERS = tuple(value for value in THRESHOLDS if 0 < value <= 1)
FIRST_STOP_BATCH = 3


class ModelError(ValueError):
    """An answer its schema or a check refuses: the model gets the error back and tries again."""


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PaperCitation(_Answer):
    id: str = Field(min_length=1, description="The arXiv id without a version, as the paper tool served it")
    version: int = Field(description="The version the paper tool served")


class DraftedHypothesis(_Answer):
    mechanism: str = Field(min_length=1, max_length=1500, description="The market mechanism the hypothesis states")
    expected: str = Field(min_length=1, max_length=1500, description="The behaviour runs should show if it holds")
    disproof: str = Field(min_length=1, max_length=1500, description="The result that would disprove it")
    papers: tuple[PaperCitation, ...] = Field(description="Papers the paper tool served in this call that it rests on")
    coins: tuple[str, ...] = Field(description="The coins a coin-specific mechanism trades, such as BTCUSDT; empty for "
                                               "a pooled rule")


class Draft(_Answer):
    theme: str = Field(min_length=1, max_length=300)
    hypotheses: tuple[DraftedHypothesis, ...] = Field(min_length=1, max_length=LOOP_SETTINGS.batch_limit)
    input_sets: tuple[InputSet, ...] = Field(min_length=1)
    timeframes: tuple[Timeframe, ...] = Field(min_length=1, description="Decision bars in hours")


class PortSource(_Answer):
    port: str
    source: str = Field(description="A node id, or a $source of the spec's input sets such as $close")


class ParameterValue(_Answer):
    name: str
    value: float | str | tuple[int, ...] = Field(description="A value on the parameter's grid")


class SpecNode(_Answer):
    id: str = Field(description="Starts with a lowercase letter, then lowercase letters, digits and underscores; unique "
                                "within the strategy")
    block: str
    inputs: tuple[PortSource, ...] = Field(description="Every port of the block, each once, and what it reads")
    params: tuple[ParameterValue, ...] = Field(description="The parameters set, each once; the others take their "
                                                           "defaults")


class SpecEntry(_Answer):
    trigger: Literal["level", "edge"]
    cooldown_hours: float
    opposite: Literal["ignore", "flip"]


class SpecExit(_Answer):
    kind: Literal["horizon", "signal", "stop", "take_profit", "trail"]
    hours: float | None
    multiplier: float
    unit: Literal["fraction", "sigma", "atr"]
    input: str | None
    trail_kind: Literal["chandelier", "donchian"]


class Variation(_Answer):
    symbol: str | None = Field(description="Null for a pooled rule; one of the hypothesis's coins for a single-coin run")
    timeframe_hours: Timeframe
    input_sets: tuple[InputSet, ...] = Field(min_length=1)
    nodes: tuple[SpecNode, ...] = Field(min_length=1, max_length=MAX_NODES)
    long: str | None
    short: str | None
    universe_filter: str | None
    rebalance: str | None
    entry: SpecEntry
    exits: tuple[SpecExit, ...]


class BlockProposal(_Answer):
    name: str = Field(min_length=1, max_length=100)
    measure: str = Field(min_length=1, max_length=1500, description="What the block measures")
    mechanism: str = Field(min_length=1, max_length=1500, description="Why it would carry information")
    inputs: tuple[str, ...] = Field(description="The sources it reads, such as close or funding_rate")
    code_sketch: str = Field(min_length=1, max_length=8000)


class Plan(_Answer):
    hypothesis: str | None = Field(description="The id of one hypothesis of the campaign's bank; null only with "
                                               "end_campaign")
    centre: Variation | None = Field(description="The strategy at the batch's centre, every parameter on its grid; "
                                                 "null only with end_campaign")
    varied: Annotated[tuple[str, ...], Field(min_length=1, max_length=2)] | None = Field(description=(
        "The one or two grid parameters the batch varies around the centre, each by its path: "
        "nodes.<node id>.<parameter>, entry.cooldown_hours, exits.horizon.hours or exits.<exit kind>.multiplier; "
        "null only with end_campaign"))
    size: BatchSize | None = Field(description="The batch's number of trials: 5, or 9 when it varies two parameters; "
                                               "null only with end_campaign")
    proposal: BlockProposal | None = Field(description="A building block the strategy language lacks, or null")
    end_campaign: Annotated[str, Field(min_length=1, max_length=1000)] | None = Field(description=(
        f"Null to plan this batch. To end the campaign instead, from batch {FIRST_STOP_BATCH} on while none of its "
        "trials clears the DSR threshold at the current trial count: why, with every batch field null"))

    @model_validator(mode="after")
    def plans_a_batch_or_ends_the_campaign(self):
        batch = (self.hypothesis, self.centre, self.varied, self.size)
        if self.end_campaign is None and None in batch:
            raise ValueError("Plan a batch with its hypothesis, centre, varied parameters and size, or end the campaign "
                             "with end_campaign")
        if self.end_campaign is not None and any(field is not None for field in (*batch, self.proposal)):
            raise ValueError("End the campaign with end_campaign alone, every batch field null")
        return self


class Report(_Answer):
    text: str = Field(min_length=1, max_length=3000)


ANSWERS = {"drafter": Draft, "planner": Plan, "reporter": Report}


def strict_schema(model: type[BaseModel]) -> dict:
    """The model's JSON schema as strict mode takes it: references inlined, every object closed with every property
    required, and the keywords strict mode refuses left out, a dropped length limit restated in its description."""
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def strict(node):
        if "$ref" in node:
            node = definitions[node["$ref"].rsplit("/", 1)[1]] | {key: value for key, value in node.items()
                                                                  if key != "$ref"}
        if "maxLength" in node or "minLength" in node:
            limit = _length_limit(node.get("minLength"), node.get("maxLength"))
            node = node | {"description": f"{node['description']} {limit}" if "description" in node else limit}
        node = {key: value for key, value in node.items() if key not in STRICT_DROPS}
        if "properties" in node:
            node["properties"] = {name: strict(value) for name, value in node["properties"].items()}
            node["required"] = list(node["properties"])
            node["additionalProperties"] = False
        if "items" in node:
            node["items"] = strict(node["items"])
        if "anyOf" in node:
            node["anyOf"] = [strict(option) for option in node["anyOf"]]
        return node

    return strict(schema)


def _length_limit(shortest, longest):
    if longest is None:
        return f"At least {shortest} character{'' if shortest == 1 else 's'}."
    return f"At most {longest} characters." if shortest is None else f"{shortest} to {longest} characters."


def schema_text(model: type[BaseModel]) -> str:
    """The schema file installed for the model's role kind."""
    return json.dumps(strict_schema(model), indent=2) + "\n"


def schema_sha256(model: type[BaseModel]) -> str:
    return sha256(schema_text(model).encode()).hexdigest()


def check_draft(draft: Draft, papers=(), *, coins):
    """The draft's choices are coherent, every paper it cites was served by the date-filtered tool in its call, and every
    coin it names is among `coins`, the contracts eligible on some day of the campaign's span."""
    if "P" not in draft.input_sets or len(set(draft.input_sets)) != len(draft.input_sets):
        raise ModelError("The input sets name P once and may add each other set once")
    if len(set(draft.timeframes)) != len(draft.timeframes):
        raise ModelError("Each timeframe appears once")
    mechanisms = [" ".join(hypothesis.mechanism.lower().split()) for hypothesis in draft.hypotheses]
    if len(set(mechanisms)) != len(mechanisms):
        raise ModelError("Every hypothesis of the bank states its own mechanism")
    served = {(paper["id"], paper["version"]) for paper in papers}
    for index, hypothesis in enumerate(draft.hypotheses, 1):
        unserved = [f"{paper.id}v{paper.version}" for paper in hypothesis.papers
                    if (paper.id, paper.version) not in served]
        if unserved:
            raise ModelError(f"Hypothesis {index} cites {', '.join(unserved)}, which the paper tool did not serve in "
                             "this call; cite only the versions it served")
        if len(set(hypothesis.coins)) != len(hypothesis.coins):
            raise ModelError(f"Hypothesis {index} names a coin twice")
        unlisted = [coin for coin in hypothesis.coins if coin not in coins]
        if unlisted:
            raise ModelError(f"Hypothesis {index} names {', '.join(unlisted)}, which no day of the campaign's span "
                             "lists as eligible; name eligible coins, or none for a pooled rule")


def hypothesis_bank(draft: Draft) -> list[dict]:
    """The bank as the declaration fixes it: each hypothesis with its immutable id."""
    return [{"id": f"h{index}"} | hypothesis.model_dump(mode="json")
            for index, hypothesis in enumerate(draft.hypotheses, 1)]


def planned_runs(plan: Plan, *, bank, input_sets, timeframes, declared=None, repeats=None) -> list[RunDeclaration]:
    """The batch's trials: the plan's centre and its neighbourhood on the grids of the parameters it varies (D15), the
    centre first. The plan names a bank hypothesis, and its centre compiles on the campaign's timeframes and input sets
    and runs pooled unless the hypothesis declared the coin; every trial must compile. A structure the campaign declared
    under another hypothesis is refused, whatever its node ids: `declared` maps each declared structure to the batch
    and hypothesis that first ran it. So is a batch whose every trial the window ran already: `repeats` maps the
    digest of each strategy the window declared to the batch that first ran it."""
    hypothesis = next((hypothesis for hypothesis in bank if hypothesis["id"] == plan.hypothesis), None)
    if hypothesis is None:
        raise ModelError(f"{plan.hypothesis} is not an id of the campaign's hypothesis bank")
    try:
        centre = StrategySpec.model_validate(strategy_spec(plan.centre))
        compiled = compile_spec(centre)
    except ValueError as error:
        raise ModelError(f"The centre does not compile: {_message(error)}") from error
    if centre.timeframe_hours not in timeframes:
        raise ModelError(f"The centre decides on {centre.timeframe_hours}h bars; the campaign declared "
                         f"{', '.join(f'{hours}h' for hours in timeframes)}")
    if not set(centre.input_sets) <= set(input_sets):
        raise ModelError(f"The centre reads input sets {', '.join(centre.input_sets)}; the campaign declared "
                         f"{', '.join(input_sets)}")
    symbol = plan.centre.symbol
    if symbol is not None and symbol not in hypothesis.get("coins", ()):
        raise ModelError(f"The centre runs on {symbol} alone, but {plan.hypothesis} declares no coin-specific "
                         "mechanism for that coin; runs are pooled rules unless it does")
    sequence, owner = (declared or {}).get(strategy_structure(centre, symbol), (None, plan.hypothesis))
    if owner != plan.hypothesis:
        raise ModelError(f"Batch {sequence} declared this strategy structure under {owner}; a structure is tested "
                         f"under one hypothesis, so {plan.hypothesis} needs a structure of its own")
    parameters = _grid_parameters(centre, compiled)
    unknown = [name for name in plan.varied if name not in parameters]
    if unknown:
        raise ModelError(f"{', '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not a grid parameter of the "
                         f"centre; its grid parameters are {', '.join(parameters)}")
    try:
        trials = neighbourhood({name: parameters[name][0] for name in plan.varied},
                               {name: parameters[name][1] for name in plan.varied}, plan.varied, plan.size)
    except ValueError as error:
        raise ModelError(str(error)) from error
    runs = []
    for number, moved in enumerate(trials, 1):
        try:
            spec = StrategySpec.model_validate(_moved(centre, moved))
            compile_spec(spec)
        except ValueError as error:
            setting = ", ".join(f"{name} {value!r}" for name, value in moved.items())
            raise ModelError(f"Trial {number} of the batch, with {setting}, does not compile: "
                             f"{_message(error)}") from error
        runs.append(RunDeclaration(spec=spec.model_dump(mode="json"), symbol=symbol))
    earlier = [(repeats or {}).get(strategy_digest(run.spec, run.symbol)) for run in runs]
    if all(earlier):
        raise ModelError(f"Every trial of this batch repeats a trial this window already ran, first in {earlier[0]}; "
                         "change the centre or the varied parameters")
    return runs


def strategy_structure(spec, symbol) -> str:
    """A strategy's structure as one digest, whatever its node ids or grid values: each node is known by its block and
    what its ports read, and the strategy by what its directions, universe filter, rebalance schedule and exits read,
    its entry, timeframe, input sets and coin."""
    return _fingerprint(spec, symbol, values=False)


def strategy_digest(spec, symbol) -> str:
    """A strategy as one digest, whatever its node ids: its structure with every grid value, defaults included, so two
    trials with one digest run the same strategy on the same coins."""
    return _fingerprint(spec, symbol, values=True)


def _fingerprint(spec, symbol, *, values):
    spec = StrategySpec.model_validate(spec)
    nodes = {node.id: node for node in spec.nodes}
    settings = ({node.id: sorted((name, _number(value)) for name, value in node.params.items()
                                 if node.block.parameters[name].is_read(node.params))
                 for node in compile_spec(spec).nodes} if values else {})
    labels = {}

    def label(source):
        if source is None or source not in nodes:
            return source or ""
        if source not in labels:
            node = nodes[source]
            reads = sorted((port, label(read)) for port, read in node.inputs.items())
            labels[source] = sha256(json.dumps([node.block, reads, *([settings[source]] if values else [])]).encode()
                                    ).hexdigest()
        return labels[source]

    entry = [spec.entry.trigger, spec.entry.opposite, *([_number(spec.entry.cooldown_hours)] if values else [])]
    exits = sorted([exit.kind, exit.unit, label(exit.input), exit.trail_kind,
                    *([_number(exit.hours), _number(exit.multiplier)] if values else [])] for exit in spec.exits)
    return sha256(json.dumps([
        spec.timeframe_hours, sorted(spec.input_sets), label(spec.long), label(spec.short), label(spec.universe_filter),
        label(spec.rebalance), *entry, exits, symbol]).encode()).hexdigest()


def _number(value):
    return int(value) if isinstance(value, float) and value.is_integer() else value



def strategy_spec(variation: Variation) -> dict:
    """A variation in the strategy language's own form."""
    nodes = []
    for node in variation.nodes:
        ports, names = [item.port for item in node.inputs], [item.name for item in node.params]
        if len(set(ports)) != len(ports) or len(set(names)) != len(names):
            raise ValueError(f"Node {node.id} names a port or a parameter twice")
        nodes.append({"id": node.id, "block": node.block, "inputs": {item.port: item.source for item in node.inputs},
                      "params": {item.name: _plain(item.value) for item in node.params}})
    return {"timeframe_hours": variation.timeframe_hours, "input_sets": list(variation.input_sets), "nodes": nodes,
            "long": variation.long, "short": variation.short, "universe_filter": variation.universe_filter,
            "rebalance": variation.rebalance,
            "entry": variation.entry.model_dump() | {"cooldown_hours": _plain(variation.entry.cooldown_hours)},
            "exits": [exit.model_dump() | {"hours": _plain(exit.hours), "multiplier": _plain(exit.multiplier)}
                      for exit in variation.exits]}


def _grid_parameters(spec, compiled):
    """Every grid parameter of a strategy by its path, with its value and its grid on the strategy's timeframe: each
    parameter of each node's block that the block reads at the strategy's values, set or left at its default, the entry
    cooldown, the horizon's hours and the multiplier of a stop, a take-profit or a chandelier trail. A node parameter's
    grid keeps only the values the compiler accepts with the node's other values, so a duration's whole bars."""
    timeframe = spec.timeframe_hours
    compiled_nodes = {node.id: node for node in compiled.nodes}
    parameters = {}
    for node in spec.nodes:
        compiled_node = compiled_nodes[node.id]
        for name, parameter in compiled_node.block.parameters.items():
            if not parameter.is_read(compiled_node.params):
                continue
            grid = tuple(value for value in parameter.grid
                         if admissible(compiled_node.block, compiled_node.params | {name: value}, timeframe))
            parameters[f"nodes.{node.id}.{name}"] = (compiled_node.params[name], grid)
    parameters["entry.cooldown_hours"] = (spec.entry.cooldown_hours, _whole_bars(COOLDOWN_HOURS, timeframe))
    for exit in spec.exits:
        if exit.kind == "horizon":
            parameters["exits.horizon.hours"] = (exit.hours, _whole_bars(DURATION_HOURS, timeframe))
        elif exit.kind in ("stop", "take_profit"):
            parameters[f"exits.{exit.kind}.multiplier"] = (
                exit.multiplier, FRACTION_MULTIPLIERS if exit.unit == "fraction" else MULTIPLIERS)
        elif exit.kind == "trail" and exit.trail_kind == "chandelier":
            parameters["exits.trail.multiplier"] = (exit.multiplier, MULTIPLIERS)
    return parameters


def varied_values(specs) -> dict[str, tuple]:
    """The grid parameters a batch moved, by path, each with the values its trials ran, from its trials' specs."""
    settings = []
    for spec in specs:
        validated = StrategySpec.model_validate(spec)
        settings.append({path: value for path, (value, _) in _grid_parameters(validated, compile_spec(validated)).items()})
    moved = {}
    for path in dict.fromkeys(path for setting in settings for path in setting):
        values = list(dict.fromkeys(setting[path] for setting in settings if path in setting))
        if len(values) > 1:
            numbers = all(isinstance(value, (int, float)) for value in values)
            moved[path] = tuple(sorted(values) if numbers else values)
    return moved


def _whole_bars(hours, timeframe):
    return tuple(duration for duration in hours if duration % timeframe == 0)


def _moved(centre, values):
    """The centre in the language's own form with each parameter, named by its path, at its value."""
    spec = centre.model_dump(mode="json")
    for path, value in values.items():
        section, *place = path.split(".")
        value = list(value) if isinstance(value, tuple) else value
        if section == "nodes":
            node_id, name = place
            next(node for node in spec["nodes"] if node["id"] == node_id)["params"][name] = value
        elif section == "entry":
            spec["entry"][place[0]] = value
        else:
            kind, name = place
            next(exit for exit in spec["exits"] if exit["kind"] == kind)[name] = value
    return spec


def _plain(value):
    if isinstance(value, float):
        if not math.isfinite(value) or abs(value) > LARGEST_EXACT_INTEGER:
            raise ValueError(f"{value!r} is not a number on any grid of the strategy language")
        return int(value) if value.is_integer() else value
    return list(value) if isinstance(value, tuple) else value


def _message(error):
    if isinstance(error, ValidationError):
        return "; ".join(f"{'.'.join(map(str, problem['loc'])) or 'spec'}: {problem['msg']}"
                         for problem in error.errors())
    return str(error)


if __name__ == "__main__":
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "host/schemas")
    for kind, answer in ANSWERS.items():
        (directory / f"{kind}.json").write_text(schema_text(answer))
