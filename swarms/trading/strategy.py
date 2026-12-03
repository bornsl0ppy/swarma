from swarms.trading.protocol_settings import ProtocolSettings

from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from swarms.trading.blocks import Block, DURATION_HOURS, MULTIPLIERS, THRESHOLDS, duration_bars, registry
from swarms.trading.execution import ExecutionPolicy, ExitRule, MarketData, run


SOURCE_SETS = {
    **dict.fromkeys(("open", "high", "low", "close", "volume", "quote_volume", "trade_count",
                     "taker_buy_volume", "taker_buy_quote_volume", "hourly_variance",
                     "hourly_up_variance", "hourly_down_variance", "listing_time_hours"), "P"),
    **dict.fromkeys(("funding_rate", "interval_hours", "settlement_time_hours", "premium_close",
                     "weighted_premium", "next_funding_time_hours", "funding_mean_3", "funding_mean_9"), "F"),
    **dict.fromkeys(("open_interest", "top_account_ratio", "top_position_ratio",
                     "global_account_ratio", "taker_long_short_ratio"), "X"),
}


class SpecRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


NODE_ID = r"^[a-z][a-z0-9_]*$"
MAX_NODES = 64


class Node(SpecRecord):
    id: str = Field(pattern=NODE_ID)
    block: str
    inputs: dict[str, str]
    params: dict[str, Any] = Field(default_factory=dict)


class EntrySettings(SpecRecord):
    trigger: Literal["level", "edge"] = "level"
    cooldown_hours: float = 0
    opposite: Literal["ignore", "flip"] = "ignore"

    @field_validator("cooldown_hours", mode="before")
    @classmethod
    def numeric_cooldown(cls, value):
        return _numeric(value)


class ExitSpec(SpecRecord):
    kind: Literal["horizon", "signal", "stop", "take_profit", "trail"]
    hours: float | None = None
    multiplier: float = 1
    unit: Literal["fraction", "sigma", "atr"] = "fraction"
    input: str | None = None
    trail_kind: Literal["chandelier", "donchian"] = "chandelier"

    @field_validator("hours", "multiplier", mode="before")
    @classmethod
    def numeric_parameters(cls, value):
        return _numeric(value) if value is not None else value


def _numeric(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError("Numeric parameters must be finite numbers")
    return value


class StrategySpec(SpecRecord):
    version: Literal[1] = 1
    timeframe_hours: Literal[1, 4, 24]
    input_sets: tuple[Literal["P", "F", "X"], ...]
    nodes: tuple[Node, ...] = Field(min_length=1, max_length=MAX_NODES)
    long: str | None = None
    short: str | None = None
    universe_filter: str | None = None
    rebalance: str | None = None
    entry: EntrySettings = Field(default_factory=EntrySettings)
    exits: tuple[ExitSpec, ...] = ()

    @field_validator("timeframe_hours", mode="before")
    @classmethod
    def timeframe_is_numeric(cls, value):
        if isinstance(value, bool):
            raise ValueError("Timeframe must be a duration")
        return value


@dataclass(frozen=True)
class CompiledNode:
    id: str
    inputs: Mapping[str, str]
    block: Block
    params: Mapping
    warmup_bars: int


@dataclass(frozen=True)
class CompiledStrategy:
    spec: StrategySpec
    nodes: tuple[CompiledNode, ...]
    required_sources: frozenset[str]
    warmup_bars: int
    policy: ExecutionPolicy
    decision_inputs: Mapping[str, str]
    membership_inputs: frozenset[str]
    universe_nodes: frozenset[str]


def _parameters(block, overrides, timeframe):
    if set(overrides) - set(block.parameters):
        raise ValueError(f"Unknown parameter for {block.name}")
    params = {}
    for name, parameter in block.parameters.items():
        value = overrides.get(name, parameter.default)
        if parameter.kind == "choice":
            value = tuple(value) if isinstance(value, list) else value
            boolean_member = isinstance(value, bool) or (isinstance(value, tuple) and any(isinstance(item, bool) for item in value))
            valid = value in parameter.grid and not boolean_member
        else:
            valid = (isinstance(value, Real) and not isinstance(value, bool)
                     and np.isfinite(value) and value in parameter.grid)
        if not valid:
            raise ValueError(f"{block.name}.{name} must use its declared parameter grid")
        if parameter.kind == "duration":
            duration_bars(value, timeframe)
        if parameter.kind == "count":
            value = int(value)
        params[name] = value
    if "lower" in params and params["lower"] > params["upper"]:
        raise ValueError("lower must not exceed upper")
    if block.parameter_problem is not None and (problem := block.parameter_problem(params, timeframe)):
        raise ValueError(f"{block.name} {problem}")
    return params


def admissible(block, params, timeframe) -> bool:
    """Whether the compiler accepts a node of the block with these parameters on the timeframe."""
    try:
        _parameters(block, params, timeframe)
    except ValueError:
        return False
    return True


def compile_spec(value: StrategySpec | dict | str) -> CompiledStrategy:
    spec = value if isinstance(value, StrategySpec) else (
        StrategySpec.model_validate_json(value) if isinstance(value, str) else StrategySpec.model_validate(value))
    catalog = registry()
    if not spec.long and not spec.short:
        raise ValueError("A strategy needs a long or short entry condition")
    if not spec.exits and spec.rebalance is None:
        raise ValueError("A strategy needs an exit or rebalance schedule")
    if len(set(spec.input_sets)) != len(spec.input_sets):
        raise ValueError("Input sets must be unique")
    if spec.entry.cooldown_hours not in (0, *DURATION_HOURS):
        raise ValueError("Cooldown must use its declared duration grid")
    cooldown = duration_bars(spec.entry.cooldown_hours, spec.timeframe_hours)
    nodes = {node.id: node for node in spec.nodes}
    if len(nodes) != len(spec.nodes):
        raise ValueError("Node names must be unique")
    compiled, visiting, sources = {}, set(), set()

    def visit(name):
        if name.startswith("$"):
            source = name[1:]
            if source not in SOURCE_SETS or SOURCE_SETS[source] not in spec.input_sets:
                raise ValueError(f"Input set does not supply source {source}")
            sources.add(source)
            return "float", 0
        if name in visiting:
            raise ValueError("Strategy graph contains a cycle")
        if name not in nodes:
            raise ValueError(f"Unknown node {name}")
        if name not in compiled:
            visiting.add(name)
            node = nodes[name]
            if node.block not in catalog:
                raise ValueError(f"Unknown building block {node.block}")
            block = catalog[node.block]
            if not block.input_sets <= set(spec.input_sets):
                raise ValueError(f"Input set does not support {block.name}")
            if spec.timeframe_hours not in block.timeframes:
                raise ValueError(f"Unsupported timeframe for {block.name}")
            if set(node.inputs) != set(block.inputs):
                raise ValueError(f"Named ports do not match {block.name}")
            warmup = 0
            for port, reference in node.inputs.items():
                kind, preceding = visit(reference)
                if kind != block.inputs[port]:
                    raise ValueError(f"Port {port} requires {block.inputs[port]}")
                warmup = max(warmup, preceding)
            params = _parameters(block, node.params, spec.timeframe_hours)
            warmup += block.warmup(params, spec.timeframe_hours)
            compiled[name] = CompiledNode(node.id, MappingProxyType(dict(node.inputs)), block,
                                          MappingProxyType(params), warmup)
            visiting.remove(name)
        result = compiled[name]
        return result.block.output_type, result.warmup_bars

    for reference in (spec.long, spec.short, spec.universe_filter, spec.rebalance):
        if reference is not None and visit(reference)[0] != "bool":
            raise ValueError("Entry, universe and schedule outputs must be bool")
    rules, decision_inputs, exit_kinds = [], {}, set()
    for exit in spec.exits:
        if exit.kind in exit_kinds:
            raise ValueError("Duplicate exit kinds are ambiguous")
        exit_kinds.add(exit.kind)
        bars, column = None, None
        if exit.kind == "horizon":
            if exit.hours not in DURATION_HOURS:
                raise ValueError("Horizon must use its declared duration grid")
            bars = duration_bars(exit.hours, spec.timeframe_hours)
        elif exit.hours is not None:
            raise ValueError("Only horizon takes hours")
        needs_input = exit.kind in ("signal", "trail") or (exit.kind in ("stop", "take_profit") and exit.unit != "fraction")
        if needs_input:
            if exit.input is None:
                raise ValueError(f"{exit.kind} requires a named input")
            expected_type = "bool" if exit.kind == "signal" else "float"
            if visit(exit.input)[0] != expected_type:
                raise ValueError(f"{exit.kind} requires a {expected_type} input")
            column = ("signal_exit" if exit.kind == "signal" else
                      "trail_atr" if exit.kind == "trail" and exit.trail_kind == "chandelier" else
                      "trail_midline" if exit.kind == "trail" else exit.unit)
            if column in decision_inputs and decision_inputs[column] != exit.input:
                raise ValueError("Exits sharing the same frozen unit must share its input")
            decision_inputs[column] = exit.input
        elif exit.input is not None:
            raise ValueError(f"{exit.kind} does not take an input for this unit")
        if exit.kind in ("stop", "take_profit", "trail"):
            grid = tuple(x for x in THRESHOLDS if 0 < x <= 1) if exit.unit == "fraction" and exit.kind != "trail" else MULTIPLIERS
            if exit.multiplier not in grid:
                raise ValueError("Exit multiplier must use its declared parameter grid")
        elif exit.multiplier != 1 or exit.unit != "fraction":
            raise ValueError("Horizon and signal exits do not take distance parameters")
        if exit.kind != "trail" and exit.trail_kind != "chandelier":
            raise ValueError("Only trail takes a trail kind")
        if exit.kind == "trail" and (exit.unit != "fraction" or (exit.trail_kind == "donchian" and exit.multiplier != 1)):
            raise ValueError("Trail input determines its units; donchian uses no multiplier")
        rules.append(ExitRule(exit.kind, bars, exit.multiplier, exit.unit, column, exit.trail_kind))
    if set(nodes) != set(compiled):
        raise ValueError(f"Unused nodes: {sorted(set(nodes) - set(compiled))}")
    policy = ExecutionPolicy(tuple(rules), spec.entry.trigger, cooldown, spec.entry.opposite, spec.rebalance is not None)
    uses_universe = {}
    for name, node in compiled.items():
        uses_universe[name] = (node.block.shape in ("cross_sectional", "market") and node.block.name != "coin"
                              or any(uses_universe.get(reference, False) for reference in node.inputs.values()))
    membership_inputs = set()

    def require_membership_input(reference):
        if not uses_universe.get(reference, False):
            membership_inputs.add(reference)
        elif compiled[reference].block.shape != "market":
            for preceding in compiled[reference].inputs.values():
                require_membership_input(preceding)

    for reference in (spec.long, spec.short, spec.universe_filter, spec.rebalance, *decision_inputs.values()):
        if reference is not None:
            require_membership_input(reference)
    return CompiledStrategy(spec, tuple(compiled.values()), frozenset(sources),
                            max((node.warmup_bars for node in compiled.values()), default=0), policy,
                            MappingProxyType(decision_inputs), frozenset(membership_inputs),
                            frozenset(name for name, uses in uses_universe.items() if uses))


def evaluate_strategy(strategy: CompiledStrategy | StrategySpec | dict | str,
                      inputs: dict[str, pd.DataFrame], eligible: pd.DataFrame, *, traded=None) -> pd.DataFrame:
    """Every coin's decisions; long and short may not both hold on a coin that trades, every coin unless `traded` names
    the one coin of a single-coin run."""
    compiled = strategy if isinstance(strategy, CompiledStrategy) else compile_spec(strategy)
    spec = compiled.spec
    if (not isinstance(eligible.index, pd.DatetimeIndex) or str(eligible.index.tz) != "UTC"
            or not eligible.index.is_unique or not eligible.index.is_monotonic_increasing
            or not eligible.columns.is_unique or eligible.empty):
        raise ValueError("Strategy inputs require unique aligned UTC clocks and coins")
    expected = pd.date_range(eligible.index[0], periods=len(eligible),
                             freq=pd.Timedelta(hours=spec.timeframe_hours))
    if not expected.equals(eligible.index):
        raise ValueError("Strategy inputs must cover every decision bar")
    if eligible.isna().any().any() or any(not pd.api.types.is_bool_dtype(dtype) for dtype in eligible.dtypes):
        raise ValueError("Eligibility must be an explicit boolean panel")
    values = {}
    inapplicable = {}
    for source in compiled.required_sources:
        if source not in inputs:
            raise ValueError(f"Missing strategy input {source}")
        panel = inputs[source]
        if not panel.index.equals(eligible.index) or not panel.columns.equals(eligible.columns):
            raise ValueError("Strategy inputs must be aligned before evaluation")
        if any(not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype) for dtype in panel.dtypes):
            raise ValueError("Strategy source values must be numeric")
        if np.isinf(panel.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError("Strategy source values must be finite or unavailable")
        values[f"${source}"] = panel
        inapplicable[f"${source}"] = pd.DataFrame(False, index=eligible.index, columns=eligible.columns)

    def evaluate_nodes(nodes, membership, frozen_filter=None, scope_membership=None):
        scope_membership = eligible if scope_membership is None else scope_membership
        for node in nodes:
            if node.id == spec.universe_filter and frozen_filter is not None:
                values[node.id] = frozen_filter
                continue
            ports = {port: values[reference] for port, reference in node.inputs.items()}
            ready = pd.DataFrame(True, index=eligible.index, columns=eligible.columns)
            absent = ~ready
            missing = ~ready
            for name, port in ports.items():
                ready &= port.notna()
                unavailable_scope = inapplicable[node.inputs[name]]
                absent |= unavailable_scope
                missing |= port.isna() & ~unavailable_scope
            history = node.block.warmup(node.params, spec.timeframe_hours) + 1
            ready = ready.rolling(history).sum().eq(history)
            absent = absent.rolling(history, min_periods=1).max().eq(1)
            missing = missing.rolling(history, min_periods=1).max().eq(1)
            applies = (~inapplicable[node.inputs["x"]] if node.block.name == "fill_forward"
                       else membership & ready)
            output = node.block.evaluate(ports, node.params, applies, spec.timeframe_hours)
            if node.block.name in ("and", "or"):
                output = output.where(~missing)
            if isinstance(output, pd.Series):
                output = pd.DataFrame({symbol: output for symbol in eligible.columns})
            if not output.index.equals(eligible.index) or not output.columns.equals(eligible.columns):
                raise ValueError(f"Building block {node.block.name} changed the aligned axes")
            if node.block.output_type == "float":
                output = output.astype(float).where(np.isfinite(output))
            else:
                output = output.astype("boolean")
            if node.block.shape != "market" and node.block.name not in ("and", "or", "fill_forward"):
                output = output.where(ready)
            output = output.copy()
            output.iloc[:node.warmup_bars] = pd.NA if node.block.output_type == "bool" else np.nan
            values[node.id] = output
            scoped = output.isna() & absent & ~missing
            if node.block.shape == "cross_sectional":
                scoped |= ~scope_membership
            elif node.block.shape == "market":
                scoped.loc[:, :] = False
            inapplicable[node.id] = scoped

    active = eligible.copy()
    evaluate_nodes([node for node in compiled.nodes if node.id not in compiled.universe_nodes], active)
    for reference in compiled.membership_inputs:
        active &= values[reference].notna()
    universe_nodes = [node for node in compiled.nodes if node.id in compiled.universe_nodes]
    if spec.universe_filter is not None:
        filter_inputs, pending = set(), [spec.universe_filter]
        while pending:
            name = pending.pop()
            if name in compiled.universe_nodes and name not in filter_inputs:
                filter_inputs.add(name)
                pending.extend(next(node for node in universe_nodes if node.id == name).inputs.values())
        evaluate_nodes([node for node in universe_nodes if node.id in filter_inputs], active)
        frozen_filter = values[spec.universe_filter].copy()
        active &= frozen_filter.fillna(False).astype(bool)
        scope_membership = eligible & ~frozen_filter.eq(False).fillna(False)
        evaluate_nodes(universe_nodes, active, frozen_filter, scope_membership)
    else:
        evaluate_nodes(universe_nodes, active)
    required_outputs = (spec.long, spec.short, spec.rebalance, *compiled.decision_inputs.values())
    for reference in required_outputs:
        if reference is not None:
            active &= values[reference].notna()
    false = pd.DataFrame(False, index=eligible.index, columns=eligible.columns)
    long = values[spec.long].fillna(False).astype(bool) & active if spec.long else false
    short = values[spec.short].fillna(False).astype(bool) & active if spec.short else false
    overlap = long & short
    if (overlap if traded is None else overlap[[traded]]).any().any():
        raise ValueError("Long and short entry conditions overlap")
    decisions = pd.DataFrame({
        "symbol": np.tile(eligible.columns, len(eligible)),
        "decision_time": eligible.index.repeat(len(eligible.columns)),
        "side": (long.astype(int) - short.astype(int)).to_numpy().reshape(-1),
        "eligible": active.to_numpy().reshape(-1),
    })
    for column, reference in compiled.decision_inputs.items():
        output = values[reference]
        if column == "signal_exit":
            output = output.mask(inapplicable[reference], False)
        decisions[column] = output.to_numpy().reshape(-1)
    if spec.rebalance:
        decisions["rebalance"] = values[spec.rebalance].fillna(False).to_numpy(dtype=bool).reshape(-1)
    return decisions


def run_strategy(market: MarketData, strategy: CompiledStrategy | StrategySpec | dict | str,
                 inputs: dict[str, pd.DataFrame], eligible: pd.DataFrame, *, start, end, settings: ProtocolSettings,
                 symbol=None, stamp_price=None):
    """The strategy evaluated on every coin of the inputs and executed on the market; with a symbol, a single-coin run,
    whose graph still reads every coin while only that coin trades, with the whole unit budget. A `stamp_price` source
    runs it at live timing (execution.run)."""
    compiled = strategy if isinstance(strategy, CompiledStrategy) else compile_spec(strategy)
    durations = market.klines.close_time - market.klines.open_time
    if not durations.eq(pd.Timedelta(hours=compiled.spec.timeframe_hours)).all():
        raise ValueError("Execution bars must match the strategy timeframe")
    known_bars = market.klines[market.klines.available_at <= market.klines.close_time]
    known_pairs = pd.MultiIndex.from_frame(known_bars[["close_time", "symbol"]])
    pairs = pd.MultiIndex.from_product([eligible.index, eligible.columns])
    available = pd.DataFrame(pairs.isin(known_pairs).reshape(eligible.shape),
                             index=eligible.index, columns=eligible.columns)
    signals = evaluate_strategy(compiled, inputs, eligible & available, traded=symbol)
    signals = signals.loc[pairs.isin(known_pairs)].reset_index(drop=True)
    if symbol is not None:
        market, signals = market.of_symbol(symbol), signals[signals.symbol == symbol].reset_index(drop=True)
    return run(market, signals, start=start, end=end, policy=compiled.policy, settings=settings,
               stamp_price=stamp_price)
