from importlib import import_module
import json
import sys

import numpy as np
import pandas as pd

from swarms.trading.blocks import registry
from swarms.trading.causality import assert_causal

COINS = ("BTCUSDT", "ETHUSDT", *(f"C{number}" for number in range(10)))
SCORED_BARS = 200


def synthetic_inputs(block, timeframe_hours, bars, *, seed=810) -> dict[str, pd.DataFrame]:
    """A panel per input port and the eligible coins, on a fixed clock.

    Ports named after prices, flows, funding or clocks get those shapes, other float ports positive values, and boolean
    ports and the eligible coins zero-one floats, so the causal checks can perturb every value.
    """
    random = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=bars, freq=f"{timeframe_hours}h", tz="UTC")
    shape = (bars, len(COINS))
    close = 100 * np.exp(random.normal(0, .02, shape).cumsum(axis=0))
    clock = np.repeat((index.as_unit("ns").asi8 / 3.6e12)[:, None], len(COINS), axis=1)
    shaped = {"open": close * .99, "high": close * 1.03, "low": close * .97, "close": close,
              "returns": random.normal(0, .01, shape), "quote_volume": random.uniform(100, 200, shape),
              "taker_buy_quote_volume": random.uniform(10, 80, shape), "funding": random.normal(0, 1e-4, shape),
              "interval_hours": np.full(shape, 8.), "weighted_premium": random.normal(0, 1e-3, shape),
              "listing_time_hours": clock - 720, "next_funding_time_hours": clock + 1}
    inputs = {}
    for port, kind in block.inputs.items():
        values = random.lognormal(size=shape)
        values = (values > 1).astype(float) if kind == "bool" else shaped.get(port, values)
        inputs[port] = pd.DataFrame(values, index=index, columns=list(COINS))
    eligible = (random.lognormal(size=shape) > .2).astype(float)
    inputs["eligible"] = pd.DataFrame(eligible, index=index, columns=list(COINS))
    return inputs


def lookahead_failure(block, *, seed=917) -> str | None:
    """Why a building block fails the D29 checks, or None.

    It must produce a value on every coin within its declared warmup and the scored bars after it, and neither
    truncating the data after a bar nor perturbing what is published after it may change any output up to that bar.
    """
    timeframe_hours = 1 if 1 in block.timeframes else min(block.timeframes)
    params = {name: parameter.default for name, parameter in block.parameters.items()}

    def evaluate(frames):
        ports = {port: frames[port].gt(.5).astype("boolean") if kind == "bool" else frames[port]
                 for port, kind in block.inputs.items()}
        return block.evaluate(ports, params, frames["eligible"].gt(.5), timeframe_hours)

    try:
        inputs = synthetic_inputs(block, timeframe_hours, block.warmup(params, timeframe_hours) + SCORED_BARS)
        present = evaluate(inputs).notna().any()
        if not (present if isinstance(present, (bool, np.bool_)) else present.all()):
            return "produces no value for some coin on the synthetic panels"
        assert_causal(evaluate, inputs, seed=seed)
    except Exception as error:
        return f"{type(error).__name__}: {(str(error).strip().splitlines() or [''])[0]}"
    return None


def main(argv=None):
    """The checks of the named block modules' blocks, with the whole registry's block names, as JSON on stdout."""
    modules = sys.argv[1:] if argv is None else argv
    report = {"registry": sorted(registry()), "modules": {}}
    for module in modules:
        report["modules"][module] = {block.name: lookahead_failure(block)
                                     for block in import_module(module).building_blocks()}
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
