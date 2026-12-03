from dataclasses import dataclass
from importlib import import_module
from numbers import Real
from typing import Callable

import math


DURATION_HOURS = (1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24, 48, 55, 60, 72, 90, 96, 100, 120,
                  168, 240, 288, 336, 400, 480, 528, 672, 720, 1200, 1320, 1440, 2160, 4320,
                  8760)
THRESHOLDS = (-90, -70, -50, -30, -20, -10, -4, -3.5, -3, -2.5, -2, -1, -.95, -.9,
              -.8, -.7, -.5, -.3, -.25, -.2, -.1, -.05, -.035, -.03, -.025, -.02, -.015,
              -.01, -.005, -.001, 0, .001, .005, .01, .015, .02, .025, .03, .035, .05, .1,
              .2, .25, .3, .5, .7, .8, .9, .95, 1, 2, 2.5, 3, 3.5, 4, 10, 20, 30, 50, 70, 90)
QUANTILES = (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95)
COUNTS = (1, 2, 3, 4, 5, 8, 9, 10, 12, 20, 24, 30, 50, 100)
MULTIPLIERS = (.5, 1, 1.5, 2, 2.5, 3, 3.5, 4)


def duration_bars(hours: float, timeframe_hours: float) -> int:
    if (isinstance(hours, bool) or not isinstance(hours, Real) or not math.isfinite(hours)
            or hours < 0 or timeframe_hours <= 0):
        raise ValueError("Durations must be finite, nonnegative hours")
    bars = hours / timeframe_hours
    if not math.isclose(bars, round(bars), rel_tol=0, abs_tol=1e-9):
        raise ValueError("Duration must contain a whole number of decision bars")
    return round(bars)


@dataclass(frozen=True)
class Parameter:
    kind: str
    grid: tuple
    default: object
    only_when: tuple[str, object] | None = None

    def is_read(self, params) -> bool:
        """Whether its block reads this parameter at these values of its node's parameters."""
        return self.only_when is None or params[self.only_when[0]] == self.only_when[1]


@dataclass(frozen=True)
class Reference:
    title: str
    url: str
    sample_period: str
    post_holdout: bool = False


@dataclass(frozen=True)
class Block:
    name: str
    category: str
    shape: str
    inputs: dict[str, str]
    parameters: dict[str, Parameter]
    output_type: str
    input_sets: frozenset[str]
    warmup: Callable
    evaluate: Callable
    references: tuple[Reference, ...]
    known_exposure: tuple[str, ...]
    version: int = 1
    timeframes: tuple[int, ...] = (1, 4, 24)
    definition: str = ""
    parameter_problem: Callable | None = None


def registry() -> dict[str, Block]:
    from swarms.trading.block_registry import BLOCK_MODULES

    blocks = [block for module in BLOCK_MODULES for block in import_module(module).building_blocks()]
    result = {block.name: block for block in blocks}
    if len(result) != len(blocks):
        raise ValueError("Building block names must be unique")
    return result
