"""A batch's neighbourhood (D15): the planner names the centre and the parameters to vary, and these steps on the
declared grids choose which variations G8 judges."""
from itertools import count
from typing import Hashable, Mapping, Sequence

SIZES = (5, 9)


def neighbourhood(centre: Mapping[str, Hashable], grids: Mapping[str, Sequence], varied: Sequence[str],
                  size: int) -> list[dict]:
    """The batch's variations, the centre first. Two varied parameters take one grid step each way on the first, then
    on the second (5), then the four diagonal steps (9); one varied parameter takes steps of 1 and 2 each way (5). At a
    grid edge a missing step becomes the next unused step on the other side, so the batch keeps its size. Each
    variation is the centre with its varied parameters moved; a grid lists each value once, in its declared order."""
    if len(set(varied)) != len(varied):
        raise ValueError("A parameter is varied once")
    if len(varied) not in (1, 2):
        raise ValueError("A batch varies one or two parameters")
    if size not in SIZES:
        raise ValueError("A batch has 5 or 9 trials")
    if size == 9 and len(varied) != 2:
        raise ValueError("A batch of 9 trials varies two parameters")
    positions = {name: _position(name, centre[name], grids[name]) for name in varied}
    planned = (-1, 1, -2, 2) if len(varied) == 1 else (-1, 1)
    steps = [_steps(name, positions[name], len(grids[name]), planned, size) for name in varied]
    if len(varied) == 1:
        offsets = [(step,) for step in steps[0]]
    else:
        first, second = steps
        offsets = [(step, 0) for step in first] + [(0, step) for step in second]
        if size == 9:
            offsets += [(first_step, second_step) for first_step in first for second_step in second]
    return [dict(centre) | {name: grids[name][positions[name] + offset] for name, offset in zip(varied, moved)}
            for moved in [(0,) * len(varied), *offsets]]


def _position(name, value, grid):
    if len(grid) < 3:
        raise ValueError(f"{name} has {len(grid)} grid values; a varied parameter needs at least 3 grid values")
    if len(set(grid)) != len(grid):
        raise ValueError(f"{name}'s grid repeats a value")
    if value not in grid:
        raise ValueError(f"{name}'s centre {value!r} is not on its grid")
    return list(grid).index(value)


def _steps(name, position, length, planned, size):
    used, steps = set(planned), []
    for step in planned:
        if not 0 <= position + step < length:
            side = 1 if step < 0 else -1
            step = next(side * distance for distance in count(1) if side * distance not in used)
            if not 0 <= position + step < length:
                raise ValueError(f"{name}'s grid of {length} values cannot keep {size} unique trials around its "
                                 f"centre")
            used.add(step)
        steps.append(step)
    return sorted(steps)
