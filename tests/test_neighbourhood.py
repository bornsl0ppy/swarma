import pytest

from swarms.trading.blocks import DURATION_HOURS, MULTIPLIERS
from swarms.trading.neighbourhood import neighbourhood

GRIDS = {"lookback": (6, 12, 24, 48, 96), "kind": ("level", "edge", "cross", "touch"), "cooldown": DURATION_HOURS,
         "stop": MULTIPLIERS}
CENTRE = {"lookback": 24, "kind": "edge", "cooldown": 12, "stop": 2}


def varied(variations, *names):
    return [tuple(variation[name] for name in names) for variation in variations]


def test_two_parameters_fill_five_trials_with_the_centre_and_one_step_each_way_on_each():
    variations = neighbourhood(CENTRE, GRIDS, ["lookback", "kind"], 5)
    assert varied(variations, "lookback", "kind") == [(24, "edge"), (12, "edge"), (48, "edge"), (24, "level"),
                                                      (24, "cross")]
    assert all(variation | {"lookback": 24, "kind": "edge"} == CENTRE for variation in variations)


def test_two_parameters_fill_nine_trials_with_the_four_diagonal_steps_added():
    variations = neighbourhood(CENTRE, GRIDS, ["lookback", "kind"], 9)
    assert variations[:5] == neighbourhood(CENTRE, GRIDS, ["lookback", "kind"], 5)
    assert varied(variations[5:], "lookback", "kind") == [(12, "level"), (12, "cross"), (48, "level"), (48, "cross")]
    assert len({tuple(sorted(variation.items())) for variation in variations}) == 9


def test_one_parameter_fills_five_trials_with_steps_of_one_and_two_each_way():
    variations = neighbourhood(CENTRE, GRIDS, ["stop"], 5)
    assert varied(variations, "stop") == [(2,), (1,), (1.5,), (2.5,), (3,)]
    assert all(variation | {"stop": 2} == CENTRE for variation in variations)


@pytest.mark.parametrize("centre,size,expected", [
    ({"lookback": 6, "kind": "edge"}, 5, [(6, "edge"), (12, "edge"), (24, "edge"), (6, "level"), (6, "cross")]),
    ({"lookback": 96, "kind": "touch"}, 5, [(96, "touch"), (24, "touch"), (48, "touch"), (96, "edge"), (96, "cross")]),
    ({"lookback": 6, "kind": "touch"}, 9, [(6, "touch"), (12, "touch"), (24, "touch"), (6, "edge"), (6, "cross"),
                                           (12, "edge"), (12, "cross"), (24, "edge"), (24, "cross")]),
])
def test_a_missing_step_at_either_grid_edge_becomes_the_next_unused_step_on_the_other_side(centre, size, expected):
    assert varied(neighbourhood(CENTRE | centre, GRIDS, ["lookback", "kind"], size), "lookback", "kind") == expected


@pytest.mark.parametrize("centre,expected", [
    (6, [6, 12, 24, 48, 96]), (12, [12, 6, 24, 48, 96]), (48, [48, 6, 12, 24, 96]), (96, [96, 6, 12, 24, 48]),
])
def test_one_parameter_at_or_near_a_grid_edge_takes_its_missing_steps_from_the_other_side(centre, expected):
    assert [variation["lookback"] for variation in neighbourhood(CENTRE | {"lookback": centre}, GRIDS, ["lookback"],
                                                                 5)] == expected


def test_the_variations_are_the_same_on_every_call_and_follow_the_order_the_parameters_are_named_in():
    first = neighbourhood(CENTRE, GRIDS, ["cooldown", "stop"], 9)
    assert first == neighbourhood(dict(reversed(CENTRE.items())), GRIDS, ["cooldown", "stop"], 9)
    swapped = neighbourhood(CENTRE, GRIDS, ["stop", "cooldown"], 9)
    assert sorted(map(str, swapped)) == sorted(map(str, first)) and swapped != first


@pytest.mark.parametrize("grids,names,size,message", [
    (GRIDS | {"kind": ("level", "edge")}, ["lookback", "kind"], 5, "at least 3 grid values"),
    (GRIDS | {"lookback": (24,)}, ["lookback"], 5, "at least 3 grid values"),
    (GRIDS, ["lookback", "lookback"], 5, "varied once"),
    (GRIDS | {"lookback": (6, 12, 24, 24, 96)}, ["lookback"], 5, "repeats"),
    (GRIDS | {"lookback": (12, 24, 48)}, ["lookback"], 5, "keep 5"),
    (GRIDS | {"lookback": (6, 12, 24, 48)}, ["lookback"], 5, "keep 5"),
    (GRIDS, ["lookback"], 9, "9 trials varies two"),
    (GRIDS, ["lookback", "kind", "stop"], 5, "one or two"),
    (GRIDS, [], 5, "one or two"),
    (GRIDS, ["lookback", "kind"], 7, "5 or 9"),
    (GRIDS | {"lookback": (6, 12, 48, 96)}, ["lookback", "kind"], 5, "not on its grid"),
])
def test_a_neighbourhood_the_grids_cannot_fill_with_unique_trials_is_refused(grids, names, size, message):
    with pytest.raises(ValueError, match=message):
        neighbourhood(CENTRE, grids, names, size)
