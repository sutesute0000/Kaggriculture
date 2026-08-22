"""Regression gate for the recipe coefficient tables.

Every number the strategic LP consumes comes from src/kagg/recipes.py. If any of
these assertions break, the LP is optimising against a fiction -- fix the recipe
before touching the model.

Expected values were produced by running the recipes against the live
environment and cross-checked by hand against kaggriculture.py.
"""

import pytest

import kaggriculture as _K
recipes = _K
from harness import run_recipe


# (recipe, expected harvests [(day, units)], expected total actions, occupancy)
CROP_CASES = [
    (recipes.WHEAT,      [(4, 4)],           6,  5),
    (recipes.CARROT,     [(3, 3)],           5,  4),
    (recipes.MELON,      [(10, 6)],         10, 11),
    (recipes.TOMATO,     [(9, 4), (11, 4)], 13, 12),
    (recipes.STRAWBERRY, [(12, 4), (16, 4)], 14, 17),
]


@pytest.mark.parametrize("recipe,expected,actions,days", CROP_CASES,
                         ids=[c[0].key for c in CROP_CASES])
def test_crop_recipe(recipe, expected, actions, days):
    _, final, harvests = run_recipe(recipe)
    assert harvests == expected
    assert recipe.total_actions() == actions
    assert recipe.occupancy() == days
    # Everything harvested lands in the shed via the end-of-day inventory drop.
    assert final["private"]["shed"].get(recipe.product, 0) == sum(u for _, u in expected)


HORIZON = 22

# (recipe, expected units over HORIZON days, expected harvest count)
ANIMAL_CASES = [
    (recipes.GOOSE, 35, 9),
    (recipes.COW,   24, 4),
    (recipes.SHEEP, 21, 5),
]


@pytest.mark.parametrize("recipe,units,n_harvests", ANIMAL_CASES,
                         ids=[c[0].key for c in ANIMAL_CASES])
def test_animal_recipe(recipe, units, n_harvests):
    _, final, harvests = run_recipe(recipe, horizon_days=HORIZON)
    assert len(harvests) == n_harvests
    assert sum(u for _, u in harvests) == units
    # The greedy harvest scheduler must be lossless: nothing decayed on the tile.
    assert final["private"]["shed"].get(recipe.product, 0) == units


def test_care_is_worth_it():
    """CARE roughly doubles animal output; the LP should never turn it off."""
    with_care = recipes.animal("GOOSE", care=True, collect_fert=False)
    without = recipes.animal("GOOSE", care=False, collect_fert=False)
    _, f1, h1 = run_recipe(with_care, horizon_days=HORIZON)
    _, f2, h2 = run_recipe(without, horizon_days=HORIZON)
    assert sum(u for _, u in h1) > 2 * sum(u for _, u in h2)


def test_fertilizer_collection_costs_exactly_one_action_per_unit():
    """1 action -> 1 fertilizer, so it is priced purely off the fertilizer curve."""
    with_fert = recipes.animal("COW", care=True, collect_fert=True)
    without = recipes.animal("COW", care=True, collect_fert=False)
    _, f1, _ = run_recipe(with_fert, horizon_days=HORIZON)
    _, f2, _ = run_recipe(without, horizon_days=HORIZON)
    extra_actions = sum(with_fert.actions(k) - without.actions(k) for k in range(HORIZON))
    assert f1["private"]["shed"].get("FERTILIZER", 0) == extra_actions
    assert f2["private"]["shed"].get("FERTILIZER", 0) == 0
