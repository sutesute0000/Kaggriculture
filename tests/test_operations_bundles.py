"""Phase 0: the CSV cell is the unit of work, and dropped work is named.

Covers requirements INV-4, INV-5 and the Phase 0 completion conditions in
docs/REQUIREMENTS.md section 9.
"""

import pytest
from kaggle_environments import make

import kaggriculture as _K
O = _K
import kaggriculture as _K
R = _K
import kaggriculture as _K
X = _K
from kaggriculture import FarmAgent


def _obs():
    env = make("kaggriculture", configuration={"seed": 0}, debug=False)
    env.reset(2)
    obs = env.steps[0][0].observation
    obs["player"] = 0
    return obs, obs["farms"][0]


def _plant(farm, pos, crop, planted_day=0, **over):
    tile = {"kind": "PLANT", "crop": crop, "planted_day": planted_day,
            "watered_today": False, "consecutive_unwatered": 0,
            "yield_units": 1, "max_lifespan_step": -1,
            "fertilized_until_day": -1}
    tile.update(over)
    farm["tiles"][pos[1]][pos[0]] = tile
    return R.BY_KEY[crop]


# --------------------------------------------------------------- INV-4, INV-5

def test_a_bundle_is_one_whole_csv_cell():
    """`recipe.ops[age]` is a table cell; the bundle carries all of it."""
    _, farm = _obs()
    roles = {(0, 0): _plant(farm, (0, 0), "WHEAT", planted_day=0)}
    bundles = O.build_bundles(farm, roles, day=2)

    assert len(bundles) == 1
    b = bundles[0]
    assert b.operations == tuple(R.BY_KEY["WHEAT"].ops[2])
    assert b.operation_count == len(b.operations)


def test_plant_and_water_are_one_indivisible_bundle():
    """INV-5. Age 0 of every crop is `Plant / Water` and must not be split.

    A seed starts at consecutive_unwatered = 1, so planting without watering the
    same day is a weed by morning -- half the cell is not half the value.
    """
    _, farm = _obs()
    farm["tiles"][0][0] = None
    roles = {(0, 0): R.BY_KEY["WHEAT"]}
    bundles = O.build_bundles(farm, roles, day=0)

    assert len(bundles) == 1
    assert bundles[0].operations == ("PLANT", "WATER")


@pytest.mark.parametrize("key", ["WHEAT", "CARROT", "MELON", "TOMATO",
                                 "STRAWBERRY", "GOOSE", "COW", "SHEEP"])
def test_every_recipe_cell_survives_as_a_whole_bundle(key):
    """No route or plan step may hand back a strict subset of a cell."""
    recipe = R.BY_KEY[key]
    for age, cell in enumerate(recipe.ops):
        bundle = O.AtomicBundle(
            tile=(0, 0), operations=tuple(cell),
            required_items=frozenset(O.carried_items(cell, recipe)),
            recipe=recipe, age=age)
        assert bundle.operations == tuple(cell)
        assert bundle.operation_count == len(cell)


def test_water_precedes_harvest_inside_a_cell():
    """CSV note 3. An annual leaves the tile on HARVEST, so the watering bonus
    is lost if the order is reversed."""
    for key in ("WHEAT", "CARROT", "MELON"):
        for cell in R.BY_KEY[key].ops:
            if "WATER" in cell and "HARVEST" in cell:
                assert cell.index("WATER") < cell.index("HARVEST"), key


def test_livestock_age_zero_is_build_then_place_without_feed():
    """CSV Age0 is `Build / Place`. A newly placed animal starts at
    consecutive_unfed = 0, so same-day feeding is not required."""
    for key in ("GOOSE", "COW", "SHEEP"):
        cell = R.BY_KEY[key].ops[0]
        assert cell[0].startswith("BUILD_")
        assert cell[1] == "PLACE"
        assert "FEED" not in cell


# ------------------------------------------------------------------ route cost

def test_route_cost_counts_item_kinds_not_units():
    """`PICKUP item n` takes n in one turn, so ten geese cost one pickup."""
    recipe = R.BY_KEY["GOOSE"]
    cell = recipe.ops[0]
    route = [
        O.AtomicBundle(tile=(4, 3 - i), operations=tuple(cell),
                       required_items=frozenset({"GOOSE"}), recipe=recipe)
        for i in range(3)
    ]
    cost = O.route_cost(route)
    ops = sum(b.operation_count for b in route)
    travel = O.travel_of(route)
    assert cost == 1 + travel + ops          # one PICKUP, not three


def test_route_cost_charges_no_turn_for_seeds_or_drop():
    """Seeds bypass the shed and inventories drop automatically at day end."""
    recipe = R.BY_KEY["WHEAT"]
    route = [O.AtomicBundle(tile=(4, 3), operations=("PLANT", "WATER"),
                            required_items=frozenset(), recipe=recipe)]
    assert O.route_cost(route) == 0 + X.shed_dist_worst((4, 3)) + 2


def test_route_cost_uses_the_worst_shed_corner():
    """INV-6. The planner does not choose which corner a unit spawns on, so a
    route costed from the nearest one does not fit for the unit on the far one.
    """
    recipe = R.BY_KEY["WHEAT"]
    route = [O.AtomicBundle(tile=(0, 0), operations=("WATER",),
                            required_items=frozenset(), recipe=recipe)]
    assert X.shed_dist_worst((0, 0)) > X.shed_dist((0, 0))
    assert O.route_cost(route) == X.shed_dist_worst((0, 0)) + 1


# ------------------------------------------------------- dropped is not silent

# MELON owes WATER on even ages; day 2 is the first day the whole board has work.
CROWDED_DAY = 2


def _crowded_board():
    """More work than a small fleet can serve."""
    obs, farm = _obs()
    roles = {}
    for pos in FarmAgent()._open_tiles(farm):
        roles[pos] = _plant(farm, pos, "MELON", planted_day=0)
    return obs, farm, roles


def test_work_beyond_the_fleet_is_dropped_not_truncated():
    """Phase 0's whole point: `routes[:n_units]` used to make work vanish."""
    obs, farm, roles = _crowded_board()
    everything = O.build_bundles(farm, roles, day=CROWDED_DAY)

    plan = O.plan(farm, roles, CROWDED_DAY, n_units=1)
    served = {b.tile for route in plan.routes for b in route}
    dropped = {b.tile for b in plan.dropped}

    assert plan.required_units > 1
    assert dropped, "a single unit cannot serve the whole board"
    assert served | dropped == {b.tile for b in everything}
    assert not (served & dropped)
    assert plan.status == "PARTIAL"


def test_a_fleet_that_fits_drops_nothing():
    obs, farm, roles = _crowded_board()
    plan = O.plan(farm, roles, CROWDED_DAY, n_units=None)
    assert plan.dropped == []
    assert plan.status == "FEASIBLE"


def test_no_bundle_is_split_between_served_and_dropped():
    """INV-5 at the plan level."""
    obs, farm, roles = _crowded_board()
    for units in (1, 2, 3, 5):
        plan = O.plan(farm, roles, CROWDED_DAY, n_units=units)
        served = [b for route in plan.routes for b in route]
        for b in served:
            assert b not in plan.dropped
        tiles = [b.tile for b in served] + [b.tile for b in plan.dropped]
        assert len(tiles) == len(set(tiles)), "a tile appears twice"


def test_every_adopted_route_fits_the_turn_budget():
    """INV-6."""
    obs, farm, roles = _crowded_board()
    for units in (1, 3, 8, 14):
        plan = O.plan(farm, roles, CROWDED_DAY, n_units=units)
        for route in plan.routes:
            assert O.route_cost(route) <= O.BUDGET


def test_dropped_value_estimate_is_none_until_values_are_set():
    """INV-8: it is an estimate from the planning model, and phase 0 has no
    value function yet. Reporting a number here would invent one."""
    obs, farm, roles = _crowded_board()
    plan = O.plan(farm, roles, CROWDED_DAY, n_units=1)
    assert plan.dropped
    assert plan.dropped_value_estimate is None
    assert O.OperationsPlan().dropped_value_estimate == 0.0


def test_dropped_counts_by_operation_are_reportable():
    obs, farm, roles = _crowded_board()
    plan = O.plan(farm, roles, CROWDED_DAY, n_units=1)
    counts = plan.counts_by_operation()
    assert counts
    assert sum(counts.values()) == sum(b.operation_count for b in plan.dropped)


# ---------------------------------------------------------------------------
# Requirement 3.6.1: a start is worth the project, not one day of it.
# ---------------------------------------------------------------------------

def _signal(obs, farm, roles):
    agent = FarmAgent()
    return O.value_signal(obs, farm, roles, agent.candidates, agent.land_schedule)


def test_a_start_is_worth_the_whole_project():
    """The delta form `npv(today) - npv(tomorrow)` is identically zero.

    Prices barely move day to day, so it only became non-zero on the day a
    project fell out of the season. Every start priced at nothing and the master
    correctly spent no turn on any of them.
    """
    obs, farm = _obs()
    roles = {pos: R.BY_KEY["GOOSE"] for pos in O.open_tiles(farm)[:2]}
    values, npv = _signal(obs, farm, roles)

    bundles = O.build_bundles(farm, roles, 0, values=values, npv=npv)
    assert bundles
    for b in bundles:
        assert set(b.operations) == {"BUILD_COOP", "PLACE"}
        assert b.value == pytest.approx(npv(b.recipe, 0, 0))
        assert b.value > 0
        # the delta the old requirement used, for contrast
        assert npv(b.recipe, 0, 0) - npv(b.recipe, 0, 1) == pytest.approx(0.0)


def test_starting_and_saving_are_priced_on_the_same_scale():
    """Creating an asset and not losing one are both the asset's whole value, so
    the master weighs them against each other rather than always preferring one.
    """
    obs, farm = _obs()
    free = O.open_tiles(farm)
    dying = free[0]
    _plant(farm, dying, "MELON", planted_day=0, consecutive_unwatered=1)
    roles = {dying: R.BY_KEY["MELON"], free[1]: R.BY_KEY["MELON"]}
    values, npv = _signal(obs, farm, roles)

    by_tile = {b.tile: b for b in
               O.build_bundles(farm, roles, 2, values=values, npv=npv)}
    rescue, start = by_tile[dying], by_tile[free[1]]
    assert rescue.deadline and not start.deadline
    assert rescue.value == pytest.approx(npv(R.BY_KEY["MELON"], 2, 2))
    assert start.value == pytest.approx(npv(R.BY_KEY["MELON"], 0, 2))


def test_the_master_puts_the_investment_layer_s_starts_in_the_ground():
    """What the investment layer asked for today actually gets planted."""
    obs, farm = _obs()
    agent = FarmAgent()
    roles = {pos: R.BY_KEY["WHEAT"] for pos in O.open_tiles(farm)[:8]}
    mix = {"WHEAT": 8}

    plan = O.day_plan(obs, farm, roles, agent.candidates, mix,
                      land_schedule=agent.land_schedule, time_limit=5.0)
    started = sum(1 for route in plan.routes for b in route
                  if "PLANT" in b.operations)
    assert plan.status in ("Optimal", "Feasible")
    assert started == 8, f"only {started} of 8 starts made it into a route"


def test_starts_never_exceed_what_the_investment_layer_asked():
    """(C8) stays an inequality: operations measures shortfall, it does not
    invent extra tiles."""
    obs, farm = _obs()
    agent = FarmAgent()
    roles = {pos: R.BY_KEY["WHEAT"] for pos in O.open_tiles(farm)[:8]}

    plan = O.day_plan(obs, farm, roles, agent.candidates, {"WHEAT": 3},
                      land_schedule=agent.land_schedule, time_limit=5.0)
    started = sum(1 for route in plan.routes for b in route
                  if "PLANT" in b.operations)
    assert started <= 3
