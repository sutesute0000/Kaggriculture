"""Contract tests for the time-indexed investment MILP."""

import inspect

import pytest
from kaggle_environments import make

import kaggriculture as _K
invest_milp = _K
import kaggriculture as _K
R = _K
import kaggriculture as _K
investment = _K
import kaggriculture as _K
operations = _K
from kaggriculture import FarmAgent


def _project(
        project_id="P", *, cost=10, occupancy=None,
        product="OUT", harvest_age=0, quantity=1,
):
    return invest_milp.InvestmentProject(
        project_id=project_id,
        investment_cost=cost,
        land_occupancy=occupancy or {0: 1},
        harvests=(invest_milp.Harvest(product, harvest_age, quantity),),
    )


def _solve(
        projects, *, today=0, final_day=2, cash=100,
        capacity=None, land_cost=None, background=None,
        exogenous_cash=None, exogenous_spend=None,
        harvest_limit=None,
        objective_quantum=None,
        economic=None, liquid=None, realization=None,
):
    days = range(today, final_day + 1)
    return invest_milp.optimize_investment(
        projects,
        today=today,
        final_day=final_day,
        initial_cash=cash,
        land_capacity=capacity or {day: 1 for day in days},
        land_cost=land_cost,
        background_occupancy=background,
        exogenous_cash_in=exogenous_cash,
        exogenous_cash_out=exogenous_spend,
        harvest_limit=harvest_limit,
        objective_quantum=objective_quantum,
        economic_value=economic or (lambda product, day: 20),
        cash_value=liquid or (lambda product, day: 10),
        cash_realization_day=realization or (
            lambda product, day: day + 1),
        time_limit=2,
    )


def test_land_constraint_is_the_time_convolution_of_starts():
    project = _project(
        cost=1, occupancy={0: 1, 1: 1}, harvest_age=1)
    plan = _solve(
        [project], final_day=2, cash=2,
        capacity={0: 2, 1: 2, 2: 2},
        economic=lambda product, day: 10 if day <= 2 else 0,
        liquid=lambda product, day: 0,
        realization=lambda product, day: day + 1,
    )

    assert plan.status is invest_milp.SolveStatus.OPTIMAL
    assert plan.schedule == {("P", 0): 2}
    assert plan.land_used == pytest.approx({0: 2, 1: 2, 2: 0})


def test_sales_value_trust_region_limits_only_the_valued_harvest_volume():
    project = _project(cost=1, occupancy={0: 1}, harvest_age=0)
    plan = _solve(
        [project], final_day=2, cash=100,
        capacity={0: 10, 1: 10, 2: 10},
        harvest_limit={"OUT": 2},
        economic=lambda product, day: 10,
        liquid=lambda product, day: 0,
        realization=lambda product, day: day,
    )

    assert sum(plan.schedule.values()) == 2
    assert plan.starts_today == {"P": 2}


def test_cash_in_is_added_and_can_fund_a_later_start():
    project = _project(cost=10, occupancy={0: 1}, harvest_age=0)
    plan = _solve(
        [project], final_day=2, cash=10,
        economic=lambda product, day: 20 if day < 2 else 0,
        liquid=lambda product, day: 10,
        realization=lambda product, day: day + 1,
    )

    assert plan.schedule == {("P", 0): 1, ("P", 1): 1}
    assert plan.cash_balance == pytest.approx({0: 0, 1: 0, 2: 10})


def test_existing_asset_cash_outflow_reduces_liquidity():
    project = _project(cost=10, occupancy={0: 1}, harvest_age=0)
    plan = _solve(
        [project], final_day=1, cash=10,
        exogenous_spend={1: 10},
    )

    assert plan.schedule == {("P", 0): 1}
    assert plan.cash_balance == pytest.approx({0: 0, 1: 0})


def test_harvest_cannot_fund_spending_before_its_realization_day():
    project = _project(cost=10, occupancy={0: 1}, harvest_age=0)
    next_morning = _solve(
        [project], final_day=1, cash=10,
        realization=lambda product, day: day + 1,
    )
    delayed = _solve(
        [project], final_day=1, cash=10,
        realization=lambda product, day: day + 2,
    )

    assert next_morning.schedule == {("P", 0): 1, ("P", 1): 1}
    assert delayed.schedule == {("P", 0): 1}


def test_liquidity_can_choose_lower_economic_value_to_pay_fixed_land_cost():
    slow = _project("SLOW", cost=10, product="SLOW")
    liquid = _project("LIQUID", cost=10, product="LIQUID")
    econ = {"SLOW": 100, "LIQUID": 30}
    cash = {"SLOW": 0, "LIQUID": 10}

    plan = _solve(
        [slow, liquid], final_day=1, cash=20,
        land_cost={0: 0, 1: 20},
        economic=lambda product, day: econ[product],
        liquid=lambda product, day: cash[product],
        realization=lambda product, day: day + 1,
    )

    assert plan.status is invest_milp.SolveStatus.OPTIMAL
    assert plan.starts_today == {"LIQUID": 1}
    assert plan.cash_balance[1] == pytest.approx(0)


def test_background_occupancy_is_not_treated_as_free_land():
    project = _project(cost=1)
    plan = _solve(
        [project], final_day=1, cash=1,
        capacity={0: 1, 1: 1},
        background={0: 1, 1: 0},
    )

    assert plan.starts_today == {}
    assert plan.schedule == {("P", 1): 1}
    assert plan.land_used == pytest.approx({0: 1, 1: 1})


def test_lexicographic_tie_break_starts_an_equivalent_project_today():
    project = _project(cost=10, occupancy={0: 1}, harvest_age=0)
    plan = _solve(
        [project], final_day=1, cash=10,
        liquid=lambda product, day: 0,
        realization=lambda product, day: day + 1,
    )

    # Starting on day 0 or 1 has the same primary value.  The second-stage
    # objective must remove the rolling-horizon "tomorrow" solution.
    assert plan.starts_today == {"P": 1}
    assert plan.schedule == {("P", 0): 1}


def test_integer_quantum_produces_the_same_lexicographic_early_start():
    project = _project(cost=10, occupancy={0: 1}, harvest_age=0)
    plan = _solve(
        [project], final_day=1, cash=10,
        liquid=lambda product, day: 0,
        realization=lambda product, day: day + 1,
        objective_quantum=1,
    )

    assert plan.starts_today == {"P": 1}
    assert plan.schedule == {("P", 0): 1}


def test_lexicographic_objective_does_not_add_zero_profit_starts_today():
    profitable = _project(
        "GOOD", cost=10, product="GOOD", occupancy={0: 2})
    neutral = _project("ZERO", cost=10, product="ZERO")
    plan = _solve(
        [profitable, neutral], final_day=0, cash=20,
        capacity={0: 3},
        economic=lambda product, day: {"GOOD": 20, "ZERO": 10}[product],
        liquid=lambda product, day: 0,
        realization=lambda product, day: day,
        objective_quantum=1,
    )

    assert plan.schedule == {("GOOD", 0): 1}


def test_second_stage_timeout_keeps_the_proven_economic_optimum(monkeypatch):
    statuses = iter((
        invest_milp.SolveStatus.OPTIMAL,
        invest_milp.SolveStatus.NOT_SOLVED,
    ))
    monkeypatch.setattr(invest_milp, "_status", lambda problem: next(statuses))
    project = _project(cost=10, occupancy={0: 1}, harvest_age=0)

    plan = _solve(
        [project], final_day=1, cash=10,
        liquid=lambda product, day: 0,
    )

    assert plan.status is invest_milp.SolveStatus.OPTIMAL
    assert plan.executable
    assert plan.objective_value == pytest.approx(10)
    assert "economic optimum kept" in plan.message


def test_fixed_land_cost_can_make_even_the_empty_plan_infeasible():
    plan = _solve(
        [], final_day=0, cash=5,
        capacity={0: 1}, land_cost={0: 10},
    )

    assert plan.status is invest_milp.SolveStatus.INFEASIBLE
    assert not plan.executable
    assert plan.schedule == {}


def test_recipe_adapter_exposes_fertilizer_as_a_second_output():
    goose = R.animal("GOOSE", care=True, collect_fert=True)
    project = invest_milp.project_from_recipe(
        goose, horizon=8, project_id="GOOSE_CARE_FERT",
        input_costs={"WHEAT": 17})
    products = {harvest.product for harvest in project.harvests}

    assert project.project_id == "GOOSE_CARE_FERT"
    assert project.investment_cost == goose.unit_cost
    assert {"EGG", "FERTILIZER"} <= products
    assert project.occupancy(7) == 1


def test_operating_cost_is_paid_on_its_project_age():
    project = invest_milp.InvestmentProject(
        project_id="FED_PROJECT",
        investment_cost=5,
        land_occupancy={0: 1, 1: 1},
        harvests=(invest_milp.Harvest("OUT", 1, 1),),
        operating_costs={1: 6},
    )

    unaffordable = _solve(
        [project], final_day=1, cash=10,
        economic=lambda product, day: 20,
        liquid=lambda product, day: 0,
        realization=lambda product, day: day + 1,
    )
    affordable = _solve(
        [project], final_day=1, cash=11,
        economic=lambda product, day: 20,
        liquid=lambda product, day: 0,
        realization=lambda product, day: day + 1,
    )

    assert unaffordable.schedule == {}
    assert affordable.schedule == {("FED_PROJECT", 0): 1}
    assert affordable.cash_balance == pytest.approx({0: 6, 1: 0})


def test_recipe_adapter_prices_feed_and_fertilizer_as_cash_outflows():
    goose = R.animal("GOOSE", care=True, collect_fert=True)
    tomato = R.TOMATO
    goose_project = invest_milp.project_from_recipe(
        goose, horizon=10, input_costs={"WHEAT": 17})
    tomato_project = invest_milp.project_from_recipe(
        tomato, horizon=12, input_costs={"FERTILIZER": 73})

    assert goose_project.cash_out(0) == goose.unit_cost
    assert goose_project.cash_out(1) == 17
    assert tomato_project.cash_out(7) == 73
    assert tomato_project.cash_out(10) == 73


def test_recipe_adapter_rejects_an_unpriced_required_input():
    goose = R.animal("GOOSE", care=True, collect_fert=True)

    with pytest.raises(ValueError, match="WHEAT"):
        invest_milp.project_from_recipe(goose, horizon=8)


def test_investment_core_has_no_labour_or_route_inputs():
    parameters = set(inspect.signature(
        invest_milp.optimize_investment).parameters)
    forbidden = {"units", "headcount", "labour", "routes", "travel", "positions"}
    assert not (parameters & forbidden)


def test_investment_project_has_no_procurement_capacity_throttle():
    fields = set(invest_milp.InvestmentProject.__dataclass_fields__)
    assert "max_starts_per_day" not in fields


def test_duplicate_project_ids_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        _solve([_project("P"), _project("P")])


def test_distinct_project_ids_cannot_collide_after_solver_name_sanitizing():
    dashed = _project("A-B", cost=1, product="DASH")
    underscored = _project("A_B", cost=1, product="UNDER")
    plan = _solve(
        [dashed, underscored], final_day=0, cash=2,
        capacity={0: 2},
        economic=lambda product, day: {"DASH": 3, "UNDER": 2}[product],
        liquid=lambda product, day: 0,
        realization=lambda product, day: day,
    )

    assert plan.schedule == {("A-B", 0): 2}
    assert plan.objective_value == pytest.approx(4)


def _initial_observation():
    env = make("kaggriculture", configuration={"seed": 0}, debug=False)
    env.reset(2)
    obs = env.steps[0][0].observation
    obs["player"] = 0
    return obs


def _state(obs, farm, roles=None, schedule=None, cash=3000.0):
    """The investment layer's own input. Land and board-to-model conversion moved
    out of FarmAgent into `investment`, so these tests address that module."""
    agent = FarmAgent()
    return investment.InvestmentState(
        obs=obs, farm=farm, roles=roles or {}, cash=cash,
        candidates=tuple(agent.candidates),
        land_tiles=len(agent._open_tiles(farm)),
        land_schedule=dict(agent.land_schedule if schedule is None else schedule))


def test_fixed_land_schedule_is_an_external_capacity_and_cost_series():
    obs = _initial_observation()
    farm = obs["farms"][0]
    state = _state(obs, farm)

    capacity, cost = investment.land_series(state)

    # The centre shed tile (4,4) is deliberately unavailable to placement, so
    # the investable capacities are 24, 49 and 74 rather than 25, 50 and 75.
    assert capacity[0] == 24
    assert capacity[6] == 24
    assert capacity[7] == 49
    assert capacity[12] == 74
    assert cost[7] == 1000
    assert cost[12] == 2000
    assert sum(cost.values()) == 3000


def test_fixed_land_schedule_honours_target_values_not_only_dates():
    obs = _initial_observation()
    farm = obs["farms"][0]
    state = _state(obs, farm, schedule={7: 2})

    capacity, cost = investment.land_series(state)

    assert capacity[6] == 24
    assert capacity[7] == 74
    assert cost[7] == 3000


def test_farm_agent_commits_one_milp_plan_per_day(monkeypatch):
    obs = _initial_observation()
    farm = obs["farms"][0]
    agent = FarmAgent(investor="milp")
    calls = 0
    initial_cash = []
    obs["private"]["shed"]["WHEAT"] = 10

    def fake_optimize(*args, **kwargs):
        nonlocal calls
        calls += 1
        initial_cash.append(kwargs["initial_cash"])
        day = kwargs["today"]
        return invest_milp.InvestmentPlan(
            invest_milp.SolveStatus.OPTIMAL,
            today=day,
            schedule={("WHEAT", day): 1},
            objective_value=1,
        )

    monkeypatch.setattr(invest_milp, "optimize_investment", fake_optimize)
    first, _ = agent._assign(obs, farm, n_units=1)
    second, _ = agent._assign(obs, farm, n_units=1)

    assert calls == 1
    assert initial_cash == [farm["money"]]
    assert agent._investment_mix == {"WHEAT": 1}
    assert first.keys() == second.keys()


def test_standing_multi_output_assets_shift_the_sales_value_curve():
    obs = _initial_observation()
    farm = obs["farms"][0]
    goose = R.animal("GOOSE", care=True, collect_fert=True)
    pos = (0, 0)
    farm["tiles"][0][0] = {
        "kind": "COOP", "animal": "GOOSE", "placed_day": 0,
        "yield_units": 0, "fed_today": False, "cared_today": False,
        "fertilizer_available": True,
    }
    state = _state(obs, farm, roles={pos: goose})

    committed = investment.committed_outputs(state)

    assert committed["EGG"] > 0
    assert committed["FERTILIZER"] > 0


def test_land_can_be_disabled_only_as_an_explicit_external_policy():
    assert FarmAgent().land_days == (7, 12)
    assert FarmAgent(buy_land=False).land_days == ()
    assert FarmAgent(land_schedule={}).land_days == ()


def test_milp_animal_plan_is_not_cut_to_legacy_two_per_day_limit():
    """Procurement follows the operations master, and the master is not capped.

    The old greedy investor grew a flock two birds a day; a MILP start quantity
    is already bounded by land and cash and must not be throttled again. What
    buys the animals now is the master's own (C7) purchase decision, so this
    checks the order comes out at the size the plan asked for rather than at
    some per-day ceiling.
    """
    obs = _initial_observation()
    farm = obs["farms"][0]
    agent = FarmAgent(investor="milp", cash_reserve=0)
    agent._mix = {"GOOSE": 5}
    agent._ops_plan = operations.OperationsPlan(purchases={"GOOSE": 5})

    orders = agent._supply_orders(obs, farm, roles={})

    assert ["BUY_ANIMAL", "GOOSE", 5] in orders


# ---------------------------------------------------------------------------
# Adversarial tests for the investment layer (spec section 21).
# ---------------------------------------------------------------------------

def _obs():
    obs = _initial_observation()
    return obs, obs["farms"][0]


def _standing(farm, crop, count, day=0):
    """Plant `count` tiles and return the roles map for them."""
    roles = {}
    for i in range(count):
        x, y = i % 5, i // 5
        farm["tiles"][y][x] = {
            "kind": "PLANT", "crop": crop, "planted_day": day,
            "watered_today": False, "consecutive_unwatered": 0,
            "yield_units": 1, "max_lifespan_step": -1,
            "fertilized_until_day": -1}
        roles[(x, y)] = R.BY_KEY[crop]
    return roles


def test_occupied_land_is_deducted_once_not_twice():
    """Test 1: 25 owned, 10 standing -> 15 tiles offered to the plan.

    `land_capacity` used to be free tiles while `background_occupancy` deducted
    the standing projects again, so a farm with 10 of 25 tiles planted saw four
    tiles of room instead of fifteen.
    """
    obs, farm = _obs()
    roles = _standing(farm, "MELON", 10)
    state = _state(obs, farm, roles=roles)

    capacity, _ = investment.land_series(state)
    standing = investment.standing_occupancy(state)
    owned = len(FarmAgent()._open_tiles(farm))

    assert capacity[0] == owned
    assert standing[0] == 10
    assert capacity[0] - standing[0] == owned - 10


def test_an_empty_farm_offers_every_owned_tile():
    """Test 2: nothing standing -> the whole quadrant is allocatable."""
    obs, farm = _obs()
    state = _state(obs, farm, roles={})
    capacity, _ = investment.land_series(state)
    assert investment.standing_occupancy(state)[0] == 0
    assert capacity[0] == len(FarmAgent()._open_tiles(farm))
    assert investment.free_tiles(state) == capacity[0]


def test_standing_production_is_not_also_charged_to_new_investment():
    """Test 9: existing output appears in the standing trajectory exactly once,
    and never as production the plan is credited with creating."""
    obs, farm = _obs()
    roles = _standing(farm, "MELON", 4)
    state = _state(obs, farm, roles=roles)

    trajectory = investment.standing_production(state)
    assert "MELON" in trajectory
    per_tile = investment.standing_production(_state(obs, _obs()[1], roles={}))
    assert per_tile == {}

    # The aggregate view is derived from the trajectory, not recomputed.
    assert investment.committed_outputs(state) == \
        investment.aggregate_production(trajectory)
    assert investment.pipeline(state) == investment.committed_outputs(state)


def test_standing_production_keeps_the_day_index():
    """Test 8 support: a season total cannot distinguish when output lands."""
    obs, farm = _obs()
    state = _state(obs, farm, roles=_standing(farm, "MELON", 1))
    days = investment.standing_production(state)["MELON"]
    assert len(days) >= 1
    assert all(isinstance(d, int) for d in days)
    assert min(days) >= state.today


def test_an_unproven_solve_is_not_recorded_as_optimal():
    """Test 12: a schedule found before the gap closed is FEASIBLE, not OPTIMAL.

    Elapsed time is not a proof, and neither is the presence of `starts_today`.
    """
    plan = invest_milp.InvestmentPlan(
        invest_milp.SolveStatus.FEASIBLE, today=0, proven_optimal=False,
        mip_gap=0.02, dual_bound=1234.0, solve_time=3.0,
        schedule={("MELON", 0): 3}, objective_value=1000.0)
    assert plan.starts_today == {"MELON": 3}
    assert plan.executable                       # still acted on: no fallback
    assert plan.status is not invest_milp.SolveStatus.OPTIMAL
    assert plan.best_bound == 1234.0
    assert plan.solve_time == 3.0
