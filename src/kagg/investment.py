"""The investment layer: what to start, when, and when to buy ground.

One module, one question. Given the tiles standing empty, the money on hand and
the days remaining, which projects maximise the bank at the end of the season.

Before this file existed the layer was spread across five: the MILP in
`invest_milp`, the value signals in `sales`, the greedy alternative in
`portfolio`/`valuation`, and -- the part that mattered -- the land schedule and
every board-to-model conversion sitting in `farm_agent`. Land is an investment
decision: its price lands on B[t] like any other outlay. Having it in the agent
put the decision outside the layer that is supposed to own it, and `LAND_PRICES`
was declared twice in two files.

Nothing here knows about routes, headcount, travel or operation capacity. What
the farm can physically tend is the operations layer's problem.

    plan_today(state) -> ({project_id: units to start today}, InvestmentPlan)
"""

from dataclasses import dataclass, field

from . import operations as X
from . import invest_milp, market, portfolio, sales

DAYS = 30
QUADRANT_TILES = 25
LAND_PRICES = (1000, 2000, 4000)     # NE, SW, SE -- the fourth is never bought
LAND_SCHEDULE = {7: 1, 12: 2}        # day -> extra quadrants owned by that day
INPUT_ITEMS = ("WHEAT", "FERTILIZER")

# Labour capacity (requirements 2.15). Fourteen hands plus the farmer, each with
# twenty-two working turns. Fourteen is where the wage curve is still flat --
# `fib(15) - 1 = $986` a day -- and the fifteenth hand alone costs $610.
MAX_HIRES = 14
TURNS_PER_UNIT = 22
LABOUR_CAPACITY = (1 + MAX_HIRES) * TURNS_PER_UNIT      # 330 turns a day

# Turns a visit costs beyond the cell's own operations. Operations owns this
# number; the investment layer only reads it, and it falls as routing improves.
#
# Measured as what serving a tile actually consumes of the hired day, not as the
# walking alone: 5,800 tiles served over four seasons against 31,746 unit-turns
# hired, less 14,726 turns of operations. Counting only travel and shed turns
# gave 2.10 and left out the part of a route that cannot be filled -- twenty-two
# turns rarely divide evenly into a serpentine band -- so the plan was eighteen
# percent light. It sized days to fifteen units that operations then had to
# staff with seventeen.
TRAVEL_PER_TILE = 2.93


@dataclass
class InvestmentState:
    """Everything the layer is allowed to see.

    Deliberately narrow: an observation, the board, the recipe assigned to each
    occupied tile, and money. No unit count, no routes.

    `land_tiles` is TOTAL owned ground, not free ground. Occupancy is subtracted
    exactly once, inside the model, against `standing_occupancy`. Passing free
    tiles here deducted it twice: a farm owning 25 with 10 standing offered the
    plan 14 tiles of capacity and then subtracted the 10 again, leaving 4 where
    15 were genuinely available.
    """

    obs: dict
    farm: dict
    roles: dict
    cash: float
    candidates: tuple
    land_tiles: int          # tiles the farm OWNS, occupied or not
    land_schedule: dict = field(default_factory=lambda: dict(LAND_SCHEDULE))
    solve_seconds: float = 3.0

    @property
    def today(self):
        return self.obs["day"]


def input_costs(obs):
    """Per-unit money price of the consumables projects burn.

    Prices, not tile requirements: where the wheat comes from is procurement's
    problem. Averaged over a reference block because a single quoted price
    ignores that buying drains supply and lifts the next unit's cost.

    These feed InvestmentCost[t], so the approximation moves the liquidity
    constraint as well as the objective.
    """
    inventory = obs["market"]["inventory"]
    reference = sales.DEFAULT_REFERENCE_VOLUME
    return {
        item: market.cumulative_cost(
            item, reference, inventory.get(item, market.MARKET_I0)) / reference
        for item in INPUT_ITEMS
    }


def standing_production(state):
    """{product: {day: units}} the farm already in the ground will deliver.

    The single source of truth for what standing assets produce. `day 5: 100`
    and `100 spread over days 5-25` are not the same economically -- the price
    is a function of inventory at each instant -- so the trajectory is kept by
    day and only aggregated where a caller genuinely needs a total.

    Recipe production logic lives here and nowhere else; duplicating it was how
    `committed_outputs` and `pipeline` drifted into two implementations of the
    same thing.
    """
    out = {}
    today = state.today
    for pos, recipe in state.roles.items():
        if recipe is None:
            continue
        tile = state.farm["tiles"][pos[1]][pos[0]]
        if _empty_structure(tile):
            continue
        age = X.tile_age(tile, today)
        for day in range(today, DAYS):
            elapsed = age + day - today
            units = recipe.units(elapsed)
            if units:
                out.setdefault(recipe.product, {})
                out[recipe.product][day] = out[recipe.product].get(day, 0) + units
            if "COLLECT_FERTILIZER" in _ops_at(recipe, elapsed):
                out.setdefault("FERTILIZER", {})
                out["FERTILIZER"][day] = out["FERTILIZER"].get(day, 0) + 1
    return out


def standing_occupancy(state):
    """{day: tiles} held by assets already on the board.

    Subtracted from total owned land inside the model. A weed holds its tile
    today but is routed for DIG, so it frees the tile tomorrow.
    """
    today = state.today
    occupancy = {day: 0.0 for day in range(today, DAYS)}
    for pos, recipe in state.roles.items():
        if recipe is None:
            occupancy[today] += 1
            continue
        age = X.tile_age(state.farm["tiles"][pos[1]][pos[0]], today)
        for day in range(today, DAYS):
            elapsed = age + day - today
            if recipe.perpetual or elapsed < recipe.occupancy():
                occupancy[day] += 1
    return occupancy


def recipe_turns(recipe, age):
    """Unit-turns one tile of `recipe` costs on its `age`-th day.

    The CSV's action count for that cell plus one visit. A rest day -- a `-` in
    the table -- costs nothing, because nobody walks to a tile that owes nothing.

    Past the end of a non-perpetual schedule the tile still owes one visit: the
    harvest if anything is standing, otherwise a DIG to free the ground. Leaving
    that out understated the standing farm by five to ten turns a day late in a
    season, which is the whole margin between fifteen units and seventeen.
    """
    if not recipe.perpetual and age >= len(recipe.ops):
        return 1 + TRAVEL_PER_TILE
    ops = _ops_at(recipe, age)
    return len(ops) + TRAVEL_PER_TILE if ops else 0.0


def project_labour(recipe, horizon=DAYS):
    """{age: turns} for `invest_milp.InvestmentProject.labour`."""
    return {age: recipe_turns(recipe, age) for age in range(horizon)
            if recipe_turns(recipe, age)}


def standing_labour(state):
    """{day: turns} the farm already on the board will demand.

    Weeds count: a weed holds a tile and owes a DIG, which is one operation and
    one visit like any other.
    """
    today = state.today
    out = {day: 0.0 for day in range(today, DAYS)}
    for pos, recipe in state.roles.items():
        if recipe is None:
            out[today] += 1 + TRAVEL_PER_TILE
            continue
        age = X.tile_age(state.farm["tiles"][pos[1]][pos[0]], today)
        for day in range(today, DAYS):
            out[day] += recipe_turns(recipe, age + day - today)
    return out


def standing_input_requirements(state):
    """{item: {day: units}} the standing farm consumes. Physical, not money."""
    today = state.today
    out = {}
    for pos, recipe in state.roles.items():
        if recipe is None:
            continue
        tile = state.farm["tiles"][pos[1]][pos[0]]
        if _empty_structure(tile):
            continue
        age = X.tile_age(tile, today)
        for day in range(today, DAYS):
            ops = _ops_at(recipe, age + day - today)
            if "FEED" in ops:
                out.setdefault("WHEAT", {})
                out["WHEAT"][day] = out["WHEAT"].get(day, 0) + 1
            if "FERTILIZE" in ops:
                out.setdefault("FERTILIZER", {})
                out["FERTILIZER"][day] = out["FERTILIZER"].get(day, 0) + 1
    return out


def aggregate_production(trajectory):
    """Season totals from a {product: {day: units}} trajectory."""
    return {p: sum(days.values()) for p, days in trajectory.items()}


def committed_outputs(state):
    """Season totals of standing production.

    Aggregate view, for the greedy investor, logging and benchmarks. The MILP
    path does not use it: a season total cannot say *when* the supply lands, and
    when it lands is exactly what decides the price it meets.
    """
    return aggregate_production(standing_production(state))


def background(state, values, costs):
    """Standing land and its committed cash flows, by absolute day.

    `standing[t]` is confirmed occupancy from existing projects; the model's
    residual capacity is A[t] - standing[t]. Keeping it separate from capacity
    is what stops occupied ground being offered to the plan as free.
    """
    today = state.today
    occupancy = standing_occupancy(state)
    cash_in = {day: 0.0 for day in range(today, DAYS)}
    cash_out = {day: 0.0 for day in range(today, DAYS)}

    # Physical quantities come from the three functions above; turning them into
    # money happens only here, so quantity and valuation are never produced by
    # the same pass.
    for product, days in standing_production(state).items():
        for day, quantity in days.items():
            realization = values.cash_realization_day(product, day)
            if today <= realization < DAYS:
                cash_in[realization] += quantity * values.cash_value(product, day)
    for item, days in standing_input_requirements(state).items():
        for day, quantity in days.items():
            cash_out[day] += quantity * costs[item]
    return occupancy, cash_in, cash_out


def land_series(state):
    """A[t] and LandCost[t] for the fixed unlock schedule.

    Ownership already held is the rolling initial condition. Each still-pending
    milestone adds one quadrant and its price on the milestone day; a milestone
    already past is caught up at `today` rather than granting phantom land that
    was never paid for.
    """
    today = state.today
    owned = len(state.farm["unlocked_quadrants"])
    projected = owned
    additions, costs = {}, {}

    for scheduled_day, extra in sorted(state.land_schedule.items()):
        target = extra + 1
        if target <= projected:
            continue
        effective = max(scheduled_day, today)
        while projected < target:
            additions[effective] = additions.get(effective, 0) + QUADRANT_TILES
            costs[effective] = costs.get(effective, 0) + LAND_PRICES[projected - 1]
            projected += 1

    capacity, land_cost, running = {}, {}, state.land_tiles
    for day in range(today, DAYS):
        running += additions.get(day, 0)
        capacity[day] = running
        land_cost[day] = costs.get(day, 0)
    return capacity, land_cost


def land_due(state):
    """Quadrants the schedule says should be owned by today, and their price."""
    owned = len(state.farm["unlocked_quadrants"]) - 1
    due = max((extra for day, extra in state.land_schedule.items()
               if state.today >= day), default=0)
    if owned >= due or owned >= len(LAND_PRICES):
        return 0, 0.0
    return due - owned, LAND_PRICES[owned]


def plan_today(state):
    """Solve one day's investment. Returns ({project_id: units}, plan).

    Nothing planted on the final day can produce, so the last day invests
    nothing.
    """
    today = state.today
    if today >= DAYS - 1:
        return {}, None

    costs = input_costs(state.obs)
    projects = [
        invest_milp.project_from_recipe(r, horizon=DAYS, input_costs=costs)
        for r in state.candidates
    ]
    products = {h.product for p in projects for h in p.harvests}
    horizon = range(today, DAYS)

    # The day-indexed trajectory goes all the way through to market valuation.
    # Collapsing it to a season total here was what made "100 units on day 5"
    # and "100 units spread over days 5-25" the same input to the price model.
    standing = standing_production(state)
    baseline = sales.baseline_inventory(
        state.obs, products=products, days=horizon, own_supply=standing)
    values = sales.from_market(
        state.obs, harvest_days=horizon, products=products, baseline=baseline)
    curves, curve_timing = sales.revenue_curves(
        state.obs, products=products, days=horizon, baseline=baseline)
    occupancy, cash_in, cash_out = background(state, values, costs)
    capacity, land_cost = land_series(state)

    plan = invest_milp.optimize_investment(
        projects,
        today=today,
        final_day=DAYS - 1,
        initial_cash=state.cash,
        land_capacity=capacity,
        land_cost=land_cost,
        background_occupancy=occupancy,
        labour_capacity={d: LABOUR_CAPACITY for d in horizon},
        standing_labour=standing_labour(state),
        exogenous_cash_in=cash_in,
        exogenous_cash_out=cash_out,
        harvest_limit=dict(values.volume_limits),
        revenue_curve=curves,
        revenue_timing=curve_timing,
        economic_value=values.economic_value,
        cash_value=values.cash_value,
        cash_realization_day=values.cash_realization_day,
        time_limit=state.solve_seconds,
        objective_quantum=1 / sales.DEFAULT_REFERENCE_VOLUME,
    )
    # No fallback while developing: an empty or infeasible plan is a defect in
    # the model, and covering it with the greedy investor hides both how often it
    # happens and what it costs.
    return dict(plan.starts_today), plan


def plan_today_greedy(state, pipeline):
    """The non-MILP investor, kept for comparison rather than as a fallback."""
    if state.today >= DAYS - 1:
        return {}
    remaining = max(1, DAYS - state.today)
    free = free_tiles(state)
    return portfolio.fill(state.obs, free, remaining, state.cash,
                          state.candidates, committed=pipeline)


def pipeline(state):
    """Season totals of standing production, for the greedy investor.

    Derived from `standing_production` rather than recomputed: two independent
    walks of the recipe tables is how they drift apart.
    """
    return aggregate_production(standing_production(state))


def value_table(state, products=None):
    """The sales-layer value signal for today, as the operations layer sees it.

    Operations must not invent prices. It ranks work by what the investment
    layer says a unit of output is worth, which is this table.
    """
    today = state.today
    horizon = range(today, DAYS)
    if products is None:
        products = {r.product for r in state.candidates} | {"FERTILIZER"}
    standing = standing_production(state)
    baseline = sales.baseline_inventory(
        state.obs, products=products, days=horizon, own_supply=standing)
    return sales.from_market(
        state.obs, harvest_days=horizon, products=products, baseline=baseline)


def marginal_npv(recipe, age, today, values, final_day=DAYS - 1):
    """What a tile running `recipe` at `age` is still worth from `today` on.

    A local proxy, not a game value: it prices the project's remaining output at
    the sales layer's current marginal values, holding the rest of the plan
    fixed. Named `marginal_npv` rather than `NPV` for that reason.
    """
    if recipe is None:
        return 0.0
    total = 0.0
    span = DAYS if recipe.perpetual else len(recipe.ops)
    for k in range(age + 1, span):
        day = today + (k - age)
        if day > final_day:
            break
        units = recipe.units(k)
        if units:
            total += units * values.economic_value(recipe.product, day)
        if "COLLECT_FERTILIZER" in _ops_at(recipe, k):
            total += values.economic_value("FERTILIZER", day)
    return total


def free_tiles(state):
    """Owned tiles holding nothing today. The greedy investor plans against this;
    the MILP does not -- it takes total land and subtracts standing occupancy."""
    return max(0, int(state.land_tiles - standing_occupancy(state)[state.today]))


def _empty_structure(tile):
    return (isinstance(tile, dict)
            and tile.get("kind") in ("COOP", "PASTURE")
            and not tile.get("animal"))


def _ops_at(recipe, elapsed):
    if elapsed < len(recipe.ops):
        return recipe.ops[elapsed]
    return recipe.ops[-1] if recipe.perpetual else ()
