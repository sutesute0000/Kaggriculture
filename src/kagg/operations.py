"""Operations layer: placement, routes, and the headcount they require.

The unit of work is the CSV cell, not the individual operation. `recipe.ops[age]`
is one cell -- `Plant / Water`, `Water / Harvest`, `CFC / Harvest` -- and the
table means all of it on the same day. Planting without watering leaves a seed
with `consecutive_unwatered = 1`, which is a weed by morning, so half a cell is
not half the value: it is the seed money gone. An `AtomicBundle` carries a cell
so nothing downstream can take part of one.

Once the investment layer has said what goes on the free tiles, the day contains
no uncertainty at all. Every tile's recipe and age are known, so the operation
table gives its ops for today exactly; the grid gives every distance exactly; a
unit has exactly 23 turns. So this is a search over a fully determined state, not
an estimate -- and it is solved as one here.

The previous version estimated. It costed tiles at a recipe's *average* ops per
day, reserved a flat two turns for pickups regardless of what a route carried,
and then papered over the resulting error with a `spare_units` fudge of three
extra hands. Every one of those is gone.

    cost(route) = one PICKUP per distinct item the route consumes
                + walk from the shed to the first tile
                + one step between consecutive tiles
                + the exact number of ops each tile owes today

    minimise |routes|  s.t.  every tile with work is on exactly one route
                             and every route costs <= 23
"""

from dataclasses import dataclass, field, replace

from . import ops_milp

BUDGET = 22           # 24 turns less two market turns (hours 0 and 1)
SHED_TILES = [(4, 4), (5, 4), (4, 5), (5, 5)]

# Ops that consume something the acting unit must be carrying. Seeds are not
# here: PLANT takes them straight from the seed store, never through the shed.
OP_REQUIRES = {
    "FEED": "WHEAT",
    "FERTILIZE": "FERTILIZER",
}
DAYS_HORIZON = 30     # season length, for perpetual recipes


@dataclass(frozen=True)
class AtomicBundle:
    """One CSV cell on one tile. The unit the planner may accept or drop.

    Never split. `operations` is already in the table's order, which is also the
    precedence order -- WATER before HARVEST, because a harvested annual leaves
    the tile and the watering bonus would be lost; BUILD before PLACE; PLANT
    before WATER.
    """

    tile: tuple
    operations: tuple
    required_items: frozenset
    recipe: object = None
    age: int = 0
    value: float | None = None      # V_b; filled by the value layer
    deadline: bool = False          # skipping it loses the asset overnight

    @property
    def operation_count(self):
        return len(self.operations)


@dataclass
class OperationsPlan:
    """One day's operations decision, with what it could not do.

    `dropped` is the point of this type. Routes used to be silently truncated to
    the unit count, so work that no one would do simply vanished from the plan
    and could only be seen afterwards as dead tiles.
    """

    routes: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    units: int = 0            # units the plan fields
    required_units: int = 0   # units the board would need to serve everything
    status: str = "FEASIBLE"
    objective_value: float | None = None
    best_bound: float | None = None
    mip_gap: float | None = None
    solve_seconds: float | None = None
    solve_time: float | None = None
    timed_out: bool = False
    purchases: dict = field(default_factory=dict)

    @property
    def dropped_value_estimate(self):
        """Sum of V_b over dropped bundles, or None if values are not set.

        An estimate from the planning model, never "the dollars lost": the value
        function approximates market impact and future play. Realised loss is
        measured separately.
        """
        if not self.dropped:
            return 0.0
        if any(b.value is None for b in self.dropped):
            return None
        return sum(b.value for b in self.dropped)

    def counts_by_operation(self):
        out = {}
        for b in self.dropped:
            for op in b.operations:
                out[op] = out.get(op, 0) + 1
        return out


def tile_ops(tile, recipe, day):
    """The exact ops this tile owes today, in schedule order."""
    if isinstance(tile, dict) and tile.get("kind") == "WEED":
        return ["DIG"]
    if recipe is None:
        return []
    age = tile_age(tile, day)
    if age >= len(recipe.ops):
        if not recipe.perpetual:
            if isinstance(tile, dict) and tile.get("yield_units", 0) > 0:
                return ["HARVEST"]
            return ["DIG"] if isinstance(tile, dict) else []
        age = len(recipe.ops) - 1
    return [op for op in recipe.ops[age] if not _satisfied(op, tile, day)]


def carried_items(ops, recipe):
    """Items a unit must be holding to perform these ops."""
    items = set()
    for op in ops:
        if op == "PLACE" and recipe is not None:
            items.add(recipe.key)
        need = OP_REQUIRES.get(op)
        if need:
            items.add(need)
    return items


def route_cost(route):
    """Exact turns to serve a route of `AtomicBundle`s.

    One PICKUP per distinct item the route carries -- `PICKUP item n` takes n in
    a single turn, so the cost is the number of item *kinds*, not units. Seeds
    never pass through the shed and end-of-day inventories drop automatically,
    so neither costs a turn.
    """
    if not route:
        return 0
    items, ops = set(), 0
    for bundle in route:
        ops += bundle.operation_count
        items |= bundle.required_items
    tiles = [b.tile for b in route]
    # Worst-case approach: the route has to fit whichever shed corner its unit
    # spawns on, and the planner does not choose that.
    travel = shed_dist_worst(tiles[0]) + sum(dist(a, b)
                                               for a, b in zip(tiles, tiles[1:]))
    return len(items) + travel + ops


def bundle_value(bundle, tile, day, values, npv):
    """V_b: what completing this cell is worth, as one state transition.

    Never a sum of independent per-operation prices. `FEED` and `CARE` together
    earn one care bonus, not two; `Water / Fertilize` on a producing day earns
    +2 rather than +1 and +1. Prices come from the investment layer's
    `economic_value`; operations never invents one.

    `npv(recipe, age, day)` is the tile's remaining marginal value. It is the
    whole value of the cell whenever skipping it loses the asset: a crop on its
    second dry day becomes a weed by morning, an animal on its second hungry day
    walks off.
    """
    recipe = bundle.recipe
    ops = set(bundle.operations)
    if recipe is None:                       # a weed holding a tile
        return 0.0
    age = bundle.age
    remaining = npv(recipe, age, day)

    # Deadline: the cell is the only thing standing between us and losing it.
    if _at_deadline(bundle, tile):
        return remaining

    if ops & {"PLANT", "BUILD_COOP", "BUILD_PASTURE", "PLACE"}:
        # The whole project, not one day of it (requirements 3.6.1).
        #
        # Pricing a start as `npv(today) - npv(tomorrow)` reads "not executed" as
        # "started tomorrow instead". Under a rolling horizon nothing promises
        # that: tomorrow's plan is solved from scratch, and the counterfactual is
        # simply a tile left empty. Empty is worth zero -- the option value of
        # bare ground is what the investment layer already optimised when it
        # chose `x[p,t]`, and re-deriving it here would be this layer bidding on
        # another's decision variable.
        #
        # The delta form was also identically zero. Prices barely move day to
        # day, so it only became non-zero on the single day a project fell out
        # of the season; every start on every other day priced at nothing, the
        # master rightly spent no turn on them, and a plan for 214 tiles put
        # none of them in the ground.
        return remaining

    total = _survival_share(recipe, ops, age, remaining)
    if "HARVEST" in ops and isinstance(tile, dict):
        total += (tile.get("yield_units", 0)
                  * values.economic_value(recipe.product, day))
    if "COLLECT_FERTILIZER" in ops:
        total += values.economic_value("FERTILIZER", day)
    if "WATER" in ops:
        # Inside the yield window a watering adds a unit, doubled while
        # fertilised. Outside it, watering only keeps the tile alive, which the
        # deadline branch above already prices.
        bonus = _water_bonus(recipe, tile, age, day)
        total += bonus * values.economic_value(recipe.product, day)
    if "FEED" in ops:
        # One care bonus for the FEED/CARE pair, counted once.
        if "CARE" in ops:
            total += values.economic_value(recipe.product, day)
    return total


def _at_deadline(bundle, tile):
    """True when skipping this cell loses the asset by morning.

    A crop dies on its second dry day, an animal leaves on its second hungry
    one, so a counter already at one means today is the last chance.
    """
    if not isinstance(tile, dict):
        return False
    ops = set(bundle.operations)
    if "WATER" in ops and tile.get("consecutive_unwatered", 0) >= 1:
        return True
    return "FEED" in ops and tile.get("consecutive_unfed", 0) >= 1


def _survival_share(recipe, ops, age, remaining):
    """What a cell is worth purely for keeping the asset alive another day.

    A crop dies on its second dry day and an animal leaves on its second hungry
    one, so a watering or a feed buys two days of tenure. Over a tile with `life`
    days left, one such cell therefore carries `2 / life` of everything the tile
    still owes.

    Without this a watering outside the yield window prices at zero, gets dropped
    as the cheapest work on the board, and puts the tile on the brink -- where
    tomorrow it prices at the whole asset. That is the rotating-neglect failure:
    each day's cheapest choice is to defer, and the deferrals collide.
    """
    if not (ops & {"WATER", "FEED"}):
        return 0.0
    life = (DAYS_HORIZON - age) if recipe.perpetual else (len(recipe.ops) - age)
    if life <= 0:
        return 0.0
    return remaining * min(2.0, life) / life


def _bonus_ages(recipe):
    """Watering ages that add yield, derived from the table itself.

    A tile starts at one unit and every watering inside the yield window adds
    one, so the schedule's total yield is `1 + (waterings in the window)`. The
    window is therefore the last `total - 1` watering ages the recipe lists.
    Checked against the environment's own window for every annual: wheat gives
    ages 2-4, carrot 2-3, melon 6-10.

    Derived rather than tabulated because the CSV is the source of truth and a
    second copy of the crop constants would be a second thing to keep right.
    """
    waters = [k for k, cell in enumerate(recipe.ops) if "WATER" in cell]
    total = sum(recipe.yield_at.values())
    if total <= 1 or not waters:
        return frozenset()
    return frozenset(waters[-(total - 1):])


_BONUS_AGES = {}


def _water_bonus(recipe, tile, age, day):
    """Extra yield units this watering buys, 0 outside the window."""
    if recipe.kind != "crop":
        return 0.0
    ages = _BONUS_AGES.get(recipe.key)
    if ages is None:
        ages = _BONUS_AGES[recipe.key] = _bonus_ages(recipe)
    if age not in ages:
        return 0.0
    fertilised = (isinstance(tile, dict)
                  and tile.get("fertilized_until_day", -1) >= day)
    return 2.0 if fertilised else 1.0


def build_bundles(farm, roles, day, values=None, npv=None):
    """Every CSV cell owed today, one `AtomicBundle` each.

    With `values` and `npv` supplied, each bundle also carries its V_b.
    """
    out = []
    for pos, recipe in roles.items():
        tile = farm["tiles"][pos[1]][pos[0]]
        ops = tile_ops(tile, recipe, day)
        if not ops:
            continue
        bundle = AtomicBundle(
            tile=pos,
            operations=tuple(ops),
            required_items=frozenset(carried_items(ops, recipe)),
            recipe=recipe,
            age=tile_age(tile, day) if isinstance(tile, dict) else 0,
        )
        bundle = replace(bundle, deadline=_at_deadline(bundle, tile))
        if values is not None and npv is not None:
            bundle = replace(bundle,
                             value=bundle_value(bundle, tile, day, values, npv))
        out.append(bundle)
    return out


def pack(bundles, budget=BUDGET):
    """Fewest routes covering every bundle, each inside the budget.

    First-fit along a serpentine sweep: consecutive tiles are grid neighbours so
    a route's internal travel is one step per tile, which is the minimum possible
    on a grid, and first-fit on a sorted list is within a small constant of
    optimal for bin packing.
    """
    if not bundles:
        return []
    by_tile = {b.tile: b for b in bundles}
    routes, current = [], []
    for pos in serpentine(list(by_tile)):
        trial = current + [by_tile[pos]]
        if current and route_cost(trial) > budget:
            routes.append(current)
            current = [by_tile[pos]]
        else:
            current = trial
    if current:
        routes.append(current)
    return routes


def place(free_tiles, wanted):
    """Lay new recipes onto free tiles so the resulting routes stay cheap.

    Same recipes go together. Every distinct consumable a route touches costs it
    a PICKUP turn, so scattering the animals means every route pays for wheat;
    clustering them means one route does. Within that, tiles are taken in
    serpentine order so new work is contiguous with old.
    """
    if not free_tiles or not wanted:
        return {}
    order = serpentine(list(free_tiles))
    grouped = sorted(wanted, key=lambda r: (r.kind != "animal", r.key))
    return dict(zip(order, grouped))


def travel_of(route):
    """Steps to walk `route`: shed to the first tile, then tile to tile.

    Accepts a route of bundles or of bare coordinates.
    """
    if not route:
        return 0
    tiles = [b.tile if isinstance(b, AtomicBundle) else b for b in route]
    return shed_dist_worst(tiles[0]) + sum(dist(a, b)
                                             for a, b in zip(tiles, tiles[1:]))


def two_opt(route, rounds=12):
    """Shorten a route by reversing segments, standard 2-opt on an open path.

    Routes are contiguous slices of a serpentine sweep, so consecutive tiles are
    normally neighbours -- but the sweep only covers tiles that owe work TODAY,
    and the gaps between them put jumps in the order. Measured 1.5 to 2.4 steps
    per tile against the 1.0 an adjacent walk costs. Routes hold five to fifteen
    tiles, so an exhaustive 2-opt pass is microseconds.

    The first tile is held fixed. Letting 2-opt choose it minimises total travel
    but can start the route at the far end of the farm, so the unit walks before
    it works and the tiles it drops when turns run out are no longer the ones
    furthest from the shed. Freeing the first tile measured $90.3k against $94.5k.
    """
    if len(route) < 3:
        return route
    best = list(route)
    best_cost = travel_of(best)
    for _ in range(rounds):
        improved = False
        for i in range(1, len(best)):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                c = travel_of(cand)
                if c < best_cost:
                    best, best_cost = cand, c
                    improved = True
        if not improved:
            break
    return best


def route_value(route):
    return sum(b.value or 0.0 for b in route)


def columns(bundles, budget=BUDGET):
    """Candidate routes for the master (requirements 3.15, stage A).

    The pool decides how good the master's answer can be, so it is built from
    several different ideas about what a good route looks like rather than one:

    - the serpentine first-fit sweep, balanced and 2-opted, which is what the
      farm ran before and is still the best generic packing on a grid;
    - routes gathering bundles that want the same carried item, so a route pays
      one PICKUP instead of every route paying for wheat;
    - routes near the shed, which finish early and reliably;
    - routes of bundles at their deadline -- the crop on its second dry day and
      the animal on its second hungry one -- so the master can always buy
      survival on its own, without dragging a whole band along with it.

    Every column is feasible by construction: nothing over `budget` is emitted.
    """
    if not bundles:
        return []
    pool, seen = [], set()

    def add(route):
        route = [b for b in route if b]
        if not route or route_cost(route) > budget:
            return
        key = tuple(sorted(b.tile for b in route))
        if key in seen:
            return
        seen.add(key)
        pool.append(route)

    base = pack(bundles, budget)
    for route in balance(base, budget):
        add(two_opt(route))
    for route in base:
        add(two_opt(route))

    # Same-item routes: one PICKUP serves the whole run.
    by_item = {}
    for b in bundles:
        by_item.setdefault(frozenset(b.required_items), []).append(b)
    for group in by_item.values():
        for route in pack(group, budget):
            add(two_opt(route))

    # Shed-first: the closest work, which a short day can always finish.
    near = sorted(bundles, key=lambda b: (shed_dist_worst(b.tile), b.tile))
    for route in pack(near, budget):
        add(two_opt(route))

    # Deadline routes: tiles that die tomorrow if today is skipped.
    urgent = [b for b in bundles if b.deadline]
    if urgent:
        for route in pack(urgent, budget):
            add(two_opt(route))

    # Highest value first, so the master always has a cheap high-value option.
    dear = sorted(bundles, key=lambda b: -(b.value or 0.0))
    for route in pack(dear, budget):
        add(two_opt(route))
    return pool


def seed_item(key):
    """Stock key for a crop's seed.

    Wheat is a crop and a feedstuff under one name, and they are not the same
    good: one lives in the seed store at a flat $10, the other in the shed at a
    market price. Sharing a key meant every sack of feed the master budgeted for
    was ordered as seed corn -- so a flock placed on day zero starved on day one
    and had walked off by day two, the board collapsing from twenty-two tiles to
    thirteen inside three days.
    """
    return "SEED:" + key


def bundle_items(bundle):
    """{item: units} the cell consumes. Physical, not money.

    Seeds and livestock count too. They have a fixed price rather than a market
    curve, but they are still stock that is either on hand or has to be bought,
    and running them through the same netting as wheat is what stops the cash
    constraint charging twice for a seed already in the store.
    """
    out = {}
    for op in bundle.operations:
        need = OP_REQUIRES.get(op)
        if need:
            out[need] = out.get(need, 0) + 1
    # A livestock cell is `Build / Place`: one animal, counted once. Adding it
    # for the BUILD and again for the PLACE charged the cash constraint twice
    # and made ten geese out of five.
    if bundle.recipe is not None and (
            set(bundle.operations) & {"PLANT", "BUILD_COOP",
                                      "BUILD_PASTURE", "PLACE"}):
        key = (seed_item(bundle.recipe.key) if bundle.recipe.kind == "crop"
               else bundle.recipe.key)
        out[key] = out.get(key, 0) + 1
    return out


def bundle_starts(bundle):
    """{project: 1} when the cell starts a new tile, else empty."""
    if bundle.recipe is None:
        return {}
    if set(bundle.operations) & {"PLANT", "BUILD_COOP", "BUILD_PASTURE"}:
        return {bundle.recipe.key: 1}
    return {}


def fixed_price_ladder(recipe, width=100):
    """A one-segment ladder for a fixed-price item (requirements 1.2 / 1.3)."""
    return [(float(width), float(recipe.unit_cost))]


def plan(farm, roles, day, n_units=None, budget=BUDGET, values=None, npv=None,
         cash=None, starts_today=None, on_hand=None, purchase_ladders=None,
         max_hires=ops_milp.MAX_HIRES, time_limit=1.0):
    """One day's operations decision as an `OperationsPlan`.

    With a value signal and a purse this solves the master problem of
    requirements 3.7 over a pool of candidate routes: which routes to run, how
    many hands to hire, and what to buy, all at once. Work the master does not
    take is *dropped* -- named, priced and reported -- never truncated away.

    Without them (`values is None`) it falls back to the plain packing, which is
    what the fleet-sizing probe needs before a purse is known.
    """
    bundles = build_bundles(farm, roles, day, values=values, npv=npv)
    required = len(pack(bundles, budget))

    if values is None or cash is None:
        routes = pack(bundles, budget)
        if n_units is not None and n_units > len(routes):
            routes = spread(routes, n_units, budget)
        routes = [two_opt(r) for r in balance(routes, budget)]
        dropped = []
        if n_units is not None and len(routes) > n_units:
            for route in routes[n_units:]:
                dropped.extend(route)
            routes = routes[:n_units]
        return OperationsPlan(routes=routes, dropped=dropped,
                              units=n_units if n_units is not None else len(routes),
                              required_units=required,
                              status="FEASIBLE" if not dropped else "PARTIAL")

    pool = columns(bundles, budget)
    # Operations is not capped by the roster it happens to have: it decides the
    # roster. `n_units` only tells the caller how many routes to hand out.
    hire_cap = max_hires
    solution = ops_milp.optimize_operations(
        bundles, pool,
        cash=cash,
        bundle_items=bundle_items,
        bundle_starts=bundle_starts,
        starts_today=starts_today,
        on_hand=on_hand,
        purchase_ladders=purchase_ladders,
        max_hires=hire_cap,
        time_limit=time_limit,
    )
    # No fallback: an infeasible or empty master is a defect in the model, and
    # covering it with the old packing would hide how often it happens.
    return OperationsPlan(
        routes=solution.routes,
        dropped=solution.dropped,
        units=solution.units,
        required_units=required,
        status=solution.status.value,
        objective_value=solution.objective_value,
        best_bound=solution.best_bound,
        mip_gap=solution.mip_gap,
        solve_seconds=solution.solve_seconds,
        solve_time=solution.solve_time,
        timed_out=solution.timed_out,
        purchases=dict(solution.purchases),
    )


def spread(routes, n_units, budget=BUDGET):
    """Split the costliest routes until every hired unit has something to do.

    Surplus hands are already paid for, so idling them buys nothing; splitting
    shortens each remaining route and leaves slack against a tile whose ops grow
    during the day.
    """
    routes = [list(r) for r in routes if r]
    while routes and len(routes) < n_units:
        i = max(range(len(routes)), key=lambda k: route_cost(routes[k]))
        if len(routes[i]) < 2:
            break
        half = len(routes[i]) // 2
        routes.append(routes[i][half:])
        routes[i] = routes[i][:half]
    return routes


def balance(routes, budget=BUDGET, rounds=40):
    """Even the load out by handing tiles from the fullest route to the emptiest.

    First-fit fills each route to the brim and leaves the last one nearly empty,
    so some units finish at noon while others run out of turns with tiles still
    owing -- measured as thirty-odd ops undone on days where fifty turns were
    spent passing. Tiles only move between routes that are grid neighbours, so a
    handover never lengthens the receiving route by more than a step.
    """
    routes = [list(r) for r in routes if r]
    if len(routes) < 2:
        return routes
    for _ in range(rounds):
        costs = [route_cost(r) for r in routes]
        hi, lo = costs.index(max(costs)), costs.index(min(costs))
        if hi == lo or costs[hi] - costs[lo] <= 1:
            break
        moved = False
        # Take from either end of the fullest route -- those are the tiles
        # nearest another route in the serpentine order.
        for end in (-1, 0):
            bundle = routes[hi][end]
            trial = (routes[lo] + [bundle] if end == -1
                     else [bundle] + routes[lo])
            if route_cost(trial) > budget:
                continue
            if route_cost(trial) >= costs[hi]:
                continue
            routes[hi].pop(end)
            routes[lo] = trial
            moved = True
            break
        if not moved or not routes[hi]:
            break
    return [r for r in routes if r]


# ---------------------------------------------------------------------------
# Execution. The half of this layer that runs on the board rather than in the
# solver: the geometry a route is costed with, what a cell owes today, and the
# single action a unit takes on a turn.
#
# This was `executor.py`. Splitting a layer across two modules meant the cost
# model and the thing it was meant to predict lived apart, and they drifted --
# route cost measured from the nearest shed corner while units spawned on the
# furthest, and the executor quietly skipped operations the planner had costed.
# ---------------------------------------------------------------------------

def dist(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def shed_dist(pos):
    """Steps from the nearest shed-access tile."""
    return min(dist(pos, s) for s in SHED_TILES)


def shed_dist_worst(pos):
    """Steps from the furthest shed-access tile.

    Units spawn on one of the four inner corners, chosen by the environment, not
    by us -- `_spawn_hand` fills them in NWSE order by occupancy. Costing a route
    from the *nearest* corner therefore understates it for whichever unit ends up
    on the far one, by up to two turns. Measured: 63 of 326 routes in a season
    were planned at 22 turns or less and actually needed up to 24.
    """
    return max(dist(pos, s) for s in SHED_TILES)


def step_toward(pos, target):
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    if abs(dx) >= abs(dy) and dx:
        return "EAST" if dx > 0 else "WEST"
    if dy:
        return "SOUTH" if dy > 0 else "NORTH"
    return "EAST" if dx > 0 else "WEST"


def tile_age(tile, day):
    """Days since the tile started its recipe."""
    if not isinstance(tile, dict):
        return 0
    if "planted_day" in tile:
        return day - tile["planted_day"]
    if tile.get("animal") and "placed_day" in tile:
        return day - tile["placed_day"]
    return 0   # empty coop/pasture: still on the age-0 build/place step


def _satisfied(op, tile, day):
    """Has this op already been done on this tile today (or ever, for one-offs)?"""
    if op == "PLANT":
        return isinstance(tile, dict)
    if op in ("BUILD_COOP", "BUILD_PASTURE"):
        return isinstance(tile, dict)
    if op == "PLACE":
        return isinstance(tile, dict) and tile.get("animal") is not None
    if op == "WATER":
        return bool(tile.get("watered_today")) if isinstance(tile, dict) else False
    if op == "FEED":
        return bool(tile.get("fed_today")) if isinstance(tile, dict) else False
    if op == "CARE":
        return bool(tile.get("cared_today")) if isinstance(tile, dict) else False
    if op == "FERTILIZE":
        return isinstance(tile, dict) and tile.get("fertilized_until_day", -1) >= day
    if op == "COLLECT_FERTILIZER":
        return not (isinstance(tile, dict) and tile.get("fertilizer_available"))
    if op == "HARVEST":
        return not (isinstance(tile, dict) and tile.get("yield_units", 0) > 0)
    return True


def _affordable(op, recipe, inv, seeds):
    if op == "PLANT":
        return seeds.get(recipe.key, 0) > 0
    if op == "PLACE":
        return inv.get(recipe.key, 0) > 0
    need = OP_REQUIRES.get(op)
    return inv.get(need, 0) > 0 if need else True


def next_op(tile, recipe, day, inv, seeds, allow_start=True, hours_left=24):
    """The next op this tile owes, or None if the whole cell is off.

    `allow_start` gates the age-0 investment ops (PLANT / BUILD / PLACE) so the
    trading layer can hold back development the farm cannot yet pay for.

    The executor does not decide what to skip. A cell is all-or-nothing: if any
    of its ops cannot be performed -- the unit is not carrying the wheat a FEED
    needs, the seed is not in store -- the tile is left alone rather than half
    done. Feeding an animal but not collecting its fertiliser is a partial cell,
    and a `Plant / Water` split is a weed by morning.

    `hours_left` is no longer used to refuse a start: the planner sizes every
    route to fit twenty-two turns from the furthest shed corner, so a unit that
    reaches a tile has the turns its cell needs. Kept in the signature because
    callers pass it and a future gate may want it.
    """
    if isinstance(tile, dict) and tile.get("kind") == "WEED":
        return ["DIG"]
    if recipe is None:
        return None

    age = tile_age(tile, day)
    if age >= len(recipe.ops):
        if not recipe.perpetual:
            # Past its schedule: take anything left, then free the tile.
            if isinstance(tile, dict) and tile.get("yield_units", 0) > 0:
                return ["HARVEST"]
            return ["DIG"] if isinstance(tile, dict) else None
        age = len(recipe.ops) - 1

    started = isinstance(tile, dict)
    outstanding = [op for op in recipe.ops[age] if not _satisfied(op, tile, day)]
    if not outstanding:
        return None

    # All-or-nothing, decided before the first turn is spent.
    #
    # Judging affordability one operation at a time discovers the problem too
    # late: a `Build / Place` cell built the coop, then found the unit was not
    # carrying a goose and stopped -- an empty structure that owes a PLACE every
    # day thereafter. Measured at 833 half-executed cells in four seasons.
    for op in outstanding:
        if op in ("PLANT", "BUILD_COOP", "BUILD_PASTURE") \
                and not (allow_start and not started):
            return None
        if not _affordable(op, recipe, inv, seeds):
            return None

    # Turns matter for the same reason. A cell begun with fewer turns left than
    # it needs is a cell abandoned half done.
    if hours_left < len(outstanding):
        return None

    op = outstanding[0]
    return [op, recipe.key] if op in ("PLANT", "PLACE") else [op]


def daily_needs(tile, recipe, day):
    """Items a unit must carry to serve this tile today, as {item: count}."""
    need = {}
    if recipe is None:
        return need
    age = tile_age(tile, day)
    ops = recipe.ops[min(age, len(recipe.ops) - 1)]
    for op in ops:
        if _satisfied(op, tile, day):
            continue
        if op == "PLACE" and not (isinstance(tile, dict) and tile.get("animal")):
            need[recipe.key] = need.get(recipe.key, 0) + 1
        item = OP_REQUIRES.get(op)
        if item:
            need[item] = need.get(item, 0) + 1
    return need


def serpentine(tiles):
    """Order tiles so consecutive entries are grid neighbours.

    Sorting by distance-from-shed and then handing every n-th tile to a unit
    produced routes that bounced across the board -- 5.6 moves per tile against
    the ~1.0 an adjacent sweep costs. At 25 tiles the waste merely left units
    idle; at 60 it made every route 65-78 steps long inside a 24-turn day, so the
    tail of each route was never reached and those tiles dried out into weeds.

    Rows are walked outward from the shed row and alternate direction, so a row
    change costs one step and a step within a row costs one step.
    """
    if not tiles:
        return []
    rows = {}
    for x, y in tiles:
        rows.setdefault(y, []).append(x)

    # Walk outward from the shed row rather than from row 0. Rows still have to
    # stay adjacent to each other -- ordering them by raw distance from the shed
    # puts row 5 next to row 3 and doubles every transition -- so sweep the
    # upper half outward, then the lower half, and eat a single long jump where
    # the two halves meet. Starting at (0,0) instead made every route pay a long
    # approach before its first tile, which is most of what a 24-turn day has.
    upper = sorted((y for y in rows if y < 5), reverse=True)
    lower = sorted(y for y in rows if y >= 5)
    order = upper + lower if len(upper) >= len(lower) else lower + upper

    out = []
    for i, y in enumerate(order):
        # Alternate direction so the end of one row sits directly beside the
        # start of the next. Starting the first row at the shed end instead
        # measured worse ($46-49k against $54k) -- it shortens the first
        # approach but lengthens every later one.
        out.extend((x, y) for x in sorted(rows[y], reverse=bool(i % 2)))
    return out


# A unit that must carry feed, fertiliser or an animal spends turns at the shed
# collecting it before it can start. Leaving this out of the budget is what let
# routes overrun their day: a tile's ops are atomic (the schedule gives PLANT and
# WATER on the same day, and a seed left unwatered is a weed by morning), so a
# route that runs out of turns mid-tile destroys the tile rather than delaying
# it.
def visit_load(recipe):
    """Rough actions per tile per day -- drives layout and unit sizing."""
    if not recipe:
        return 1.0   # a weed: one DIG
    span = len(recipe.ops) if not recipe.perpetual else min(len(recipe.ops), 30)
    return recipe.total_actions() / max(1, span)


# ---------------------------------------------------------------------------
# The layer's entry points. Everything above is machinery; a caller needs only
# these four, and none of them touches an agent's attributes.
# ---------------------------------------------------------------------------

def open_tiles(farm):
    """Owned tiles that can hold work, nearest the shed first.

    (4, 4) is excluded: it is a shed-access tile and units spawn on it.
    """
    out = []
    for y, row in enumerate(farm["tiles"]):
        for x, tile in enumerate(row):
            if tile != "LOCKED" and (x, y) != (4, 4):
                out.append((x, y))
    out.sort(key=lambda p: (shed_dist(p), p))
    return out


def recipe_on(farm, pos, candidates):
    """Which recipe is physically running on this tile, if any."""
    from . import recipes as R
    tile = farm["tiles"][pos[1]][pos[0]]
    if not isinstance(tile, dict):
        return None
    by_key = {r.key: r for r in candidates}
    if tile.get("crop"):
        return by_key.get(tile["crop"]) or R.BY_KEY.get(tile["crop"])
    if tile.get("animal"):
        return by_key.get(tile["animal"])
    kind = tile.get("kind")
    if kind in ("COOP", "PASTURE"):
        # An empty structure is committed to whichever animal wants it.
        for r in candidates:
            if r.structure == kind:
                return r
    return None


def value_signal(obs, farm, roles, candidates, land_schedule):
    """(values, npv) for today, taken from the investment layer.

    Operations ranks work by what the investment layer says output is worth and
    never invents a price of its own (requirements 5.1).
    """
    from . import investment
    state = investment.InvestmentState(
        obs=obs, farm=farm, roles=roles, cash=farm["money"],
        candidates=tuple(candidates), land_tiles=len(open_tiles(farm)),
        land_schedule=land_schedule)
    values = investment.value_table(state)
    return values, (lambda recipe, age, day:
                    investment.marginal_npv(recipe, age, day, values))


def master_inputs(obs, farm, candidates, mix):
    """(cash, starts_today, on_hand, purchase_ladders) for the master problem.

    Seeds and livestock join wheat and fertiliser as stock: fixed price rather
    than a market curve, but netted the same way, so the cash constraint never
    charges twice for something already bought.
    """
    from . import investment, sales
    shed = obs["private"]["shed"]
    seeds = obs["private"]["seeds"]
    on_hand = {k: shed.get(k, 0) for k in investment.INPUT_ITEMS}
    for held in obs["private"]["inventories"]:
        for k, n in held.items():
            on_hand[k] = on_hand.get(k, 0) + n
    ladders = {item: sales.purchase_ladder(obs, item, max_units=120)
               for item in investment.INPUT_ITEMS}
    for recipe in candidates:
        key = (seed_item(recipe.key) if recipe.kind == "crop" else recipe.key)
        held = (seeds.get(recipe.key, 0) if recipe.kind == "crop"
                else shed.get(recipe.key, 0))
        on_hand[key] = on_hand.get(key, 0) + held
        ladders[key] = fixed_price_ladder(recipe)
    return farm["money"], dict(mix or {}), on_hand, ladders


def day_plan(obs, farm, roles, candidates, mix, *, n_units=None,
             land_schedule=None, max_hires=ops_milp.MAX_HIRES, time_limit=1.0,
             signal=None):
    """The whole operations decision for today, in one call.

    Returns the `OperationsPlan`: routes, the bundles no unit will reach, the
    headcount the master chose, and the solver's own account of how sure it is.
    """
    values, npv = signal or value_signal(
        obs, farm, roles, candidates, land_schedule or {})
    cash, starts, on_hand, ladders = master_inputs(obs, farm, candidates, mix)
    return plan(farm, roles, obs["day"], n_units, values=values, npv=npv,
                cash=cash, starts_today=starts, on_hand=on_hand,
                purchase_ladders=ladders, max_hires=max_hires,
                time_limit=time_limit)


def pickups(obs, farm, routes, roles):
    """Shed pickups per unit, allocated so units do not race for stock.

    Letting each unit ask independently made the first one hoard every animal in
    the shed and carry them past tiles that had none to place.
    """
    shed = dict(obs["private"]["shed"])
    day = obs["day"]
    out = []
    for route in routes:
        need = {}
        for pos in route:
            for item, n in daily_needs(farm["tiles"][pos[1]][pos[0]],
                                       roles.get(pos), day).items():
                need[item] = need.get(item, 0) + n
        ops = []
        for item, n in need.items():
            take = min(n, shed.get(item, 0))
            if take > 0:
                ops.append(["PICKUP", item, take])
                shed[item] -= take
        out.append(ops)
    return out


def unit_action(obs, farm, pos, route, roles, prefix, progress):
    """One unit's action this turn, and how far along its route it now is.

    Returns ``(action, progress)``. No cash gate: the investment layer already
    sized its plan to the purse, so operations simply carries it out. Re-checking
    money per tile was the investment layer leaking into this one.
    """
    invs = obs["private"]["inventories"]
    inv = invs[0] if invs else {}
    if prefix:
        if pos in SHED_TILES:
            return prefix.pop(0), progress
        return [step_toward(pos, min(SHED_TILES,
                                     key=lambda s: dist(pos, s)))], progress
    while progress < len(route):
        target = route[progress]
        if pos != target:
            return [step_toward(pos, target)], progress
        op = next_op(farm["tiles"][target[1]][target[0]], roles.get(target),
                     obs["day"], inv, obs["private"]["seeds"],
                     hours_left=24 - obs["hour"])
        if op:
            return op, progress
        progress += 1
    return ["PASS"], progress
