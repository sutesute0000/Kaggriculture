"""Recipe-agnostic farm agent: valuation -> portfolio -> layout -> execution.

Nothing in this file names a crop or an animal. What the farm grows is whatever
the valuation layer says is worth the most per action at the prices actually
observed this episode, and how a tile is tended comes straight from the verified
recipe tables. The previous agent hard-coded a goose-and-wheat farm; that was a
conclusion about one price table, not a mechanism.

Per day:
    hour 0   market only -- hires and purchases resolve after this turn, so the
             unit roster and the shed contents are both still stale
    hour 1   re-plan: target portfolio, tile roles, one route per unit
    hour 1+  sweep routes, executing whatever each tile owes today
"""

from . import investment
from . import operations
from . import operations as X    # execution helpers now live in `operations`
from . import sales, market, portfolio
from . import recipes as R

# Season shape and land prices belong to the investment layer; they are
# aliased here rather than restated so there is one definition of each.
DAYS = investment.DAYS
QUADRANT_TILES = investment.QUADRANT_TILES
LAND_PRICES = investment.LAND_PRICES
# Quadrant two on day 7, quadrant three on day 12. The fourth is never opened.
LAND_DAYS = (7, 12)
SELL_HOUR = 0        # requirements 3.12: selling makes room for the day's buying
MARKET_HOURS = 2     # requirements 1.12: hours 0-1 market, units work 2..23
MAX_ORDERS_PER_TURN = 10
SHED_CAPACITY = 100
# Free tiles we tolerate before more ground can possibly be worth buying.
# Free tiles tolerated before more ground can be worth buying. Gating this
# tightly measured far worse ($4.3k against $51.3k): the top episodes open all
# four quadrants by day 15, so land is not a late-game luxury.
LAND_SLACK = 10**6
# Quadrant unlock is on a fixed schedule rather than a valuation call: the third
# quadrant only pays back if it is opened early enough to plant, and the fourth
# never does at the headcount the wage curve allows.
LAND_SCHEDULE = investment.LAND_SCHEDULE


class FarmAgent:
    def __init__(self, max_hires=operations.ops_milp.MAX_HIRES, buy_land=True,
                 cash_reserve=400,
                 ops_seconds=1.0,
                 start_buffer=3, replan_every=1, candidates=None,
                 route_budget=23, auto_hire=True, routing_mode="fleet",
                 land_schedule=None, fleet_safety=2.5, spare_units=3,
                 land_slack=LAND_SLACK, investor="milp", solve_seconds=3.0):
        # Requirements 3.7.2: the investment layer plans against fourteen hands
        # so a normal day fits; operations hires whatever the day needs and is
        # bounded only by cash. Passing the planning figure here capped the
        # master at fifteen units and it dropped work it could have covered --
        # seven cells on one measured day, none once the cap was lifted.
        self.max_hires = max_hires
        self.ops_seconds = ops_seconds
        self.buy_land = buy_land
        self.cash_reserve = cash_reserve
        # Developing a few tiles ahead of the cash to stock them: an animal
        # bought at hour 1 with no structure waiting idles a whole day.
        self.start_buffer = start_buffer
        self.replan_every = replan_every
        # 24 turns minus the hour-0 pass; pickups come out of this too.
        self.route_budget = route_budget
        self.auto_hire = auto_hire
        self.routing_mode = routing_mode
        # Land timing is an exogenous policy, not an MILP decision.  The default
        # follows the fixed schedule used by the time-indexed model; callers can
        # pass buy_land=False (legacy API) or land_schedule={} for a known
        # one-quadrant scenario.
        if land_schedule is None:
            self.land_schedule = dict(LAND_SCHEDULE if buy_land else {})
        else:
            self.land_schedule = dict(land_schedule)
        previous_target = 0
        for policy_day, target_extra in sorted(self.land_schedule.items()):
            if isinstance(policy_day, bool) or not isinstance(policy_day, int) \
                    or policy_day < 0:
                raise ValueError("land schedule days must be non-negative integers")
            if isinstance(target_extra, bool) or not isinstance(target_extra, int) \
                    or not 0 <= target_extra <= len(LAND_PRICES):
                raise ValueError(
                    "land schedule targets must be integer extra-quadrant counts")
            if target_extra < previous_target:
                raise ValueError("land schedule targets must be non-decreasing")
            previous_target = target_extra
        # min_fleet sizes the day's maintenance exactly, but a unit's real day is
        # shorter than the model thinks -- the hour-0 pass, shed pickups, and
        # re-walking a tile whose ops changed all come out of the same 24 turns.
        # Extra hands also parallelise development, which compounds.
        self.fleet_safety = fleet_safety
        # Slack hands against estimate error. min_fleet prices a perfect day;
        # a rebuilt route, a tile whose ops changed, or produce that needs a
        # second trip all cost turns it does not model.
        self.spare_units = spare_units
        self.land_slack = land_slack
        self.land_days = tuple(sorted(self.land_schedule))
        self.investor = investor
        # Days whose investment solve hit the clock instead of proving optimality.
        self._unproven_days = []
        # Cleared for the rest of the episode if the solver cannot be imported.
        self.solve_seconds = solve_seconds
        self.candidates = candidates or portfolio.DEFAULT_CANDIDATES
        self._by_key = {r.key: r for r in self.candidates}
        # Season-long, so NOT in _reset(): that runs every morning and would
        # wipe the record of what the day before could not do.
        self._dropped_log = {}
        self._plan_mismatch = []
        self._master_plan = None
        self._ops_plan_day = None
        self._values_day = None
        self._values = None
        self._npv = None
        self._reset()

    def _reset(self):
        self._day = None
        self._n_units = 0
        self._roles = {}
        self._routes = []
        self._ops_plan = None
        self._progress = []
        self._prefix = []
        self._mix = {}
        self._starts_left = 0
        self._dropped = []
        self._pending = []
        self._free_tiles = 0
        self._absorbable = 0
        self._needed = 1
        self._fleet = 1
        self._investment_plan_day = None
        self._investment_plan = None
        self._investment_mix = None

    # ------------------------------------------------------------------ layout
    def _open_tiles(self, farm):
        return operations.open_tiles(farm)

    def _recipe_on(self, farm, pos):
        return operations.recipe_on(farm, pos, self.candidates)

    def _value_signal(self, obs, farm, roles):
        """Cached per day: the table is the same all day and rebuilding it per
        turn was the most expensive thing this agent did."""
        if self._values_day != obs["day"] or self._values is None:
            self._values, self._npv = operations.value_signal(
                obs, farm, roles, self.candidates, self.land_schedule)
            self._values_day = obs["day"]
        return self._values, self._npv

    def _day_plan(self, obs, farm, roles, n_units):
        """The day's operations decision, solved once and reused.

        Solving again once the hands have arrived re-decides a roster already
        bought, and the second answer then has to be cut down to the units that
        actually exist -- which is how whole routes went missing without ever
        appearing in `dropped`. One solve, at hour 0, is the decision.
        """
        if self._ops_plan_day == obs["day"] and self._ops_plan is not None:
            return self._ops_plan
        plan = operations.day_plan(
            obs, farm, roles, self.candidates, self._mix, n_units=n_units,
            land_schedule=self.land_schedule, max_hires=self.max_hires,
            time_limit=self.ops_seconds,
            signal=self._value_signal(obs, farm, roles))
        self._ops_plan_day = obs["day"]
        self._ops_plan = plan
        self._dropped_log[obs["day"]] = plan
        return plan

    def _cut_routes(self, obs, farm, roles, n_units):
        """Tile sequences per unit, from the one plan this day has.

        Routes are never cut to fit the roster. If fewer hands turned up than the
        master hired for -- ten market orders clear a turn, so a big batch can
        straddle two -- the surplus routes go unwalked and that is a
        PLAN_EXECUTION_MISMATCH, not a quiet truncation.
        """
        plan = self._day_plan(obs, farm, roles, n_units)
        self._fleet = plan.units
        routes = [[b.tile for b in route] for route in plan.routes]
        if n_units is None:
            return routes
        if len(routes) > n_units:
            self._plan_mismatch.append((obs["day"], len(routes), n_units))
        routes += [[] for _ in range(max(0, n_units - len(routes)))]
        return routes[:n_units]

    def _routes_needed(self, obs, farm):
        """Units to field today: what the master hired for."""
        roles, _ = self._assign(obs, farm, None)
        plan = self._day_plan(obs, farm, roles, None)
        self._master_plan = plan
        self._fleet = max(1, plan.units)
        return self._fleet

    def _prefixes(self, obs, farm, routes, roles):
        return operations.pickups(obs, farm, routes, roles)

    def _unit_action(self, obs, farm, i, pos):
        route = self._routes[i] if i < len(self._routes) else []
        prefix = self._prefix[i] if i < len(self._prefix) else []
        held = obs["private"]["inventories"]
        view = dict(obs)
        view["private"] = dict(obs["private"])
        view["private"]["inventories"] = [held[i]] if i < len(held) else [{}]
        action, self._progress[i] = operations.unit_action(
            view, farm, pos, route, self._roles, prefix, self._progress[i])
        return action

    def _assign(self, obs, farm, n_units, plan_units=None):
        """Tile -> recipe, then one route per unit.

        Standing crops keep their tile; the target mix only ever fills vacancies,
        so re-planning never orphans something already growing.
        """
        tiles = self._open_tiles(farm)
        roles, free, weeds = {}, [], []
        for pos in tiles:
            tile = farm["tiles"][pos[1]][pos[0]]
            if isinstance(tile, dict) and tile.get("kind") == "WEED":
                # Weeds need a route slot or they are never dug. Leaving them out
                # of `roles` made them invisible to routing, so a tile that dried
                # out once was lost for the rest of the season -- the farm decayed
                # to sixteen weeds and four empty pastures once a second quadrant
                # spread the watering too thin.
                weeds.append(pos)
                continue
            r = self._recipe_on(farm, pos)
            if r is not None:
                roles[pos] = r
            else:
                free.append(pos)

        remaining = max(1, DAYS - obs["day"])
        # MILP liquidity starts from cash that exists now. Treating every shed
        # item as immediately sellable counted reserved feed as both an input and
        # as cash, authorising starts procurement could not pay for. The greedy
        # contract keeps its historical expected-cash definition.
        cash = (farm["money"] if self.investor == "milp"
                else portfolio.expected_cash(obs, farm))
        # Weeds enter as a role of None: they hold their tile today and are
        # routed for DIG, so the layer sees the tile occupied now and free
        # afterwards. `land_tiles` is every tile the farm owns, occupied or not
        # -- occupancy is subtracted once, inside the model.
        standing = dict(roles)
        for pos in weeds:
            standing.setdefault(pos, None)
        state = investment.InvestmentState(
            obs=obs, farm=farm, roles=standing, cash=cash,
            candidates=tuple(self.candidates), land_tiles=len(tiles),
            land_schedule=self.land_schedule,
            solve_seconds=self.solve_seconds)
        mix = self._invest(state, remaining)
        self._mix = mix
        self._free_tiles = len(free)

        wanted = []
        for key, n in mix.items():
            wanted.extend([self._by_key.get(key) or R.BY_KEY[key]] * n)
        roles.update(operations.place(free, wanted))

        for pos in weeds:
            roles.setdefault(pos, None)
        routes = self._cut_routes(obs, farm, roles, n_units)
        return roles, routes

    def _invest(self, state, remaining):
        """One investment decision per day, cached for the rest of it.

        Hour 0/1 market actions change the roster, the shed and sometimes the
        land, so routes are rebuilt during the day. The investment decision must
        not be: supplies bought against one plan cannot safely execute a
        different one at hour 2.
        """
        day = state.today
        if self._investment_plan_day == day and self._investment_mix is not None:
            return dict(self._investment_mix)

        if self.investor == "milp":
            mix, plan = investment.plan_today(state)
            self._investment_plan = plan
            if plan is not None and not plan.proven_optimal:
                self._unproven_days.append(day)
        else:
            mix = investment.plan_today_greedy(state, investment.pipeline(state))

        self._investment_plan_day = day
        self._investment_mix = dict(mix)
        return dict(mix)

    def _standing(self, farm, roles, day, horizon):
        """What the farm already in the ground contributes, as (pipeline, labour, feed).

        `pipeline` is produce still to come from tiles already planted. Without
        it the allocator re-discovers the same crop every morning, because the
        marginal revenue curve starts at an untouched market no matter how much
        is already growing toward it.
        """
        pipeline, load, feed = {}, 0.0, 0
        for pos, r in roles.items():
            if r is None:
                continue
            tile = farm["tiles"][pos[1]][pos[0]]
            age = X.tile_age(tile, day)
            future = sum(r.units(k) for k in range(age + 1, age + horizon))
            if future:
                pipeline[r.product] = pipeline.get(r.product, 0) + future
            load += X.visit_load(r)
            feed += 1 if r.feeds else 0
        return pipeline, load, feed

    def _orders(self, obs, farm, roles):
        day, hour = obs["day"], obs["hour"]
        shed = obs["private"]["shed"]
        seeds = obs["private"]["seeds"]
        money = farm["money"]
        orders = []

        # Requirements 3.12. Order within the day is load-bearing:
        #
        #   hour 0  land, then SELL, then whatever hiring slots are left
        #   hour 1  supplies, then the rest of the hiring
        #   hour 2+ units walk their routes
        #
        # Selling has to precede buying. The shed holds a hundred and refuses
        # anything over, so a farm still carrying yesterday's harvest cannot buy
        # today's feed: measured on seed 0, day 17 ordered thirty-three wheat
        # into a shed at 100/100, received none, and sent twenty-six geese out
        # unfed -- while the sale that would have made room ran an hour later.
        if hour == 0:
            owned = len(farm["unlocked_quadrants"]) - 1
            due = max(
                (target for policy_day, target in self.land_schedule.items()
                 if day >= policy_day), default=0)
            land_commitment = 0
            while owned < due \
                    and money - land_commitment >= LAND_PRICES[owned]:
                orders.append(["BUY_LAND"])
                land_commitment += LAND_PRICES[owned]
                owned += 1

        # Sales. Two jobs, and they want different turns.
        #
        # Making room comes first: hour 1 buys the day's feed and a shed at
        # 100/100 refuses it, so hour 0 sells the biggest stacks until there is
        # space for what the master intends to buy. Realising the rest is not
        # urgent and would crowd out the hiring, which also has to be placed
        # before the units set off -- so the remainder goes at hour 2, where the
        # order book is empty.
        if hour in (SELL_HOUR, 2):
            reserve_days = 1 if self.investor == "milp" else 2
            reserved = self._input_reserve(roles, reserve_days)
            plan = self._ops_plan
            wanted = sum((plan.purchases if plan else {}).values())
            room = SHED_CAPACITY - sum(shed.values())
            sellable = []
            for item, qty in sorted(shed.items(), key=lambda kv: -kv[1]):
                if qty <= 0 or item in R.ANIMAL_SPECS:
                    continue
                spare = qty - reserved.get(item, 0)
                if spare > 0 and market.price(
                        item, obs["market"]["inventory"].get(
                            item, market.MARKET_I0)) > 1:
                    sellable.append(["SELL", item, spare])
            if hour == SELL_HOUR:
                for order in sellable:
                    if room >= wanted:
                        break
                    orders.append(order)
                    room += order[2]
            else:
                orders.extend(sellable)

        if hour == 1:
            orders.extend(self._supply_orders(obs, farm, roles))

        # Hiring straddles both market turns: ten orders clear per turn and a
        # busy day wants fourteen hands on top of the land, the sales that make
        # room, and the supplies.
        if hour in (0, 1):
            want = min(self.max_hires, max(1, self._fleet - 1))
            room = MAX_ORDERS_PER_TURN - len(orders)
            for _ in range(min(room, max(0, want - farm["hires_today"]))):
                orders.append(["HIRE"])

        return orders[:MAX_ORDERS_PER_TURN]

    def _supply_orders(self, obs, farm, roles, reserved_cash=0):
        """Exactly what the master decided to buy -- nothing else.

        This used to compute its own shopping list from the day's mix and the
        shed. That made two decisions about one purse: the master satisfied (C5)
        against the money on hand at hour 0, procurement then spent it, and the
        hires the master had budgeted for were refused for want of cash. Days
        that planned fourteen hands fielded six.

        (C7) already sizes every purchase to the routes the master adopted, and
        (C5) already checked the total against the purse, so the list is simply
        read off the solution.
        """
        plan = self._ops_plan
        if plan is None or not plan.purchases:
            return []
        out = []
        for item, quantity in sorted(plan.purchases.items()):
            if quantity <= 0:
                continue
            if item.startswith("SEED:"):
                out.append(["BUY_SEED", item[5:], int(quantity)])
            elif item in self._by_key and self._by_key[item].kind == "animal":
                out.append(["BUY_ANIMAL", item, int(quantity)])
            else:
                out.append(["BUY_PRODUCT", item, int(quantity)])
        return out

    def _input_reserve(self, roles, days=2):
        """Consumables tomorrow's operations will need."""
        out = {}
        for r in roles.values():
            if r is None:
                continue
            if r.feeds:
                out["WHEAT"] = out.get("WHEAT", 0) + days
            if r.fertilizer_used():
                out["FERTILIZER"] = out.get("FERTILIZER", 0) + 1
        return out

    def _empty_structures(self, farm, roles):
        out = {}
        for pos, r in roles.items():
            if r is None or r.kind != "animal":
                continue
            tile = farm["tiles"][pos[1]][pos[0]]
            if isinstance(tile, dict) and tile.get("kind") == r.structure \
                    and not tile.get("animal"):
                out[r.key] = out.get(r.key, 0) + 1
        return out

    # --------------------------------------------------------------- execution
    def __call__(self, obs, config=None):
        farm = obs["farms"][obs["player"]]
        day, hour = obs["day"], obs["hour"]
        units = [tuple(farm["farmer"])] + [tuple(h) for h in farm["hands"]]

        if hour <= MARKET_HOURS - 1:
            # Two market turns before any work, per requirements 1.12 and 3.12.
            # Ten orders clear per turn, so a day has twenty slots; see the
            # known-problem note in docs/REQUIREMENTS.md 3.12 -- a late-season day
            # wants roughly twenty-five and the overflow is silently cut.
            # Reset BEFORE sizing the fleet: _reset() clears _fleet, and doing it
            # afterwards wiped the number the hiring order depends on, so demand
            # -driven staffing silently hired a single hand every day no matter
            # how much work the board had.
            if hour == 0:
                self._reset()
            roles, _ = self._assign(obs, farm, max(1, self._n_units or 1),
                                    plan_units=self.max_hires + 1)
            self._routes_needed(obs, farm)   # sets self._fleet
            return {"farmer": ["PASS"], "hands": [["PASS"]] * (len(units) - 1),
                    "market": self._orders(obs, farm, roles)}

        if self._day != day or self._n_units != len(units):
            fresh = self._day != day
            self._day, self._n_units = day, len(units)
            self._roles, self._routes = self._assign(obs, farm, len(units),
                                                    plan_units=self.max_hires + 1)
            # A hand arriving mid-morning must not restart the units already
            # walking: their progress is where they are, and resetting it sends
            # them back over tiles whose work is done, one wasted turn a tile.
            previous = [] if fresh else list(self._progress)
            self._progress = [(previous[i] if i < len(previous) else 0)
                              for i in range(len(units))]
            prefixes = self._prefixes(obs, farm, self._routes, self._roles)
            self._prefix = [(self._prefix[i] if not fresh and i < len(self._prefix)
                             else prefixes[i]) for i in range(len(units))]

        orders = self._orders(obs, farm, self._roles)
        acts = [self._unit_action(obs, farm, i, pos) for i, pos in enumerate(units)]
        return {"farmer": acts[0], "hands": acts[1:], "market": orders}

    def _start_budget(self, obs, farm, roles):
        """Cash the farm may commit to new tiles today.

        Counted in money, not tile count. Budgeting by "cheapest animal" let the
        agent open sixteen melon tiles at $80 a seed on day two, which emptied the
        bank ten days before the first melon was harvestable; the animals it had
        already bought then starved for want of feed money.

        Operating costs come off the top: feed and fertilizer for the standing
        farm have to be affordable every day between now and the next harvest, and
        missing them loses the asset outright rather than merely delaying it.
        """
        reserve = self._input_reserve(roles)
        inv = obs["market"]["inventory"]
        operating = sum(
            n * market.price(item, inv.get(item, market.MARKET_I0))
            for item, n in reserve.items()
        )
        return max(0.0, farm["money"] - self.cash_reserve - operating)


def _payback_days(recipe):
    """Days before a fresh tile of this recipe has produced anything."""
    for k in range(len(recipe.ops)):
        if recipe.units(k):
            return k + 1
    return len(recipe.ops)


_default = FarmAgent()


def agent(obs):
    return _default(obs)
