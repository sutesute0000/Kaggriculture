"""Kaggriculture -- 投資 / オペレーション / 販売 の3層エージェント。

このファイルが唯一のソースであり、そのまま提出物でもある。Kaggle はこれを読み込んで
毎ターン `agent(obs)` を呼ぶ。`agent` は最後に定義された callable でなければならず、
ローダーは import ではなく exec するので `__file__` は存在しない。

    操作表 → 市場 → 販売層 → 投資層 → オペレーション層 → エージェント

の順に並ぶ。層の境界は決定権で引かれていて、各層は他層の決定変数を直接最適化せず、
明示された状態・価格シグナル・数量要求だけを受け渡す。仕様は docs/REQUIREMENTS.md、
その11節の INV-1〜12 が実装全体の不変条件。

一つのファイルに畳んであるのは、提出単位がそうだからというだけではない。層を別々の
モジュールに置いていたとき、コストを見積もる側と実際に動く側が離れて食い違った --
ルートコストは倉庫の最寄り角から測られ、ユニットは最遠角にスポーンしていた。同じ
ファイルに並べば、その手の乖離は目で追える距離にある。

`PLANNING_HIRES` と `OPERATIONS_HIRES` が別名なのは意図的で、投資層は14人で回る量
しか計画せず、オペ層はその日のタスクを終えるのに必要なだけ雇う（要件 3.7.2）。
"""

import math
import re
import time
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Iterable, Iterator, Mapping

import pulp


# ----------------------------------------------------------------------------
# 操作表 — CSV から起こしたレシピ。全層の一次資料
# ----------------------------------------------------------------------------

# Ops that act on the tile the unit is standing on.
CFC = ["COLLECT_FERTILIZER", "FEED", "CARE"]


@dataclass
class Recipe:
    name: str            # human label
    key: str             # env key: WHEAT / GOOSE / ...
    kind: str            # "crop" | "animal"
    product: str         # what it sells as
    unit_cost: int       # seed cost or animal cost
    ops: list            # ops[k] = list of tile ops to run on day k
    perpetual: bool = False   # animal: ops repeat past the listed horizon
    structure: str = ""       # COOP / PASTURE for animals
    feeds: bool = False       # consumes 1 WHEAT/day via FEED
    notes: str = ""
    yield_at: dict = field(default_factory=dict)   # age -> units harvested

    def actions(self, k: int) -> int:
        """Tile actions required on day k after start (excludes PICKUP/travel)."""
        if k < len(self.ops):
            return len(self.ops[k])
        return len(self.ops[-1]) if self.perpetual else 0

    def units(self, k: int) -> int:
        """Units of `product` harvested on day k after start."""
        if k < len(self.ops) or not self.perpetual:
            return self.yield_at.get(k, 0)
        # Animals settle into a fixed cycle; replay it past the built horizon.
        cycle = self.steady_cycle()
        if not cycle:
            return 0
        period, per_period = cycle
        anchor = max(self.yield_at)
        return per_period if (k - anchor) % period == 0 else 0

    def steady_cycle(self):
        """(period, units per harvest) once the animal reaches steady state."""
        if not self.perpetual or len(self.yield_at) < 3:
            return None
        days = sorted(self.yield_at)[-3:]
        gaps = {days[1] - days[0], days[2] - days[1]}
        vals = {self.yield_at[d] for d in days[-2:]}
        if len(gaps) != 1 or len(vals) != 1:
            return None
        return gaps.pop(), vals.pop()

    def occupancy(self) -> int:
        """Days the tile is occupied. -1 for perpetual (a decision variable)."""
        return -1 if self.perpetual else len(self.ops)

    def total_actions(self) -> int:
        return sum(len(o) for o in self.ops)

    def fertilizer_used(self) -> int:
        return sum(o.count("FERTILIZE") for o in self.ops)


def _crop(name, key, product, cost, ops, yields, notes=""):
    return Recipe(name, key, "crop", product, cost, ops, notes=notes, yield_at=yields)


WHEAT = _crop(
    "小麦", "WHEAT", "WHEAT", 10,
    [
        ["PLANT", "WATER"],   # age0  seed starts consecutive_unwatered=1 -> must water
        [],                   # age1  skip: consecutive_unwatered goes to 1, survives
        ["WATER"],            # age2  bonus window opens (ceil(4/2)=2) -> +1
        ["WATER"],            # age3  +1
        ["WATER", "HARVEST"],  # age4  +1 -> base1+3 = 4, harvest same day
    ],
    {4: 4},
    notes="No fertilizer: +1 action + $100 buys only +2 wheat ($50). Net -$50.",
)


CARROT = _crop(
    "人参", "CARROT", "CARROT", 20,
    [
        ["PLANT", "WATER"],   # age0
        [],                   # age1
        ["WATER"],            # age2  window opens (ceil(3/2)=2)
        ["WATER", "HARVEST"],  # age3  base1+2 = 3
    ],
    {3: 3},
    notes="No fertilizer: +1 action + $100 buys only +1 carrot ($35).",
)


MELON = _crop(
    "メロン", "MELON", "MELON", 80,
    [
        ["PLANT", "WATER"],   # age0
        [],                   # age1
        ["WATER"],            # age2  survival only
        [],                   # age3
        ["WATER"],            # age4  survival only
        [],                   # age5
        ["WATER"],            # age6  window opens (ceil(12/2)=6) -> +1
        ["WATER"],            # age7  +1
        ["WATER"],            # age8  +1
        ["WATER"],            # age9  +1
        ["WATER", "HARVEST"],  # age10 +1 -> base1+5 = 6 (cap). first_yield_day=10
    ],
    {10: 6},
    notes="Fertilizer hits the cap sooner but first_yield_day=10 blocks harvest "
          "anyway, so it only burns $100. Skip it.",
)


TOMATO = _crop(
    "トマト", "TOMATO", "TOMATO", 50,
    [
        ["PLANT", "WATER"],          # age0
        [],                          # age1
        ["WATER"],                   # age2
        [],                          # age3
        ["WATER"],                   # age4
        [],                          # age5
        ["WATER"],                   # age6
        ["WATER", "FERTILIZE"],      # age7  fert covers 7,8,9 -> productions 1,2,3
        ["WATER"],                   # age8
        ["WATER", "HARVEST"],        # age9  cap is 4: drain before it overflows
        ["WATER", "FERTILIZE"],      # age10 fert covers 10 -> production 4
        ["HARVEST"],                 # age11 collect the last 4
    ],
    {9: 4, 11: 4},
    notes="Productions land at end of ages 7,8,9,10 (=1 day before they show). "
          "2 harvests suffice because yield_units caps at 4.",
)


STRAWBERRY = _crop(
    "苺", "STRAWBERRY", "STRAWBERRY", 100,
    [
        ["PLANT", "WATER"],          # age0
        [],                          # age1
        ["WATER"],                   # age2
        [],                          # age3
        ["WATER"],                   # age4
        [],                          # age5
        ["WATER"],                   # age6
        [],                          # age7
        ["WATER"],                   # age8
        ["WATER", "FERTILIZE"],      # age9  production 1 lands here; fert covers 9,10,11
        [],                          # age10
        ["WATER"],                   # age11 production 2 lands here (still fertilized)
        ["HARVEST"],                 # age12 collect 4
        ["WATER", "FERTILIZE"],      # age13 production 3; fert covers 13,14,15
        [],                          # age14
        ["WATER"],                   # age15 production 4 (still fertilized)
        ["HARVEST"],                 # age16 collect 4
    ],
    {12: 4, 16: 4},
    notes="Productions are 2 days apart, so one 3-day fertilizer window covers "
          "two of them. 2 applications double all 4 productions.",
)


ANIMAL_SPECS = {
    # key: (structure, cost, product, first_yield_day, interval, max_held)
    "GOOSE": ("COOP", 300, "EGG", 4, 1, 4),
    "COW": ("PASTURE", 400, "MILK", 8, 2, 6),
    "SHEEP": ("PASTURE", 500, "WOOL", 6, 3, 6),
}


def _animal_ops(structure, first_yield_day, interval, max_held,
                care=True, collect_fert=True, horizon=31):
    """Build the per-age op list for an animal, choosing harvest days greedily.

    This mirrors _daily_refresh_animals exactly: at the end of day d a
    production lands when (d + 1 - first_yield_day) % interval == 0; the banked
    care bonus is consumed by that production BEFORE the current day's care is
    added; yield_units saturates at max_held.

    We harvest on the morning of day d only when leaving the produce another
    day would push yield_units past max_held and lose units. That is the
    minimum number of HARVEST actions that still captures every unit.
    """
    build = "BUILD_COOP" if structure == "COOP" else "BUILD_PASTURE"
    base_day = ["FEED"]
    if collect_fert:
        base_day = ["COLLECT_FERTILIZER"] + base_day
    if care:
        base_day = base_day + ["CARE"]

    ops = [[build, "PLACE"]]
    yields = {}
    yield_units, pending = 0, 0

    def production_lands(day):
        k = day + 1 - first_yield_day
        return k >= 0 and k % interval == 0

    for age in range(1, horizon):
        day_ops = list(base_day)

        # Would this day's production overflow the cap? If so, harvest first.
        incoming = (1 + pending) if production_lands(age) else 0
        if yield_units > 0 and yield_units + incoming > max_held:
            day_ops.append("HARVEST")
            yields[age] = yield_units
            yield_units = 0

        # End-of-day refresh, in env order.
        if production_lands(age):
            yield_units = min(max_held, yield_units + 1 + pending)
            pending = 0
        if care:
            pending += 1

        ops.append(day_ops)

    # Whatever is still standing on the tile gets one final harvest.
    if yield_units > 0:
        ops[-1] = ops[-1] + ["HARVEST"]
        yields[horizon - 1] = yield_units
    return ops, yields


def animal(key, care=True, collect_fert=True):
    """Build one animal recipe variant."""
    structure, cost, product, fyd, interval, max_held = ANIMAL_SPECS[key]
    label = {"GOOSE": "ガチョウ", "COW": "牛", "SHEEP": "羊"}[key]
    tag = ("+care" if care else "-care") + ("+fert" if collect_fert else "-fert")
    ops, yields = _animal_ops(structure, fyd, interval, max_held, care, collect_fert)
    return Recipe(
        f"{label}{tag}", key, "animal", product, cost, ops,
        perpetual=True, structure=structure, feeds=True,
        notes=f"care={care} collect_fertilizer={collect_fert}",
        yield_at=yields,
    )


# The four care/fertilizer variants are genuine strategic choices, not settings:
# CARE costs 1 action/day to roughly double output, COLLECT_FERTILIZER costs
# 1 action/day for a product whose market is a finite ~$25k pool. Let the LP pick.
GOOSE = animal("GOOSE")


COW = animal("COW")


SHEEP = animal("SHEEP")


ANIMAL_VARIANTS = [
    animal(k, care=c, collect_fert=f)
    for k in ANIMAL_SPECS
    for c in (True, False)
    for f in (True, False)
]


ALL = [WHEAT, CARROT, MELON, TOMATO, STRAWBERRY] + ANIMAL_VARIANTS


BY_KEY = {r.key: r for r in ALL}


CROPS = [r for r in ALL if r.kind == "crop"]


ANIMALS = [r for r in ALL if r.kind == "animal"]


# ----------------------------------------------------------------------------
# 市場価格モデル — 環境と完全一致を検証済み
# ----------------------------------------------------------------------------

MARKET_I0 = 10_000


MARKET_PARAMS = {
    "WHEAT":      {"base":  25, "I0": MARKET_I0, "T": 400, "below_func": "sqrt",   "below_target": 0.80, "above_func": "log",    "above_target": 0.20},
    "CARROT":     {"base":  35, "I0": MARKET_I0, "T": 450, "below_func": "hinge",  "below_target": 1.00, "above_func": "sqrt",   "above_target": 0.70},
    "TOMATO":     {"base":  60, "I0": MARKET_I0, "T": 200, "below_func": "hinge",  "below_target": 0.40, "above_func": "sqrt",   "above_target": 0.60},
    "STRAWBERRY": {"base": 120, "I0": MARKET_I0, "T": 100, "below_func": "sqrt",   "below_target": 0.70, "above_func": "linear", "above_target": 1.60},
    "MELON":      {"base": 250, "I0": MARKET_I0, "T": 300, "below_func": "log",    "below_target": 0.20, "above_func": "sq",     "above_target": 3.60},
    "EGG":        {"base":  50, "I0": MARKET_I0, "T": 332, "below_func": "hinge",  "below_target": 0.40, "above_func": "log",    "above_target": 0.20},
    "MILK":       {"base": 160, "I0": MARKET_I0, "T": 122, "below_func": "sqrt",   "below_target": 0.60, "above_func": "linear", "above_target": 1.60},
    "WOOL":       {"base": 200, "I0": MARKET_I0, "T": 105, "below_func": "log",    "below_target": 0.20, "above_func": "sq",     "above_target": 3.20},
    "FERTILIZER": {"base": 100, "I0": MARKET_I0, "T": 200, "below_func": "linear", "below_target": 0.40, "above_func": "linear", "above_target": 0.40},
}


PRODUCTS = list(MARKET_PARAMS)


HINGE_GAIN = 8.0


def _shape(func, x, T=None):
    x = max(0.0, x)
    if func == "linear":
        return x
    if func == "sq":
        return x * x
    if func == "sqrt":
        return math.sqrt(x)
    if func == "log":
        return math.log(1.0 + x)
    if func == "log10":
        return math.log10(1.0 + x)
    if func == "hinge":
        if not T or T <= 0:
            return x
        u = x / T
        return u + HINGE_GAIN * max(0.0, u - 1.0) ** 2
    return x


def market_price(item, inventory):
    """Per-unit sale price at a given market inventory. Mirrors market_price()."""
    p = MARKET_PARAMS[item]
    base, I0, T = p["base"], p["I0"], p["T"]
    if inventory < I0:
        amp = p["below_target"] * base / _shape(p["below_func"], T, T)
        v = base + amp * _shape(p["below_func"], I0 - inventory, T)
    elif inventory > I0:
        amp = p["above_target"] * base / _shape(p["above_func"], T, T)
        v = base - amp * _shape(p["above_func"], inventory - I0, T)
    else:
        v = float(base)
    return max(1.0, float(round(v)))


def cumulative_revenue(item, units, start_inventory=MARKET_I0):
    """Revenue from selling `units` one at a time, quoted at pre-sell inventory.

    Matches the env: a sale at the $1 floor does not add to market inventory.
    """
    total, inv = 0.0, start_inventory
    for _ in range(int(units)):
        pr = market_price(item, inv)
        total += pr
        if pr > 1:
            inv += 1
    return total


def cumulative_cost(item, units, start_inventory=MARKET_I0):
    """Cost of buying `units` via BUY_PRODUCT (WHEAT / FERTILIZER only).

    The env quotes at POST-buy inventory, so a buy immediately followed by a
    sell against an unchanged market nets exactly zero.
    """
    total, inv = 0.0, start_inventory
    for _ in range(int(units)):
        inv -= 1
        total += market_price(item, inv)
    return total


def revenue_segments(item, n_segments=12, max_units=None, start_inventory=MARKET_I0):
    """Concave PWL approximation of cumulative_revenue as (width, slope) pairs.

    Slopes are strictly decreasing, so in a maximisation LP the solver fills the
    high-slope segments first without needing SOS2 or binaries:

        S = sum_j sigma_j,  0 <= sigma_j <= width_j,  revenue = sum_j slope_j * sigma_j

    `max_units` defaults to the point where the price bottoms out (either the $1
    floor, or -- for the log-shaped curves that never reach it -- a generous cap).
    """
    if max_units is None:
        max_units = _saturation_point(item, start_inventory)
    max_units = max(1, int(max_units))

    edges = [round(max_units * (i / n_segments) ** 1.6) for i in range(n_segments + 1)]
    edges = sorted(set(edges))
    if edges[-1] != max_units:
        edges.append(max_units)

    segments, prev_rev = [], 0.0
    for lo, hi in zip(edges, edges[1:]):
        if hi <= lo:
            continue
        rev = cumulative_revenue(item, hi, start_inventory)
        segments.append((hi - lo, (rev - prev_rev) / (hi - lo)))
        prev_rev = rev

    # Enforce strict concavity; tiny rounding wobbles would let the LP cheat.
    for i in range(1, len(segments)):
        if segments[i][1] > segments[i - 1][1]:
            segments[i] = (segments[i][0], segments[i - 1][1])
    return segments


def _saturation_point(item, start_inventory=MARKET_I0, cap=3000):
    """Units sellable before the price stops being worth chasing."""
    inv = start_inventory
    for n in range(cap):
        pr = market_price(item, inv)
        if pr <= 1:
            return max(1, n)
        inv += 1
    return cap


def summary_table():
    """Diagnostic: how much of each product the market can absorb."""
    rows = []
    for item in PRODUCTS:
        base = MARKET_PARAMS[item]["base"]
        inv, x90, x50, x1 = MARKET_I0, None, None, None
        for x in range(0, 20001):
            pr = market_price(item, inv)
            if x90 is None and pr < 0.9 * base:
                x90 = x
            if x50 is None and pr < 0.5 * base:
                x50 = x
            if pr <= 1:
                x1 = x
                break
            inv += 1
        rows.append({
            "item": item, "base": base, "x90": x90, "x50": x50, "x1": x1,
            "sat": _saturation_point(item),
            "rev_at_sat": cumulative_revenue(item, _saturation_point(item)),
        })
    return rows


# ----------------------------------------------------------------------------
# greedy 投資家のための評価（ベンチマーク専用）
# ----------------------------------------------------------------------------

@dataclass
class Valuation:
    recipe: object
    units: float          # product units harvested within the horizon
    revenue: float        # marginal revenue for those units at current prices
    cost: float           # seed / animal / fertilizer outlay, all cycles
    actions: int          # tile actions required within the horizon
    tile_days: int        # how long the tile is tied up
    feed: int             # wheat consumed (animals)
    cycles: int = 1       # replantings that fit in the horizon
    upfront: float = 0.0  # cash needed to start the FIRST cycle only

    @property
    def profit(self):
        return self.revenue - self.cost

    @property
    def per_action(self):
        return self.profit / self.actions if self.actions else 0.0

    @property
    def per_tile_day(self):
        return self.profit / self.tile_days if self.tile_days else 0.0


def _fertilizer_price(obs):
    inv = obs["market"]["inventory"].get("FERTILIZER", MARKET_I0)
    return market_price("FERTILIZER", inv)


def evaluate(recipe, obs, remaining_days, already_selling=0, feed_price=None):
    """Value one more tile of `recipe`, started today.

    `already_selling` is how many units of this product the plan has already
    committed to sell; the revenue here is quoted past that point, which makes
    repeated calls give a properly diminishing marginal value.
    """
    horizon = max(0, remaining_days)
    units = sum(recipe.units(k) for k in range(horizon))
    actions = sum(recipe.actions(k) for k in range(horizon))
    inv0 = obs["market"]["inventory"].get(recipe.product, MARKET_I0)

    per_cycle = recipe.unit_cost + recipe.fertilizer_used() * _fertilizer_price(obs)

    if recipe.perpetual:
        cycles = 1
        tile_days = horizon
        feed = horizon - 1 if recipe.feeds else 0
    else:
        # One tile held for the rest of the season, not one planting. A 5-day
        # wheat cycle fits four times into the same 22 days that hold a single
        # melon, and comparing them one-planting-to-one-planting made the
        # allocator buy melon even when cash -- not tiles -- was the binding
        # constraint. Wheat compounds capital at 1.58x/day against melon's 1.31x.
        occupancy = max(1, recipe.occupancy())
        cycles = max(1, horizon // occupancy)
        tile_days = min(occupancy * cycles, horizon)
        units *= cycles
        actions *= cycles
        feed = 0

    revenue = cumulative_revenue(recipe.product, units,
                                        inv0 + already_selling)

    cost = per_cycle * cycles
    if feed:
        # Feed is wheat we either grow or buy; the caller supplies the price it
        # actually expects to pay so a wheat-growing plan is not double-charged.
        cost += feed * (market_price("WHEAT", inv0) if feed_price is None
                        else feed_price)

    # Only the first cycle has to be paid for now; the rest is funded by the
    # harvests in between, so the liquidity check must not see the whole run.
    return Valuation(recipe, units, revenue, cost, actions, tile_days, feed,
                     cycles=cycles, upfront=per_cycle)


def rank(recipes, obs, remaining_days, committed=None, feed_price=None):
    """All recipes that can still finish, best value-per-action first."""
    committed = committed or {}
    out = []
    for r in recipes:
        v = evaluate(r, obs, remaining_days,
                     committed.get(r.product, 0), feed_price)
        if v.units > 0 and v.actions > 0:
            out.append(v)
    out.sort(key=lambda v: v.per_action, reverse=True)
    return out


# ----------------------------------------------------------------------------
# greedy 投資家（ベンチマーク専用）
# ----------------------------------------------------------------------------

LAND_PRICES = [1000, 2000, 4000]      # NE, SW, SE


QUADRANT_TILES = 25


def _score(profit, outlay, purse, tiles_free):
    """Profit per unit of the resources it consumes, weighted by scarcity.

    Money and ground are both scarce and they trade off. Ranking by profit alone
    fills the farm with whatever is dearest and leaves nothing to plant it with;
    ranking by profit-per-dollar ignores that a tile held for twenty days cannot
    be used for anything else. Dividing by summed fractional usage lets whichever
    resource is actually tight drive the choice -- early, when the purse is thin,
    cheap fast-turning crops win; later, when ground binds, high yield per
    tile-day does.
    """
    usage = 0.0
    if purse not in (0, float("inf")):
        usage += outlay / purse
    if tiles_free > 0:
        usage += 1.0 / tiles_free
    return profit / usage if usage > 0 else profit


def fill(obs, tiles_free, remaining_days, cash, candidates=None, committed=None):
    """{recipe_key: tile count} to place on the free tiles today.

    Greedy on the marginal value of one more tile, re-ranked every round: the
    revenue curve is concave, so committing to a product lowers what the next
    tile of it is worth and the leader changes as the plan fills.
    """
    candidates = candidates or DEFAULT_CANDIDATES
    purse = float("inf") if cash is None else max(0.0, cash)
    mix, used = {}, 0
    committed = dict(committed or {})

    while used < tiles_free:
        best = None
        # Feed is charged at the market price, not assumed grown. It is a cost,
        # not a labour question: an animal eats a wheat a day and the farm either
        # buys it or grows it, and pricing it at zero here -- with nothing
        # reserving the tiles to grow it on -- planned flocks with no feed behind
        # them, which then starved.
        for v in rank(candidates, obs, remaining_days, committed):
            if v.profit <= 0 or v.upfront > purse:
                continue
            s = _score(v.profit, v.upfront, purse, tiles_free - used)
            if best is None or s > best[0]:
                best = (s, v)
        if best is None:
            break
        v = best[1]
        mix[v.recipe.key] = mix.get(v.recipe.key, 0) + 1
        committed[v.recipe.product] = committed.get(v.recipe.product, 0) + v.units
        purse -= v.upfront
        used += 1
    return mix


def land_worth_buying(obs, owned, remaining_days, cash, candidates=None,
                      committed=None):
    """Is the next quadrant worth its price?

    Twenty-five tiles for the rest of the season, valued exactly the way any
    other purchase is: what the best use of that ground earns before day 30.
    Bought only when the gain clears the price AND the seed to fill it is still
    affordable afterwards -- a quadrant bought with the last dollar stays bare.
    """
    if owned >= len(LAND_PRICES):
        return False
    price = LAND_PRICES[owned]
    if cash <= price:
        return False

    candidates = candidates or DEFAULT_CANDIDATES
    by_key = {r.key: r for r in candidates}
    plan = fill(obs, QUADRANT_TILES, remaining_days, cash - price,
                candidates, committed)
    if not plan:
        return False

    gain, seed_cost = 0.0, 0.0
    running = dict(committed or {})
    for key, n in plan.items():
        r = by_key.get(key) or BY_KEY[key]
        for _ in range(n):
            v = evaluate(r, obs, remaining_days,
                                   running.get(r.product, 0), feed_price=0)
            gain += v.profit
            seed_cost += v.upfront
            running[r.product] = running.get(r.product, 0) + v.units
    return gain > price and cash >= price + seed_cost


def expected_cash(obs, farm):
    """Money available to invest today: the bank plus this morning's sales."""
    inv = obs["market"]["inventory"]
    proceeds = 0.0
    for item, qty in obs["private"]["shed"].items():
        if qty <= 0 or item in ANIMAL_SPECS or item not in PRODUCTS:
            continue
        proceeds += cumulative_revenue(
            item, qty, inv.get(item, MARKET_I0))
    return farm["money"] + proceeds


# Animals collect fertiliser every day, exactly as the operation table says.
# Dropping it -- which an earlier version did, meaning to make it a daily choice
# and then never making one -- silently deleted a unit of product per animal per
# day from the plan.
DEFAULT_CANDIDATES = [
    WHEAT, CARROT, MELON, TOMATO, STRAWBERRY,
    animal("GOOSE", care=True, collect_fert=True),
    animal("COW", care=True, collect_fert=True),
    animal("SHEEP", care=True, collect_fert=True),
]


# ----------------------------------------------------------------------------
# 販売層 — 価値シグナルと購入費ラダー
# ----------------------------------------------------------------------------

DEFAULT_FINAL_SALE_DAY = 29


DEFAULT_REFERENCE_VOLUME = 200


DEFAULT_SALE_LAG = 1


def _day(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _value(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


@dataclass(frozen=True, slots=True)
class ProductValue:
    """Sales-layer valuation of one unit of a product harvested on one day.

    ``cash_value`` becomes usable at ``cash_realization_day``; before that day
    it contributes nothing to a cash constraint.  The realization day may lie
    beyond a planning horizon while economic value remains positive: this is
    precisely the distinction between terminal value and in-horizon liquidity.
    """

    product: str
    harvest_day: int
    economic_value: float
    cash_value: float
    cash_realization_day: int

    def __post_init__(self) -> None:
        if not isinstance(self.product, str):
            raise TypeError("product must be a string")
        if not self.product:
            raise ValueError("product must not be empty")
        harvest_day = _day(self.harvest_day, "harvest_day")
        realization_day = _day(
            self.cash_realization_day, "cash_realization_day")
        if realization_day < harvest_day:
            raise ValueError(
                "cash_realization_day must not precede harvest_day")
        object.__setattr__(
            self, "economic_value", _value(self.economic_value, "economic_value"))
        object.__setattr__(
            self, "cash_value", _value(self.cash_value, "cash_value"))


@dataclass(frozen=True, slots=True)
class SalesValueTable:
    """Immutable product-by-harvest-day values for an investment solve.

    Missing keys are errors rather than silently receiving a zero valuation;
    this prevents a newly introduced output product from disappearing from the
    objective or cash ledger unnoticed.
    """

    entries: tuple[ProductValue, ...]
    final_sale_day: int = DEFAULT_FINAL_SALE_DAY
    volume_limits: object = ()
    _keys: tuple[tuple[str, int], ...] = field(
        init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        final_sale_day = _day(self.final_sale_day, "final_sale_day")
        try:
            entries = tuple(self.entries)
        except TypeError as exc:
            raise TypeError("entries must be an iterable of ProductValue") from exc
        if not all(isinstance(entry, ProductValue) for entry in entries):
            raise TypeError("entries must contain only ProductValue instances")

        entries = tuple(sorted(
            entries, key=lambda entry: (entry.product, entry.harvest_day)))
        keys = tuple((entry.product, entry.harvest_day) for entry in entries)
        if len(keys) != len(set(keys)):
            raise ValueError("product/harvest_day entries must be unique")

        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "final_sale_day", final_sale_day)
        object.__setattr__(self, "_keys", keys)
        try:
            raw_limits = (self.volume_limits.items()
                          if hasattr(self.volume_limits, "items")
                          else iter(self.volume_limits))
            limits = tuple(sorted(
                (product, _value(limit, f"volume_limits[{product}]"))
                for product, limit in raw_limits
            ))
        except TypeError as exc:
            raise TypeError(
                "volume_limits must be a product-to-limit mapping or pairs"
            ) from exc
        if any(not isinstance(product, str) or not product for product, _ in limits):
            raise ValueError("volume-limit products must be non-empty strings")
        if len({product for product, _ in limits}) != len(limits):
            raise ValueError("volume-limit products must be unique")
        object.__setattr__(self, "volume_limits", limits)

    def __iter__(self) -> Iterator[ProductValue]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def lookup(self, product: str, harvest_day: int) -> ProductValue:
        """Return the exact signal for ``(product, harvest_day)``.

        ``KeyError`` is intentional: an incomplete sales signal must not turn
        into an apparently valid zero-profit production plan.
        """

        if not isinstance(product, str):
            raise TypeError("product must be a string")
        harvest_day = _day(harvest_day, "harvest_day")
        key = (product, harvest_day)
        index = bisect_left(self._keys, key)
        if index == len(self._keys) or self._keys[index] != key:
            raise KeyError(key)
        return self.entries[index]

    def economic_value(self, product: str, harvest_day: int) -> float:
        """Return ``v_hat`` for one unit generated on ``harvest_day``."""

        return self.lookup(product, harvest_day).economic_value

    def cash_value(
            self, product: str, harvest_day: int, by_day: int | None = None) -> float:
        """Return cash contributed by one unit no later than ``by_day``.

        With no ``by_day``, this returns the eventual in-horizon liquidation
        value.  With a deadline, it returns zero until the configured
        realization day.  This is the lookup intended for daily liquidity
        constraints.
        """

        entry = self.lookup(product, harvest_day)
        if by_day is not None:
            by_day = _day(by_day, "by_day")
            if by_day < entry.cash_realization_day:
                return 0.0
        return entry.cash_value

    def cash_realization_day(self, product: str, harvest_day: int) -> int:
        """Return the first day on which ``cash_value`` may enter the ledger."""

        return self.lookup(product, harvest_day).cash_realization_day


def baseline_inventory(
        obs,
        *,
        products: Iterable[str],
        days: Iterable[int],
        own_supply=None,
        opponent_supply=None,
        town_demand=None,
):
    """``{product: {day: inventory}}`` the market is predicted to hold.

    The trajectory a new unit is priced against. Built from the observed
    inventory plus everything already destined for the market, so the sales
    curve quoted for a given day starts where the market will actually be on
    that day rather than where it is this morning.

    Each argument is a ``{product: {day: units}}`` trajectory:

    ``own_supply``
        production from assets already standing on our own board -- irreversible
        and therefore part of the baseline, not something the plan is credited
        with creating.
    ``opponent_supply``
        expected market supply from the opponent. An estimate, never a fact:
        what they *produce* and what they *sell* differ by whatever sits in a
        shed we cannot see.
    ``town_demand``
        inventory the town removes.

    A unit produced on day ``d`` competes with everything realized up to and
    including day ``d``; the sums are taken over ``s <= d`` accordingly.
    Inventory is floored at zero -- the price model is not defined below it.

    Aggregating any of these to a season total would make "100 on day 5" and
    "100 spread over days 5-25" the same input, and they are not the same
    market.
    """

    inventory = obs.get("market", {}).get("inventory", {})
    days = sorted(days)
    additions = [t for t in (own_supply, opponent_supply) if t]
    removals = [t for t in (town_demand,) if t]

    out = {}
    for product in products:
        level = float(inventory.get(product, MARKET_I0))
        series, running = {}, 0.0
        for day in days:
            for trajectory in additions:
                running += float(trajectory.get(product, {}).get(day, 0.0))
            for trajectory in removals:
                running -= float(trajectory.get(product, {}).get(day, 0.0))
            series[day] = max(0.0, level + running)
        out[product] = series
    return out


def from_market(
        obs,
        *,
        harvest_days: Iterable[int] | None = None,
        products: Iterable[str] | None = None,
        committed_volume=None,
        baseline=None,
        reference_volume: int = DEFAULT_REFERENCE_VOLUME,
        final_sale_day: int = DEFAULT_FINAL_SALE_DAY,
        sale_lag: int = DEFAULT_SALE_LAG,
) -> SalesValueTable:
    """Build an interim value table from the currently observed market.

    For each product, ``economic_value`` is average cumulative revenue over
    the next ``reference_volume`` units after both observed inventory and
    ``committed_volume``.  Committed volume is production already standing in
    the field; moving the valuation block past it prevents the investment solve
    from repeatedly claiming the untouched top of the same demand curve.
    This compresses the concave sales curve into the exogenous ``v_hat``
    required by the investment layer.

    ``cash_value`` is the price of the last unit in that reference block.  It
    is therefore a conservative liquidation value, not the misleading price
    of the first unit before planned volume depresses the market.  It becomes
    available ``sale_lag`` days after harvest (one day by default, because an
    end-of-day harvest reaches the shed for sale the following morning).

    This provisional factory does not forecast town consumption or opponents,
    so sellable harvest days share today's valuation.  A future sales optimiser
    can provide time-varying entries through the same immutable table API.
    When realization would be later than ``final_sale_day``, both values are
    zero: unsellable terminal inventory is not profit and cannot fund spending.
    """

    if isinstance(reference_volume, bool) or not isinstance(reference_volume, int):
        raise TypeError("reference_volume must be an integer")
    if reference_volume <= 0:
        raise ValueError("reference_volume must be positive")
    final_sale_day = _day(final_sale_day, "final_sale_day")
    sale_lag = _day(sale_lag, "sale_lag")

    if not isinstance(obs, dict):
        raise TypeError("obs must be a mapping-like observation dictionary")
    if harvest_days is None:
        start_day = _day(obs.get("day", 0), "obs day")
        harvest_days = range(start_day, final_sale_day + 1)
    days = tuple(harvest_days)
    for day in days:
        _day(day, "harvest_day")

    if products is None:
        products = PRODUCTS
    products = tuple(products)
    if any(not isinstance(product, str) for product in products):
        raise TypeError("products must contain only strings")

    inventory = obs.get("market", {}).get("inventory", {})
    committed_volume = dict(committed_volume or {})
    for product, quantity in committed_volume.items():
        if not isinstance(product, str):
            raise TypeError("committed-volume products must be strings")
        _value(quantity, f"committed_volume[{product}]")

    def anchor(product, harvest_day):
        """Inventory a unit produced on ``harvest_day`` is priced against."""
        if baseline is not None:
            return float(baseline[product][harvest_day])
        return float(inventory.get(product, MARKET_I0)
                     + committed_volume.get(product, 0))

    entries = []
    for product in products:
        for harvest_day in days:
            start_inventory = anchor(product, harvest_day)
            economic = cumulative_revenue(
                product, reference_volume, start_inventory) / reference_volume
            # Prices are non-increasing with inventory, so the last reference
            # unit is a conservative per-unit amount for cash-flow feasibility.
            cash = market_price(product, start_inventory + reference_volume - 1)
            realization_day = harvest_day + sale_lag
            sellable = realization_day <= final_sale_day
            entries.append(ProductValue(
                product=product,
                harvest_day=harvest_day,
                economic_value=economic if sellable else 0.0,
                cash_value=cash if sellable else 0.0,
                cash_realization_day=realization_day,
            ))

    return SalesValueTable(
        tuple(entries), final_sale_day=final_sale_day,
        volume_limits={product: reference_volume for product in products},
    )


def purchase_ladder(obs, item, *, max_units, segments=8):
    """Convex piecewise-linear purchase cost: [(width, marginal cost), ...].

    Requirements 2.7 / INV-9: a model called a MILP must not contain a nonlinear
    `market_price()`. Buying drains the market and lifts the next unit's cost, so the
    cost of `q` units is convex in `q` -- which linearises exactly, with no
    binaries, because a minimising model fills the cheap segments first.

    Marginal cost is forced non-decreasing: a rounding wobble that made a later
    segment cheaper would let the model buy out of order.
    """
    max_units = max(1, int(max_units))
    inventory = obs.get("market", {}).get("inventory", {}).get(
        item, MARKET_I0)
    edges = sorted({round(max_units * (i / segments)) for i in range(segments + 1)}
                   | {max_units})
    out, previous = [], 0.0
    for lo, hi in zip(edges, edges[1:]):
        if hi <= lo:
            continue
        total = cumulative_cost(item, hi, inventory)
        out.append((float(hi - lo), (total - previous) / (hi - lo)))
        previous = total
    for i in range(1, len(out)):
        if out[i][1] < out[i - 1][1]:
            out[i] = (out[i][0], out[i - 1][1])
    return out


def revenue_curves(obs, *, products, days, baseline, segments=12,
                   final_sale_day=DEFAULT_FINAL_SALE_DAY,
                   sale_lag=DEFAULT_SALE_LAG):
    """Season demand curves plus the per-day factor that times them.

    Returns ``(ladder, timing)``:

    ``ladder[product]``
        ``[(width, slope), ...]`` for the whole season, anchored at the earliest
        day's predicted baseline. One ladder, not one per day: the widths are a
        shared budget, so units the plan sells early genuinely reduce what the
        later ones fetch. Handing each day its own copy of the curve resells the
        steep opening once per day, which measured 2.44x the true revenue of the
        schedule it produced.

    ``timing[product, day]``
        how much of that day's price survives the baseline -- the ratio of the
        price at day ``d``'s predicted inventory to the price at the anchor.
        Standing output, the opponent and the town push it below one, so
        producing into a day the market has not yet filled is worth more. This
        is what makes production timing carry value.

    Days whose output can no longer be sold get no factor and therefore no
    revenue at all.
    """
    days = sorted(days)
    sellable = [d for d in days if d + sale_lag <= final_sale_day]
    ladder, timing = {}, {}
    if not sellable:
        return ladder, timing

    for product in products:
        anchor_day = sellable[0]
        anchor = baseline[product][anchor_day]
        pieces = revenue_curve(obs, product, segments=segments,
                               start_inventory=anchor)
        if not pieces:
            continue
        ladder[product] = pieces
        anchor_price = market_price(product, anchor)
        for day in sellable:
            price = market_price(product, baseline[product][day])
            timing[product, day] = (
                1.0 if anchor_price <= 0 else min(1.0, price / anchor_price))
    return ladder, timing


def revenue_curve(obs, product, *, segments=12, max_units=None,
                  committed_volume=None, start_inventory=None):
    """Concave piecewise-linear revenue for `product`, as [(width, slope), ...].

    `economic_value` compresses the sales curve to one price, which is a local
    linearisation: it is only honest over the volume it was averaged across, and
    a linear objective paired with a flat price has no interior optimum -- the
    plan produces to whatever cap is bolted on and then stops, because past the
    cap another unit adds nothing. That is a fence, not a demand curve.

    The real curve is known exactly (`price` mirrors the environment), and
    it is concave: each unit sold pushes the price down. Splitting it into
    segments of strictly decreasing slope lets a maximising LP fill the
    profitable ones first with no integer variables at all, so production stops
    where marginal revenue meets marginal cost instead of where a constant ran
    out of room.

    Widths are spaced so the steep opening of the curve gets finer segments.
    """
    if start_inventory is not None:
        start = float(start_inventory)
    else:
        inv = obs["market"]["inventory"]
        start = inv.get(product, MARKET_I0)
        start += float((committed_volume or {}).get(product, 0.0))

    if max_units is None:
        # Far enough out that another unit is worth ~nothing: either the $1
        # floor, or -- for the log-shaped curves that never reach it -- the point
        # where the price stops moving.
        max_units = 0
        inv_at = start
        while max_units < 5000:
            price = market_price(product, inv_at)
            if price <= 1:
                break
            max_units += 1
            inv_at += 1
    max_units = max(1, int(max_units))

    edges = sorted({round(max_units * (i / segments) ** 1.6)
                    for i in range(segments + 1)} | {max_units})
    out, previous = [], 0.0
    for lo, hi in zip(edges, edges[1:]):
        if hi <= lo:
            continue
        total = cumulative_revenue(product, hi, start)
        out.append((float(hi - lo), (total - previous) / (hi - lo)))
        previous = total
    # Enforce strict concavity: a rounding wobble that raises a later slope
    # would let the solver buy the cheap segment first.
    for i in range(1, len(out)):
        if out[i][1] > out[i - 1][1]:
            out[i] = (out[i][0], out[i - 1][1])
    return out


# ----------------------------------------------------------------------------
# 投資層の MILP
# ----------------------------------------------------------------------------

DAYS = 30


_TOL = 1e-6


def _finite_non_negative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


@dataclass(frozen=True, slots=True)
class Harvest:
    """One deterministic output from a project at ``age`` after its start."""

    product: str
    age: int
    quantity: float

    def __post_init__(self):
        if not isinstance(self.product, str) or not self.product:
            raise ValueError("product must be a non-empty string")
        object.__setattr__(self, "age", _day(self.age, "harvest age"))
        quantity = _finite_non_negative(self.quantity, "harvest quantity")
        if quantity == 0:
            raise ValueError("harvest quantity must be positive")
        object.__setattr__(self, "quantity", quantity)


@dataclass(frozen=True, slots=True)
class InvestmentProject:
    """A deterministic investment project used by the MILP.

    ``land_occupancy`` accepts either ``{age: tiles}`` or an age-indexed
    sequence. It is normalised to sorted ``(age, tiles)`` pairs so the object is
    immutable and safe to reuse between rolling solves. Normally each entry is
    one, but allowing a general coefficient keeps the core faithful to
    ``a[i, tau]``.

    ``investment_cost`` is paid once, on the start day.
    """

    project_id: str
    investment_cost: float
    land_occupancy: object
    labour: object = ()       # {age: turns} the tile costs on that day
    harvests: tuple[Harvest, ...] = ()
    operating_costs: object = ()

    def __post_init__(self):
        if not isinstance(self.project_id, str) or not self.project_id:
            raise ValueError("project_id must be a non-empty string")
        object.__setattr__(
            self, "investment_cost",
            _finite_non_negative(self.investment_cost, "investment_cost"))

        source = self.land_occupancy
        if isinstance(source, Mapping):
            raw = source.items()
        else:
            try:
                raw = enumerate(source)
            except TypeError as exc:
                raise TypeError(
                    "land_occupancy must be a mapping or age-indexed sequence"
                ) from exc

        occupancy = []
        for age, tiles in raw:
            age = _day(age, "occupancy age")
            tiles = _finite_non_negative(tiles, "occupancy")
            if tiles:
                occupancy.append((age, tiles))
        occupancy.sort()
        if not occupancy or occupancy[0][0] != 0 or occupancy[0][1] <= 0:
            raise ValueError("a project must occupy land on age 0")
        if len({age for age, _ in occupancy}) != len(occupancy):
            raise ValueError("land_occupancy ages must be unique")
        object.__setattr__(self, "land_occupancy", tuple(occupancy))

        try:
            harvests = tuple(self.harvests)
        except TypeError as exc:
            raise TypeError("harvests must be iterable") from exc
        if not all(isinstance(h, Harvest) for h in harvests):
            raise TypeError("harvests must contain Harvest values")
        object.__setattr__(
            self, "harvests",
            tuple(sorted(harvests, key=lambda h: (h.age, h.product))))

        cost_source = self.operating_costs
        if isinstance(cost_source, Mapping):
            raw_costs = cost_source.items()
        else:
            try:
                raw_costs = enumerate(cost_source)
            except TypeError as exc:
                raise TypeError(
                    "operating_costs must be a mapping or age-indexed sequence"
                ) from exc
        operating_costs = []
        for age, cost in raw_costs:
            age = _day(age, "operating-cost age")
            cost = _finite_non_negative(cost, "operating cost")
            if cost:
                operating_costs.append((age, cost))
        operating_costs.sort()
        if len({age for age, _ in operating_costs}) != len(operating_costs):
            raise ValueError("operating_cost ages must be unique")
        object.__setattr__(self, "operating_costs", tuple(operating_costs))

        labour = self.labour
        if hasattr(labour, "items"):
            labour = tuple(labour.items())
        else:
            labour = tuple(enumerate(labour))
        object.__setattr__(self, "labour", tuple(sorted(
            (int(a), float(t)) for a, t in labour if t)))

    def occupancy(self, age):
        """Land used at an elapsed project age."""

        if age < 0:
            return 0.0
        return next((tiles for a, tiles in self.land_occupancy if a == age), 0.0)

    def turns(self, age):
        """Unit-turns this tile costs on the day it is `age` days old.

        The CSV's action count for that cell, plus the travel a visit costs.
        Zero on a rest day: the table has no operations, so nobody walks there.
        """

        if age < 0:
            return 0.0
        return next((t for a, t in self.labour if a == age), 0.0)

    def cash_out(self, age):
        """Deterministic cash outflow at an elapsed project age."""

        if age < 0:
            return 0.0
        operating = next(
            (cost for a, cost in self.operating_costs if a == age), 0.0)
        return operating + (self.investment_cost if age == 0 else 0.0)


class SolveStatus(str, Enum):
    OPTIMAL = "Optimal"           # gap closed: the solver proved it
    FEASIBLE = "Feasible"         # an incumbent, gap still open at the limit
    INFEASIBLE = "Infeasible"
    UNBOUNDED = "Unbounded"
    NOT_SOLVED = "Not Solved"
    ERROR = "Error"


@dataclass(slots=True)
class InvestmentPlan:
    """Typed result of one investment solve.

    ``OPTIMAL`` means the solver closed the gap. An incumbent found before a
    time limit is ``FEASIBLE``: it is still executed -- there is no fallback
    investor -- but recording it as optimal would make the search look finished
    when it was only interrupted. Having a schedule and having a proof are
    different facts and are stored as different fields.
    """

    status: SolveStatus
    today: int
    proven_optimal: bool = True
    mip_gap: float | None = None      # relative gap reported by the solver
    dual_bound: float | None = None   # best bound; the incumbent cannot beat it
    solve_time: float | None = None   # wall seconds spent in the solver
    schedule: dict[tuple[str, int], int] = field(default_factory=dict)
    objective_value: float | None = None
    cash_balance: dict[int, float] = field(default_factory=dict)
    land_used: dict[int, float] = field(default_factory=dict)
    message: str = ""

    @property
    def starts_today(self):
        return {
            project_id: units
            for (project_id, day), units in self.schedule.items()
            if day == self.today and units > 0
        }

    @property
    def executable(self):
        """A schedule exists and may be acted on -- proven or not."""
        return self.status in (SolveStatus.OPTIMAL, SolveStatus.FEASIBLE)

    @property
    def best_bound(self):
        return self.dual_bound


def _normalise_series(days, values, name, default=None):
    values = {} if values is None else dict(values)
    out = {}
    for day in days:
        if day not in values:
            if default is None:
                raise ValueError(f"{name} is missing day {day}")
            value = default
        else:
            value = values[day]
        out[day] = _finite_non_negative(value, f"{name}[{day}]")
    extra = set(values) - set(days)
    if extra:
        for day in extra:
            _day(day, f"{name} day")
    return out


def _optimality(problem, elapsed, limit):
    """(proven, relative gap, dual bound) as reported by the solver itself.

    Elapsed time is not an optimality proof -- it says the solve stopped, not why.
    HiGHS exposes its own model status plus the MIP gap and best bound, so the
    question is answered from the search tree rather than the clock. The
    behaviour is specific to this solver and interface: another backend, or a
    PuLP release that does not surface `solverModel`, needs its own reading, and
    the time-based check below is only the fallback for that case.
    """
    model = getattr(problem, "solverModel", None)
    try:
        info = model.getInfo()
        gap = float(getattr(info, "mip_gap", float("nan")))
        bound = float(getattr(info, "mip_dual_bound", float("nan")))
        status = str(model.getModelStatus())
        if gap == gap:                      # not NaN
            proven = gap <= 1e-6 and "TimeLimit" not in status
            # HiGHS minimises internally, so a maximisation's bound comes back
            # negated; report it in the caller's own sense.
            if bound == bound and problem.sense == pulp.LpMaximize:
                bound = -bound
            return proven, gap, (bound if bound == bound else None)
    except Exception:
        pass
    return elapsed < limit * 0.95, None, None


def _status(problem):
    label = pulp.LpStatus.get(problem.status, "Not Solved")
    return {
        "Optimal": SolveStatus.OPTIMAL,
        "Infeasible": SolveStatus.INFEASIBLE,
        "Unbounded": SolveStatus.UNBOUNDED,
        "Not Solved": SolveStatus.NOT_SOLVED,
        "Undefined": SolveStatus.NOT_SOLVED,
    }.get(label, SolveStatus.NOT_SOLVED)


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_]", "_", value)


def optimize_investment(
        projects: Iterable[InvestmentProject],
        *,
        today: int,
        final_day: int,
        initial_cash: float,
        land_capacity: Mapping[int, float],
        economic_value: Callable[[str, int], float],
        cash_value: Callable[[str, int], float],
        cash_realization_day: Callable[[str, int], int],
        land_cost: Mapping[int, float] | None = None,
        background_occupancy: Mapping[int, float] | None = None,
        exogenous_cash_in: Mapping[int, float] | None = None,
        exogenous_cash_out: Mapping[int, float] | None = None,
        labour_capacity: Mapping[int, float] | None = None,
        standing_labour: Mapping[int, float] | None = None,
        harvest_limit: Mapping[str, float] | None = None,
        revenue_curve: Mapping[str, object] | None = None,
        revenue_timing: Mapping[tuple[str, int], float] | None = None,
        time_limit: float = 2.0,
        lexicographic: bool = True,
        objective_quantum: float | None = None,
        solver_backend: str = "highs",
) -> InvestmentPlan:
    """Solve the finite-horizon investment problem.

    The three product-value callables are the sole sales-layer contract. For a
    harvest of product ``p`` on day ``h``:

    - ``economic_value(p, h)`` enters the objective;
    - ``cash_value(p, h)`` enters liquidity exactly once;
    - ``cash_realization_day(p, h)`` selects the day it becomes cash.

    Existing farm cash flows are passed as ``exogenous_cash_in`` and
    ``exogenous_cash_out``. Existing land commitments are passed separately as
    ``background_occupancy`` and therefore cannot be mistaken for free capacity.

    This is a finite-horizon model: occupancy, costs and outputs after
    ``final_day`` do not exist in the problem.  A caller that attaches a
    terminal salvage value or a continuation liability must expose it explicitly
    through the value/cash series rather than relying on an implicit tail.
    """

    today = _day(today, "today")
    final_day = _day(final_day, "final_day")
    if final_day < today:
        return InvestmentPlan(SolveStatus.OPTIMAL, today, objective_value=0.0,
                              solve_time=0.0)
    initial_cash = _finite_non_negative(initial_cash, "initial_cash")
    time_limit = _finite_non_negative(time_limit, "time_limit")
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")
    if solver_backend not in {"cbc", "highs"}:
        raise ValueError("solver_backend must be 'cbc' or 'highs'")
    if objective_quantum is not None:
        objective_quantum = _finite_non_negative(
            objective_quantum, "objective_quantum")
        if objective_quantum <= 0:
            raise ValueError("objective_quantum must be positive")
    if not callable(economic_value) or not callable(cash_value) \
            or not callable(cash_realization_day):
        raise TypeError("sales values must be callable")

    projects = tuple(projects)
    if not all(isinstance(p, InvestmentProject) for p in projects):
        raise TypeError("projects must contain InvestmentProject values")
    ids = [p.project_id for p in projects]
    if len(ids) != len(set(ids)):
        raise ValueError("project_id values must be unique")

    days = tuple(range(today, final_day + 1))
    capacity = _normalise_series(days, land_capacity, "land_capacity")
    fixed_land_cost = _normalise_series(days, land_cost, "land_cost", 0.0)
    background = _normalise_series(
        days, background_occupancy, "background_occupancy", 0.0)
    outside_cash = _normalise_series(
        days, exogenous_cash_in, "exogenous_cash_in", 0.0)
    outside_spend = _normalise_series(
        days, exogenous_cash_out, "exogenous_cash_out", 0.0)
    labour_capacity = _normalise_series(
        days, labour_capacity, "labour_capacity") if labour_capacity else None
    standing_labour = _normalise_series(
        days, standing_labour, "standing_labour", default=0.0)
    harvest_limit = dict(harvest_limit or {})
    for product, limit in tuple(harvest_limit.items()):
        if not isinstance(product, str) or not product:
            raise ValueError("harvest-limit products must be non-empty strings")
        harvest_limit[product] = _finite_non_negative(
            limit, f"harvest_limit[{product}]")

    # Cache the sales-layer values once, keeping one immutable planning snapshot.
    product_days = {
        (harvest.product, start + harvest.age)
        for project in projects
        for start in days
        for harvest in project.harvests
        if start + harvest.age <= final_day
    }
    values = {}
    for product, harvest_day in sorted(product_days):
        econ = _finite_non_negative(
            economic_value(product, harvest_day),
            f"economic_value[{product},{harvest_day}]")
        liquid = _finite_non_negative(
            cash_value(product, harvest_day),
            f"cash_value[{product},{harvest_day}]")
        realization = _day(
            cash_realization_day(product, harvest_day),
            f"cash_realization_day[{product},{harvest_day}]")
        if realization < harvest_day:
            raise ValueError("cash cannot be realized before harvest")
        values[product, harvest_day] = (econ, liquid, realization)

    problem = pulp.LpProblem("time_indexed_investment", pulp.LpMaximize)
    project_numbers = {
        project.project_id: number for number, project in enumerate(projects)
    }
    # Upper bounds, not just non-negativity. An integer variable with no ceiling
    # gives branch-and-bound nothing to branch against, and the LP relaxation is
    # correspondingly loose: the solve reached only 0.4% of optimum inside a 0.3s
    # budget and needed eight seconds to prove optimality. Nothing can start more
    # copies on a day than that day's free land divides into, and a project can
    # never be started more times than land allows across its own lifetime.
    x = {}
    for project in projects:
        age_zero = max(1, project.occupancy(0))
        for start in days:
            room = max(0.0, capacity[start] - background[start])
            x[project.project_id, start] = problem.add_variable(
                f"x_{project_numbers[project.project_id]}_"
                f"{_safe_name(project.project_id)}_{start}",
                lowBound=0, upBound=math.floor(room / age_zero),
                cat=pulp.LpInteger)
    # Land: sum_i,sum_s a[i,t-s] x[i,s] + standing[t] <= A[t].
    land_expr = {}
    for day in days:
        used = pulp.lpSum(
            project.occupancy(day - start) * x[project.project_id, start]
            for project in projects
            for start in days
            if start <= day and project.occupancy(day - start)
        )
        land_expr[day] = used + background[day]
        problem += land_expr[day] <= capacity[day], f"land_{day}"

    # Labour: what the plan asks the farm to do has to fit in a day.
    #
    # Requirements 2.15. A single scalar -- unit-turns available -- and nothing
    # about routes, who goes where, or how many hands to hire today. Without it
    # the plan asked for 1,497 cells a season, operations reached 68.9% of them,
    # and sixty-seven animals a season walked off unfed. Route packing was
    # already at 91.4% of capacity, so the shortfall was not something better
    # routing could recover: fifteen units times twenty-two turns is a physical
    # ceiling and the plan was above it.
    #
    # Convolution in `t - s`, exactly like the land constraint: a project
    # started on day s costs `turns(t - s)` on day t.
    if labour_capacity:
        for day in days:
            work = pulp.lpSum(
                project.turns(day - start) * x[project.project_id, start]
                for project in projects
                for start in days
                if start <= day and project.turns(day - start)
            )
            problem += work + standing_labour[day] <= labour_capacity[day], \
                f"labour_{day}"

    # Harvest terms are reused by objective and cash realization.
    harvest_terms = []
    for project in projects:
        for start in days:
            variable = x[project.project_id, start]
            for harvest in project.harvests:
                harvest_day = start + harvest.age
                if harvest_day > final_day:
                    continue
                econ, liquid, realization = values[harvest.product, harvest_day]
                harvest_terms.append(
                    (variable, harvest.quantity, harvest_day,
                     econ, liquid, realization, harvest.product))

    # A scalar v_hat is a local linearisation of a concave sales problem.  The
    # sales layer may bound the quantity over which that coefficient is valid;
    # this is a price-model trust region, not an operations-capacity throttle.
    for key in dict(revenue_timing or {}):
        if not (isinstance(key, tuple) and len(key) == 2
                and isinstance(key[0], str) and isinstance(key[1], int)
                and not isinstance(key[1], bool)):
            raise TypeError(
                "revenue_timing must be keyed by (product, production day); "
                f"got {key!r}")

    curve_products = {
        product for product, pieces in dict(revenue_curve or {}).items()
        if any(w > 0 for w, _ in pieces)
    }
    for limit_number, (product, limit) in enumerate(harvest_limit.items()):
        if product in curve_products:
            continue   # the curve already prices the volume; a scalar cap on
                       # top of it would bind twice
        planned = pulp.lpSum(
            harvest.quantity * x[project.project_id, start]
            for project in projects
            for start in days
            for harvest in project.harvests
            if harvest.product == product
            and start + harvest.age <= final_day
        )
        problem += planned <= limit, \
            f"harvest_limit_{limit_number}_{_safe_name(product)}"

    # Cash recurrence. CashIn is added, never subtracted.
    balance_vars = {}
    previous = initial_cash
    for day in days:
        cash_in = outside_cash[day] + pulp.lpSum(
            quantity * liquid * variable
            for variable, quantity, _, _, liquid, realization, _ in harvest_terms
            if realization == day
        )
        investment = pulp.lpSum(
            project.cash_out(day - start) * x[project.project_id, start]
            for project in projects
            for start in days
            if start <= day and project.cash_out(day - start)
        )
        balance = problem.add_variable(f"cash_{day}", lowBound=0)
        problem += balance == (
            previous + cash_in - investment - fixed_land_cost[day]
            - outside_spend[day]
        ), f"cash_flow_{day}"
        balance_vars[day] = balance
        previous = balance

    # A concave sales curve, when the sales layer supplies one, replaces the
    # scalar price for that product.
    #
    # A constant v_hat gives the objective no interior optimum: above marginal
    # cost the plan produces until some cap stops it, and at the cap another unit
    # is worth exactly nothing -- so free land and idle cash buy nothing and the
    # schedule simply ends. Segments of strictly decreasing slope put the real
    # curve in, and production stops where marginal revenue meets marginal cost.
    # No integer variables are needed: maximising, the solver fills the steep
    # segments first on its own.
    curves = {
        product: [(float(w), float(m)) for w, m in pieces if w > 0]
        for product, pieces in dict(revenue_curve or {}).items()
    }
    curves = {p: pieces for p, pieces in curves.items() if pieces}
    timing = {k: float(v) for k, v in dict(revenue_timing or {}).items()}

    # New production only, kept by the day it lands. Standing output is already
    # inside the baseline the curve is anchored at; counting it again here would
    # price it twice -- once as the market it displaced, once as revenue the plan
    # created.
    produced = {}
    for product in curves:
        for day in days:
            produced[product, day] = pulp.lpSum(
                quantity * variable
                for variable, quantity, harvest_day, _, _, _, term_product
                in harvest_terms
                if term_product == product and harvest_day == day
            )

    # Each segment is a slice of one season-long demand curve and may be sold
    # once, from whichever day's production the plan chooses. That shared width
    # is what makes the plan pay for its own market impact: give every day its
    # own private copy of the curve instead and the steep opening gets resold
    # thirty times -- measured at 2.44x the true revenue of the same schedule,
    # $218,228 credited against $89,551 actually obtainable.
    #
    # Timing still moves the price, through `revenue_timing`: a factor per
    # (product, day) carrying how far that day's predicted baseline -- standing
    # output, the opponent, the town -- has already pushed the market down.
    # Selling into an emptier day is worth more, and the solver chooses the day.
    curve_terms = []
    for product, pieces in curves.items():
        sellable_days = [d for d in days if (product, d) in timing]
        sold_on = {d: [] for d in sellable_days}
        for index, (width, slope) in enumerate(pieces):
            slots = []
            for day in sellable_days:
                slot = problem.add_variable(
                    f"sell_{_safe_name(product)}_{day}_{index}",
                    lowBound=0, upBound=width)
                slots.append(slot)
                sold_on[day].append(slot)
                curve_terms.append(slope * timing[product, day] * slot)
            if slots:
                problem += pulp.lpSum(slots) <= width, \
                    f"segment_width_{_safe_name(product)}_{index}"
        for day in sellable_days:
            problem += pulp.lpSum(sold_on[day]) <= produced[product, day], \
                f"sell_within_harvest_{_safe_name(product)}_{day}"

    economic_return = pulp.lpSum(
        [quantity * econ * variable
         for variable, quantity, _, econ, _, _, term_product in harvest_terms
         if term_product not in curves]
        + curve_terms
    )
    investment_outlay = pulp.lpSum(
        project.cash_out(day - start) * x[project.project_id, start]
        for project in projects
        for start in days
        for day in days
        if start <= day and project.cash_out(day - start)
    )
    primary_objective = economic_return - investment_outlay
    delay = pulp.lpSum(
        (start - today) * variable
        for (_, start), variable in x.items()
    )
    total_starts = pulp.lpSum(x.values())
    if x:
        minimum_age_zero_occupancy = min(
            project.occupancy(0) for project in projects)
        daily_start_bounds = {
            day: math.floor(
                max(0.0, capacity[day] - background[day])
                / minimum_age_zero_occupancy)
            for day in days
        }
        total_start_bound = sum(daily_start_bounds.values())
        delay_bound = sum(
            (day - today) * daily_start_bounds[day] for day in days)
        # Earliest start is the second priority.  Among schedules with the same
        # total delay, fewer starts removes economically neutral age-0 projects.
        secondary = delay * (total_start_bound + 1) + total_starts
        secondary_bound = (
            delay_bound * (total_start_bound + 1) + total_start_bound)
    else:
        secondary = delay
        secondary_bound = 0
    # The integer-tick tie-break assumes every objective variable is integer.
    # The curve's sell variables are continuous, so with a curve in play the
    # exact two-pass lexicographic path is used instead.
    scaled_tie_break = bool(
        lexicographic and objective_quantum is not None and x
        and not curve_products)
    if scaled_tie_break:
        # Every x is integer.  If every monetary coefficient is an integer
        # multiple of objective_quantum, the primary objective can be expressed
        # in integer ticks.  One tick is then made larger than the greatest
        # possible total-delay difference, giving an exact lexicographic solve
        # in one solver invocation.
        tick_terms = []
        for variable, coefficient in primary_objective.items():
            ticks = coefficient / objective_quantum
            rounded = round(ticks)
            if abs(ticks - rounded) > 1e-5:
                raise ValueError(
                    "primary objective coefficient is not an integer multiple "
                    "of objective_quantum")
            tick_terms.append(rounded * variable)
        primary_ticks = pulp.lpSum(tick_terms)
        problem += (secondary_bound + 1) * primary_ticks - secondary
    elif lexicographic and x and curve_products:
        # Only when a concave sales curve is in play. Its continuous sell
        # variables cannot be written in integer ticks, so the exact tie-break
        # above does not apply, and the remaining exact option -- a second solve
        # pinned to the first one's optimum -- tripled the time to close the gap
        # (2.7s to 8.4s on a 30-day plan).
        #
        # Without a curve the exact two-stage path below still runs: this
        # approximation is a concession to the curve, not a replacement for
        # lexicographic optimisation in general.
        #
        # A small penalty on lateness gets the same preference in one solve. The
        # weight is scaled so the whole penalty cannot reach one part in a
        # million of the objective, far below any difference between genuinely
        # distinct plans, but still enough to separate schedules the primary
        # objective scores identically.
        scale = max(1.0, abs(sum(abs(c) for c in primary_objective.values())))
        epsilon = scale * 1e-6 / max(1.0, secondary_bound)
        problem += primary_objective - epsilon * secondary
        lexicographic = False      # the preference is already in the objective
    else:
        problem += primary_objective

    stage_limit = (time_limit / 2
                   if lexicographic and not scaled_tie_break else time_limit)
    if solver_backend == "cbc":
        solver = pulp.PULP_CBC_CMD(
            msg=False, timeLimit=max(0.01, stage_limit), threads=1)
    else:
        solver = pulp.HiGHS(msg=False, timeLimit=max(0.01, stage_limit))
    _t0 = time.perf_counter()
    try:
        problem.solve(solver)
    except Exception as exc:
        return InvestmentPlan(
            SolveStatus.ERROR, today, message=f"primary solve failed: {exc}")

    elapsed = time.perf_counter() - _t0
    proven, gap, bound = _optimality(problem, elapsed, stage_limit)
    first_status = _status(problem)
    if first_status is not SolveStatus.OPTIMAL:
        return InvestmentPlan(first_status, today, proven_optimal=proven,
                              mip_gap=gap, dual_bound=bound, solve_time=elapsed,
                              message="primary solve not optimal")
    optimum = float(pulp.value(primary_objective) or 0.0)

    def value(expression):
        result = pulp.value(expression)
        return float(result or 0.0)

    def snapshot_schedule():
        schedule = {}
        for key, variable in x.items():
            units = int(round(value(variable)))
            if units > 0:
                schedule[key] = units
        return schedule

    # Keep the proven economic optimum.  The tie-break is a refinement, not a
    # reason to discard an otherwise executable optimum when its second solve
    # times out.
    primary_schedule = snapshot_schedule()
    primary_cash = {day: value(balance_vars[day]) for day in days}
    primary_land = {day: value(land_expr[day]) for day in days}

    def primary_plan(message):
        return InvestmentPlan(
            status=(SolveStatus.OPTIMAL if proven else SolveStatus.FEASIBLE),
            today=today,
            proven_optimal=proven,
            mip_gap=gap,
            dual_bound=bound,
            solve_time=elapsed,
            schedule=primary_schedule,
            objective_value=optimum,
            cash_balance=primary_cash,
            land_used=primary_land,
            message=message,
        )

    if lexicographic and x and not scaled_tie_break:
        # Preserve the economic optimum, then select its earliest schedule.
        problem += primary_objective >= optimum - _TOL, "primary_optimum"
        problem.sense = pulp.LpMinimize
        problem.setObjective(secondary)
        try:
            problem.solve(solver)
        except Exception as exc:
            return primary_plan(
                f"economic optimum kept; lexicographic solve failed: {exc}")
        second_status = _status(problem)
        if second_status is not SolveStatus.OPTIMAL:
            return primary_plan(
                "economic optimum kept; lexicographic solve not optimal")

    schedule = snapshot_schedule()

    return InvestmentPlan(
        status=(SolveStatus.OPTIMAL if proven else SolveStatus.FEASIBLE),
        today=today,
        proven_optimal=proven,
        mip_gap=gap,
        dual_bound=bound,
        solve_time=time.perf_counter() - _t0,
        schedule=schedule,
        objective_value=optimum,
        cash_balance={day: value(balance_vars[day]) for day in days},
        land_used={day: value(land_expr[day]) for day in days},
    )


def project_from_recipe(
        recipe, *, horizon=DAYS, project_id=None, input_costs=None,
):
    """Adapt a verified recipe to deterministic investment coefficients.

    Main-product yields come from ``Recipe.units``. A
    ``COLLECT_FERTILIZER`` operation is represented as a second output, so the
    core can value multi-output livestock without knowing anything about routes
    or coordinates.
    """

    horizon = _day(horizon, "horizon")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    occupancy = {
        age: 1.0
        for age in range(horizon)
        if recipe.perpetual or age < recipe.occupancy()
    }
    labour = project_labour(recipe, horizon)
    input_costs = dict(input_costs or {})
    required_inputs = set()
    for age in range(horizon):
        if age < len(recipe.ops):
            priced_ops = recipe.ops[age]
        elif recipe.perpetual:
            priced_ops = recipe.ops[-1]
        else:
            priced_ops = ()
        if "FEED" in priced_ops:
            required_inputs.add("WHEAT")
        if "FERTILIZE" in priced_ops:
            required_inputs.add("FERTILIZER")
    missing_inputs = required_inputs - set(input_costs)
    if missing_inputs:
        raise ValueError(
            "missing monetary input costs for "
            + ", ".join(sorted(missing_inputs)))
    harvests = []
    operating_costs = {}
    for age in range(horizon):
        units = recipe.units(age)
        if units:
            harvests.append(Harvest(recipe.product, age, units))
        if age < len(recipe.ops):
            ops = recipe.ops[age]
        elif recipe.perpetual:
            ops = recipe.ops[-1]
        else:
            ops = ()
        if "COLLECT_FERTILIZER" in ops:
            harvests.append(Harvest("FERTILIZER", age, 1))
        if "FEED" in ops:
            operating_costs[age] = operating_costs.get(age, 0) \
                + _finite_non_negative(input_costs.get("WHEAT", 0),
                                       "WHEAT input cost")
        if "FERTILIZE" in ops:
            operating_costs[age] = operating_costs.get(age, 0) \
                + _finite_non_negative(input_costs.get("FERTILIZER", 0),
                                       "FERTILIZER input cost")
    return InvestmentProject(
        project_id=project_id or recipe.key,
        investment_cost=recipe.unit_cost,
        land_occupancy=occupancy,
        labour=labour,
        harvests=tuple(harvests),
        operating_costs=operating_costs,
    )


# ----------------------------------------------------------------------------
# オペレーション層のマスター問題（集合被覆・最小費用）
# ----------------------------------------------------------------------------

# Operations hires whatever the day needs; only cash bounds it (requirements
# 3.7.2). The investment layer plans against fourteen -- deliberately lower --
# so that a normal day fits and operations only exceeds it to catch up.
OPERATIONS_HIRES = 25


@dataclass
class MasterSolution:
    """What the master decided, and how sure it is."""

    status: SolveStatus
    routes: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    hires: int = 0
    purchases: dict = field(default_factory=dict)
    objective_value: float | None = None
    best_bound: float | None = None
    mip_gap: float | None = None
    solve_seconds: float | None = None
    solve_time: float | None = None
    timed_out: bool = False
    message: str = ""

    @property
    def units(self):
        return 1 + self.hires


def hire_cost(n_already_today):
    """Cost of the (n+1)-th hire of the day: fib(0)=1, fib(1)=1, fib(2)=2, ..."""
    a, b = 1, 1
    for _ in range(max(0, n_already_today)):
        a, b = b, a + b
    return a


def _solver(time_limit):
    return pulp.HiGHS(msg=False, timeLimit=time_limit)


def optimize_operations(
        bundles,
        columns,
        *,
        cash,
        bundle_items,
        bundle_starts,
        starts_today=None,
        on_hand=None,
        purchase_ladders=None,
        max_hires=OPERATIONS_HIRES,
        time_limit=1.0,
):
    """Solve one day's master problem over the given column pool.

    ``columns``            candidate routes, each a sequence of bundles
    ``bundle_items(b)``    {item: units} the bundle consumes (WHEAT / FERTILIZER)
    ``bundle_starts(b)``   {project: 1} if the bundle starts a new tile
    ``purchase_ladders``   {item: [(width, marginal cost), ...]}, convex.
                           Seeds and livestock appear here as a single segment
                           at their fixed price.
    """
    started = time.perf_counter()
    on_hand = dict(on_hand or {})
    starts_today = dict(starts_today or {})
    ladders = {k: list(v) for k, v in (purchase_ladders or {}).items()}
    columns = [list(r) for r in columns if r]
    if not columns:
        return MasterSolution(SolveStatus.OPTIMAL, dropped=list(bundles),
                              objective_value=0.0, solve_seconds=time_limit,
                              solve_time=0.0, message="no columns")

    problem = pulp.LpProblem("operations", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y_{i}", cat="Binary") for i in range(len(columns))]
    w = [pulp.LpVariable(f"w_{k}", cat="Binary") for k in range(1, max_hires + 1)]

    # (C1) every bundle gets served. `z` is the release valve, priced identically
    # for every bundle so no task is ever weighed against another on merit.
    reachable = {id(b): b for route in columns for b in route}
    z = {key: pulp.LpVariable(f"z_{key}", cat="Binary") for key in reachable}
    covering = {}
    for i, route in enumerate(columns):
        for b in route:
            covering.setdefault(id(b), []).append(y[i])
    for key, vs in covering.items():
        problem += pulp.lpSum(vs) + z[key] >= 1, f"cover_{key}"

    # (C2) one route per unit; the farmer is free, hands are hired.
    problem += pulp.lpSum(y) <= 1 + pulp.lpSum(w), "fleet"

    # (C3) hire cheapest-first, which is what makes the fib cost convex.
    for k in range(1, len(w)):
        problem += w[k] <= w[k - 1], f"hire_order_{k}"

    wages = pulp.lpSum(hire_cost(k) * w[k] for k in range(len(w)))

    # (C7) buy what the adopted routes will consume, less what is already held.
    buy_segments, purchase_cost = {}, []
    for item, ladder in ladders.items():
        seg = []
        for q, (width, marginal) in enumerate(ladder):
            v = pulp.LpVariable(f"buy_{item}_{q}", lowBound=0, upBound=width)
            seg.append(v)
            purchase_cost.append(marginal * v)
        buy_segments[item] = seg
        need = pulp.lpSum(
            bundle_items(b).get(item, 0) * y[i]
            for i, route in enumerate(columns) for b in route
            if bundle_items(b).get(item, 0)
        )
        problem += pulp.lpSum(seg) >= need - on_hand.get(item, 0), \
            f"need_{item}"

    # (C5) the day has to be payable out of today's purse. Every purchase is in
    # `purchase_cost`, netted against stock by (C7), so a seed already bought is
    # not charged again -- which it was, and it made the master refuse every
    # route from the moment procurement had run.
    problem += wages + pulp.lpSum(purchase_cost) <= max(0.0, cash), "cash"

    # (C8) never start more tiles of a project than the investment layer asked.
    per_project = {}
    for i, route in enumerate(columns):
        for b in route:
            for project, n in bundle_starts(b).items():
                per_project.setdefault(project, []).append(n * y[i])
    for project, terms in per_project.items():
        limit = starts_today.get(project)
        if limit is not None:
            problem += pulp.lpSum(terms) <= limit, f"starts_{project}"

    # Requirements 3.7: unreached work first, then the cost of reaching the rest.
    #
    # `M` only has to outrank anything the day could spend, so leaving a bundle
    # unserved is never cheaper than hiring for it. It is flat across bundles --
    # that is the whole point of the rewrite -- so the model minimises how many
    # cells go unserved and never picks which ones on their merits.
    penalty = 10.0 * (max(0.0, cash) + hire_cost(max_hires) * max_hires + 1.0)
    problem += (penalty * pulp.lpSum(z.values())
                + wages
                + pulp.lpSum(purchase_cost))

    try:
        problem.solve(_solver(time_limit))
    except Exception as exc:
        return MasterSolution(SolveStatus.ERROR, dropped=list(bundles),
                              solve_seconds=time_limit,
                              solve_time=time.perf_counter() - started,
                              message=f"solve failed: {exc}")

    elapsed = time.perf_counter() - started
    proven, gap, bound = _optimality(problem, elapsed, time_limit)
    status = _status(problem)
    if status is not SolveStatus.OPTIMAL:
        return MasterSolution(status, dropped=list(bundles), mip_gap=gap,
                              best_bound=bound, solve_seconds=time_limit,
                              solve_time=elapsed, timed_out=not proven,
                              message="master not optimal")

    chosen = [columns[i] for i in range(len(columns))
              if (pulp.value(y[i]) or 0) > 0.5]
    served = {id(b) for route in chosen for b in route}
    dropped = [b for b in bundles if id(b) not in served]
    hires = sum(1 for v in w if (pulp.value(v) or 0) > 0.5)
    purchases = {
        item: sum(pulp.value(v) or 0.0 for v in seg)
        for item, seg in buy_segments.items()
    }
    return MasterSolution(
        status=(SolveStatus.OPTIMAL if proven else SolveStatus.FEASIBLE),
        routes=chosen,
        dropped=dropped,
        hires=hires,
        purchases={k: int(math.ceil(v - 1e-9)) for k, v in purchases.items()},
        objective_value=float(pulp.value(problem.objective) or 0.0),
        best_bound=bound,
        mip_gap=gap,
        solve_seconds=time_limit,
        solve_time=elapsed,
        timed_out=not proven,
    )


# ----------------------------------------------------------------------------
# オペレーション層 — 配置・経路・雇用・実行
# ----------------------------------------------------------------------------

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
         max_hires=OPERATIONS_HIRES, time_limit=1.0):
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
    solution = optimize_operations(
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
    tile = farm["tiles"][pos[1]][pos[0]]
    if not isinstance(tile, dict):
        return None
    by_key = {r.key: r for r in candidates}
    if tile.get("crop"):
        return by_key.get(tile["crop"]) or BY_KEY.get(tile["crop"])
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
    state = InvestmentState(
        obs=obs, farm=farm, roles=roles, cash=farm["money"],
        candidates=tuple(candidates), land_tiles=len(open_tiles(farm)),
        land_schedule=land_schedule)
    values = value_table(state)
    return values, (lambda recipe, age, day:
                    marginal_npv(recipe, age, day, values))


def master_inputs(obs, farm, candidates, mix):
    """(cash, starts_today, on_hand, purchase_ladders) for the master problem.

    Seeds and livestock join wheat and fertiliser as stock: fixed price rather
    than a market curve, but netted the same way, so the cash constraint never
    charges twice for something already bought.
    """
    shed = obs["private"]["shed"]
    seeds = obs["private"]["seeds"]
    on_hand = {k: shed.get(k, 0) for k in INPUT_ITEMS}
    for held in obs["private"]["inventories"]:
        for k, n in held.items():
            on_hand[k] = on_hand.get(k, 0) + n
    ladders = {item: purchase_ladder(obs, item, max_units=120)
               for item in INPUT_ITEMS}
    for recipe in candidates:
        key = (seed_item(recipe.key) if recipe.kind == "crop" else recipe.key)
        held = (seeds.get(recipe.key, 0) if recipe.kind == "crop"
                else shed.get(recipe.key, 0))
        on_hand[key] = on_hand.get(key, 0) + held
        ladders[key] = fixed_price_ladder(recipe)
    return farm["money"], dict(mix or {}), on_hand, ladders


def day_plan(obs, farm, roles, candidates, mix, *, n_units=None,
             land_schedule=None, max_hires=OPERATIONS_HIRES, time_limit=1.0,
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


# ----------------------------------------------------------------------------
# 投資層 — 何をいつ始めるか
# ----------------------------------------------------------------------------

DAYS = 30


QUADRANT_TILES = 25


LAND_PRICES = (1000, 2000, 4000)     # NE, SW, SE -- the fourth is never bought


LAND_SCHEDULE = {7: 1, 12: 2}        # day -> extra quadrants owned by that day


INPUT_ITEMS = ("WHEAT", "FERTILIZER")


# Labour capacity (requirements 2.15). Fourteen hands plus the farmer, each with
# twenty-two working turns. Fourteen is where the wage curve is still flat --
# `fib(15) - 1 = $986` a day -- and the fifteenth hand alone costs $610.
PLANNING_HIRES = 14


TURNS_PER_UNIT = 22


LABOUR_CAPACITY = (1 + PLANNING_HIRES) * TURNS_PER_UNIT      # 330 turns a day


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
    reference = DEFAULT_REFERENCE_VOLUME
    return {
        item: cumulative_cost(
            item, reference, inventory.get(item, MARKET_I0)) / reference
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
        age = tile_age(tile, today)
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
        age = tile_age(state.farm["tiles"][pos[1]][pos[0]], today)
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
    """{age: turns} for `InvestmentProject.labour`."""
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
        age = tile_age(state.farm["tiles"][pos[1]][pos[0]], today)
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
        age = tile_age(tile, today)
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
        project_from_recipe(r, horizon=DAYS, input_costs=costs)
        for r in state.candidates
    ]
    products = {h.product for p in projects for h in p.harvests}
    horizon = range(today, DAYS)

    # The day-indexed trajectory goes all the way through to market valuation.
    # Collapsing it to a season total here was what made "100 units on day 5"
    # and "100 units spread over days 5-25" the same input to the price model.
    standing = standing_production(state)
    baseline = baseline_inventory(
        state.obs, products=products, days=horizon, own_supply=standing)
    values = from_market(
        state.obs, harvest_days=horizon, products=products, baseline=baseline)
    curves, curve_timing = revenue_curves(
        state.obs, products=products, days=horizon, baseline=baseline)
    occupancy, cash_in, cash_out = background(state, values, costs)
    capacity, land_cost = land_series(state)

    plan = optimize_investment(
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
        objective_quantum=1 / DEFAULT_REFERENCE_VOLUME,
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
    return fill(state.obs, free, remaining, state.cash,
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
    baseline = baseline_inventory(
        state.obs, products=products, days=horizon, own_supply=standing)
    return from_market(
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


# ----------------------------------------------------------------------------
# エージェント — ターンループと市場注文
# ----------------------------------------------------------------------------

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


class FarmAgent:
    def __init__(self, max_hires=OPERATIONS_HIRES, buy_land=True,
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
        self.candidates = candidates or DEFAULT_CANDIDATES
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
        return open_tiles(farm)

    def _recipe_on(self, farm, pos):
        return recipe_on(farm, pos, self.candidates)

    def _value_signal(self, obs, farm, roles):
        """Cached per day: the table is the same all day and rebuilding it per
        turn was the most expensive thing this agent did."""
        if self._values_day != obs["day"] or self._values is None:
            self._values, self._npv = value_signal(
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
        plan = day_plan(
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
        return pickups(obs, farm, routes, roles)

    def _unit_action(self, obs, farm, i, pos):
        route = self._routes[i] if i < len(self._routes) else []
        prefix = self._prefix[i] if i < len(self._prefix) else []
        held = obs["private"]["inventories"]
        view = dict(obs)
        view["private"] = dict(obs["private"])
        view["private"]["inventories"] = [held[i]] if i < len(held) else [{}]
        action, self._progress[i] = unit_action(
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
                else expected_cash(obs, farm))
        # Weeds enter as a role of None: they hold their tile today and are
        # routed for DIG, so the layer sees the tile occupied now and free
        # afterwards. `land_tiles` is every tile the farm owns, occupied or not
        # -- occupancy is subtracted once, inside the model.
        standing = dict(roles)
        for pos in weeds:
            standing.setdefault(pos, None)
        state = InvestmentState(
            obs=obs, farm=farm, roles=standing, cash=cash,
            candidates=tuple(self.candidates), land_tiles=len(tiles),
            land_schedule=self.land_schedule,
            solve_seconds=self.solve_seconds)
        mix = self._invest(state, remaining)
        self._mix = mix
        self._free_tiles = len(free)

        wanted = []
        for key, n in mix.items():
            wanted.extend([self._by_key.get(key) or BY_KEY[key]] * n)
        roles.update(place(free, wanted))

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
            mix, plan = plan_today(state)
            self._investment_plan = plan
            if plan is not None and not plan.proven_optimal:
                self._unproven_days.append(day)
        else:
            mix = plan_today_greedy(state, pipeline(state))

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
            age = tile_age(tile, day)
            future = sum(r.units(k) for k in range(age + 1, age + horizon))
            if future:
                pipeline[r.product] = pipeline.get(r.product, 0) + future
            load += visit_load(r)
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
                if qty <= 0 or item in ANIMAL_SPECS:
                    continue
                spare = qty - reserved.get(item, 0)
                if spare > 0 and market_price(
                        item, obs["market"]["inventory"].get(
                            item, MARKET_I0)) > 1:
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
            n * market_price(item, inv.get(item, MARKET_I0))
            for item, n in reserve.items()
        )
        return max(0.0, farm["money"] - self.cash_reserve - operating)


def _payback_days(recipe):
    """Days before a fresh tile of this recipe has produced anything."""
    for k in range(len(recipe.ops)):
        if recipe.units(k):
            return k + 1
    return len(recipe.ops)


# ------------------------------------------------------------------------------
# 提出エントリポイント。ローダーは名前空間の最後の callable を拾うので、
# これより下に関数を足さないこと。
# ------------------------------------------------------------------------------

_default = FarmAgent()


def agent(obs):
    return _default(obs)
