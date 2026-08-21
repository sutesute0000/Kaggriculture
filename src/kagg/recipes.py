"""Recipe definitions: the per-age operation script for each crop / animal.

A "recipe" is the canonical way to run one tile of one product. It fixes the
watering / fertilizing / harvesting schedule, which in turn fixes:

  - a_c(k)      actions required on day k after start
  - yield_c(k)  units harvested on day k after start
  - occupancy   how many days the tile is tied up

These three vectors are the entire input to the strategic LP. Everything here
is verified against the live environment by tests/test_recipes.py -- do not
edit a schedule without re-running that.

Design notes that drive the schedules:

  - One-time crops (wheat/carrot/melon) gain +1 yield per watered day inside
    the bonus window [ceil(max_yield_day/2), max_yield_day], applied inside the
    WATER handler, so WATER and HARVEST can share a day as long as WATER runs
    on the earlier turn.
  - Outside the bonus window a plant only needs water every OTHER day: it dies
    when consecutive_unwatered reaches 2. Skipping those days is the single
    biggest action saving available.
  - Ongoing crops (tomato/strawberry) produce on a fixed schedule and double
    the unit only if the plant is both fertilized and watered on the day the
    production lands -- which is the day BEFORE it becomes visible, since
    production happens in the end-of-day refresh.
  - FERTILIZE covers day..day+2 inclusive. Strawberry productions are 2 days
    apart, so one application covers two of them; tomato's are 1 day apart, so
    4 productions need exactly 2 applications either way.
  - yield_units is capped at max_yield (crops) / max_held (animals), so
    harvesting is only needed often enough to keep the tile below its cap.
    Tomato and strawberry need just 2 harvests, not 4.
  - Animals bank +1 per fed-and-cared day and pay the whole bank out on the
    next scheduled production, so CARE every day is correct. The bank is
    consumed before the current day's care is added.
"""

from dataclasses import dataclass, field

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


# ---------------------------------------------------------------- one-time crops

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

# ------------------------------------------------------------------ ongoing crops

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

# ----------------------------------------------------------------------- animals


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
