"""Investment layer: what to put on the free tiles, and whether to buy land.

Revenue only. This layer answers exactly one question -- given the tiles standing
empty and the money on hand, which recipes maximise the bank at day 30 -- and it
answers it without knowing anything about routes, headcount or travel. An earlier
version took the standing farm's labour load, its feed demand and an assumed unit
count as inputs; those are operations concerns and had no business here. What the
farm can physically tend is the operations layer's problem, and that layer says so
if the plan is beyond it.

Cash includes today's sales: the shed is emptied into the market every morning
before anything is bought, so the money available to invest is the bank plus what
the overnight harvest will fetch.
"""

from . import market
from . import recipes as R
from . import valuation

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
        for v in valuation.rank(candidates, obs, remaining_days, committed):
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
        r = by_key.get(key) or R.BY_KEY[key]
        for _ in range(n):
            v = valuation.evaluate(r, obs, remaining_days,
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
        if qty <= 0 or item in R.ANIMAL_SPECS or item not in market.PRODUCTS:
            continue
        proceeds += market.cumulative_revenue(
            item, qty, inv.get(item, market.MARKET_I0))
    return farm["money"] + proceeds


# Animals collect fertiliser every day, exactly as the operation table says.
# Dropping it -- which an earlier version did, meaning to make it a daily choice
# and then never making one -- silently deleted a unit of product per animal per
# day from the plan.
DEFAULT_CANDIDATES = [
    R.WHEAT, R.CARROT, R.MELON, R.TOMATO, R.STRAWBERRY,
    R.animal("GOOSE", care=True, collect_fert=True),
    R.animal("COW", care=True, collect_fert=True),
    R.animal("SHEEP", care=True, collect_fert=True),
]
