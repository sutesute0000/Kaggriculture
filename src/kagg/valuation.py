"""What is a tile of X worth right now? -- the economics layer.

Nothing here knows that geese happen to be good. It reads the verified recipe
tables and the live market and reports, for every recipe, what one more tile of
it would earn per action and per tile-day. If eggs were priced differently, or
the town unlocked three yarn stores, the ranking changes on its own.

Two scarcities matter and they trade off:

  - actions   a unit gets 24 turns/day and travel eats some of them
  - tile-days the board is 25 tiles per unlocked quadrant

A recipe is only worth starting if it can still finish: a melon started on day 25
never reaches its day-10 harvest, so `remaining_days` truncates every yield.

Marginal, not average: selling into a finite market drives the price down, so the
value of the Nth tile is quoted at the inventory left after the first N-1 have
sold. That is what stops the greedy portfolio from putting the whole farm into
whichever product happens to lead the table.
"""

from dataclasses import dataclass

from . import market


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
    inv = obs["market"]["inventory"].get("FERTILIZER", market.MARKET_I0)
    return market.price("FERTILIZER", inv)


def evaluate(recipe, obs, remaining_days, already_selling=0, feed_price=None):
    """Value one more tile of `recipe`, started today.

    `already_selling` is how many units of this product the plan has already
    committed to sell; the revenue here is quoted past that point, which makes
    repeated calls give a properly diminishing marginal value.
    """
    horizon = max(0, remaining_days)
    units = sum(recipe.units(k) for k in range(horizon))
    actions = sum(recipe.actions(k) for k in range(horizon))
    inv0 = obs["market"]["inventory"].get(recipe.product, market.MARKET_I0)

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

    revenue = market.cumulative_revenue(recipe.product, units,
                                        inv0 + already_selling)

    cost = per_cycle * cycles
    if feed:
        # Feed is wheat we either grow or buy; the caller supplies the price it
        # actually expects to pay so a wheat-growing plan is not double-charged.
        cost += feed * (market.price("WHEAT", inv0) if feed_price is None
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
