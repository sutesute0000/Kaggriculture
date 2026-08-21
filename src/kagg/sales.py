"""Value signals exported by the sales layer to the investment layer.

The investment model decides *production*, not sales.  It therefore consumes a
small, immutable table rather than importing the market model itself:

``economic_value(product, harvest_day)``
    ``v_hat`` in the investment objective: the value of creating one unit.

``cash_value(product, harvest_day, by_day)``
    The amount that may be counted in the liquidity balance by ``by_day``.
    It is zero until ``cash_realization_day``.

Economic value and cash value deliberately remain separate.  A product may be
worth more when sold later while only its lower liquidation value is available
to fund an earlier land purchase.

``from_market`` is a deliberately simple interim sales policy.  It is the only
code in this interface that reads :mod:`kagg.market`; callers may replace its
output with forecast or sales-optimisation values without changing the
investment model.
"""

from bisect import bisect_left
from dataclasses import dataclass, field
import math
from typing import Iterable, Iterator

from . import market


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
        level = float(inventory.get(product, market.MARKET_I0))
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
        products = market.PRODUCTS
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
        return float(inventory.get(product, market.MARKET_I0)
                     + committed_volume.get(product, 0))

    entries = []
    for product in products:
        for harvest_day in days:
            start_inventory = anchor(product, harvest_day)
            economic = market.cumulative_revenue(
                product, reference_volume, start_inventory) / reference_volume
            # Prices are non-increasing with inventory, so the last reference
            # unit is a conservative per-unit amount for cash-flow feasibility.
            cash = market.price(product, start_inventory + reference_volume - 1)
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


__all__ = [
    "DEFAULT_FINAL_SALE_DAY",
    "DEFAULT_REFERENCE_VOLUME",
    "DEFAULT_SALE_LAG",
    "ProductValue",
    "SalesValueTable",
    "baseline_inventory",
    "from_market",
    "purchase_ladder",
    "revenue_curve",
    "revenue_curves",
]


def purchase_ladder(obs, item, *, max_units, segments=8):
    """Convex piecewise-linear purchase cost: [(width, marginal cost), ...].

    Requirements 2.7 / INV-9: a model called a MILP must not contain a nonlinear
    `price()`. Buying drains the market and lifts the next unit's cost, so the
    cost of `q` units is convex in `q` -- which linearises exactly, with no
    binaries, because a minimising model fills the cheap segments first.

    Marginal cost is forced non-decreasing: a rounding wobble that made a later
    segment cheaper would let the model buy out of order.
    """
    max_units = max(1, int(max_units))
    inventory = obs.get("market", {}).get("inventory", {}).get(
        item, market.MARKET_I0)
    edges = sorted({round(max_units * (i / segments)) for i in range(segments + 1)}
                   | {max_units})
    out, previous = [], 0.0
    for lo, hi in zip(edges, edges[1:]):
        if hi <= lo:
            continue
        total = market.cumulative_cost(item, hi, inventory)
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
        anchor_price = market.price(product, anchor)
        for day in sellable:
            price = market.price(product, baseline[product][day])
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

    The real curve is known exactly (`market.price` mirrors the environment), and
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
        start = inv.get(product, market.MARKET_I0)
        start += float((committed_volume or {}).get(product, 0.0))

    if max_units is None:
        # Far enough out that another unit is worth ~nothing: either the $1
        # floor, or -- for the log-shaped curves that never reach it -- the point
        # where the price stops moving.
        max_units = 0
        inv_at = start
        while max_units < 5000:
            price = market.price(product, inv_at)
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
        total = market.cumulative_revenue(product, hi, start)
        out.append((float(hi - lo), (total - previous) / (hi - lo)))
        previous = total
    # Enforce strict concavity: a rounding wobble that raises a later slope
    # would let the solver buy the cheap segment first.
    for i in range(1, len(out)):
        if out[i][1] > out[i - 1][1]:
            out[i] = (out[i][0], out[i - 1][1])
    return out
