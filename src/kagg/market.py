"""Market price model, mirrored from kaggriculture.py, plus the concave
piecewise-linear revenue curves the LP needs.

The price of a product is a function of the market's inventory of it:

    price(inv) = base +/- amp * f(|inv - I0|),  floored at $1 and rounded

Selling pushes inventory up and the price down; the town consuming pushes it
back. Because price is non-increasing in inventory, the CUMULATIVE revenue from
selling x units into an untouched market

    R(x) = sum_{k=0}^{x-1} price(I0 + k)

is CONCAVE in x. That is the property the LP leans on: a concave function can be
maximised over a linear program with no integer variables at all, by splitting x
into segments with strictly decreasing slopes.

Two facts fall out of the curve shapes and drive the whole strategy:

  - WHEAT and EGG use `log` on the glut side with above_target 0.20, so their
    prices decay logarithmically and never approach the $1 floor. They are
    effectively unlimited sinks (~$17 and ~$34 respectively, forever).
  - STRAWBERRY / MILK / WOOL / MELON use `linear` or `sq` with above_target
    >= 1.6, so a few dozen units drives them to $1. They are rate-limited
    resources: only sellable as fast as the town consumes them.
"""

import math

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


def price(item, inventory):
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
        pr = price(item, inv)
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
        total += price(item, inv)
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
        pr = price(item, inv)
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
            pr = price(item, inv)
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
