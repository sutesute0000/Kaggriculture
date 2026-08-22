"""Contract tests for the sales-layer value signal consumed by investment."""

from dataclasses import FrozenInstanceError

import pytest

import kaggriculture as _K
market = _K
sales = _K


def _obs(day=0, inventories=None):
    inventory = {product: market.MARKET_I0 for product in market.PRODUCTS}
    inventory.update(inventories or {})
    return {"day": day, "market": {"inventory": inventory}}


def test_manual_values_keep_economic_value_separate_from_liquidity():
    signal = sales.SalesValueTable((
        sales.ProductValue(
            product="MELON",
            harvest_day=8,
            economic_value=120,
            cash_value=50,
            cash_realization_day=9,
        ),
    ))

    assert signal.economic_value("MELON", 8) == 120
    assert signal.cash_value("MELON", 8) == 50
    assert signal.cash_value("MELON", 8, by_day=8) == 0
    assert signal.cash_value("MELON", 8, by_day=9) == 50
    assert signal.cash_value("MELON", 8, by_day=10) == 50
    assert signal.cash_realization_day("MELON", 8) == 9


def test_values_and_table_are_immutable():
    value = sales.ProductValue("WHEAT", 4, 20, 18, 5)
    signal = sales.SalesValueTable([value])

    assert isinstance(signal.entries, tuple)
    with pytest.raises(FrozenInstanceError):
        value.cash_value = 999
    with pytest.raises(FrozenInstanceError):
        signal.entries = ()


def test_market_factory_uses_reference_block_not_first_unit_price():
    inventory = market.MARKET_I0 + 7
    volume = 20
    signal = sales.from_market(
        _obs(inventories={"MELON": inventory}),
        products=["MELON"],
        harvest_days=[8],
        reference_volume=volume,
    )
    value = signal.lookup("MELON", 8)

    assert value.economic_value == pytest.approx(
        market.cumulative_revenue("MELON", volume, inventory) / volume)
    assert value.cash_value == market.market_price("MELON", inventory + volume - 1)
    assert value.cash_value <= value.economic_value
    assert value.cash_value < market.market_price("MELON", inventory)
    assert dict(signal.volume_limits) == {"MELON": volume}


def test_committed_production_moves_value_past_the_already_claimed_demand():
    inventory = market.MARKET_I0
    committed = 40
    volume = 20
    signal = sales.from_market(
        _obs(inventories={"MELON": inventory}),
        products=["MELON"], harvest_days=[8],
        committed_volume={"MELON": committed},
        reference_volume=volume,
    )

    value = signal.lookup("MELON", 8)
    assert value.economic_value == pytest.approx(
        market.cumulative_revenue(
            "MELON", volume, inventory + committed) / volume)
    assert value.cash_value == market.market_price(
        "MELON", inventory + committed + volume - 1)


def test_harvest_must_reach_a_sellable_morning_before_it_has_value():
    signal = sales.from_market(
        _obs(day=28),
        products=["WHEAT"],
        harvest_days=[28, 29],
        reference_volume=10,
        final_sale_day=29,
        sale_lag=1,
    )

    sellable = signal.lookup("WHEAT", 28)
    terminal = signal.lookup("WHEAT", 29)
    assert sellable.cash_realization_day == 29
    assert sellable.economic_value > 0
    assert signal.cash_value("WHEAT", 28, by_day=28) == 0
    assert signal.cash_value("WHEAT", 28, by_day=29) > 0

    assert terminal.cash_realization_day == 30
    assert terminal.economic_value == 0
    assert terminal.cash_value == 0


def test_terminal_economic_value_can_exist_without_in_horizon_cash():
    terminal = sales.ProductValue("EGG", 29, 50, 0, 30)
    signal = sales.SalesValueTable((terminal,), final_sale_day=29)

    assert signal.economic_value("EGG", 29) == 50
    assert signal.cash_value("EGG", 29, by_day=29) == 0


def test_lookup_fails_loudly_for_missing_product_day():
    signal = sales.SalesValueTable((
        sales.ProductValue("WHEAT", 4, 20, 18, 5),
    ))

    with pytest.raises(KeyError) as exc_info:
        signal.lookup("WHEAT", 5)
    assert exc_info.value.args[0] == ("WHEAT", 5)


def test_table_rejects_duplicate_product_day_entries():
    value = sales.ProductValue("WHEAT", 4, 20, 18, 5)
    with pytest.raises(ValueError, match="unique"):
        sales.SalesValueTable((value, value))


@pytest.mark.parametrize("reference_volume", [0, -1])
def test_market_factory_requires_positive_reference_volume(reference_volume):
    with pytest.raises(ValueError, match="positive"):
        sales.from_market(_obs(), reference_volume=reference_volume)


# ---------------------------------------------------------------------------
# Day-indexed market valuation (spec section 21, tests 1, 2 and 7).
# ---------------------------------------------------------------------------

def _traj(product, mapping):
    return {product: dict(mapping)}


def test_production_timing_changes_value_for_the_same_total():
    """Test 1: 100 units on one day is not 100 units spread over sixteen.

    A season aggregate makes these the same input. They are not the same market:
    dumping the lot at once meets a price the concave curve has already pushed
    down, while spreading it meets a baseline that recovers nothing but is at
    least entered gradually.
    """
    obs = _obs()
    days = range(5, 25)
    massed = sales.baseline_inventory(
        obs, products=["WHEAT"], days=days, own_supply=_traj("WHEAT", {5: 100}))
    spread = sales.baseline_inventory(
        obs, products=["WHEAT"], days=days,
        own_supply=_traj("WHEAT", {d: 100 // 16 for d in range(5, 21)}))

    assert massed["WHEAT"][6] > spread["WHEAT"][6]
    assert massed["WHEAT"] != spread["WHEAT"]

    # The economic quantity is the ladder slope times that day's timing factor:
    # the ladder carries the level at the anchor day, the factor carries the
    # drift away from it. Neither half means anything on its own.
    def marginal(baseline, day):
        ladder, timing = sales.revenue_curves(
            obs, products=["WHEAT"], days=days, baseline=baseline)
        return ladder["WHEAT"][0][1] * timing["WHEAT", day]

    assert marginal(spread, 6) > marginal(massed, 6)


def test_existing_supply_lowers_the_marginal_value_of_more_of_it():
    """Test 2: a market already full of wheat pays less for the next wheat."""
    obs = _obs()
    days = range(0, 20)
    empty = sales.baseline_inventory(obs, products=["WHEAT"], days=days)
    full = sales.baseline_inventory(
        obs, products=["WHEAT"], days=days,
        own_supply=_traj("WHEAT", {0: 5000}))

    ladder_empty, _ = sales.revenue_curves(
        obs, products=["WHEAT"], days=days, baseline=empty)
    ladder_full, _ = sales.revenue_curves(
        obs, products=["WHEAT"], days=days, baseline=full)
    assert ladder_full["WHEAT"][0][1] < ladder_empty["WHEAT"][0][1]


def test_standing_supply_is_baseline_not_revenue_the_plan_created():
    """Test 7: standing output moves the baseline and is never also credited.

    The curve is anchored past the standing supply, so what it prices is only
    the increment new investment adds.
    """
    obs = _obs()
    days = range(0, 20)
    standing = _traj("WHEAT", {3: 200})
    baseline = sales.baseline_inventory(
        obs, products=["WHEAT"], days=days, own_supply=standing)

    inventory = obs["market"]["inventory"]["WHEAT"]
    assert baseline["WHEAT"][0] == inventory          # nothing yet
    assert baseline["WHEAT"][3] == inventory + 200    # counted exactly once
    assert baseline["WHEAT"][9] == inventory + 200    # and not again

    # The curve is quoted past the standing supply, so a new unit meets the
    # lower price the standing supply already created rather than re-claiming
    # the untouched top of the same demand curve.
    ladder, timing = sales.revenue_curves(
        obs, products=["WHEAT"], days=days, baseline=baseline)
    plain, plain_timing = sales.revenue_curves(
        obs, products=["WHEAT"], days=days,
        baseline=sales.baseline_inventory(obs, products=["WHEAT"], days=days))
    assert (ladder["WHEAT"][0][1] * timing["WHEAT", 9]
            < plain["WHEAT"][0][1] * plain_timing["WHEAT", 9])


def test_the_segment_ladder_is_a_shared_season_budget():
    """One ladder per product, not one per day.

    Per-day ladders let the steep opening of the curve be sold once per day; on
    a measured 30-day plan that credited $218,228 where $89,551 was obtainable.
    """
    obs = _obs()
    days = range(0, 20)
    baseline = sales.baseline_inventory(obs, products=["MELON"], days=days)
    ladder, timing = sales.revenue_curves(
        obs, products=["MELON"], days=days, baseline=baseline)

    assert set(ladder) == {"MELON"}                     # keyed by product alone
    assert all(key[0] == "MELON" for key in timing)     # timing carries the day
    slopes = [m for _, m in ladder["MELON"]]
    assert slopes == sorted(slopes, reverse=True)       # concave
    assert all(0.0 <= f <= 1.0 for f in timing.values())
