"""The market model must match the environment exactly -- the LP prices every
decision off it, so a drift here silently corrupts every plan."""

import pytest
from kaggle_environments.envs.kaggriculture import kaggriculture as kg

import kaggriculture as _K
market = _K


@pytest.mark.parametrize("item", market.PRODUCTS)
def test_price_matches_env(item):
    """Sweep both sides of equilibrium, including past the $1 floor."""
    I0 = market.MARKET_I0
    offsets = list(range(-2000, 2001, 7)) + [-9999, -1, 0, 1, 9999]
    for off in offsets:
        inv = I0 + off
        assert market.market_price(item, inv) == kg.market_price(item, inv), (item, inv)


def test_params_match_env():
    assert market.MARKET_PARAMS == kg.MARKET_PARAMS


@pytest.mark.parametrize("item", market.PRODUCTS)
def test_revenue_is_concave(item):
    """Concavity is what lets the LP drop SOS2/binaries for the revenue curve."""
    segs = market.revenue_segments(item)
    slopes = [s for _, s in segs]
    assert slopes == sorted(slopes, reverse=True)
    assert all(w > 0 for w, _ in segs)


@pytest.mark.parametrize("item", market.PRODUCTS)
def test_pwl_tracks_true_revenue(item):
    """The PWL must over-estimate by only a few percent, or plans will be rosy."""
    segs = market.revenue_segments(item, n_segments=12)
    total_units = sum(w for w, _ in segs)
    pwl = sum(w * s for w, s in segs)
    exact = market.cumulative_revenue(item, total_units)
    assert pwl == pytest.approx(exact, rel=0.02)


def test_unlimited_sinks_never_hit_the_floor():
    """WHEAT and EGG are the only products that survive an unbounded glut."""
    for item, floor in (("WHEAT", 15), ("EGG", 30)):
        assert market.market_price(item, market.MARKET_I0 + 20_000) > floor


def test_premium_products_crash_fast():
    """A few dozen units is enough to destroy these markets."""
    for item in ("STRAWBERRY", "MILK", "WOOL"):
        assert market.market_price(item, market.MARKET_I0 + 80) <= 1


def test_buy_then_sell_nets_zero():
    """The env quotes buys at post-buy inventory precisely so this holds."""
    for item in ("WHEAT", "FERTILIZER"):
        cost = market.cumulative_cost(item, 1)
        revenue = market.cumulative_revenue(item, 1, market.MARKET_I0 - 1)
        assert cost == revenue
