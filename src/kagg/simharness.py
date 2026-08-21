"""Scripted single-tile recipe runner, used to verify recipes against the live env.

Runs one recipe on tile (4,4) -- which is inside the always-unlocked NW quadrant
AND is one of the four shed-adjacent centre tiles, so PICKUP works without
moving. The farmer spawns there, so no travel is needed and the recorded action
counts are exactly the recipe's tile actions.

Day layout used by the runner:
    hour 0      : market orders for today (buys land in the shed AFTER this turn)
    hour 1..    : PICKUPs for today, then the recipe's tile ops in order
This guarantees WATER runs before HARVEST on shared days, which matters because
the one-time-crop bonus is applied inside the WATER handler.
"""

from kaggle_environments import make

TILE_X, TILE_Y = 4, 4


def build_agent(recipe, horizon_days, log):
    """Return a (agent_fn, log) pair that runs `recipe` on one tile."""

    def plan_for_day(day):
        """(market orders, pickups, tile ops) for this day of the recipe."""
        market, pickups = [], []
        ops = list(recipe.ops[day]) if day < len(recipe.ops) else (
            list(recipe.ops[-1]) if recipe.perpetual else []
        )

        if day == 0:
            if recipe.kind == "crop":
                market.append(["BUY_SEED", recipe.key, 1])
            else:
                market.append(["BUY_ANIMAL", recipe.key, 1])
                pickups.append(["PICKUP", recipe.key, 1])

        if "FERTILIZE" in ops:
            market.append(["BUY_PRODUCT", "FERTILIZER", 1])
            pickups.append(["PICKUP", "FERTILIZER", 1])

        if "FEED" in ops:
            # Inventory is emptied into the shed every night, so wheat has to be
            # re-picked-up each morning. Buy it the same day to keep the shed small.
            market.append(["BUY_PRODUCT", "WHEAT", 1])
            pickups.append(["PICKUP", "WHEAT", 1])

        return market, pickups, ops

    def agent(obs):
        day, hour = obs["day"], obs["hour"]
        farm = obs["farms"][obs["player"]]
        tile = farm["tiles"][TILE_Y][TILE_X]

        if day >= horizon_days:
            return {"farmer": ["PASS"], "hands": [], "market": []}

        market, pickups, ops = plan_for_day(day)
        # PLANT and PLACE take the crop / animal key as an argument.
        queue = pickups + [
            [o, recipe.key] if o in ("PLANT", "PLACE") else [o] for o in ops
        ]

        if hour == 0:
            log.append({"day": day, "hour": hour, "act": "MARKET",
                        "orders": market, "tile": tile})
            return {"farmer": ["PASS"], "hands": [], "market": market}

        idx = hour - 1
        if idx < len(queue):
            act = queue[idx]
            log.append({"day": day, "hour": hour, "act": act[0],
                        "tile": tile,
                        "yield_units": tile.get("yield_units") if isinstance(tile, dict) else None,
                        "shed": dict(obs["private"]["shed"]),
                        "inv": dict(obs["private"]["inventories"][0])})
            return {"farmer": act, "hands": [], "market": []}

        return {"farmer": ["PASS"], "hands": [], "market": []}

    return agent


def run_recipe(recipe, horizon_days=None):
    """Run one recipe end to end. Returns (log, final_obs, harvests)."""
    if horizon_days is None:
        horizon_days = len(recipe.ops) if not recipe.perpetual else 22

    log = []
    agent = build_agent(recipe, horizon_days, log)
    steps = (horizon_days + 1) * 24
    env = make("kaggriculture", configuration={"episodeSteps": steps}, debug=False)
    env.run([agent, "pass"])

    # A HARVEST collects exactly the yield_units standing on the tile at that turn.
    harvests = [(e["day"], e["yield_units"]) for e in log if e["act"] == "HARVEST"]
    final = env.steps[-1][0].observation
    return log, final, harvests
