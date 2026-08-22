"""開発用ハーネス。提出物には入らないのでテスト側に置く。

評価ループ（`play` / `evaluate`）と、レシピを1タイルで逐日実行して
収穫を数える `run_recipe` の二本立て。
"""

from kaggriculture import *  # noqa: F401,F403

import statistics
from concurrent.futures import ProcessPoolExecutor

from kaggle_environments import make

DEFAULT_SEEDS = list(range(20))
OPPONENTS = ["starter", "random", "pass"]


def play(agent, opponent="starter", seed=0, steps=720, want_env=False,
         act_timeout=None):
    """One episode. Returns (our bank, their bank).

    `act_timeout` raises the per-turn limit so a planner that is too slow for the
    competition can still be measured for quality. The real rules give one second
    a turn plus a 60 second cumulative overage pool, and an agent is only killed
    once a turn's excess exhausts that pool -- so a local run that never trips it
    is measuring the agent, not the clock. Raising this hides that signal, so use
    `timed_out` below to check afterwards.
    """
    config = {"episodeSteps": steps, "seed": seed}
    if act_timeout is not None:
        config["actTimeout"] = act_timeout
    env = make("kaggriculture", configuration=config, debug=False)
    env.run([agent, opponent])
    final = env.steps[-1]
    banks = [s.observation["farms"][i]["money"] for i, s in enumerate(final)]
    return (banks[0], banks[1], env) if want_env else (banks[0], banks[1])


def timed_out(env):
    """Did either agent run out of clock during this episode?

    A timed-out turn is recorded as a DeadlineExceeded action, and the overage
    pool is drained rather than the episode stopping, so a slow agent degrades
    quietly instead of failing. Any measurement taken without checking this may
    be reporting a crippled agent.
    """
    return [any(str(s.status) not in ("ACTIVE", "DONE", "INACTIVE")
                for s in step)
            for step in [env.steps[-1]]][0]


def overage_left(env, player=0):
    """Seconds of the 60s overage pool still unspent at the end."""
    obs = env.steps[-1][player].observation
    return obs.get("remainingOverageTime")


def _one(args):
    factory, opponent, seed, steps, act_timeout = args
    return (opponent, seed) + play(factory(), opponent, seed, steps,
                                   act_timeout=act_timeout)


def evaluate(factory, seeds=None, opponents=None, steps=720, workers=None,
             act_timeout=None):
    """Run `factory()` (a zero-arg callable returning an agent) over the grid.

    A factory rather than an agent instance because agents may hold per-episode
    state and the runs are spread across processes.
    """
    seeds = DEFAULT_SEEDS if seeds is None else seeds
    opponents = OPPONENTS if opponents is None else opponents
    jobs = [(factory, o, s, steps, act_timeout)
            for o in opponents for s in seeds]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_one, jobs))

    by_opp = {}
    for opp, seed, us, them in rows:
        by_opp.setdefault(opp, []).append((seed, us, them))

    report = {}
    for opp, results in by_opp.items():
        ours = [u for _, u, _ in results]
        wins = sum(1 for _, u, t in results if u > t)
        report[opp] = {
            "mean": statistics.mean(ours),
            "median": statistics.median(ours),
            "min": min(ours),
            "max": max(ours),
            "winrate": wins / len(results),
            "n": len(results),
        }
    allv = [u for r in by_opp.values() for _, u, _ in r]
    report["OVERALL"] = {
        "mean": statistics.mean(allv),
        "median": statistics.median(allv),
        "min": min(allv),
        "max": max(allv),
        "winrate": sum(r["winrate"] * r["n"] for k, r in report.items()) / len(allv),
        "n": len(allv),
    }
    return report


def print_report(report, label=""):
    if label:
        print(f"== {label}")
    head = f"{'opponent':10s} {'mean':>9s} {'median':>9s} {'min':>9s} {'max':>9s} {'win%':>6s}"
    print(head)
    print("-" * len(head))
    for opp, r in report.items():
        print(f"{opp:10s} {r['mean']:9,.0f} {r['median']:9,.0f} "
              f"{r['min']:9,.0f} {r['max']:9,.0f} {r['winrate']*100:5.0f}%")


# --- レシピの逐日シミュレーション ---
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
