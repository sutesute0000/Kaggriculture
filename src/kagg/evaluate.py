"""Phase 0: the evaluation harness. Nothing else is trustworthy without it.

Runs an agent over a fixed seed set against a fixed opponent pool and reports the
mean final bank. Every later change -- a new recipe, an LP tweak, a routing fix --
has to beat the current number here before it is worth keeping.

Seeds are fixed so two runs are comparable: the only randomness in an episode is
which town shops unlock (every 3 days, drawn with replacement) and weed spawns,
both of which swing revenue a lot, so unseeded comparisons are noise.
"""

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
