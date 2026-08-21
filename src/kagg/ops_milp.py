"""The operations master problem: hire and route so the day's work all happens.

Minimum-cost set covering over a pool of candidate routes. Requirements 3.7:

    min  M * sum_b z_b  +  sum_k fib(k) w_k  +  sum_i,q c[i,q] BuySeg[i,q]

    (C1)  sum_{r contains b} y_r + z_b  >=  1        every cell gets served
    (C2)  sum_r y_r  <=  1 + sum_k w_k               routes <= units
    (C3)  w_k <= w_{k-1}                             hire cheapest-first
    (C5)  wages + purchases  <=  available cash
    (C7)  sum_q BuySeg[i,q] >= Need_i(y) - OnHand_i  buy what the plan consumes
    (C8)  sum_r Starts[p,r] y_r  <=  StartsToday[p]  cannot start more than asked

This layer does not decide *what* is worth doing. It decides who to hire and
where they walk so that all of it happens.

The previous shape maximised `sum V_b y_r - sum fib(k) w_k`, and the value term
did the damage. Of eighty-nine days that dropped work, seven could not afford
the hands and forty simply judged them not worth buying -- one of them holding
$40,179, able to hire fifteen units on wages alone, and fielding two. Late in a
season `marginal_npv` decays toward zero, so `V_b` decays with it and "hire
nobody" becomes optimal on exactly the days a farm still has crops to lose.

So coverage is a constraint now, not a preference. `z_b` is an elastic release
valve with one flat penalty `M` for every bundle alike -- large enough to beat
any wage the day could run up -- so the model minimises the *count* of work it
cannot reach, never choosing between one task and another on merit.

`>= 1` rather than `= 1`: an arbitrary column pool need not contain an exact
partition, and covering a tile twice is merely wasteful (the second unit finds
nothing to do), which the wage term already discourages.

(C3) is what makes the wage convex. The n-th hire of a day costs fib(n) and the
whole roster is cleared overnight, so without an ordering the model would take a
cheap seat and an expensive one interchangeably.

(C5) is not advisory: wages fall due the day they are incurred, and the
environment simply refuses an order the farm cannot pay for.

`price()` never appears. Purchase cost enters as a convex ladder (INV-9).
"""

import math
import time
from dataclasses import dataclass, field
from enum import Enum

import pulp


# Operations hires whatever the day needs; only cash bounds it (requirements
# 3.7.2). The investment layer plans against fourteen -- deliberately lower --
# so that a normal day fits and operations only exceeds it to catch up.
MAX_HIRES = 25


class SolveStatus(str, Enum):
    OPTIMAL = "Optimal"           # gap closed: the solver proved it
    FEASIBLE = "Feasible"         # an incumbent, gap still open at the limit
    INFEASIBLE = "Infeasible"
    UNBOUNDED = "Unbounded"
    NOT_SOLVED = "Not Solved"
    ERROR = "Error"


@dataclass
class MasterSolution:
    """What the master decided, and how sure it is."""

    status: SolveStatus
    routes: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    hires: int = 0
    purchases: dict = field(default_factory=dict)
    objective_value: float | None = None
    best_bound: float | None = None
    mip_gap: float | None = None
    solve_seconds: float | None = None
    solve_time: float | None = None
    timed_out: bool = False
    message: str = ""

    @property
    def units(self):
        return 1 + self.hires


def hire_cost(n_already_today):
    """Cost of the (n+1)-th hire of the day: fib(0)=1, fib(1)=1, fib(2)=2, ..."""
    a, b = 1, 1
    for _ in range(max(0, n_already_today)):
        a, b = b, a + b
    return a


def _solver(time_limit):
    return pulp.HiGHS(msg=False, timeLimit=time_limit)


def _optimality(problem, elapsed, limit):
    """(proven, gap, bound) from the solver, not from the clock.

    Elapsed time says the solve stopped, not why. Mirrors `invest_milp` so both
    layers report optimality the same way.
    """
    model = getattr(problem, "solverModel", None)
    try:
        info = model.getInfo()
        gap = float(getattr(info, "mip_gap", float("nan")))
        bound = float(getattr(info, "mip_dual_bound", float("nan")))
        status = str(model.getModelStatus())
        if gap == gap:
            proven = gap <= 1e-6 and "TimeLimit" not in status
            if bound == bound and problem.sense == pulp.LpMaximize:
                bound = -bound
            return proven, gap, (bound if bound == bound else None)
    except Exception:
        pass
    return elapsed < limit * 0.95, None, None


def _status(problem):
    return {
        "Optimal": SolveStatus.OPTIMAL,
        "Infeasible": SolveStatus.INFEASIBLE,
        "Unbounded": SolveStatus.UNBOUNDED,
        "Not Solved": SolveStatus.NOT_SOLVED,
    }.get(pulp.LpStatus.get(problem.status, "Not Solved"), SolveStatus.NOT_SOLVED)


def optimize_operations(
        bundles,
        columns,
        *,
        cash,
        bundle_items,
        bundle_starts,
        starts_today=None,
        on_hand=None,
        purchase_ladders=None,
        max_hires=MAX_HIRES,
        time_limit=1.0,
):
    """Solve one day's master problem over the given column pool.

    ``columns``            candidate routes, each a sequence of bundles
    ``bundle_items(b)``    {item: units} the bundle consumes (WHEAT / FERTILIZER)
    ``bundle_starts(b)``   {project: 1} if the bundle starts a new tile
    ``purchase_ladders``   {item: [(width, marginal cost), ...]}, convex.
                           Seeds and livestock appear here as a single segment
                           at their fixed price.
    """
    started = time.perf_counter()
    on_hand = dict(on_hand or {})
    starts_today = dict(starts_today or {})
    ladders = {k: list(v) for k, v in (purchase_ladders or {}).items()}
    columns = [list(r) for r in columns if r]
    if not columns:
        return MasterSolution(SolveStatus.OPTIMAL, dropped=list(bundles),
                              objective_value=0.0, solve_seconds=time_limit,
                              solve_time=0.0, message="no columns")

    problem = pulp.LpProblem("operations", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y_{i}", cat="Binary") for i in range(len(columns))]
    w = [pulp.LpVariable(f"w_{k}", cat="Binary") for k in range(1, max_hires + 1)]

    # (C1) every bundle gets served. `z` is the release valve, priced identically
    # for every bundle so no task is ever weighed against another on merit.
    reachable = {id(b): b for route in columns for b in route}
    z = {key: pulp.LpVariable(f"z_{key}", cat="Binary") for key in reachable}
    covering = {}
    for i, route in enumerate(columns):
        for b in route:
            covering.setdefault(id(b), []).append(y[i])
    for key, vs in covering.items():
        problem += pulp.lpSum(vs) + z[key] >= 1, f"cover_{key}"

    # (C2) one route per unit; the farmer is free, hands are hired.
    problem += pulp.lpSum(y) <= 1 + pulp.lpSum(w), "fleet"

    # (C3) hire cheapest-first, which is what makes the fib cost convex.
    for k in range(1, len(w)):
        problem += w[k] <= w[k - 1], f"hire_order_{k}"

    wages = pulp.lpSum(hire_cost(k) * w[k] for k in range(len(w)))

    # (C7) buy what the adopted routes will consume, less what is already held.
    buy_segments, purchase_cost = {}, []
    for item, ladder in ladders.items():
        seg = []
        for q, (width, marginal) in enumerate(ladder):
            v = pulp.LpVariable(f"buy_{item}_{q}", lowBound=0, upBound=width)
            seg.append(v)
            purchase_cost.append(marginal * v)
        buy_segments[item] = seg
        need = pulp.lpSum(
            bundle_items(b).get(item, 0) * y[i]
            for i, route in enumerate(columns) for b in route
            if bundle_items(b).get(item, 0)
        )
        problem += pulp.lpSum(seg) >= need - on_hand.get(item, 0), \
            f"need_{item}"

    # (C5) the day has to be payable out of today's purse. Every purchase is in
    # `purchase_cost`, netted against stock by (C7), so a seed already bought is
    # not charged again -- which it was, and it made the master refuse every
    # route from the moment procurement had run.
    problem += wages + pulp.lpSum(purchase_cost) <= max(0.0, cash), "cash"

    # (C8) never start more tiles of a project than the investment layer asked.
    per_project = {}
    for i, route in enumerate(columns):
        for b in route:
            for project, n in bundle_starts(b).items():
                per_project.setdefault(project, []).append(n * y[i])
    for project, terms in per_project.items():
        limit = starts_today.get(project)
        if limit is not None:
            problem += pulp.lpSum(terms) <= limit, f"starts_{project}"

    # Requirements 3.7: unreached work first, then the cost of reaching the rest.
    #
    # `M` only has to outrank anything the day could spend, so leaving a bundle
    # unserved is never cheaper than hiring for it. It is flat across bundles --
    # that is the whole point of the rewrite -- so the model minimises how many
    # cells go unserved and never picks which ones on their merits.
    penalty = 10.0 * (max(0.0, cash) + hire_cost(max_hires) * max_hires + 1.0)
    problem += (penalty * pulp.lpSum(z.values())
                + wages
                + pulp.lpSum(purchase_cost))

    try:
        problem.solve(_solver(time_limit))
    except Exception as exc:
        return MasterSolution(SolveStatus.ERROR, dropped=list(bundles),
                              solve_seconds=time_limit,
                              solve_time=time.perf_counter() - started,
                              message=f"solve failed: {exc}")

    elapsed = time.perf_counter() - started
    proven, gap, bound = _optimality(problem, elapsed, time_limit)
    status = _status(problem)
    if status is not SolveStatus.OPTIMAL:
        return MasterSolution(status, dropped=list(bundles), mip_gap=gap,
                              best_bound=bound, solve_seconds=time_limit,
                              solve_time=elapsed, timed_out=not proven,
                              message="master not optimal")

    chosen = [columns[i] for i in range(len(columns))
              if (pulp.value(y[i]) or 0) > 0.5]
    served = {id(b) for route in chosen for b in route}
    dropped = [b for b in bundles if id(b) not in served]
    hires = sum(1 for v in w if (pulp.value(v) or 0) > 0.5)
    purchases = {
        item: sum(pulp.value(v) or 0.0 for v in seg)
        for item, seg in buy_segments.items()
    }
    return MasterSolution(
        status=(SolveStatus.OPTIMAL if proven else SolveStatus.FEASIBLE),
        routes=chosen,
        dropped=dropped,
        hires=hires,
        purchases={k: int(math.ceil(v - 1e-9)) for k, v in purchases.items()},
        objective_value=float(pulp.value(problem.objective) or 0.0),
        best_bound=bound,
        mip_gap=gap,
        solve_seconds=time_limit,
        solve_time=elapsed,
        timed_out=not proven,
    )
