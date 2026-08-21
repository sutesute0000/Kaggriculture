"""Time-indexed MILP for finite-horizon capital allocation.

The investment layer decides only *what to start and when*::

    x[i, t] = integer units of investment project i started on day t

Each project supplies deterministic age-indexed land occupancy and harvests.
Land capacity and land cost are fixed external time series. Product values are
also external: the sales layer provides one value for the objective and a
separate liquidation value/date for the daily cash constraints.

No coordinate, route, headcount, travel, or operation-capacity concept belongs
in this module.

For every day t the model enforces::

    sum(i, s <= t) a[i, t-s] x[i, s] + background_land[t] <= A[t]

    B[t] = B[t-1] + CashIn[t] - InvestmentCost[t] - LandCost[t]
    B[t] >= 0

``CashIn`` is positive. Economic value and cash value deliberately differ: a
unit may be worth 120 in the objective but contribute only 50, on a later day,
to liquidity.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
import re
import time
from typing import Callable, Iterable, Mapping

import pulp


DAYS = 30
_TOL = 1e-6


def _finite_non_negative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _day(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True, slots=True)
class Harvest:
    """One deterministic output from a project at ``age`` after its start."""

    product: str
    age: int
    quantity: float

    def __post_init__(self):
        if not isinstance(self.product, str) or not self.product:
            raise ValueError("product must be a non-empty string")
        object.__setattr__(self, "age", _day(self.age, "harvest age"))
        quantity = _finite_non_negative(self.quantity, "harvest quantity")
        if quantity == 0:
            raise ValueError("harvest quantity must be positive")
        object.__setattr__(self, "quantity", quantity)


@dataclass(frozen=True, slots=True)
class InvestmentProject:
    """A deterministic investment project used by the MILP.

    ``land_occupancy`` accepts either ``{age: tiles}`` or an age-indexed
    sequence. It is normalised to sorted ``(age, tiles)`` pairs so the object is
    immutable and safe to reuse between rolling solves. Normally each entry is
    one, but allowing a general coefficient keeps the core faithful to
    ``a[i, tau]``.

    ``investment_cost`` is paid once, on the start day.
    """

    project_id: str
    investment_cost: float
    land_occupancy: object
    labour: object = ()       # {age: turns} the tile costs on that day
    harvests: tuple[Harvest, ...] = ()
    operating_costs: object = ()

    def __post_init__(self):
        if not isinstance(self.project_id, str) or not self.project_id:
            raise ValueError("project_id must be a non-empty string")
        object.__setattr__(
            self, "investment_cost",
            _finite_non_negative(self.investment_cost, "investment_cost"))

        source = self.land_occupancy
        if isinstance(source, Mapping):
            raw = source.items()
        else:
            try:
                raw = enumerate(source)
            except TypeError as exc:
                raise TypeError(
                    "land_occupancy must be a mapping or age-indexed sequence"
                ) from exc

        occupancy = []
        for age, tiles in raw:
            age = _day(age, "occupancy age")
            tiles = _finite_non_negative(tiles, "occupancy")
            if tiles:
                occupancy.append((age, tiles))
        occupancy.sort()
        if not occupancy or occupancy[0][0] != 0 or occupancy[0][1] <= 0:
            raise ValueError("a project must occupy land on age 0")
        if len({age for age, _ in occupancy}) != len(occupancy):
            raise ValueError("land_occupancy ages must be unique")
        object.__setattr__(self, "land_occupancy", tuple(occupancy))

        try:
            harvests = tuple(self.harvests)
        except TypeError as exc:
            raise TypeError("harvests must be iterable") from exc
        if not all(isinstance(h, Harvest) for h in harvests):
            raise TypeError("harvests must contain Harvest values")
        object.__setattr__(
            self, "harvests",
            tuple(sorted(harvests, key=lambda h: (h.age, h.product))))

        cost_source = self.operating_costs
        if isinstance(cost_source, Mapping):
            raw_costs = cost_source.items()
        else:
            try:
                raw_costs = enumerate(cost_source)
            except TypeError as exc:
                raise TypeError(
                    "operating_costs must be a mapping or age-indexed sequence"
                ) from exc
        operating_costs = []
        for age, cost in raw_costs:
            age = _day(age, "operating-cost age")
            cost = _finite_non_negative(cost, "operating cost")
            if cost:
                operating_costs.append((age, cost))
        operating_costs.sort()
        if len({age for age, _ in operating_costs}) != len(operating_costs):
            raise ValueError("operating_cost ages must be unique")
        object.__setattr__(self, "operating_costs", tuple(operating_costs))

        labour = self.labour
        if hasattr(labour, "items"):
            labour = tuple(labour.items())
        else:
            labour = tuple(enumerate(labour))
        object.__setattr__(self, "labour", tuple(sorted(
            (int(a), float(t)) for a, t in labour if t)))

    def occupancy(self, age):
        """Land used at an elapsed project age."""

        if age < 0:
            return 0.0
        return next((tiles for a, tiles in self.land_occupancy if a == age), 0.0)

    def turns(self, age):
        """Unit-turns this tile costs on the day it is `age` days old.

        The CSV's action count for that cell, plus the travel a visit costs.
        Zero on a rest day: the table has no operations, so nobody walks there.
        """

        if age < 0:
            return 0.0
        return next((t for a, t in self.labour if a == age), 0.0)

    def cash_out(self, age):
        """Deterministic cash outflow at an elapsed project age."""

        if age < 0:
            return 0.0
        operating = next(
            (cost for a, cost in self.operating_costs if a == age), 0.0)
        return operating + (self.investment_cost if age == 0 else 0.0)


class SolveStatus(str, Enum):
    OPTIMAL = "Optimal"           # gap closed: the solver proved it
    FEASIBLE = "Feasible"         # an incumbent, gap still open at the limit
    INFEASIBLE = "Infeasible"
    UNBOUNDED = "Unbounded"
    NOT_SOLVED = "Not Solved"
    ERROR = "Error"


@dataclass(slots=True)
class InvestmentPlan:
    """Typed result of one investment solve.

    ``OPTIMAL`` means the solver closed the gap. An incumbent found before a
    time limit is ``FEASIBLE``: it is still executed -- there is no fallback
    investor -- but recording it as optimal would make the search look finished
    when it was only interrupted. Having a schedule and having a proof are
    different facts and are stored as different fields.
    """

    status: SolveStatus
    today: int
    proven_optimal: bool = True
    mip_gap: float | None = None      # relative gap reported by the solver
    dual_bound: float | None = None   # best bound; the incumbent cannot beat it
    solve_time: float | None = None   # wall seconds spent in the solver
    schedule: dict[tuple[str, int], int] = field(default_factory=dict)
    objective_value: float | None = None
    cash_balance: dict[int, float] = field(default_factory=dict)
    land_used: dict[int, float] = field(default_factory=dict)
    message: str = ""

    @property
    def starts_today(self):
        return {
            project_id: units
            for (project_id, day), units in self.schedule.items()
            if day == self.today and units > 0
        }

    @property
    def executable(self):
        """A schedule exists and may be acted on -- proven or not."""
        return self.status in (SolveStatus.OPTIMAL, SolveStatus.FEASIBLE)

    @property
    def best_bound(self):
        return self.dual_bound


def _normalise_series(days, values, name, default=None):
    values = {} if values is None else dict(values)
    out = {}
    for day in days:
        if day not in values:
            if default is None:
                raise ValueError(f"{name} is missing day {day}")
            value = default
        else:
            value = values[day]
        out[day] = _finite_non_negative(value, f"{name}[{day}]")
    extra = set(values) - set(days)
    if extra:
        for day in extra:
            _day(day, f"{name} day")
    return out


def _optimality(problem, elapsed, limit):
    """(proven, relative gap, dual bound) as reported by the solver itself.

    Elapsed time is not an optimality proof -- it says the solve stopped, not why.
    HiGHS exposes its own model status plus the MIP gap and best bound, so the
    question is answered from the search tree rather than the clock. The
    behaviour is specific to this solver and interface: another backend, or a
    PuLP release that does not surface `solverModel`, needs its own reading, and
    the time-based check below is only the fallback for that case.
    """
    model = getattr(problem, "solverModel", None)
    try:
        info = model.getInfo()
        gap = float(getattr(info, "mip_gap", float("nan")))
        bound = float(getattr(info, "mip_dual_bound", float("nan")))
        status = str(model.getModelStatus())
        if gap == gap:                      # not NaN
            proven = gap <= 1e-6 and "TimeLimit" not in status
            # HiGHS minimises internally, so a maximisation's bound comes back
            # negated; report it in the caller's own sense.
            if bound == bound and problem.sense == pulp.LpMaximize:
                bound = -bound
            return proven, gap, (bound if bound == bound else None)
    except Exception:
        pass
    return elapsed < limit * 0.95, None, None


def _status(problem):
    label = pulp.LpStatus.get(problem.status, "Not Solved")
    return {
        "Optimal": SolveStatus.OPTIMAL,
        "Infeasible": SolveStatus.INFEASIBLE,
        "Unbounded": SolveStatus.UNBOUNDED,
        "Not Solved": SolveStatus.NOT_SOLVED,
        "Undefined": SolveStatus.NOT_SOLVED,
    }.get(label, SolveStatus.NOT_SOLVED)


def _safe_name(value):
    return re.sub(r"[^A-Za-z0-9_]", "_", value)


def optimize_investment(
        projects: Iterable[InvestmentProject],
        *,
        today: int,
        final_day: int,
        initial_cash: float,
        land_capacity: Mapping[int, float],
        economic_value: Callable[[str, int], float],
        cash_value: Callable[[str, int], float],
        cash_realization_day: Callable[[str, int], int],
        land_cost: Mapping[int, float] | None = None,
        background_occupancy: Mapping[int, float] | None = None,
        exogenous_cash_in: Mapping[int, float] | None = None,
        exogenous_cash_out: Mapping[int, float] | None = None,
        labour_capacity: Mapping[int, float] | None = None,
        standing_labour: Mapping[int, float] | None = None,
        harvest_limit: Mapping[str, float] | None = None,
        revenue_curve: Mapping[str, object] | None = None,
        revenue_timing: Mapping[tuple[str, int], float] | None = None,
        time_limit: float = 2.0,
        lexicographic: bool = True,
        objective_quantum: float | None = None,
        solver_backend: str = "highs",
) -> InvestmentPlan:
    """Solve the finite-horizon investment problem.

    The three product-value callables are the sole sales-layer contract. For a
    harvest of product ``p`` on day ``h``:

    - ``economic_value(p, h)`` enters the objective;
    - ``cash_value(p, h)`` enters liquidity exactly once;
    - ``cash_realization_day(p, h)`` selects the day it becomes cash.

    Existing farm cash flows are passed as ``exogenous_cash_in`` and
    ``exogenous_cash_out``. Existing land commitments are passed separately as
    ``background_occupancy`` and therefore cannot be mistaken for free capacity.

    This is a finite-horizon model: occupancy, costs and outputs after
    ``final_day`` do not exist in the problem.  A caller that attaches a
    terminal salvage value or a continuation liability must expose it explicitly
    through the value/cash series rather than relying on an implicit tail.
    """

    today = _day(today, "today")
    final_day = _day(final_day, "final_day")
    if final_day < today:
        return InvestmentPlan(SolveStatus.OPTIMAL, today, objective_value=0.0,
                              solve_time=0.0)
    initial_cash = _finite_non_negative(initial_cash, "initial_cash")
    time_limit = _finite_non_negative(time_limit, "time_limit")
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")
    if solver_backend not in {"cbc", "highs"}:
        raise ValueError("solver_backend must be 'cbc' or 'highs'")
    if objective_quantum is not None:
        objective_quantum = _finite_non_negative(
            objective_quantum, "objective_quantum")
        if objective_quantum <= 0:
            raise ValueError("objective_quantum must be positive")
    if not callable(economic_value) or not callable(cash_value) \
            or not callable(cash_realization_day):
        raise TypeError("sales values must be callable")

    projects = tuple(projects)
    if not all(isinstance(p, InvestmentProject) for p in projects):
        raise TypeError("projects must contain InvestmentProject values")
    ids = [p.project_id for p in projects]
    if len(ids) != len(set(ids)):
        raise ValueError("project_id values must be unique")

    days = tuple(range(today, final_day + 1))
    capacity = _normalise_series(days, land_capacity, "land_capacity")
    fixed_land_cost = _normalise_series(days, land_cost, "land_cost", 0.0)
    background = _normalise_series(
        days, background_occupancy, "background_occupancy", 0.0)
    outside_cash = _normalise_series(
        days, exogenous_cash_in, "exogenous_cash_in", 0.0)
    outside_spend = _normalise_series(
        days, exogenous_cash_out, "exogenous_cash_out", 0.0)
    labour_capacity = _normalise_series(
        days, labour_capacity, "labour_capacity") if labour_capacity else None
    standing_labour = _normalise_series(
        days, standing_labour, "standing_labour", default=0.0)
    harvest_limit = dict(harvest_limit or {})
    for product, limit in tuple(harvest_limit.items()):
        if not isinstance(product, str) or not product:
            raise ValueError("harvest-limit products must be non-empty strings")
        harvest_limit[product] = _finite_non_negative(
            limit, f"harvest_limit[{product}]")

    # Cache the sales-layer values once, keeping one immutable planning snapshot.
    product_days = {
        (harvest.product, start + harvest.age)
        for project in projects
        for start in days
        for harvest in project.harvests
        if start + harvest.age <= final_day
    }
    values = {}
    for product, harvest_day in sorted(product_days):
        econ = _finite_non_negative(
            economic_value(product, harvest_day),
            f"economic_value[{product},{harvest_day}]")
        liquid = _finite_non_negative(
            cash_value(product, harvest_day),
            f"cash_value[{product},{harvest_day}]")
        realization = _day(
            cash_realization_day(product, harvest_day),
            f"cash_realization_day[{product},{harvest_day}]")
        if realization < harvest_day:
            raise ValueError("cash cannot be realized before harvest")
        values[product, harvest_day] = (econ, liquid, realization)

    problem = pulp.LpProblem("time_indexed_investment", pulp.LpMaximize)
    project_numbers = {
        project.project_id: number for number, project in enumerate(projects)
    }
    # Upper bounds, not just non-negativity. An integer variable with no ceiling
    # gives branch-and-bound nothing to branch against, and the LP relaxation is
    # correspondingly loose: the solve reached only 0.4% of optimum inside a 0.3s
    # budget and needed eight seconds to prove optimality. Nothing can start more
    # copies on a day than that day's free land divides into, and a project can
    # never be started more times than land allows across its own lifetime.
    x = {}
    for project in projects:
        age_zero = max(1, project.occupancy(0))
        for start in days:
            room = max(0.0, capacity[start] - background[start])
            x[project.project_id, start] = problem.add_variable(
                f"x_{project_numbers[project.project_id]}_"
                f"{_safe_name(project.project_id)}_{start}",
                lowBound=0, upBound=math.floor(room / age_zero),
                cat=pulp.LpInteger)
    # Land: sum_i,sum_s a[i,t-s] x[i,s] + standing[t] <= A[t].
    land_expr = {}
    for day in days:
        used = pulp.lpSum(
            project.occupancy(day - start) * x[project.project_id, start]
            for project in projects
            for start in days
            if start <= day and project.occupancy(day - start)
        )
        land_expr[day] = used + background[day]
        problem += land_expr[day] <= capacity[day], f"land_{day}"

    # Labour: what the plan asks the farm to do has to fit in a day.
    #
    # Requirements 2.15. A single scalar -- unit-turns available -- and nothing
    # about routes, who goes where, or how many hands to hire today. Without it
    # the plan asked for 1,497 cells a season, operations reached 68.9% of them,
    # and sixty-seven animals a season walked off unfed. Route packing was
    # already at 91.4% of capacity, so the shortfall was not something better
    # routing could recover: fifteen units times twenty-two turns is a physical
    # ceiling and the plan was above it.
    #
    # Convolution in `t - s`, exactly like the land constraint: a project
    # started on day s costs `turns(t - s)` on day t.
    if labour_capacity:
        for day in days:
            work = pulp.lpSum(
                project.turns(day - start) * x[project.project_id, start]
                for project in projects
                for start in days
                if start <= day and project.turns(day - start)
            )
            problem += work + standing_labour[day] <= labour_capacity[day], \
                f"labour_{day}"

    # Harvest terms are reused by objective and cash realization.
    harvest_terms = []
    for project in projects:
        for start in days:
            variable = x[project.project_id, start]
            for harvest in project.harvests:
                harvest_day = start + harvest.age
                if harvest_day > final_day:
                    continue
                econ, liquid, realization = values[harvest.product, harvest_day]
                harvest_terms.append(
                    (variable, harvest.quantity, harvest_day,
                     econ, liquid, realization, harvest.product))

    # A scalar v_hat is a local linearisation of a concave sales problem.  The
    # sales layer may bound the quantity over which that coefficient is valid;
    # this is a price-model trust region, not an operations-capacity throttle.
    for key in dict(revenue_timing or {}):
        if not (isinstance(key, tuple) and len(key) == 2
                and isinstance(key[0], str) and isinstance(key[1], int)
                and not isinstance(key[1], bool)):
            raise TypeError(
                "revenue_timing must be keyed by (product, production day); "
                f"got {key!r}")

    curve_products = {
        product for product, pieces in dict(revenue_curve or {}).items()
        if any(w > 0 for w, _ in pieces)
    }
    for limit_number, (product, limit) in enumerate(harvest_limit.items()):
        if product in curve_products:
            continue   # the curve already prices the volume; a scalar cap on
                       # top of it would bind twice
        planned = pulp.lpSum(
            harvest.quantity * x[project.project_id, start]
            for project in projects
            for start in days
            for harvest in project.harvests
            if harvest.product == product
            and start + harvest.age <= final_day
        )
        problem += planned <= limit, \
            f"harvest_limit_{limit_number}_{_safe_name(product)}"

    # Cash recurrence. CashIn is added, never subtracted.
    balance_vars = {}
    previous = initial_cash
    for day in days:
        cash_in = outside_cash[day] + pulp.lpSum(
            quantity * liquid * variable
            for variable, quantity, _, _, liquid, realization, _ in harvest_terms
            if realization == day
        )
        investment = pulp.lpSum(
            project.cash_out(day - start) * x[project.project_id, start]
            for project in projects
            for start in days
            if start <= day and project.cash_out(day - start)
        )
        balance = problem.add_variable(f"cash_{day}", lowBound=0)
        problem += balance == (
            previous + cash_in - investment - fixed_land_cost[day]
            - outside_spend[day]
        ), f"cash_flow_{day}"
        balance_vars[day] = balance
        previous = balance

    # A concave sales curve, when the sales layer supplies one, replaces the
    # scalar price for that product.
    #
    # A constant v_hat gives the objective no interior optimum: above marginal
    # cost the plan produces until some cap stops it, and at the cap another unit
    # is worth exactly nothing -- so free land and idle cash buy nothing and the
    # schedule simply ends. Segments of strictly decreasing slope put the real
    # curve in, and production stops where marginal revenue meets marginal cost.
    # No integer variables are needed: maximising, the solver fills the steep
    # segments first on its own.
    curves = {
        product: [(float(w), float(m)) for w, m in pieces if w > 0]
        for product, pieces in dict(revenue_curve or {}).items()
    }
    curves = {p: pieces for p, pieces in curves.items() if pieces}
    timing = {k: float(v) for k, v in dict(revenue_timing or {}).items()}

    # New production only, kept by the day it lands. Standing output is already
    # inside the baseline the curve is anchored at; counting it again here would
    # price it twice -- once as the market it displaced, once as revenue the plan
    # created.
    produced = {}
    for product in curves:
        for day in days:
            produced[product, day] = pulp.lpSum(
                quantity * variable
                for variable, quantity, harvest_day, _, _, _, term_product
                in harvest_terms
                if term_product == product and harvest_day == day
            )

    # Each segment is a slice of one season-long demand curve and may be sold
    # once, from whichever day's production the plan chooses. That shared width
    # is what makes the plan pay for its own market impact: give every day its
    # own private copy of the curve instead and the steep opening gets resold
    # thirty times -- measured at 2.44x the true revenue of the same schedule,
    # $218,228 credited against $89,551 actually obtainable.
    #
    # Timing still moves the price, through `revenue_timing`: a factor per
    # (product, day) carrying how far that day's predicted baseline -- standing
    # output, the opponent, the town -- has already pushed the market down.
    # Selling into an emptier day is worth more, and the solver chooses the day.
    curve_terms = []
    for product, pieces in curves.items():
        sellable_days = [d for d in days if (product, d) in timing]
        sold_on = {d: [] for d in sellable_days}
        for index, (width, slope) in enumerate(pieces):
            slots = []
            for day in sellable_days:
                slot = problem.add_variable(
                    f"sell_{_safe_name(product)}_{day}_{index}",
                    lowBound=0, upBound=width)
                slots.append(slot)
                sold_on[day].append(slot)
                curve_terms.append(slope * timing[product, day] * slot)
            if slots:
                problem += pulp.lpSum(slots) <= width, \
                    f"segment_width_{_safe_name(product)}_{index}"
        for day in sellable_days:
            problem += pulp.lpSum(sold_on[day]) <= produced[product, day], \
                f"sell_within_harvest_{_safe_name(product)}_{day}"

    economic_return = pulp.lpSum(
        [quantity * econ * variable
         for variable, quantity, _, econ, _, _, term_product in harvest_terms
         if term_product not in curves]
        + curve_terms
    )
    investment_outlay = pulp.lpSum(
        project.cash_out(day - start) * x[project.project_id, start]
        for project in projects
        for start in days
        for day in days
        if start <= day and project.cash_out(day - start)
    )
    primary_objective = economic_return - investment_outlay
    delay = pulp.lpSum(
        (start - today) * variable
        for (_, start), variable in x.items()
    )
    total_starts = pulp.lpSum(x.values())
    if x:
        minimum_age_zero_occupancy = min(
            project.occupancy(0) for project in projects)
        daily_start_bounds = {
            day: math.floor(
                max(0.0, capacity[day] - background[day])
                / minimum_age_zero_occupancy)
            for day in days
        }
        total_start_bound = sum(daily_start_bounds.values())
        delay_bound = sum(
            (day - today) * daily_start_bounds[day] for day in days)
        # Earliest start is the second priority.  Among schedules with the same
        # total delay, fewer starts removes economically neutral age-0 projects.
        secondary = delay * (total_start_bound + 1) + total_starts
        secondary_bound = (
            delay_bound * (total_start_bound + 1) + total_start_bound)
    else:
        secondary = delay
        secondary_bound = 0
    # The integer-tick tie-break assumes every objective variable is integer.
    # The curve's sell variables are continuous, so with a curve in play the
    # exact two-pass lexicographic path is used instead.
    scaled_tie_break = bool(
        lexicographic and objective_quantum is not None and x
        and not curve_products)
    if scaled_tie_break:
        # Every x is integer.  If every monetary coefficient is an integer
        # multiple of objective_quantum, the primary objective can be expressed
        # in integer ticks.  One tick is then made larger than the greatest
        # possible total-delay difference, giving an exact lexicographic solve
        # in one solver invocation.
        tick_terms = []
        for variable, coefficient in primary_objective.items():
            ticks = coefficient / objective_quantum
            rounded = round(ticks)
            if abs(ticks - rounded) > 1e-5:
                raise ValueError(
                    "primary objective coefficient is not an integer multiple "
                    "of objective_quantum")
            tick_terms.append(rounded * variable)
        primary_ticks = pulp.lpSum(tick_terms)
        problem += (secondary_bound + 1) * primary_ticks - secondary
    elif lexicographic and x and curve_products:
        # Only when a concave sales curve is in play. Its continuous sell
        # variables cannot be written in integer ticks, so the exact tie-break
        # above does not apply, and the remaining exact option -- a second solve
        # pinned to the first one's optimum -- tripled the time to close the gap
        # (2.7s to 8.4s on a 30-day plan).
        #
        # Without a curve the exact two-stage path below still runs: this
        # approximation is a concession to the curve, not a replacement for
        # lexicographic optimisation in general.
        #
        # A small penalty on lateness gets the same preference in one solve. The
        # weight is scaled so the whole penalty cannot reach one part in a
        # million of the objective, far below any difference between genuinely
        # distinct plans, but still enough to separate schedules the primary
        # objective scores identically.
        scale = max(1.0, abs(sum(abs(c) for c in primary_objective.values())))
        epsilon = scale * 1e-6 / max(1.0, secondary_bound)
        problem += primary_objective - epsilon * secondary
        lexicographic = False      # the preference is already in the objective
    else:
        problem += primary_objective

    stage_limit = (time_limit / 2
                   if lexicographic and not scaled_tie_break else time_limit)
    if solver_backend == "cbc":
        solver = pulp.PULP_CBC_CMD(
            msg=False, timeLimit=max(0.01, stage_limit), threads=1)
    else:
        solver = pulp.HiGHS(msg=False, timeLimit=max(0.01, stage_limit))
    _t0 = time.perf_counter()
    try:
        problem.solve(solver)
    except Exception as exc:
        return InvestmentPlan(
            SolveStatus.ERROR, today, message=f"primary solve failed: {exc}")

    elapsed = time.perf_counter() - _t0
    proven, gap, bound = _optimality(problem, elapsed, stage_limit)
    first_status = _status(problem)
    if first_status is not SolveStatus.OPTIMAL:
        return InvestmentPlan(first_status, today, proven_optimal=proven,
                              mip_gap=gap, dual_bound=bound, solve_time=elapsed,
                              message="primary solve not optimal")
    optimum = float(pulp.value(primary_objective) or 0.0)

    def value(expression):
        result = pulp.value(expression)
        return float(result or 0.0)

    def snapshot_schedule():
        schedule = {}
        for key, variable in x.items():
            units = int(round(value(variable)))
            if units > 0:
                schedule[key] = units
        return schedule

    # Keep the proven economic optimum.  The tie-break is a refinement, not a
    # reason to discard an otherwise executable optimum when its second solve
    # times out.
    primary_schedule = snapshot_schedule()
    primary_cash = {day: value(balance_vars[day]) for day in days}
    primary_land = {day: value(land_expr[day]) for day in days}

    def primary_plan(message):
        return InvestmentPlan(
            status=(SolveStatus.OPTIMAL if proven else SolveStatus.FEASIBLE),
            today=today,
            proven_optimal=proven,
            mip_gap=gap,
            dual_bound=bound,
            solve_time=elapsed,
            schedule=primary_schedule,
            objective_value=optimum,
            cash_balance=primary_cash,
            land_used=primary_land,
            message=message,
        )

    if lexicographic and x and not scaled_tie_break:
        # Preserve the economic optimum, then select its earliest schedule.
        problem += primary_objective >= optimum - _TOL, "primary_optimum"
        problem.sense = pulp.LpMinimize
        problem.setObjective(secondary)
        try:
            problem.solve(solver)
        except Exception as exc:
            return primary_plan(
                f"economic optimum kept; lexicographic solve failed: {exc}")
        second_status = _status(problem)
        if second_status is not SolveStatus.OPTIMAL:
            return primary_plan(
                "economic optimum kept; lexicographic solve not optimal")

    schedule = snapshot_schedule()

    return InvestmentPlan(
        status=(SolveStatus.OPTIMAL if proven else SolveStatus.FEASIBLE),
        today=today,
        proven_optimal=proven,
        mip_gap=gap,
        dual_bound=bound,
        solve_time=time.perf_counter() - _t0,
        schedule=schedule,
        objective_value=optimum,
        cash_balance={day: value(balance_vars[day]) for day in days},
        land_used={day: value(land_expr[day]) for day in days},
    )


def project_from_recipe(
        recipe, *, horizon=DAYS, project_id=None, input_costs=None,
):
    """Adapt a verified recipe to deterministic investment coefficients.

    Main-product yields come from ``Recipe.units``. A
    ``COLLECT_FERTILIZER`` operation is represented as a second output, so the
    core can value multi-output livestock without knowing anything about routes
    or coordinates.
    """

    horizon = _day(horizon, "horizon")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    occupancy = {
        age: 1.0
        for age in range(horizon)
        if recipe.perpetual or age < recipe.occupancy()
    }
    from . import investment
    labour = investment.project_labour(recipe, horizon)
    input_costs = dict(input_costs or {})
    required_inputs = set()
    for age in range(horizon):
        if age < len(recipe.ops):
            priced_ops = recipe.ops[age]
        elif recipe.perpetual:
            priced_ops = recipe.ops[-1]
        else:
            priced_ops = ()
        if "FEED" in priced_ops:
            required_inputs.add("WHEAT")
        if "FERTILIZE" in priced_ops:
            required_inputs.add("FERTILIZER")
    missing_inputs = required_inputs - set(input_costs)
    if missing_inputs:
        raise ValueError(
            "missing monetary input costs for "
            + ", ".join(sorted(missing_inputs)))
    harvests = []
    operating_costs = {}
    for age in range(horizon):
        units = recipe.units(age)
        if units:
            harvests.append(Harvest(recipe.product, age, units))
        if age < len(recipe.ops):
            ops = recipe.ops[age]
        elif recipe.perpetual:
            ops = recipe.ops[-1]
        else:
            ops = ()
        if "COLLECT_FERTILIZER" in ops:
            harvests.append(Harvest("FERTILIZER", age, 1))
        if "FEED" in ops:
            operating_costs[age] = operating_costs.get(age, 0) \
                + _finite_non_negative(input_costs.get("WHEAT", 0),
                                       "WHEAT input cost")
        if "FERTILIZE" in ops:
            operating_costs[age] = operating_costs.get(age, 0) \
                + _finite_non_negative(input_costs.get("FERTILIZER", 0),
                                       "FERTILIZER input cost")
    return InvestmentProject(
        project_id=project_id or recipe.key,
        investment_cost=recipe.unit_cost,
        land_occupancy=occupancy,
        labour=labour,
        harvests=tuple(harvests),
        operating_costs=operating_costs,
    )


__all__ = [
    "DAYS",
    "Harvest",
    "InvestmentPlan",
    "InvestmentProject",
    "SolveStatus",
    "optimize_investment",
    "project_from_recipe",
]
