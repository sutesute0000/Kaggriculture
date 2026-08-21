"""Phase 0 evaluation entry point.

    PYTHONPATH=src .venv/bin/python scripts/evaluate_agent.py [n_seeds]

Runs the tuned agent over a fixed seed set against every built-in opponent and
prints mean / median / min / max / win rate. Any change to recipes, layout,
routing or the LP has to move the OVERALL mean here to count as an improvement.
"""

import sys

from kagg.agent import EggEngine
from kagg.farm_agent import FarmAgent
from kagg.evaluate import evaluate, print_report


def tuned():
    """The generic valuation-driven agent -- the one to beat."""
    return FarmAgent(buy_land=False, max_hires=8, cash_reserve=400)


def baseline():
    """The hand-coded goose farm, kept as the regression reference."""
    return EggEngine(buy_land=False, max_hires=5, geese_per_day=2,
                     cash_reserve=400, coop_buffer=3)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print_report(evaluate(baseline, seeds=list(range(n))),
                 f"EggEngine (hard-coded goose farm)  {n} seeds x 3 opponents")
    print()
    print_report(evaluate(tuned, seeds=list(range(n))),
                 f"FarmAgent (valuation-driven)  {n} seeds x 3 opponents")
