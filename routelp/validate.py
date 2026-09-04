"""Independent feasibility checker.

Every plan the system produces goes through :func:`check`. It recomputes
everything from the instance and trusts nothing the solver reports:

* every route starts and ends at the depot and visits it nowhere else
* every customer is delivered exactly once (no misses, no duplicates)
* no vehicle carries more than its capacity
* the reported cost equals the cost recomputed from the matrix

A plan that fails is a bug, never a result.
"""

from __future__ import annotations

from collections import Counter

from .model import CVRPInstance, Solution, route_cost


class InfeasiblePlan(AssertionError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def check(inst: CVRPInstance, sol: Solution, rel_tol: float = 1e-9,
          max_vehicles: int | None = None) -> list[str]:
    """Return a list of violations (empty when the plan is feasible)."""
    errors: list[str] = []
    n = inst.n_customers
    seen: Counter[int] = Counter()
    total = 0.0
    for k, route in enumerate(sol.routes):
        if len(route) < 2 or route[0] != 0:
            errors.append(f"route {k} does not start at the depot: {route[:3]}")
        if len(route) < 2 or route[-1] != 0:
            errors.append(f"route {k} does not return to the depot: {route[-3:]}")
        interior = route[1:-1] if len(route) >= 2 else route
        if 0 in interior:
            errors.append(f"route {k} passes through the depot mid-route")
        load = 0
        for c in interior:
            if c == 0:
                continue
            if not (1 <= c <= n):
                errors.append(f"route {k} visits unknown customer {c}")
                continue
            seen[c] += 1
            load += int(inst.demand[c])
        if load > inst.capacity:
            errors.append(f"route {k} over capacity: load {load} > {inst.capacity}")
        if all(0 <= v <= n for v in route):
            total += route_cost(inst.dist, route)
    missing = [c for c in range(1, n + 1) if seen[c] == 0]
    dupes = [c for c, m in seen.items() if m > 1]
    if missing:
        errors.append(f"{len(missing)} customer(s) never delivered, e.g. {missing[:5]}")
    if dupes:
        errors.append(f"{len(dupes)} customer(s) delivered more than once, e.g. {dupes[:5]}")
    if max_vehicles is not None and sol.n_vehicles > max_vehicles:
        errors.append(f"uses {sol.n_vehicles} vehicles > {max_vehicles}")
    if not errors and abs(total - sol.cost) > rel_tol * max(1.0, abs(total)):
        errors.append(f"reported cost {sol.cost:.6f} != recomputed {total:.6f}")
    return errors


def assert_feasible(inst: CVRPInstance, sol: Solution, **kw) -> Solution:
    errors = check(inst, sol, **kw)
    if errors:
        raise InfeasiblePlan(errors)
    return sol
