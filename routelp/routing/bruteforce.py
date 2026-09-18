"""Brute force references for testing: exact TSP order and exact tiny CVRP."""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations

from ..model import CVRPInstance, Solution, make_solution, route_cost


def best_order(dist, stops: list[int]) -> tuple[float, list[int]]:
    """Cheapest depot -> stops -> depot ordering by trying every permutation."""
    if not stops:
        return 0.0, []
    best = (float("inf"), [])
    first = stops[0]
    for perm in permutations(stops):
        c = route_cost(dist, [0, *perm, 0])
        if c < best[0]:
            best = (c, list(perm))
    return best


def solve_tiny_cvrp(inst: CVRPInstance) -> Solution:
    """Exact CVRP by enumerating set partitions (n <= ~8)."""
    n = inst.n_customers
    q, Q = inst.demand, inst.capacity
    full = (1 << n) - 1

    @lru_cache(maxsize=None)
    def tour(mask: int):
        stops = [i + 1 for i in range(n) if mask >> i & 1]
        if sum(q[s] for s in stops) > Q:
            return float("inf"), ()
        c, order = best_order(inst.dist, stops)
        return c, tuple(order)

    @lru_cache(maxsize=None)
    def best(mask: int):
        if mask == 0:
            return 0.0, ()
        low = mask & -mask  # the lowest customer must be in some route
        rest = mask ^ low
        result = (float("inf"), ())
        sub = rest
        while True:
            group = sub | low
            c, order = tour(group)
            if c < result[0]:
                c2, routes = best(mask ^ group)
                if c + c2 < result[0]:
                    result = (c + c2, (order, *routes))
            if sub == 0:
                break
            sub = (sub - 1) & rest
        return result

    cost, routes = best(full)
    return make_solution(inst, [list(r) for r in routes], solver="bruteforce", status="optimal")
