"""Clarke-Wright savings construction (parallel version).

Start with one route per customer, 0 -> i -> 0. Joining the route that ends
at i with the route that starts at j saves

    s(i, j) = d(i, 0) + d(0, j) - d(i, j)

Sort all savings once, O(n^2 log n), then scan them in decreasing order and
merge whenever i ends one route, j starts another and the merged load fits.
With asymmetric travel times only the direction i -> j is merged; routes are
never reversed, since that would change their cost.
"""

from __future__ import annotations

import time

import numpy as np

from ..model import CVRPInstance, Solution, make_solution
from .base import RoutingSolver


def savings_routes(inst: CVRPInstance) -> list[list[int]]:
    D = inst.dist
    n = inst.n_customers
    q = inst.demand
    Q = inst.capacity
    if n == 0:
        return []
    c = np.arange(1, n + 1)
    S = D[c, 0][:, None] + D[0, c][None, :] - D[np.ix_(c, c)]
    np.fill_diagonal(S, -np.inf)
    flat = np.argsort(-S, axis=None, kind="stable")
    vals = S.ravel()[flat]
    flat = flat[vals > 0]

    route_of = list(range(n + 1))  # customer -> route id
    routes: dict[int, list[int]] = {i: [i] for i in range(1, n + 1)}
    load = {i: int(q[i]) for i in range(1, n + 1)}
    for f in flat.tolist():
        i, j = divmod(f, n)
        i += 1
        j += 1
        ri, rj = route_of[i], route_of[j]
        if ri == rj:
            continue
        a, b = routes[ri], routes[rj]
        if a[-1] != i or b[0] != j or load[ri] + load[rj] > Q:
            continue
        a.extend(b)
        load[ri] += load.pop(rj)
        for k in b:
            route_of[k] = ri
        del routes[rj]
    return list(routes.values())


class Savings(RoutingSolver):
    name = "savings"

    def solve(self, inst, time_limit=None, seed=0) -> Solution:
        t0 = time.perf_counter()
        return make_solution(inst, savings_routes(inst), solver=self.name,
                             runtime_s=time.perf_counter() - t0)
