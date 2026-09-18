"""The layered heuristic: savings -> local search -> simulated annealing."""

from __future__ import annotations

import random
import time

from ..model import make_solution
from .annealing import anneal
from .base import RoutingSolver
from .local_search import descend
from .moves import RouteState
from .savings import savings_routes


class HeuristicSolver(RoutingSolver):
    """Savings construction, optionally improved by local search and SA.

    ``layers`` picks how far to go: ``"savings"``, ``"ls"`` or ``"sa"``.
    SA runs for ``time_limit`` seconds when given, otherwise for
    ``iters_per_customer * n`` iterations.
    """

    def __init__(self, layers: str = "sa", n_neighbors: int = 30, iters_per_customer: int = 2000):
        if layers not in ("savings", "ls", "sa"):
            raise ValueError(layers)
        self.layers = layers
        self.n_neighbors = n_neighbors
        self.iters_per_customer = iters_per_customer
        self.name = {"savings": "savings", "ls": "savings+ls", "sa": "savings+ls+sa"}[layers]

    def solve(self, inst, time_limit=None, seed=0):
        t0 = time.perf_counter()
        rng = random.Random(seed)
        routes = savings_routes(inst)
        info = {}
        if self.layers != "savings" and inst.n_customers > 1:
            state = RouteState(inst, routes, self.n_neighbors)
            descend(state, rng)
            if self.layers == "sa":
                remaining = None
                if time_limit is not None:
                    remaining = max(0.0, time_limit - (time.perf_counter() - t0)) * 0.95
                iters = None if remaining is not None else self.iters_per_customer * inst.n_customers
                info = anneal(state, rng, iterations=iters, time_limit=remaining)
                descend(state, rng)
            routes = state.interiors()
        return make_solution(inst, routes, solver=self.name, runtime_s=time.perf_counter() - t0,
                             meta={"seed": seed, **info})
