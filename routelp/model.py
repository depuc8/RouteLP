"""Core data types shared by every stage: CVRP instances and solutions.

Index 0 is always the depot (the hub). ``dist[i][j]`` is the cost of driving
from i to j and need not equal ``dist[j][i]``: one-way streets make city
travel times asymmetric.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CVRPInstance:
    name: str
    dist: np.ndarray  # (n+1, n+1) cost matrix, depot at index 0
    demand: np.ndarray  # (n+1,) integer demand, demand[0] == 0
    capacity: int
    coords: np.ndarray | None = None  # (n+1, 2), for plots only
    bks: float | None = None  # best known solution cost, if published
    min_vehicles: int | None = None
    node_ids: np.ndarray | None = None  # road-graph node behind each index

    @property
    def n_customers(self) -> int:
        return len(self.demand) - 1

    @property
    def customers(self) -> range:
        return range(1, len(self.demand))

    def lower_bound_vehicles(self) -> int:
        return int(np.ceil(self.demand[1:].sum() / self.capacity))

    def subset(self, customers: list[int], name: str | None = None) -> "CVRPInstance":
        """Instance on the depot plus the given customers (re-indexed 1..k)."""
        idx = np.array([0, *customers])
        return CVRPInstance(
            name=name or f"{self.name}-sub{len(customers)}",
            dist=self.dist[np.ix_(idx, idx)],
            demand=self.demand[idx],
            capacity=self.capacity,
            coords=None if self.coords is None else self.coords[idx],
            node_ids=None if self.node_ids is None else self.node_ids[idx],
        )


@dataclass
class Solution:
    """A routing plan. Every route is a full tour ``[0, c1, ..., ck, 0]``."""

    routes: list[list[int]]
    cost: float
    solver: str = ""
    status: str = "heuristic"  # optimal | time_limit | heuristic | infeasible
    gap: float | None = None  # solver-reported optimality gap, when known
    runtime_s: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def n_vehicles(self) -> int:
        return sum(1 for r in self.routes if len(r) > 2)


def route_cost(dist, route) -> float:
    return float(sum(dist[a][b] for a, b in zip(route, route[1:])))


def plan_cost(dist, routes) -> float:
    return float(sum(route_cost(dist, r) for r in routes))


def tours(interiors: list[list[int]]) -> list[list[int]]:
    """Wrap route interiors with the depot: [[3, 1]] -> [[0, 3, 1, 0]]."""
    return [[0, *r, 0] for r in interiors if r]


def make_solution(inst: CVRPInstance, interiors, **kw) -> Solution:
    routes = tours(interiors)
    return Solution(routes=routes, cost=plan_cost(inst.dist, routes), **kw)
