"""Assign orders to hubs: the transportation LP and a greedy baseline.

With x_ij = 1 when hub j serves order i and c_ij the travel time hub j -> i:

    minimise   sum_ij c_ij x_ij
    subject to sum_j x_ij = 1      every order i
               sum_i x_ij <= C_j   every hub j (capacity counted in orders)
               x_ij >= 0

This is a transportation problem. Its constraint matrix is the incidence
matrix of a bipartite graph, which is totally unimodular, and the right-hand
sides are integers, so every vertex of the polytope is integral: the plain LP
returns 0/1 answers without integer variables. That stops being true as soon
as capacity is counted in parcel sizes (sum_i s_i x_ij <= C_j): that is the
generalized assignment problem, which is NP-hard and needs integer variables.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import product

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


@dataclass
class Assignment:
    hub_of: np.ndarray  # hub index (0..k-1) for every order
    cost: float
    method: str
    integral: bool = True
    status: str = "optimal"
    runtime_s: float = 0.0
    max_fractional: float = 0.0  # largest distance of any x_ij from 0/1


class Assigner(ABC):
    name = "base"

    @abstractmethod
    def assign(self, cost: np.ndarray, capacity: np.ndarray) -> Assignment:
        """``cost`` is (orders x hubs); ``capacity`` is orders per hub."""


def _check_capacity(cost, capacity):
    if np.sum(capacity) < cost.shape[0]:
        raise ValueError(f"hub capacity {np.sum(capacity)} < {cost.shape[0]} orders")


class LPAssigner(Assigner):
    name = "lp"

    def assign(self, cost, capacity):
        t0 = time.perf_counter()
        _check_capacity(cost, capacity)
        n, k = cost.shape
        idx = np.arange(n * k).reshape(n, k)  # x_ij at i * k + j
        A_eq = sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n * k))
        A_ub = sp.csr_matrix((np.ones(n * k), (np.tile(np.arange(k), n), idx.ravel())), shape=(k, n * k))
        res = linprog(cost.ravel(), A_ub=A_ub, b_ub=capacity, A_eq=A_eq, b_eq=np.ones(n),
                      bounds=(0, None), method="highs")
        if res.status != 0:
            raise RuntimeError(res.message)
        X = res.x.reshape(n, k)
        frac = float(np.max(np.minimum(X, np.abs(1 - X))))
        return Assignment(X.argmax(1), float(res.fun), self.name, integral=frac < 1e-9,
                          runtime_s=time.perf_counter() - t0, max_fractional=frac)


class GreedyAssigner(Assigner):
    """Each order, in order id sequence, goes to its nearest hub with room left."""

    name = "greedy"

    def assign(self, cost, capacity):
        t0 = time.perf_counter()
        _check_capacity(cost, capacity)
        left = np.array(capacity, dtype=np.int64).copy()
        hub_of = np.empty(cost.shape[0], dtype=np.int64)
        for i in range(cost.shape[0]):
            for j in np.argsort(cost[i], kind="stable"):
                if left[j] > 0:
                    hub_of[i] = j
                    left[j] -= 1
                    break
        total = float(cost[np.arange(len(hub_of)), hub_of].sum())
        return Assignment(hub_of, total, self.name, status="heuristic",
                          runtime_s=time.perf_counter() - t0)


def brute_force_assignment(cost, capacity) -> float:
    """Optimal cost by enumerating all k^n assignments (tiny instances only)."""
    n, k = cost.shape
    best = np.inf
    for combo in product(range(k), repeat=n):
        if np.all(np.bincount(combo, minlength=k) <= capacity):
            best = min(best, float(cost[np.arange(n), combo].sum()))
    return best
