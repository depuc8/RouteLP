"""Exact CVRP: two-index formulation with Miller-Tucker-Zemlin constraints.

Variables: x[i, j] = 1 when a vehicle drives i -> j (i != j), and a load
variable u[i] for each customer.

    minimise    sum_ij d[i, j] x[i, j]
    subject to  sum_j x[i, j] = 1                    every customer i (leave once)
                sum_i x[i, j] = 1                    every customer j (enter once)
                sum_j x[0, j] = sum_i x[i, 0]        vehicles leaving = returning
                sum_j x[0, j] >= ceil(total demand / Q)
                u[j] >= u[i] + q[j] - Q (1 - x[i, j])  customers i != j   (MTZ)
                q[i] <= u[i] <= Q

The MTZ rows forbid subtours that skip the depot: around any such cycle the
load would have to strictly increase forever. They are big-M constraints, so
the LP relaxation is weak and the branch-and-bound tree explodes as n grows;
that is why this model only solves small instances.

Solved with HiGHS through ``scipy.optimize.milp``. Every result carries its
status (optimal, or stopped at the time limit) and the optimality gap.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from ..model import CVRPInstance, Solution, make_solution
from .base import RoutingSolver


def build_mtz(inst: CVRPInstance):
    n1 = inst.n_customers + 1
    q = inst.demand.astype(float)
    Q = float(inst.capacity)
    arcs = [(i, j) for i in range(n1) for j in range(n1)
            if i != j and not (i and j and q[i] + q[j] > Q)]
    nx = len(arcs)
    nu = n1 - 1
    col = {a: k for k, a in enumerate(arcs)}
    c = np.concatenate([[inst.dist[i, j] for i, j in arcs], np.zeros(nu)])

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0

    def add(entries, l, h):
        nonlocal r
        for k, v in entries:
            rows.append(r); cols.append(k); vals.append(v)
        lo.append(l); hi.append(h)
        r += 1

    out_arcs = [[] for _ in range(n1)]
    in_arcs = [[] for _ in range(n1)]
    for k, (i, j) in enumerate(arcs):
        out_arcs[i].append(k)
        in_arcs[j].append(k)
    for i in range(1, n1):
        add([(k, 1.0) for k in out_arcs[i]], 1, 1)
        add([(k, 1.0) for k in in_arcs[i]], 1, 1)
    add([(k, 1.0) for k in out_arcs[0]] + [(k, -1.0) for k in in_arcs[0]], 0, 0)
    kmin = int(np.ceil(q[1:].sum() / Q))
    add([(k, 1.0) for k in out_arcs[0]], kmin, np.inf)
    # MTZ: u_i - u_j + Q x_ij <= Q - q_j
    for (i, j), k in col.items():
        if i and j:
            add([(nx + i - 1, 1.0), (nx + j - 1, -1.0), (k, Q)], -np.inf, Q - q[j])

    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nx + nu))
    lb = np.concatenate([np.zeros(nx), q[1:]])
    ub = np.concatenate([np.ones(nx), np.full(nu, Q)])
    integrality = np.concatenate([np.ones(nx), np.zeros(nu)])
    return c, LinearConstraint(A, lo, hi), Bounds(lb, ub), integrality, arcs


def extract_routes(x: np.ndarray, arcs, n1: int) -> list[list[int]]:
    succ: dict[int, list[int]] = {}
    for k, (i, j) in enumerate(arcs):
        if x[k] > 0.5:
            succ.setdefault(i, []).append(j)
    routes = []
    for start in succ.get(0, []):
        route, cur = [], start
        while cur != 0:
            route.append(cur)
            cur = succ[cur][0]
        routes.append(route)
    return routes


class MTZSolver(RoutingSolver):
    name = "mtz"

    def __init__(self, mip_rel_gap: float = 1e-6):
        self.mip_rel_gap = mip_rel_gap

    def solve(self, inst, time_limit=None, seed=0) -> Solution:
        t0 = time.perf_counter()
        c, cons, bounds, integrality, arcs = build_mtz(inst)
        opts = {"mip_rel_gap": self.mip_rel_gap, "disp": False}
        if time_limit is not None:
            opts["time_limit"] = float(time_limit)
        res = milp(c, constraints=cons, bounds=bounds, integrality=integrality, options=opts)
        rt = time.perf_counter() - t0
        status = {0: "optimal", 1: "time_limit"}.get(res.status, "failed")
        gap = getattr(res, "mip_gap", None)
        bound = getattr(res, "mip_dual_bound", None)
        if res.x is None:
            return Solution([], float("inf"), solver=self.name,
                            status="time_limit_no_solution" if res.status == 1 else status,
                            gap=None, runtime_s=rt, meta={"dual_bound": bound, "message": res.message})
        routes = extract_routes(res.x, arcs, inst.n_customers + 1)
        return make_solution(inst, routes, solver=self.name, status=status,
                             gap=float(gap) if gap is not None else None, runtime_s=rt,
                             meta={"dual_bound": bound, "n_vars": len(c)})
