"""Hub placement: continuous Weber model and discrete p-median model.

Continuous (nonlinear)
    minimise over y:  f(y) = sum_i w_i * ||y - p_i||

f is convex but not linear and not differentiable at the order points. It is
solved two ways: SciPy ``minimize`` (BFGS on a smoothed norm) and our own
Weiszfeld iteration, a fixed-point scheme

    y <- (sum_i w_i p_i / ||y - p_i||) / (sum_i w_i / ||y - p_i||)

which decreases f monotonically. For k hubs, Cooper's location-allocation
alternates between assigning every order to its nearest hub and re-solving
each hub's Weber problem. That only reaches a local optimum, so it runs from
several k-means++ starts and keeps the best. All geometry is in projected
UTM metres, never degrees. The final points are snapped to the nearest road
node.

Discrete (integer program, p-median)
    minimise   sum_ij w_i t_ij x_ij
    subject to sum_j x_ij = 1          every order i
               x_ij <= y_j             only open sites serve orders
               sum_j y_j = k
               sum_i x_ij <= C_j y_j   optional hub capacity (stretch)
               y_j in {0, 1}, x_ij >= 0

where t_ij is the road travel time from candidate site j to order i. Unlike
the continuous model it sees the real road network: rivers, rail lines and
one-way streets.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp, minimize

from .graph import RoadGraph


@dataclass
class Placement:
    hubs: np.ndarray  # road-graph node ids of the k hubs
    method: str
    objective: float  # the model's own objective (metres or seconds)
    status: str = "ok"
    gap: float | None = None
    runtime_s: float = 0.0
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------ Weber
def weber_objective(y, pts, w) -> float:
    return float((w * np.hypot(pts[:, 0] - y[0], pts[:, 1] - y[1])).sum())


def weiszfeld(pts: np.ndarray, w: np.ndarray, y0=None, tol: float = 1e-6,
              max_iter: int = 1000) -> tuple[np.ndarray, int]:
    """Weiszfeld iteration with the Vardi-Zhang fix for landing on a data point."""
    w = np.asarray(w, float)
    y = np.average(pts, axis=0, weights=w) if y0 is None else np.asarray(y0, float)
    for it in range(1, max_iter + 1):
        d = np.hypot(pts[:, 0] - y[0], pts[:, 1] - y[1])
        at = d < 1e-12
        dd = np.where(at, 1.0, d)
        coef = np.where(at, 0.0, w / dd)
        T = (coef[:, None] * pts).sum(0) / coef.sum()
        if at.any():
            # y sits on a data point: step out only if the pull exceeds its weight.
            R = (coef[:, None] * (pts - y)).sum(0)
            r = np.hypot(*R)
            eta = w[at].sum()
            if r <= eta:
                return y, it
            y_new = (1 - eta / r) * T + min(1.0, eta / r) * y
        else:
            y_new = T
        if np.hypot(*(y_new - y)) < tol:
            return y_new, it
        y = y_new
    return y, max_iter


def weber_scipy(pts: np.ndarray, w: np.ndarray, y0=None, eps: float = 1e-3) -> np.ndarray:
    """SciPy BFGS on the smoothed objective sum w * sqrt(||y-p||^2 + eps^2)."""
    w = np.asarray(w, float)
    y0 = np.average(pts, axis=0, weights=w) if y0 is None else y0
    scale = 1.0 / w.sum()

    def f(y):
        dx, dy = y[0] - pts[:, 0], y[1] - pts[:, 1]
        r = np.sqrt(dx * dx + dy * dy + eps * eps)
        val = (w * r).sum() * scale
        grad = np.array([(w * dx / r).sum(), (w * dy / r).sum()]) * scale
        return val, grad

    return minimize(f, y0, jac=True, method="BFGS", options={"gtol": 1e-8}).x


def _kmeanspp(pts, w, k, rng):
    centres = [pts[rng.choice(len(pts), p=w / w.sum())]]
    for _ in range(1, k):
        d2 = np.min([((pts - c) ** 2).sum(1) for c in centres], axis=0)
        p = w * d2
        centres.append(pts[rng.choice(len(pts), p=p / p.sum())] if p.sum() > 0 else pts[rng.integers(len(pts))])
    return np.array(centres, float)


def cooper(pts, w, k, starts: int = 8, seed: int = 0, solver: str = "weiszfeld",
           max_rounds: int = 100):
    """Multi-start location-allocation for k continuous hubs."""
    rng = np.random.default_rng(seed)
    solve = weiszfeld if solver == "weiszfeld" else None
    best = (np.inf, None, None)
    for _ in range(starts):
        Y = _kmeanspp(pts, w, k, rng)
        prev = None
        for _ in range(max_rounds):
            d = np.hypot(pts[:, None, 0] - Y[None, :, 0], pts[:, None, 1] - Y[None, :, 1])
            lab = d.argmin(1)
            if prev is not None and np.array_equal(lab, prev):
                break
            prev = lab
            for j in range(k):
                m = lab == j
                if m.any():
                    Y[j] = solve(pts[m], w[m], Y[j])[0] if solve else weber_scipy(pts[m], w[m], Y[j])
        d = np.hypot(pts[:, None, 0] - Y[None, :, 0], pts[:, None, 1] - Y[None, :, 1])
        obj = float((w * d.min(1)).sum())
        if obj < best[0]:
            best = (obj, Y.copy(), d.argmin(1))
    return best


class PlacementModel(ABC):
    name = "base"

    @abstractmethod
    def place(self, g: RoadGraph, order_nodes: np.ndarray, weights: np.ndarray, k: int,
              seed: int = 0) -> Placement: ...


class ContinuousPlacement(PlacementModel):
    """Weber / Cooper in the plane, then snap each hub to the nearest road node."""

    def __init__(self, solver: str = "weiszfeld", starts: int = 8):
        self.solver = solver
        self.starts = starts
        self.name = f"weber-{solver}"

    def place(self, g, order_nodes, weights, k, seed=0):
        t0 = time.perf_counter()
        pts = np.column_stack([g.x[order_nodes], g.y[order_nodes]])
        w = np.asarray(weights, float)
        obj, Y, _ = cooper(pts, w, k, starts=self.starts, seed=seed, solver=self.solver)
        hubs = np.array([g.nearest_node(*y) for y in Y], dtype=np.int64)
        snap = float(np.mean([np.hypot(g.x[h] - y[0], g.y[h] - y[1]) for h, y in zip(hubs, Y)]))
        return Placement(hubs, self.name, obj, runtime_s=time.perf_counter() - t0,
                         meta={"points_xy": Y.tolist(), "mean_snap_m": snap, "units": "metres"})


def candidate_sites(g: RoadGraph, m: int, seed: int = 0) -> np.ndarray:
    """About m candidate hub sites spread evenly over the city.

    Lays a square grid over the graph's bounding box and takes the road node
    nearest each cell centre (farthest-point sampling would favour the edge
    of the map, where no hub belongs).
    """
    side = max(1, int(np.ceil(np.sqrt(m))))
    xs = np.linspace(g.x.min(), g.x.max(), side + 2)[1:-1]
    ys = np.linspace(g.y.min(), g.y.max(), side + 2)[1:-1]
    rng = np.random.default_rng(seed)
    cells = [(x, y) for x in xs for y in ys]
    order = rng.permutation(len(cells))[:m]
    nodes = {g.nearest_node(*cells[i]) for i in order}
    return np.array(sorted(nodes), dtype=np.int64)


def solve_p_median(T: np.ndarray, w: np.ndarray, k: int, capacity: np.ndarray | None = None,
                   time_limit: float | None = 60.0):
    """p-median IP on a (sites x orders) travel-time matrix ``T``.

    Returns (open site indices, assignment site per order, objective, status, gap).
    """
    m, n = T.shape
    nx = m * n  # x[j, i] at j * n + i
    c = np.concatenate([(T * w[None, :]).ravel(), np.zeros(m)])
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for i in range(n):  # each order assigned once
        for j in range(m):
            rows.append(r); cols.append(j * n + i); vals.append(1.0)
        lo.append(1); hi.append(1); r += 1
    for j in range(m):  # x_ij <= y_j
        for i in range(n):
            rows += [r, r]; cols += [j * n + i, nx + j]; vals += [1.0, -1.0]
            lo.append(-np.inf); hi.append(0); r += 1
    for j in range(m):
        rows.append(r); cols.append(nx + j); vals.append(1.0)
    lo.append(k); hi.append(k); r += 1
    if capacity is not None:
        for j in range(m):
            for i in range(n):
                rows.append(r); cols.append(j * n + i); vals.append(1.0)
            rows.append(r); cols.append(nx + j); vals.append(-float(capacity[j]))
            lo.append(-np.inf); hi.append(0); r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nx + m))
    integrality = np.concatenate([np.zeros(nx), np.ones(m)])
    opts = {"disp": False}
    if time_limit:
        opts["time_limit"] = time_limit
    res = milp(c, constraints=LinearConstraint(A, lo, hi), bounds=Bounds(0, 1),
               integrality=integrality, options=opts)
    if res.x is None:
        raise RuntimeError(f"p-median failed: {res.message}")
    y = res.x[nx:]
    open_ = np.flatnonzero(y > 0.5)
    X = res.x[:nx].reshape(m, n)
    status = {0: "optimal", 1: "time_limit"}.get(res.status, "failed")
    return open_, X.argmax(0), float(res.fun), status, getattr(res, "mip_gap", None)


class PMedianPlacement(PlacementModel):
    """Choose k of m candidate road nodes by the p-median integer program.

    ``matrix_fn(sources, targets)`` supplies road travel times; the pipeline
    passes the parallel Dijkstra matrix builder.
    """

    def __init__(self, n_candidates: int = 40, matrix_fn=None, capacity: float | None = None,
                 time_limit: float = 60.0):
        self.m = n_candidates
        self.matrix_fn = matrix_fn
        self.capacity = capacity
        self.time_limit = time_limit
        self.name = "p-median" + ("-cap" if capacity else "")

    def place(self, g, order_nodes, weights, k, seed=0):
        from .matrix import travel_time_matrix

        t0 = time.perf_counter()
        cands = candidate_sites(g, self.m, seed)
        fn = self.matrix_fn or (lambda s, t: travel_time_matrix(g, s, t))
        T = fn(cands, order_nodes)
        cap = None if self.capacity is None else np.full(len(cands), self.capacity)
        open_, _, obj, status, gap = solve_p_median(T, np.asarray(weights, float), k, cap,
                                                    self.time_limit)
        return Placement(cands[open_], self.name, obj, status=status, gap=gap,
                         runtime_s=time.perf_counter() - t0,
                         meta={"candidates": cands.tolist(), "units": "seconds x size"})
