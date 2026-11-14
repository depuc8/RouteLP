"""End-to-end city plan: road graph -> orders -> hubs -> assignment -> routes.

Every routing plan passes the feasibility checker before it reaches a report.
The cost of a plan is total driving time in seconds over all vehicles.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .assignment import Assignment, GreedyAssigner, LPAssigner
from .graph import RoadGraph, grid_graph, load_osm
from .matrix import travel_time_matrix
from .model import CVRPInstance, Solution
from .orders import Orders, generate_orders
from .placement import ContinuousPlacement, PMedianPlacement, Placement
from .routing.heuristic import HeuristicSolver
from .validate import assert_feasible

DEFAULT_POINT = (12.9716, 77.5946)  # central Bengaluru (MG Road area)


@dataclass
class CityConfig:
    city: str = "bengaluru"  # "bengaluru" (OSM around DEFAULT_POINT), "grid", or an OSM place name
    radius_m: float = 5000.0
    n_orders: int = 300
    n_hubs: int = 4
    placement: str = "pmedian"  # pmedian | weber
    n_candidates: int = 40
    hub_slack: float = 1.05  # hub capacity = ceil(slack * orders / hubs)
    vehicle_capacity: int = 60  # parcel size units per vehicle
    size_range: tuple[int, int] = (1, 8)
    clustered: bool = True
    routing: str = "sa"  # savings | ls | sa
    route_iters: int = 1500  # SA iterations per customer (iterations, not seconds,
                             # so a seeded run is exactly reproducible)
    seed: int = 0
    workers: int = 0  # matrix worker processes (0 = all cores)

    def key(self) -> str:
        return (f"{self.city}-n{self.n_orders}-k{self.n_hubs}-{self.placement}"
                f"-slack{self.hub_slack}-s{self.seed}")


@dataclass
class HubPlan:
    hub: int  # road node
    orders: list[int]  # order indices
    solution: Solution
    instance: CVRPInstance


@dataclass
class CityPlan:
    assigner: str
    assignment: Assignment
    hubs: list[HubPlan]

    @property
    def cost(self) -> float:
        return sum(h.solution.cost for h in self.hubs)

    @property
    def vehicles(self) -> int:
        return sum(h.solution.n_vehicles for h in self.hubs)


@dataclass
class CityResult:
    config: CityConfig
    graph: RoadGraph
    orders: Orders
    placement: Placement
    matrix: np.ndarray  # (k + n) square: hubs first, then orders
    plans: dict[str, CityPlan]
    timings: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict:
        c = self.config
        lp, gr = self.plans["lp"], self.plans["greedy"]
        row = {**{k: v for k, v in asdict(c).items() if k != "size_range"},
               "graph_nodes": self.graph.n_nodes, "graph_edges": self.graph.n_edges,
               "placement_objective": self.placement.objective,
               "placement_status": self.placement.status,
               "lp_integral": lp.assignment.integral,
               "lp_max_fractional": lp.assignment.max_fractional,
               "assign_cost_lp_s": lp.assignment.cost, "assign_cost_greedy_s": gr.assignment.cost,
               "route_cost_lp_s": lp.cost, "route_cost_greedy_s": gr.cost,
               "vehicles_lp": lp.vehicles, "vehicles_greedy": gr.vehicles,
               "saving_pct": 100 * (gr.cost - lp.cost) / gr.cost if gr.cost else 0.0,
               "assign_saving_pct": 100 * (gr.assignment.cost - lp.assignment.cost) / gr.assignment.cost
               if gr.assignment.cost else 0.0}
        row.update({f"time_{k}_s": v for k, v in self.timings.items()})
        return row


def load_city(cfg: CityConfig) -> RoadGraph:
    if cfg.city == "grid":
        return grid_graph(30, 30, seed=cfg.seed)
    if cfg.city == "bengaluru":
        return load_osm(point=DEFAULT_POINT, dist_m=cfg.radius_m)
    return load_osm(place=cfg.city)


def route_hubs(cfg: CityConfig, M: np.ndarray, orders: Orders, hubs: np.ndarray,
               assignment: Assignment, name: str) -> CityPlan:
    k = len(hubs)
    solver = HeuristicSolver(cfg.routing, iters_per_customer=cfg.route_iters)
    plans = []
    for j in range(k):
        idx = np.flatnonzero(assignment.hub_of == j)
        rows = np.concatenate([[j], k + idx])
        inst = CVRPInstance(
            name=f"{name}-hub{j}", dist=M[np.ix_(rows, rows)],
            demand=np.concatenate([[0], orders.sizes[idx]]),
            capacity=cfg.vehicle_capacity,
            node_ids=np.concatenate([[hubs[j]], orders.nodes[idx]]))
        if len(idx) == 0:
            sol = Solution([], 0.0, solver=solver.name)
        else:
            sol = solver.solve(inst, seed=cfg.seed)
        assert_feasible(inst, sol)  # a plan that fails is a bug, never a result
        plans.append(HubPlan(int(hubs[j]), idx.tolist(), sol, inst))
    return CityPlan(name, assignment, plans)


def run_city(cfg: CityConfig, graph: RoadGraph | None = None) -> CityResult:
    timings = {}
    t = time.perf_counter()
    g = graph or load_city(cfg)
    timings["load"] = time.perf_counter() - t
    workers = cfg.workers or None

    orders = generate_orders(g, cfg.n_orders, seed=cfg.seed, size_range=cfg.size_range,
                             clustered=cfg.clustered)

    t = time.perf_counter()
    if cfg.placement == "pmedian":
        model = PMedianPlacement(cfg.n_candidates,
                                 matrix_fn=lambda s, tg: travel_time_matrix(g, s, tg, workers=workers))
    elif cfg.placement == "weber":
        model = ContinuousPlacement()
    else:
        raise ValueError(cfg.placement)
    placement = model.place(g, orders.nodes, orders.sizes, cfg.n_hubs, seed=cfg.seed)
    hubs = placement.hubs
    timings["placement"] = time.perf_counter() - t

    t = time.perf_counter()
    points = np.concatenate([hubs, orders.nodes])
    M = travel_time_matrix(g, points, workers=workers)
    timings["matrix"] = time.perf_counter() - t
    if not np.isfinite(M).all():
        raise RuntimeError("travel-time matrix has unreachable pairs")

    k = len(hubs)
    cost = M[:k, k:].T  # orders x hubs, hub -> order travel time
    capacity = np.full(k, math.ceil(cfg.hub_slack * cfg.n_orders / k))
    plans = {}
    for assigner in (LPAssigner(), GreedyAssigner()):
        t = time.perf_counter()
        a = assigner.assign(cost, capacity)
        plans[assigner.name] = route_hubs(cfg, M, orders, hubs, a, assigner.name)
        timings[f"plan_{assigner.name}"] = time.perf_counter() - t
    return CityResult(cfg, g, orders, placement, M, plans, timings)
