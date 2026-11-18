"""Google OR-Tools routing solver, used only as a baseline."""

from __future__ import annotations

import math
import time

import numpy as np

from ..model import Solution, make_solution
from .base import RoutingSolver


class ORToolsSolver(RoutingSolver):
    name = "ortools"

    def __init__(self, scale: float = 1.0):
        self.scale = scale  # OR-Tools needs integer arc costs

    def solve(self, inst, time_limit=None, seed=0) -> Solution:
        from ortools.constraint_solver import pywrapcp, routing_enums_pb2

        t0 = time.perf_counter()
        n1 = inst.n_customers + 1
        dist = np.rint(inst.dist * self.scale).astype(np.int64).tolist()
        demand = [int(x) for x in inst.demand]
        vehicles = max(1, n1 - 1)  # fleet size is free: unused vehicles cost nothing
        manager = pywrapcp.RoutingIndexManager(n1, vehicles, 0)
        routing = pywrapcp.RoutingModel(manager)
        # Native matrix and vector callbacks: Python lambdas would make every
        # arc lookup cross the C++/Python boundary and throttle the search.
        transit = routing.RegisterTransitMatrix(dist)
        routing.SetArcCostEvaluatorOfAllVehicles(transit)
        dem = routing.RegisterUnaryTransitVector(demand)
        routing.AddDimensionWithVehicleCapacity(dem, 0, [int(inst.capacity)] * vehicles, True, "Load")

        params = pywrapcp.DefaultRoutingSearchParameters()
        params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.SAVINGS
        params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        params.time_limit.FromMilliseconds(int(1000 * (time_limit or 10)))
        sol = routing.SolveWithParameters(params)
        if sol is None:
            return Solution([], math.inf, solver=self.name, status="failed",
                            runtime_s=time.perf_counter() - t0)
        routes = []
        for v in range(vehicles):
            idx = routing.Start(v)
            r = []
            while not routing.IsEnd(idx):
                node = manager.IndexToNode(idx)
                if node:
                    r.append(node)
                idx = sol.Value(routing.NextVar(idx))
            if r:
                routes.append(r)
        return make_solution(inst, routes, solver=self.name, runtime_s=time.perf_counter() - t0)
