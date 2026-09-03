"""Shortest paths: our own Dijkstra and A*, plus SciPy as a reference.

Complexity (binary heap, lazy deletion):

* Dijkstra: O((V + E) log V) per source. Every edge may push one heap entry,
  so the heap holds O(E) items and each push/pop costs O(log E) = O(log V).
* A*: same worst case. With a consistent heuristic it settles each node at
  most once and, in practice, expands far fewer nodes than Dijkstra because
  it steers toward the target.

The A* heuristic is great-circle distance to the target divided by the
fastest speed on any road. Every edge's OSM length is the length of its
geometry, which is never shorter than the great-circle distance between its
end points, and no edge is faster than the top speed, so h never
overestimates the remaining travel time: A* stays exact.
"""

from __future__ import annotations

import heapq
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .graph import EARTH_RADIUS_M, RoadGraph

INF = math.inf


@dataclass
class PathResult:
    cost: float  # seconds; inf when unreachable
    path: list[int]  # node ids from source to target; empty when unreachable
    expanded: int  # nodes popped and settled


class ShortestPathSolver(ABC):
    """Point-to-point shortest path interface."""

    name = "base"

    def __init__(self, graph: RoadGraph):
        self.g = graph

    @abstractmethod
    def query(self, s: int, t: int) -> PathResult: ...


def _reconstruct(pred: dict[int, int] | list[int], s: int, t: int) -> list[int]:
    path = [t]
    while path[-1] != s:
        path.append(pred[path[-1]])
    path.reverse()
    return path


class Dijkstra(ShortestPathSolver):
    name = "dijkstra"

    def query(self, s: int, t: int) -> PathResult:
        adj = self.g.adjacency()
        dist = {s: 0.0}
        pred: dict[int, int] = {}
        done = set()
        heap = [(0.0, s)]
        while heap:
            d, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if u == t:
                return PathResult(d, _reconstruct(pred, s, t), len(done))
            for v, w in adj[u]:
                nd = d + w
                if nd < dist.get(v, INF):
                    dist[v] = nd
                    pred[v] = u
                    heapq.heappush(heap, (nd, v))
        return PathResult(INF, [], len(done))

    def single_source(self, s: int, targets=None) -> np.ndarray:
        """Travel times from ``s`` to every node (or until all ``targets`` settle)."""
        adj = self.g.adjacency()
        n = self.g.n_nodes
        dist = [INF] * n
        dist[s] = 0.0
        settled = [False] * n
        remaining = None if targets is None else set(int(t) for t in targets)
        heap = [(0.0, s)]
        while heap:
            d, u = heapq.heappop(heap)
            if settled[u]:
                continue
            settled[u] = True
            if remaining is not None:
                remaining.discard(u)
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))
        return np.array(dist)


class AStar(ShortestPathSolver):
    name = "astar"

    def __init__(self, graph: RoadGraph):
        super().__init__(graph)
        # Precompute in radians for a fast haversine heuristic.
        self._lat = np.radians(graph.lat).tolist()
        self._lon = np.radians(graph.lon).tolist()
        self._coslat = np.cos(np.radians(graph.lat)).tolist()
        # Tiny safety factor absorbs floating-point noise in the lower bound.
        self._scale = 2 * EARTH_RADIUS_M / graph.max_speed_ms * (1 - 1e-9)

    def heuristic(self, u: int, t: int) -> float:
        lat, lon, cl = self._lat, self._lon, self._coslat
        a = math.sin((lat[t] - lat[u]) / 2) ** 2 + cl[u] * cl[t] * math.sin((lon[t] - lon[u]) / 2) ** 2
        return self._scale * math.asin(min(1.0, math.sqrt(a)))

    def query(self, s: int, t: int) -> PathResult:
        adj = self.g.adjacency()
        h = self.heuristic
        g = {s: 0.0}
        pred: dict[int, int] = {}
        done = set()
        heap = [(h(s, t), 0.0, s)]
        while heap:
            _, d, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if u == t:
                return PathResult(d, _reconstruct(pred, s, t), len(done))
            for v, w in adj[u]:
                if v in done:
                    continue
                nd = d + w
                if nd < g.get(v, INF):
                    g[v] = nd
                    pred[v] = u
                    heapq.heappush(heap, (nd + h(v, t), nd, v))
        return PathResult(INF, [], len(done))


class ScipyDijkstra(ShortestPathSolver):
    """Reference implementation (C code in scipy.sparse.csgraph)."""

    name = "scipy"

    def __init__(self, graph: RoadGraph):
        super().__init__(graph)
        self._csr = graph.to_scipy()

    def query(self, s: int, t: int) -> PathResult:
        from scipy.sparse.csgraph import dijkstra

        dist, pred = dijkstra(self._csr, directed=True, indices=s, return_predecessors=True)
        if not np.isfinite(dist[t]):
            return PathResult(INF, [], 0)
        path = [t]
        while path[-1] != s:
            path.append(int(pred[path[-1]]))
        return PathResult(float(dist[t]), path[::-1], 0)

    def single_source(self, s: int, targets=None) -> np.ndarray:
        from scipy.sparse.csgraph import dijkstra

        return dijkstra(self._csr, directed=True, indices=s)


SOLVERS = {cls.name: cls for cls in (Dijkstra, AStar, ScipyDijkstra)}
