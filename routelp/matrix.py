"""Many-to-many travel-time matrix built from one Dijkstra per source.

Sources are spread over worker processes. Each worker receives the graph
once (via the pool initializer) and then answers many sources, each with a
single-source Dijkstra that stops as soon as every target is settled.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .graph import RoadGraph
from .shortest_paths import Dijkstra

_WORKER: dict = {}


def _init(graph: RoadGraph, targets: np.ndarray) -> None:
    _WORKER["solver"] = Dijkstra(graph)
    _WORKER["targets"] = targets


def _rows(sources: list[int]) -> list[np.ndarray]:
    solver, targets = _WORKER["solver"], _WORKER["targets"]
    return [solver.single_source(s, targets)[targets] for s in sources]


def travel_time_matrix(g: RoadGraph, sources, targets=None, workers: int | None = None,
                       chunk: int = 8) -> np.ndarray:
    """``M[i, j]`` = travel time in seconds from ``sources[i]`` to ``targets[j]``."""
    sources = np.asarray(sources, dtype=np.int64)
    targets = sources if targets is None else np.asarray(targets, dtype=np.int64)
    workers = workers or os.cpu_count() or 1
    if workers <= 1 or len(sources) < 2 * chunk:
        _init(g, targets)
        return np.vstack(_rows(sources.tolist())) if len(sources) else np.zeros((0, len(targets)))
    batches = [sources[i: i + chunk].tolist() for i in range(0, len(sources), chunk)]
    # forkserver: forking a process that already runs threads (BLAS, HiGHS)
    # can deadlock, so workers start from a clean server process instead.
    ctx = mp.get_context("forkserver")
    # Import the heavy modules once in the server so each worker forks warm.
    ctx.set_forkserver_preload(["numpy", "scipy.sparse", "routelp.shortest_paths"])
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init,
                             initargs=(g, targets)) as ex:
        rows = [r for batch in ex.map(_rows, batches) for r in batch]
    return np.vstack(rows)


def timed_matrix(g: RoadGraph, sources, targets=None, workers: int = 1) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    m = travel_time_matrix(g, sources, targets, workers=workers)
    return m, time.perf_counter() - t0
