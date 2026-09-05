"""Seeded synthetic order generator.

THE ORDERS ARE SYNTHETIC. There is no public dataset of real Indian delivery
orders; every order here is drawn at random on residential road nodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graph import RoadGraph


@dataclass
class Orders:
    nodes: np.ndarray  # road-graph node of each order
    sizes: np.ndarray  # integer parcel size (vehicle capacity units)
    seed: int
    synthetic: bool = True

    def __len__(self) -> int:
        return len(self.nodes)

    def xy(self, g: RoadGraph) -> np.ndarray:
        return np.column_stack([g.x[self.nodes], g.y[self.nodes]])


def generate_orders(g: RoadGraph, n: int, seed: int = 0, size_range: tuple[int, int] = (1, 10),
                    clustered: bool = False, n_clusters: int = 6,
                    cluster_sd_m: float = 600.0) -> Orders:
    """Draw ``n`` synthetic orders on distinct residential road nodes.

    With ``clustered=True`` demand concentrates around a few random centres
    (Gaussian kernels), mimicking dense neighbourhoods.
    """
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(g.residential)
    if len(pool) < n:
        pool = np.arange(g.n_nodes)
    if len(pool) < n:
        raise ValueError(f"graph has only {len(pool)} nodes for {n} orders")
    if clustered:
        centres = rng.choice(pool, size=n_clusters, replace=False)
        px, py = g.x[pool], g.y[pool]
        w = np.zeros(len(pool))
        for c in centres:
            w += np.exp(-((px - g.x[c]) ** 2 + (py - g.y[c]) ** 2) / (2 * cluster_sd_m ** 2))
        w += 1e-3 * w.max()  # some background demand everywhere
        p = w / w.sum()
    else:
        p = None
    nodes = rng.choice(pool, size=n, replace=False, p=p)
    lo, hi = size_range
    sizes = rng.integers(lo, hi + 1, size=n)
    return Orders(nodes=nodes.astype(np.int64), sizes=sizes.astype(np.int64), seed=seed)
