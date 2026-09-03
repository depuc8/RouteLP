import math

import numpy as np
import pytest

from routelp.graph import from_edges, grid_graph
from routelp.shortest_paths import AStar, Dijkstra, ScipyDijkstra


def _path_cost(g, path):
    adj = g.adjacency()
    total = 0.0
    for u, v in zip(path, path[1:]):
        total += min(w for h, w in adj[u] if h == v)
    return total


def test_graph_is_strongly_connected(grid):
    from scipy.sparse.csgraph import connected_components

    n, _ = connected_components(grid.to_scipy(), directed=True, connection="strong")
    assert n == 1


def test_grid_has_one_way_streets(grid):
    m = grid.to_scipy()
    asym = abs(m - m.T)
    assert asym.nnz > 0


def test_dijkstra_and_astar_match_scipy_on_1000_pairs(grid):
    rng = np.random.default_rng(0)
    dij, ast, ref = Dijkstra(grid), AStar(grid), ScipyDijkstra(grid)
    from scipy.sparse.csgraph import dijkstra as sp_dijkstra

    pairs = rng.integers(0, grid.n_nodes, size=(1000, 2))
    sources = np.unique(pairs[:, 0])
    table = dict(zip(sources.tolist(), sp_dijkstra(ref._csr, indices=sources)))
    exp_d = exp_a = 0
    for s, t in pairs.tolist():
        want = table[s][t]
        rd, ra = dij.query(s, t), ast.query(s, t)
        assert rd.cost == pytest.approx(want, rel=1e-12, abs=1e-9)
        assert ra.cost == pytest.approx(want, rel=1e-12, abs=1e-9)
        assert _path_cost(grid, rd.path) == pytest.approx(want, rel=1e-12)
        assert _path_cost(grid, ra.path) == pytest.approx(want, rel=1e-12)
        exp_d += rd.expanded
        exp_a += ra.expanded
    assert exp_a < exp_d


def test_heuristic_is_admissible(grid):
    ast, ref = AStar(grid), ScipyDijkstra(grid)
    rng = np.random.default_rng(1)
    for t in rng.integers(0, grid.n_nodes, 10).tolist():
        # distances *to* t = distances from t on the reversed graph
        from scipy.sparse.csgraph import dijkstra

        to_t = dijkstra(ref._csr.T.tocsr(), indices=t)
        for u in rng.integers(0, grid.n_nodes, 50).tolist():
            assert ast.heuristic(u, t) <= to_t[u] + 1e-9


def test_unreachable_target():
    # 0 -> 1 -> 2, and 3 is isolated: nothing reaches 3, and 2 reaches nothing.
    g = from_edges(4, [0, 1], [1, 2], [5.0, 7.0], lon=[77.0, 77.001, 77.002, 77.01],
                   lat=[13.0] * 4, x=[0, 100, 200, 1000], y=[0] * 4,
                   residential=[True] * 4, max_speed_ms=20.0)
    for solver in (Dijkstra(g), AStar(g), ScipyDijkstra(g)):
        assert solver.query(0, 2).cost == pytest.approx(12.0)
        assert solver.query(0, 2).path == [0, 1, 2]
        assert math.isinf(solver.query(0, 3).cost)
        assert math.isinf(solver.query(2, 0).cost)
        assert solver.query(0, 3).path == []


def test_single_source_matches_scipy(grid):
    d = Dijkstra(grid).single_source(5)
    ref = ScipyDijkstra(grid).single_source(5)
    np.testing.assert_allclose(d, ref, rtol=1e-12)


def test_save_load_roundtrip(tmp_path):
    g = grid_graph(5, 6, seed=1)
    g.save(tmp_path / "g.npz")
    h = type(g).load(tmp_path / "g.npz")
    np.testing.assert_array_equal(g.indptr, h.indptr)
    np.testing.assert_allclose(g.weights, h.weights)
    assert h.max_speed_ms == pytest.approx(g.max_speed_ms)
