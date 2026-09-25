import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from routelp.orders import generate_orders
from routelp.placement import (ContinuousPlacement, PMedianPlacement, cooper, solve_p_median,
                               weber_objective, weber_scipy, weiszfeld)


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(3, 40))
def test_weiszfeld_and_scipy_agree_and_beat_centroid(seed, n):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 5000, size=(n, 2))
    w = rng.integers(1, 10, n).astype(float)
    y1, _ = weiszfeld(pts, w)
    y2 = weber_scipy(pts, w)
    f1, f2 = weber_objective(y1, pts, w), weber_objective(y2, pts, w)
    centroid = np.average(pts, axis=0, weights=w)
    assert f1 <= weber_objective(centroid, pts, w) + 1e-6
    assert f1 == pytest.approx(f2, rel=1e-4)


def test_weiszfeld_dominant_point_is_optimal():
    # One point carries more weight than all the others: it is the optimum.
    pts = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
    w = np.array([10.0, 1.0, 1.0])
    y, _ = weiszfeld(pts, w, y0=np.array([30.0, 30.0]))
    assert np.allclose(y, [0, 0], atol=1e-3)


def test_cooper_two_obvious_clusters():
    rng = np.random.default_rng(0)
    a = rng.normal([0, 0], 50, size=(30, 2))
    b = rng.normal([5000, 5000], 50, size=(30, 2))
    obj, Y, lab = cooper(np.vstack([a, b]), np.ones(60), k=2, seed=1)
    Y = Y[np.argsort(Y[:, 0])]
    assert np.allclose(Y[0], [0, 0], atol=60) and np.allclose(Y[1], [5000, 5000], atol=60)


def test_p_median_matches_enumeration():
    from itertools import combinations

    rng = np.random.default_rng(4)
    T = rng.uniform(1, 100, size=(7, 15))
    w = rng.integers(1, 5, 15).astype(float)
    open_, assign, obj, status, _ = solve_p_median(T, w, 3)
    best = min((w * T[list(c)].min(0)).sum() for c in combinations(range(7), 3))
    assert status == "optimal" and obj == pytest.approx(best)
    assert sorted(set(assign.tolist())) == sorted(open_.tolist())


def test_placements_on_grid(grid):
    o = generate_orders(grid, 60, seed=0)
    c = ContinuousPlacement().place(grid, o.nodes, o.sizes, k=3)
    p = PMedianPlacement(n_candidates=25).place(grid, o.nodes, o.sizes, k=3)
    for pl in (c, p):
        assert len(pl.hubs) == 3 and np.all((0 <= pl.hubs) & (pl.hubs < grid.n_nodes))
    assert p.status == "optimal"
