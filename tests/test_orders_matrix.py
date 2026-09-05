import numpy as np

from routelp.matrix import travel_time_matrix
from routelp.orders import generate_orders
from routelp.shortest_paths import ScipyDijkstra


def test_orders_are_seeded_and_on_residential_nodes(grid):
    a = generate_orders(grid, 50, seed=7)
    b = generate_orders(grid, 50, seed=7)
    c = generate_orders(grid, 50, seed=8)
    np.testing.assert_array_equal(a.nodes, b.nodes)
    np.testing.assert_array_equal(a.sizes, b.sizes)
    assert not np.array_equal(a.nodes, c.nodes)
    assert grid.residential[a.nodes].all()
    assert len(set(a.nodes.tolist())) == 50
    assert a.synthetic


def test_clustered_orders(grid):
    o = generate_orders(grid, 60, seed=1, clustered=True)
    assert len(o) == 60


def test_parallel_matrix_matches_serial_and_scipy(grid):
    o = generate_orders(grid, 40, seed=2)
    serial = travel_time_matrix(grid, o.nodes, workers=1)
    par = travel_time_matrix(grid, o.nodes, workers=4, chunk=4)
    np.testing.assert_array_equal(serial, par)
    ref = ScipyDijkstra(grid)
    for i, s in enumerate(o.nodes[:10]):
        np.testing.assert_allclose(serial[i], ref.single_source(int(s))[o.nodes], rtol=1e-12)
    assert np.all(np.diag(serial) == 0)


def test_rectangular_matrix(grid):
    o = generate_orders(grid, 30, seed=3)
    m = travel_time_matrix(grid, o.nodes[:5], o.nodes, workers=1)
    assert m.shape == (5, 30)
