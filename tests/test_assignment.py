import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from routelp.assignment import GreedyAssigner, LPAssigner, brute_force_assignment


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(1, 7), k=st.integers(1, 3))
def test_lp_is_integral_and_matches_brute_force(seed, n, k):
    rng = np.random.default_rng(seed)
    cost = rng.uniform(1, 100, size=(n, k)).round(1)
    capacity = rng.integers(0, n + 1, size=k)
    if capacity.sum() < n:
        capacity[0] += n - capacity.sum()
    lp = LPAssigner().assign(cost, capacity)
    assert lp.integral, lp.max_fractional
    assert np.all(np.bincount(lp.hub_of, minlength=k) <= capacity)
    assert lp.cost == pytest.approx(brute_force_assignment(cost, capacity))
    g = GreedyAssigner().assign(cost, capacity)
    assert np.all(np.bincount(g.hub_of, minlength=k) <= capacity)
    assert g.cost >= lp.cost - 1e-9


def test_lp_integral_at_scale():
    rng = np.random.default_rng(0)
    cost = rng.uniform(60, 3600, size=(500, 5))
    lp = LPAssigner().assign(cost, np.full(5, 100))
    assert lp.integral
    assert lp.cost < GreedyAssigner().assign(cost, np.full(5, 100)).cost


def test_greedy_overflows_to_next_nearest():
    cost = np.array([[1.0, 5.0], [1.0, 2.0], [1.0, 9.0]])
    g = GreedyAssigner().assign(cost, np.array([2, 1]))
    assert g.hub_of.tolist() == [0, 0, 1]
    lp = LPAssigner().assign(cost, np.array([2, 1]))
    assert lp.hub_of.tolist() == [0, 1, 0] and lp.cost == 4.0 < g.cost


def test_infeasible_capacity_raises():
    with pytest.raises(ValueError):
        LPAssigner().assign(np.ones((5, 2)), np.array([2, 2]))
