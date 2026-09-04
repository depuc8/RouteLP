import numpy as np
import pytest

from routelp.model import CVRPInstance, Solution, plan_cost
from routelp.validate import InfeasiblePlan, assert_feasible, check


@pytest.fixture
def inst():
    rng = np.random.default_rng(0)
    d = rng.uniform(1, 10, size=(6, 6))
    np.fill_diagonal(d, 0)
    return CVRPInstance("tiny", d, np.array([0, 3, 4, 2, 5, 1]), capacity=8)


def sol(inst, routes, cost=None):
    return Solution(routes, plan_cost(inst.dist, routes) if cost is None else cost)


def test_good_plan_passes(inst):
    s = sol(inst, [[0, 1, 2, 0], [0, 3, 4, 5, 0]])
    assert check(inst, s) == []
    assert_feasible(inst, s)


def test_rejects_missed_order(inst):
    errs = check(inst, sol(inst, [[0, 1, 2, 0], [0, 3, 4, 0]]))
    assert any("never delivered" in e for e in errs)


def test_rejects_duplicate_delivery(inst):
    errs = check(inst, sol(inst, [[0, 1, 2, 0], [0, 3, 4, 5, 1, 0]]))
    assert any("more than once" in e for e in errs)


def test_rejects_overfull_vehicle(inst):
    errs = check(inst, sol(inst, [[0, 1, 2, 4, 0], [0, 3, 5, 0]]))
    assert any("over capacity" in e for e in errs)


def test_rejects_route_not_returning_to_hub(inst):
    errs = check(inst, sol(inst, [[0, 1, 2], [0, 3, 4, 5, 0]]))
    assert any("does not return" in e for e in errs)


def test_rejects_route_not_starting_at_hub(inst):
    errs = check(inst, sol(inst, [[1, 2, 0], [0, 3, 4, 5, 0]]))
    assert any("does not start" in e for e in errs)


def test_rejects_wrong_reported_cost(inst):
    good = sol(inst, [[0, 1, 2, 0], [0, 3, 4, 5, 0]])
    bad = Solution(good.routes, good.cost * 0.9)
    errs = check(inst, bad)
    assert any("reported cost" in e for e in errs)
    with pytest.raises(InfeasiblePlan):
        assert_feasible(inst, bad)


def test_rejects_unknown_customer_and_depot_midroute(inst):
    errs = check(inst, sol(inst, [[0, 1, 0, 2, 0], [0, 3, 4, 5, 0]], cost=0))
    assert any("mid-route" in e for e in errs)
    errs = check(inst, Solution([[0, 1, 2, 9, 0], [0, 3, 4, 5, 0]], 0))
    assert any("unknown customer" in e for e in errs)


def test_rejects_too_many_vehicles(inst):
    s = sol(inst, [[0, 1, 0], [0, 2, 0], [0, 3, 4, 0], [0, 5, 0]])
    assert check(inst, s, max_vehicles=3)
