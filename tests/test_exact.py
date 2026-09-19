import pytest

from routelp import cvrplib
from routelp.routing.bruteforce import solve_tiny_cvrp
from routelp.routing.exact import MTZSolver
from routelp.routing.heuristic import HeuristicSolver
from routelp.validate import assert_feasible
from tests.test_routing_moves import random_instance


@pytest.mark.parametrize("seed", range(4))
def test_mtz_matches_brute_force(seed):
    inst = random_instance(seed, 6, cap=18)
    s = MTZSolver().solve(inst, time_limit=30)
    assert s.status == "optimal"
    assert_feasible(inst, s)
    assert s.cost == pytest.approx(solve_tiny_cvrp(inst).cost)


def test_mtz_proves_optimality_on_p_n16_k8():
    inst = cvrplib.load("P-n16-k8")
    s = MTZSolver().solve(inst, time_limit=60)
    assert s.status == "optimal" and s.gap == pytest.approx(0, abs=1e-6)
    assert_feasible(inst, s)
    assert s.cost == inst.bks
    h = HeuristicSolver("sa", iters_per_customer=1000).solve(inst, seed=0)
    assert h.cost >= s.cost


def test_mtz_reports_time_limit_status():
    inst = cvrplib.load("A-n32-k5")
    s = MTZSolver().solve(inst, time_limit=2)
    assert s.status in ("time_limit", "time_limit_no_solution")
    if s.routes:
        assert_feasible(inst, s)
        assert s.gap is not None and s.gap > 0


def test_ortools_baseline_feasible():
    pytest.importorskip("ortools")
    from routelp.routing.ortools_solver import ORToolsSolver

    inst = cvrplib.load("A-n32-k5")
    s = ORToolsSolver().solve(inst, time_limit=2)
    assert_feasible(inst, s)
    assert s.cost >= inst.bks
