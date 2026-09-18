import numpy as np
import pytest

from routelp import cvrplib
from routelp.model import CVRPInstance
from routelp.routing.bruteforce import best_order, solve_tiny_cvrp
from routelp.routing.heuristic import HeuristicSolver
from routelp.routing.savings import Savings
from routelp.validate import assert_feasible
from tests.test_routing_moves import random_instance


@pytest.mark.parametrize("layers", ["savings", "ls", "sa"])
@pytest.mark.parametrize("name", ["A-n32-k5", "P-n19-k2", "A-n45-k6"])
def test_heuristics_feasible_on_cvrplib(name, layers):
    inst = cvrplib.load(name)
    s = HeuristicSolver(layers, iters_per_customer=300).solve(inst, seed=0)
    assert_feasible(inst, s)
    assert s.cost >= inst.bks - 1e-9


def test_layers_do_not_get_worse():
    inst = cvrplib.load("A-n45-k6")
    costs = [HeuristicSolver(l, iters_per_customer=500).solve(inst, seed=3).cost
             for l in ("savings", "ls", "sa")]
    assert costs[0] >= costs[1] >= costs[2]


def test_heuristic_is_seeded():
    inst = cvrplib.load("A-n32-k5")
    a = HeuristicSolver("sa", iters_per_customer=200).solve(inst, seed=5)
    b = HeuristicSolver("sa", iters_per_customer=200).solve(inst, seed=5)
    assert a.routes == b.routes


@pytest.mark.parametrize("seed", range(5))
def test_routes_no_worse_than_brute_force_order_allows(seed):
    """Each route of an LS plan is compared to the optimal order of its stops
    (<= 8 stops): local search must stay feasible and never beat brute force."""
    inst = random_instance(seed, 12, cap=25)
    s = HeuristicSolver("sa", iters_per_customer=400).solve(inst, seed=seed)
    assert_feasible(inst, s)
    for r in s.routes:
        stops = r[1:-1]
        if len(stops) <= 8:
            opt, _ = best_order(inst.dist, stops)
            from routelp.model import route_cost
            assert route_cost(inst.dist, r) >= opt - 1e-9


@pytest.mark.parametrize("seed", range(6))
def test_sa_matches_brute_force_on_tiny_instances(seed):
    inst = random_instance(seed, 7, cap=20)
    exact = solve_tiny_cvrp(inst)
    assert_feasible(inst, exact)
    heur = HeuristicSolver("sa", iters_per_customer=2000).solve(inst, seed=seed)
    assert_feasible(inst, heur)
    assert heur.cost >= exact.cost - 1e-9
    assert heur.cost == pytest.approx(exact.cost)


def test_savings_merges_in_travel_direction():
    # Two customers on a one-way loop: 0 -> 1 -> 2 -> 0 is cheap, reverse is not.
    d = np.array([[0, 1, 50], [50, 0, 1], [1, 50, 0]], dtype=float)
    inst = CVRPInstance("loop", d, np.array([0, 1, 1]), capacity=5)
    s = Savings().solve(inst)
    assert s.routes == [[0, 1, 2, 0]] and s.cost == 3
