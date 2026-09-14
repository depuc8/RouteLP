"""Property tests: every move's O(1) delta equals the cost change after
applying it and re-scoring the whole plan, on asymmetric matrices."""

import random

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from routelp.model import CVRPInstance
from routelp.routing.moves import RouteState


def random_instance(seed, n, cap=None):
    rng = np.random.default_rng(seed)
    d = rng.integers(1, 100, size=(n + 1, n + 1)).astype(float)  # asymmetric
    np.fill_diagonal(d, 0)
    q = np.concatenate([[0], rng.integers(1, 10, n)])
    cap = cap or int(q.sum() // 3 + 10)
    return CVRPInstance("rand", d, q, cap)


def random_routes(inst, seed):
    rng = random.Random(seed)
    cust = list(inst.customers)
    rng.shuffle(cust)
    routes, cur, load = [], [], 0
    for c in cust:
        if load + inst.demand[c] > inst.capacity:
            routes.append(cur)
            cur, load = [], 0
        cur.append(c)
        load += inst.demand[c]
    routes.append(cur)
    return routes


def check_state(state):
    seen = sorted(c for r in state.routes for c in r)
    assert seen == list(range(1, state.n + 1))
    for r, route in enumerate(state.routes):
        assert sum(state.q[c] for c in route) == state.load[r] <= state.Q
        for i, c in enumerate(route):
            assert state.route_of[c] == r and state.pos_of[c] == i


@settings(max_examples=150, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(3, 25), steps=st.integers(1, 40))
def test_move_deltas_match_rescoring(seed, n, steps):
    inst = random_instance(seed, n)
    state = RouteState(inst, random_routes(inst, seed), n_neighbors=8)
    rng = random.Random(seed)
    for _ in range(steps):
        u = rng.randint(1, n)
        v = rng.choice(state.nb[u])
        moves = state.candidate_moves(u, v)
        d = state.delta_new_route(u)
        if d is not None:
            moves.append((d, "new", (u,)))
        if not moves:
            continue
        delta, kind, args = rng.choice(moves)
        before = state.cost()
        state.apply(kind, args)
        after = state.cost()
        assert abs((after - before) - delta) < 1e-6, (kind, args)
        check_state(state)


@settings(max_examples=100, deadline=None)
@given(seed=st.integers(0, 10_000), n=st.integers(3, 15))
def test_two_opt_reversal_rescored_on_asymmetric_matrix(seed, n):
    inst = random_instance(seed, n, cap=10_000)
    state = RouteState(inst, [list(range(1, n + 1))])
    rng = random.Random(seed)
    i = rng.randrange(n - 1)
    j = rng.randrange(i + 1, n)
    d = state.delta_two_opt(0, i, j)
    before = state.cost()
    state.apply_two_opt(0, i, j)
    assert abs(state.cost() - before - d) < 1e-6
    best, arg = state.best_two_opt(0)
    if arg is not None:
        before = state.cost()
        state.apply_two_opt(0, *arg)
        assert abs(state.cost() - before - best) < 1e-6
