"""Simulated annealing over the same neighbourhood as local search.

At temperature T a move with cost change delta is accepted with probability
min(1, exp(-delta / T)), so uphill moves that let the search leave a local
optimum are taken often when T is high and rarely when it is low.

Temperature schedule: T0 is set so that the average uphill move seen in a
random sample is accepted with probability ``p0`` (default 0.3); T then
cools geometrically to ``T0 * end_ratio``. The run is split into ``cycles``
equal cooling cycles (measured in iterations or, with a time limit, in
elapsed time); each cycle restarts from the best plan seen so far and
reheats, which helps escape deep valleys when capacity is tight. The best
plan is kept and polished with local search at the end.
"""

from __future__ import annotations

import math
import random
import time

from .moves import EPS, RouteState


def random_move(state: RouteState, rng: random.Random):
    u = rng.randint(1, state.n)
    nb = state.nb[u]
    if not nb:
        return None
    if rng.random() < 0.02:
        d = state.delta_new_route(u)
        return None if d is None else (d, "new", (u,))
    v = nb[rng.randrange(len(nb))]
    moves = state.candidate_moves(u, v)
    return moves[rng.randrange(len(moves))] if moves else None


def initial_temperature(state: RouteState, rng: random.Random, p0: float = 0.3,
                        samples: int = 300) -> float:
    ups = []
    for _ in range(samples):
        m = random_move(state, rng)
        if m is not None and m[0] > EPS:
            ups.append(m[0])
    if not ups:
        return 1.0
    return -(sum(ups) / len(ups)) / math.log(p0)


def anneal(state: RouteState, rng: random.Random, iterations: int | None = None,
           time_limit: float | None = None, p0: float = 0.3, end_ratio: float = 1e-3,
           cycles: int = 4):
    """Run SA in place; leaves the *best* plan found in ``state``."""
    if iterations is None and time_limit is None:
        raise ValueError("give iterations or time_limit")
    T0 = initial_temperature(state, rng, p0)
    log_ratio = math.log(end_ratio)
    cur = state.cost()
    best, best_routes = cur, state.snapshot()
    start = time.perf_counter()
    it = accepted = 0
    frac = 0.0
    cycle = 0
    k = len(state.nb[1]) if state.n > 1 else 0
    while True:
        if iterations is not None:
            if it >= iterations:
                break
            frac = it / iterations
        if time_limit is not None and it % 64 == 0:
            frac_t = (time.perf_counter() - start) / time_limit
            if frac_t >= 1:
                break
            frac = frac_t if iterations is None else max(frac, frac_t)
        it += 1
        cyc = min(int(frac * cycles), cycles - 1)
        if cyc != cycle:  # reheat from the best plan
            cycle = cyc
            state.__init__(state.inst, [r[:] for r in best_routes], n_neighbors=k)
            cur = best
        T = T0 * math.exp(log_ratio * (frac * cycles - cyc))
        m = random_move(state, rng)
        if m is None:
            continue
        delta, kind, args = m
        if delta < 0 or rng.random() < math.exp(-delta / T):
            state.apply(kind, args)
            cur += delta
            accepted += 1
            if cur < best - EPS:
                best, best_routes = cur, state.snapshot()
    state.__init__(state.inst, best_routes, n_neighbors=k)
    return {"iterations": it, "accepted": accepted, "T0": T0}
