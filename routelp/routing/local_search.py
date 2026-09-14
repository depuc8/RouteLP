"""Local search: descend with relocate, swap, 2-opt* and 2-opt until no move improves.

Each pass visits customers in random order and, for each neighbour in its
granular list, applies the best improving move. Intra-route 2-opt then runs
on every route. Every applied move strictly lowers the cost, so the search
terminates at a local optimum.
"""

from __future__ import annotations

import random
import time

from .moves import EPS, RouteState


def two_opt_all(state: RouteState) -> bool:
    improved = False
    for r in range(len(state.routes)):
        while True:
            d, arg = state.best_two_opt(r)
            if arg is None:
                break
            state.apply_two_opt(r, *arg)
            improved = True
    return improved


def descend(state: RouteState, rng: random.Random, deadline: float | None = None) -> int:
    """Run local search in place. Returns the number of moves applied."""
    applied = 0
    customers = list(range(1, state.n + 1))
    improved = True
    while improved:
        improved = two_opt_all(state)
        rng.shuffle(customers)
        for u in customers:
            d = state.delta_new_route(u)
            if d is not None and d < -EPS:
                state.apply_new_route(u)
                applied += 1
                improved = True
            for v in state.nb[u]:
                best = None
                for move in state.candidate_moves(u, v):
                    if move[0] < -EPS and (best is None or move[0] < best[0]):
                        best = move
                if best is not None:
                    state.apply(best[1], best[2])
                    applied += 1
                    improved = True
            if deadline is not None and time.perf_counter() > deadline:
                return applied
    return applied
