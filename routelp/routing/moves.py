"""Neighbourhood moves with O(1) cost deltas, shared by local search and SA.

A :class:`RouteState` holds the current routes (interiors, without the depot)
and, for each customer, which route it is in and at what position. Each move
computes its cost change from the handful of edges it touches instead of
re-scoring whole routes:

* relocate  -- move customer u between two consecutive stops (a, b)
* swap      -- exchange customers u and v of two different routes
* 2-opt*    -- exchange the tails of two routes (no reversal)
* 2-opt     -- reverse a segment inside one route
* new route -- move u out to a vehicle of its own

Travel times are asymmetric (one-way streets), so reversing a segment changes
the cost of the edges *inside* it. 2-opt therefore keeps forward and backward
segment sums and charges ``rev - fwd`` for the reversed part.

Every move keeps the plan capacity-feasible.
"""

from __future__ import annotations

import numpy as np

from ..model import CVRPInstance

EPS = 1e-9


class RouteState:
    def __init__(self, inst: CVRPInstance, routes: list[list[int]], n_neighbors: int = 30):
        self.inst = inst
        self.D = inst.dist.tolist()
        self.q = [int(x) for x in inst.demand]
        self.Q = int(inst.capacity)
        n = inst.n_customers
        self.n = n
        self.routes: list[list[int]] = [list(r) for r in routes if r]
        self.load: list[int] = [0] * len(self.routes)
        self.cum: list[list[int]] = [[] for _ in self.routes]  # prefix loads
        self.route_of = [-1] * (n + 1)
        self.pos_of = [-1] * (n + 1)
        for r in range(len(self.routes)):
            self._reindex(r)
        # Granular neighbourhoods: only pair each customer with its k nearest.
        d = inst.dist[1:, 1:]
        sym = np.minimum(d, d.T).astype(float)
        np.fill_diagonal(sym, np.inf)
        k = min(n_neighbors, max(n - 1, 0))
        if k > 0:
            nb = np.argsort(sym, axis=1, kind="stable")[:, :k] + 1
            self.nb = [[]] + nb.tolist()
        else:
            self.nb = [[] for _ in range(n + 1)]

    # ------------------------------------------------------------ bookkeeping
    def _reindex(self, r: int) -> None:
        route = self.routes[r]
        q = self.q
        acc = 0
        cum = []
        for i, c in enumerate(route):
            self.route_of[c] = r
            self.pos_of[c] = i
            acc += q[c]
            cum.append(acc)
        self.cum[r] = cum
        self.load[r] = acc

    def prev(self, c: int) -> int:
        i = self.pos_of[c]
        return self.routes[self.route_of[c]][i - 1] if i > 0 else 0

    def next(self, c: int) -> int:
        r, i = self.route_of[c], self.pos_of[c]
        route = self.routes[r]
        return route[i + 1] if i + 1 < len(route) else 0

    def route_cost(self, r: int) -> float:
        D = self.D
        route = self.routes[r]
        if not route:
            return 0.0
        total = D[0][route[0]] + D[route[-1]][0]
        for a, b in zip(route, route[1:]):
            total += D[a][b]
        return total

    def cost(self) -> float:
        return sum(self.route_cost(r) for r in range(len(self.routes)))

    def interiors(self) -> list[list[int]]:
        return [list(r) for r in self.routes if r]

    def snapshot(self) -> list[list[int]]:
        return [r[:] for r in self.routes]

    # ------------------------------------------------------------- relocate
    def delta_relocate(self, u: int, a: int, b: int, rv: int):
        """Cost change of moving u between consecutive stops a -> b of route rv."""
        if u == a or u == b:
            return None
        ru = self.route_of[u]
        if ru != rv and self.load[rv] + self.q[u] > self.Q:
            return None
        D = self.D
        pu, nu = self.prev(u), self.next(u)
        if a == pu and b == nu:  # only possible when (a, b) is the same slot
            return None
        return (D[pu][nu] - D[pu][u] - D[u][nu]) + (D[a][u] + D[u][b] - D[a][b])

    def apply_relocate(self, u: int, a: int, b: int, rv: int) -> None:
        ru = self.route_of[u]
        self.routes[ru].pop(self.pos_of[u])
        self._reindex(ru)
        route = self.routes[rv]
        if a != 0:
            idx = self.pos_of[a] + 1
        elif b != 0:
            idx = self.pos_of[b]
        else:
            idx = 0
        route.insert(idx, u)
        self._reindex(rv)

    def delta_new_route(self, u: int):
        """Cost change of moving u out to a route of its own (one more vehicle)."""
        if len(self.routes[self.route_of[u]]) == 1:
            return None
        D = self.D
        pu, nu = self.prev(u), self.next(u)
        return D[pu][nu] - D[pu][u] - D[u][nu] + D[0][u] + D[u][0]

    def apply_new_route(self, u: int) -> None:
        ru = self.route_of[u]
        self.routes[ru].pop(self.pos_of[u])
        self._reindex(ru)
        self.routes.append([u])
        self.load.append(0)
        self.cum.append([])
        self._reindex(len(self.routes) - 1)

    # ----------------------------------------------------------------- swap
    def delta_swap(self, u: int, v: int):
        ru, rv = self.route_of[u], self.route_of[v]
        if ru == rv:
            return None
        q = self.q
        if self.load[ru] - q[u] + q[v] > self.Q or self.load[rv] - q[v] + q[u] > self.Q:
            return None
        D = self.D
        pu, nu, pv, nv = self.prev(u), self.next(u), self.prev(v), self.next(v)
        return (D[pu][v] + D[v][nu] - D[pu][u] - D[u][nu]
                + D[pv][u] + D[u][nv] - D[pv][v] - D[v][nv])

    def apply_swap(self, u: int, v: int) -> None:
        ru, rv = self.route_of[u], self.route_of[v]
        self.routes[ru][self.pos_of[u]] = v
        self.routes[rv][self.pos_of[v]] = u
        self._reindex(ru)
        self._reindex(rv)

    # --------------------------------------------------------------- 2-opt*
    def delta_two_opt_star(self, u: int, v: int, link_to_v: bool):
        """Exchange route tails between the routes of u and v.

        ``link_to_v=False``: cut after u and after v, giving
        ``ru[..u] + rv[v+1..]`` and ``rv[..v] + ru[u+1..]``.
        ``link_to_v=True``: cut after u and before v, giving
        ``ru[..u] + rv[v..]`` and ``rv[..prev v] + ru[u+1..]`` (new edge u -> v).
        """
        ru, rv = self.route_of[u], self.route_of[v]
        if ru == rv:
            return None
        iu, iv = self.pos_of[u], self.pos_of[v]
        head_u = self.cum[ru][iu]
        tail_u = self.load[ru] - head_u
        head_v = self.cum[rv][iv] if not link_to_v else (self.cum[rv][iv - 1] if iv > 0 else 0)
        tail_v = self.load[rv] - head_v
        if head_u + tail_v > self.Q or head_v + tail_u > self.Q:
            return None
        D = self.D
        nu = self.next(u)
        if link_to_v:
            pv = self.prev(v)
            return D[u][v] + D[pv][nu] - D[u][nu] - D[pv][v]
        nv = self.next(v)
        return D[u][nv] + D[v][nu] - D[u][nu] - D[v][nv]

    def apply_two_opt_star(self, u: int, v: int, link_to_v: bool) -> None:
        ru, rv = self.route_of[u], self.route_of[v]
        iu, iv = self.pos_of[u], self.pos_of[v]
        a, b = self.routes[ru], self.routes[rv]
        cut_v = iv if link_to_v else iv + 1
        self.routes[ru] = a[: iu + 1] + b[cut_v:]
        self.routes[rv] = b[:cut_v] + a[iu + 1:]
        self._reindex(ru)
        self._reindex(rv)

    # ---------------------------------------------------------------- 2-opt
    def delta_two_opt(self, r: int, i: int, j: int):
        """Cost change of reversing positions i..j (inclusive) of route r."""
        if i >= j:
            return None
        D = self.D
        route = self.routes[r]
        pred = route[i - 1] if i > 0 else 0
        succ = route[j + 1] if j + 1 < len(route) else 0
        fwd = rev = 0.0
        for t in range(i, j):
            a, b = route[t], route[t + 1]
            fwd += D[a][b]
            rev += D[b][a]
        return D[pred][route[j]] + D[route[i]][succ] - D[pred][route[i]] - D[route[j]][succ] + rev - fwd

    def apply_two_opt(self, r: int, i: int, j: int) -> None:
        route = self.routes[r]
        route[i: j + 1] = route[i: j + 1][::-1]
        self._reindex(r)

    def best_two_opt(self, r: int):
        """Best segment reversal in route r, O(L^2) with running segment sums."""
        D = self.D
        route = self.routes[r]
        L = len(route)
        best, arg = -EPS, None
        for i in range(L - 1):
            pred = route[i - 1] if i > 0 else 0
            ri = route[i]
            base_in = D[pred][ri]
            fwd = rev = 0.0
            for j in range(i + 1, L):
                a, b = route[j - 1], route[j]
                fwd += D[a][b]
                rev += D[b][a]
                succ = route[j + 1] if j + 1 < L else 0
                delta = D[pred][b] + D[ri][succ] - base_in - D[b][succ] + rev - fwd
                if delta < best:
                    best, arg = delta, (i, j)
        return (best, arg) if arg else (None, None)

    # ---------------------------------------------------------- neighbourhood
    def candidate_moves(self, u: int, v: int):
        """All moves pairing u with neighbour v, as (delta, kind, args)."""
        out = []
        rv = self.route_of[v]
        for a, b in ((v, self.next(v)), (self.prev(v), v)):
            d = self.delta_relocate(u, a, b, rv)
            if d is not None:
                out.append((d, "relocate", (u, a, b, rv)))
        if self.route_of[u] != rv:
            d = self.delta_swap(u, v)
            if d is not None:
                out.append((d, "swap", (u, v)))
            for link in (False, True):
                d = self.delta_two_opt_star(u, v, link)
                if d is not None:
                    out.append((d, "2opt*", (u, v, link)))
        else:
            i, j = sorted((self.pos_of[u], self.pos_of[v]))
            # reverse so that u and v become adjacent: segment after the first
            if self.pos_of[u] < self.pos_of[v]:
                seg = (i + 1, j)
            else:
                seg = (i, j - 1)
            d = self.delta_two_opt(self.route_of[u], *seg)
            if d is not None:
                out.append((d, "2opt", (self.route_of[u], *seg)))
        return out

    def apply(self, kind: str, args) -> None:
        if kind == "relocate":
            self.apply_relocate(*args)
        elif kind == "swap":
            self.apply_swap(*args)
        elif kind == "2opt*":
            self.apply_two_opt_star(*args)
        elif kind == "2opt":
            self.apply_two_opt(*args)
        elif kind == "new":
            self.apply_new_route(*args)
        else:
            raise ValueError(kind)
