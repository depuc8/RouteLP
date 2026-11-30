# Interview notes

Short answers to the questions in the build spec, each tied to something this
repo measured. Numbers come from [`results/`](results).

**1. How did you split "deliver orders at lowest cost", and why in that order?**
I split it into three decisions that run on very different time scales:

1. where the hubs go (months),
2. which hub serves each order (daily),
3. how each vehicle drives (each trip).

Each step fixes the inputs of the next. Hubs define the assignment's columns,
and the assignment defines one CVRP per hub. The split loses some optimality,
because the LP minimises direct hub-to-order time rather than routed time. In
2 of 120 scenarios that made the LP plan 1.8–2.6 % worse after routing. In
return, every piece becomes a standard problem with a known method and a
benchmark to test it against.

**2. Why is assignment an LP but routing an integer program? Why is routing NP-hard?**
Assignment with unit capacity is a transportation problem. Its matrix is
totally unimodular, so the LP optimum is already integral. Routing needs
binary arc variables, plus constraints that tie arcs into tours. CVRP
contains the TSP as a special case (one vehicle with infinite capacity), and
the TSP is NP-hard, so CVRP is too.

**3. Why does the LP return whole numbers, and when would it stop?**
The constraint matrix is the incidence matrix of a bipartite graph, which is
totally unimodular. With integer right-hand sides, every vertex of the
polytope is integral, and the simplex method returns a vertex. All 155 city
LPs came back exactly 0/1. That stops as soon as capacity counts parcel sizes
(Σ sᵢxᵢⱼ ≤ Cⱼ), which turns the problem into the generalized assignment
problem, and fractional vertices appear.

**4. What are subtours, how does MTZ stop them, and why does it scale badly?**
A subtour is a cycle of customers that never visits the depot. Each one
satisfies the in-degree and out-degree constraints, but it is not a real
route. MTZ gives each customer a load uᵢ and requires uⱼ ≥ uᵢ + qⱼ whenever
i→j is used. Around a cycle without the depot, the load would have to grow
forever, which is impossible. The constraint is enforced with a big-M term
(−Q(1−xᵢⱼ)), which makes the LP relaxation weak, so branch-and-bound has
little bound to prune with. In this repo the exact model proved optimality on
every instance up to 14 customers, missed some at 16, and missed all from 20,
where it ended with 11–41 % gaps.

**5. Clarke–Wright savings and its complexity.**
Start with one route per customer. Joining the route that ends at i to the
route that starts at j saves d(i,0) + d(0,j) − d(i,j). Compute every saving,
sort them once (O(n² log n)), and merge greedily in that order whenever i
ends one route, j starts another, and the combined load fits. On the 72
CVRPLIB instances this gives a 6.3 % gap in about 2 ms.

**6. How does simulated annealing escape local optima, and how did you set the temperature?**
It accepts a worsening move with probability exp(−Δ/T), so at high
temperature it can climb out of a valley. T₀ is calibrated from a sample of
uphill moves, so that an average one is accepted with probability 0.3. T then
cools geometrically to T₀/1000, in 4 reheat cycles that each restart from the
best plan found so far. Local search reaches a 4.7 % gap; adding SA brings it
to 0.73 %.

**7. Why is A* exact here, and what if the heuristic overestimates?**
The heuristic is great-circle distance ÷ the top speed, which is a lower
bound on the remaining travel time, so it is admissible and A* stays optimal.
If it overestimated, A* could settle the target through a worse path before
finding the better one, and the costs would be wrong. The tests check
admissibility directly and compare every result against SciPy (0 mismatches
in 1,000 pairs).

**8. Where does continuous placement go wrong on a real road network?**
It measures straight lines. It ignores one-way streets, rail lines, lakes and
the sparse crossings of arterial roads, and its optimal point may not lie on
a road at all, so it has to be snapped. With 1–3 hubs, p-median beat Weber on
road travel time by up to 11 % (at k = 2). The two models' hubs sat 0.5–1.4 km
apart.

**9. How do you know a plan is correct, and how do you know it is good?**
Correct: an independent checker recomputes everything on every plan. It
checks that each order is delivered once, that no vehicle exceeds capacity,
that each route starts and ends at its hub, and that the cost matches the
matrix. Good: three references.

* CVRPLIB best known costs: 0.73 % mean gap.
* Proven MTZ optima: matched on 25 of 26.
* Brute force on tiny cases: matched in the tests.

**10. Where does the remaining 0.73 % gap come from?**
Mostly from the X set (1.85 %), where instances have many short, tight routes.
There, single-customer moves rarely find feasible improvements, and 10 s of
pure-Python SA is a small search budget. The fixes would be richer
neighbourhoods (cross-exchange, ejection chains), infeasible-space search
with capacity penalties, or a population method such as HGS.

**11. What changes if orders arrive continuously?**
The problem becomes dynamic. Hubs stay fixed. Assignment and routing are
re-solved over a rolling horizon, and new orders are inserted into existing
routes using the same O(1) insertion deltas as the relocate move. Time
windows and vehicle positions become constraints. This is the "real-time
re-routing" that the spec leaves out of scope.
