# RouteLP

RouteLP plans last-mile delivery for one Indian city, Bengaluru, on its real
OpenStreetMap road network. It decides where to put delivery hubs, which hub
serves each order, and the route each vehicle drives, at the lowest total
driving time. The broad problem ("deliver orders at lowest cost") is split
into three standard optimization problems, each solved with the right kind of
method:

1. **Hub placement:** a nonlinear Weber model (continuous) and a p-median
   integer program that picks k of a set of candidate sites.
2. **Assignment:** a linear program (the transportation problem).
3. **Routing:** the capacitated vehicle routing problem (CVRP). Small cases are
   solved exactly with an MTZ integer program. Large ones use our own
   heuristics: Clarke–Wright savings, local search and simulated annealing.

Dijkstra, A*, Weiszfeld and every routing heuristic are written from scratch
in Python. HiGHS (through SciPy) solves only the LP and integer-program
models, and Google OR-Tools is used only as a baseline. An independent
checker validates every plan the system produces before it reaches a report.

> **The orders are synthetic.** No public dataset of real Indian delivery
> orders exists, so all orders are seeded random draws on residential road
> nodes.

![LP plan on central Bengaluru](docs/plan/routes_lp.png)

*300 synthetic orders, 4 p-median hubs, routes drawn along real roads
([interactive map](docs/plan/routes_lp.html)). Map data © OpenStreetMap contributors.*

## Headline results (all measured)

| Claim | Measured |
|---|---|
| Road network | 26,337 nodes, 69,589 directed edges (5 km around MG Road, largest strongly connected component) |
| Dijkstra and A* vs SciPy | 1,000 random pairs, **0 mismatches**; A* expands **46.5 %** of the nodes Dijkstra expands |
| LP assignment vs greedy nearest hub | **12.8 % ± 5.8 %** less routed driving time when hubs are 5 % above fair share (40 scenarios); 18.2 % when hubs are exactly full; 0 % when hubs have spare room |
| LP integrality | every one of the 155 city LPs came back exactly 0/1 (largest distance from 0/1: 0.0) |
| Routing heuristic on CVRPLIB | **0.73 %** mean gap to best known over **72** instances (A, P and X up to 200 customers), 3 seeds, 10 s each; reaches the best known cost on 32 of 72 |
| vs OR-Tools at the same 10 s limit | OR-Tools: 2.74 % mean gap; our heuristic is better on 53 instances, worse on 5 |
| Exact MTZ model | proves optimality on every instance up to **14** customers within 60 s; first misses at 16; none solved from 20 |
| Heuristic vs proven optimum | equal on 25 of 26 instances the exact model solved; 1.49 % above on the other |
| Parallel matrix (1200×1200) | **4.2×** faster with 8 worker processes than with 1 (16.5 s → 3.9 s) |

## Pipeline

```
 City road network ──► Travel-time matrix ◄── Order generator
 OSM drive graph,      our Dijkstra, one       synthetic, seeded,
 largest SCC,          per source, parallel    sizes on residential
 travel times          worker processes        nodes
                              │ travel times
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
 Hub placement ──────► Assignment ─────────► Routing (CVRP)
 Weber (nonlinear)     LP with hub            savings + LS + SA,
 p-median (IP)         capacities vs          exact MTZ for small n
                       greedy nearest hub            │
                                                     ▼
 CVRPLIB instances ──► (benchmarks)          Feasibility checker
 best known costs                            every order once, capacity,
                                             starts/ends at hub, cost
                              Reports and maps ◄─────┘
```

Every stage sits behind an interface, so methods can be swapped and compared:
`ShortestPathSolver` (Dijkstra, A*, SciPy), `PlacementModel` (Weber, p-median),
`Assigner` (LP, greedy) and `RoutingSolver` (savings, savings+LS,
savings+LS+SA, MTZ, OR-Tools).

| Module | What it does |
|---|---|
| `routelp/graph.py` | OSMnx download, largest SCC, travel time = length ÷ speed for the road type, CSR storage, synthetic grid city for offline tests |
| `routelp/shortest_paths.py` | Dijkstra and A* with binary heaps; SciPy reference |
| `routelp/matrix.py` | many-to-many travel-time matrix over a process pool |
| `routelp/orders.py` | seeded synthetic orders (uniform or clustered by area) |
| `routelp/placement.py` | Weiszfeld, SciPy BFGS, Cooper multi-start, p-median IP |
| `routelp/assignment.py` | transportation LP, greedy baseline, brute-force reference |
| `routelp/routing/` | savings, move engine, local search, SA, MTZ, OR-Tools, brute force |
| `routelp/validate.py` | the independent feasibility checker |
| `routelp/pipeline.py` | city → hubs → assignment → routes |
| `routelp/scenarios.py` | many seeds and settings across worker processes into one table |
| `routelp/experiments.py` | the benchmark suite below |
| `routelp/viz.py`, `report.py` | Folium and Matplotlib maps, Markdown cost report |

## The models

### Road network and shortest paths

The OSM drive network is reduced to its largest strongly connected component,
so every node can reach every other. Edge cost is length ÷ a speed for the road
type, which gives travel time in seconds. The speeds are deliberately slow
urban values (45 km/h on trunk roads, 18 km/h on residential streets; see
`SPEED_KMH`).

* **Dijkstra**, binary heap with lazy deletion: O((V + E) log V) per source.
* **A\***: the heuristic is great-circle distance to the target ÷ the top road
  speed. An OSM edge's length follows its geometry, so it is never shorter
  than the great-circle distance between its ends, and no road is faster than
  the top speed. The heuristic therefore never overestimates, and A* stays
  exact.
* One-way streets make the matrix **asymmetric**. Every routing algorithm
  respects direction, and 2-opt re-scores reversed segments (see below).

### Hub placement

**Continuous (nonlinear Weber problem).** Over the hub location y,

  minimise f(y) = Σᵢ wᵢ ‖y − pᵢ‖

where pᵢ is order i's location in UTM metres (never degrees) and wᵢ its size.
f is convex but not linear, and it is not differentiable at the order points.
It is solved two ways, and the two answers agree in the tests:

* SciPy `minimize` (BFGS) on a smoothed norm.
* Our own **Weiszfeld** fixed-point iteration,
  y ← Σ(wᵢpᵢ/‖y−pᵢ‖) / Σ(wᵢ/‖y−pᵢ‖), with the Vardi–Zhang step for when it
  lands on a data point.

For k hubs, Cooper's location–allocation alternates between "assign each
order to the nearest hub" and "re-solve each hub's Weber problem". That only
finds a local optimum, so it runs from 8 k-means++ starts and keeps the best.
Each hub is then snapped to its nearest road node.

**Discrete (p-median integer program).** Candidate sites lie on an even grid
over the city. The model, solved with HiGHS:

  minimise Σᵢⱼ wᵢ tᵢⱼ xᵢⱼ  s.t.  Σⱼ xᵢⱼ = 1,  xᵢⱼ ≤ yⱼ,  Σⱼ yⱼ = k,  yⱼ ∈ {0,1}

where tᵢⱼ is the *road* travel time from site j to order i. An optional
per-hub capacity constraint is included (a stretch goal).

### Assignment (linear program)

With xᵢⱼ = 1 when hub j serves order i, and cᵢⱼ the travel time from hub j to order i:

  minimise Σᵢ Σⱼ cᵢⱼ xᵢⱼ
  subject to Σⱼ xᵢⱼ = 1 (each order gets exactly one hub), Σᵢ xᵢⱼ ≤ Cⱼ (hub capacity in orders), xᵢⱼ ≥ 0

This is a transportation problem. Its constraint matrix is the incidence
matrix of a bipartite graph, which is **totally unimodular**, and the
right-hand sides are integers, so every vertex is integral: the plain LP
returns 0/1 answers. `Assignment.max_fractional` records this on every run,
and it was 0.0 in all 155 city LPs. The property stops holding as soon as
capacity is counted in parcel sizes (Σᵢ sᵢxᵢⱼ ≤ Cⱼ). That is the generalized
assignment problem, which is NP-hard and needs integer variables, so the MVP
keeps unit sizes for assignment.

Baseline: greedy nearest hub, taking orders in id order and overflowing to
the next-nearest hub when one is full.

### Routing (CVRP)

* **Exact.** A two-index integer program with Miller–Tucker–Zemlin
  constraints, uᵢ − uⱼ + Q·xᵢⱼ ≤ Q − qⱼ, to forbid subtours, solved by HiGHS
  under a time limit. Every result carries its status (optimal or time limit)
  and the MIP gap.
* **Construct.** Clarke–Wright savings s(i,j) = d(i,0) + d(0,j) − d(i,j), in
  O(n² log n). Routes are merged only in the direction of travel.
* **Improve.** Local search with relocate, swap, 2-opt\* (route tail
  exchange), intra-route 2-opt and "open a new route". Each move's cost change
  is computed in O(1) from the edges it touches, using granular neighbour
  lists (30 nearest). For 2-opt on an asymmetric matrix, forward and backward
  segment sums are kept so a reversed segment is charged rev − fwd.
* **Simulated annealing.** Runs over the same moves. T₀ is set so that an
  average uphill move is accepted with probability 0.3, then cools
  geometrically to T₀/1000 in 4 reheat cycles, each restarting from the best
  plan found so far. The result is polished with local search. City runs use
  an iteration budget rather than a time budget, so a seeded run is exactly
  reproducible.
* **Baseline.** OR-Tools routing (savings start, guided local search) on the
  same instances with the same time limit.

## How to run

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                   # 66 tests: unit, property (Hypothesis), feasibility

routelp plan --orders 300 --hubs 4          # one Bengaluru plan -> results/plan/{report.md,routes_lp.html,...}
routelp scenarios                           # 120 scenarios across worker processes -> results/scenarios.csv
python -m routelp.experiments cvrplib       # CVRPLIB benchmark (72 instances, all solvers)
python -m routelp.experiments all           # every experiment below (~20 min on the machine below)
```

The first run downloads the road network with OSMnx and caches it in
`data/cache/`. Pass `--city grid` to run offline on a synthetic grid city.

## Benchmarks

**Setup.** Intel Core i5-12500H (4 performance + 8 efficiency cores, 16
threads), Python 3.12.16, Fedora Linux 6.19, commit `e22361b` (CVRPLIB and
matrix were re-run at `2be6835` after the OR-Tools and process-pool fixes).
CVRPLIB: all of sets A and P, plus set X up to 200 customers. Seeds 0–2 for
routing and 0–4 for city scenarios. Raw CSVs are in
[`docs/results/`](docs/results).

### Heuristic quality and OR-Tools (CVRPLIB)

![CVRPLIB gaps](docs/results/cvrplib_gap.png)

Mean gap to the best known solution, in %, averaged over instances; the SA
and LS rows are also averaged over 3 seeds. SA and OR-Tools each get 10 s per
instance:

| Set (instances) | savings | + local search | + simulated annealing | OR-Tools (GLS) |
|---|---:|---:|---:|---:|
| A (27) | 5.13 | 3.40 | **0.36** | 0.84 |
| P (23) | 7.33 | 5.97 | **0.09** | 1.42 |
| X ≤ 200 (22) | 6.56 | 4.98 | **1.85** | 6.43 |
| **all (72)** | 6.27 | 4.70 | **0.73** | 2.74 |

Each layer cuts the gap. Savings alone runs in about 2 ms, local search in
about 16 ms, and SA uses its 10 s. The worst single instance under SA has a
4.7 % gap. The spread across seeds averages 0.27 percentage points per
instance. The spec expected OR-Tools to win. At a 10 s limit it did not, and
it is weakest on the X set, whose instances have many short routes. With
longer limits or tuned operators OR-Tools would close some of the gap; this
compares one default configuration, not the best OR-Tools can do.

### Exact vs heuristic routing

![Exact scaling](docs/results/exact_scaling.png)

These instances are random subsets of A-n80-k10 customers, with 3 seeds per
size and a 60 s limit:

| customers | 5 | 8 | 10 | 12 | 14 | 16 | 18 | 20–35 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MTZ proved optimal | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 | 1/3 | 0/15 |
| MTZ mean time (s) | 0.03 | 0.12 | 0.12 | 11.0 | 18.9 | 22.2 | 46.9 | 60 (limit) |
| heuristic time (s) | 0.04 | 0.09 | 0.11 | 0.11 | 0.12 | 0.14 | 0.16 | 0.17–0.30 |

The weak big-M LP relaxation shows up directly. From 20 customers, every MTZ
run ends at the time limit with an 11–41 % MIP gap, and at 35 customers the
heuristic's plan is 10–17 % cheaper than MTZ's incumbent. Where MTZ did prove
optimality (26 instances), the heuristic matched it on 25 and was 1.49 %
above on one.

### Shortest paths

![Shortest paths](docs/results/shortest_paths.png)

On the 26,337-node Bengaluru graph, over 1,000 random pairs, both of our
algorithms match SciPy exactly on every pair:

| | nodes expanded (mean) | ms per query (mean) |
|---|---:|---:|
| our Dijkstra (stops at target) | 13,398 | 8.6 |
| our A* | 6,235 (46.5 %) | 7.4 |
| SciPy `csgraph.dijkstra` (C, full single-source) | — | 2.4 |

A* settles less than half as many nodes. Its wall-clock gain is smaller,
because every expansion pays for a haversine evaluation in Python. SciPy's C
code computes the *whole* single-source tree in under a third of the time our
Python takes to reach one target. That is why the matrix builder is
parallelised.

### Matrix build

![Matrix speed-up](docs/results/matrix_speedup.png)

A 1,200 × 1,200 matrix, 3 repetitions per setting:

| workers | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| seconds | 16.5 | 9.4 | 5.7 | 3.9 | 3.5 | 3.7 |
| speed-up | 1.0× | 1.76× | 2.89× | **4.21×** | 4.65× | 4.47× |

Speed-up is close to linear up to the 4 performance cores, then flattens. The
remaining work moves onto efficiency cores and hyper-threads, and process
start-up plus shipping the graph to each worker is a fixed cost that does not shrink with more workers.

### Assignment: LP vs greedy

![LP vs greedy](docs/results/assignment_lp_vs_greedy.png)

Bengaluru, 300 orders, 4 p-median hubs, 5 seeds per setting. Hub capacity is
the slack factor × the hub's fair share (300 orders ÷ 4 hubs):

| hub slack | 1.0 | 1.05 | 1.1 | 1.25 | 1.5 | 2.0 | 4.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| routed driving time saved (%) | 18.2 ± 3.4 | 15.4 ± 5.9 | 15.3 ± 5.3 | 7.9 ± 4.1 | 1.7 ± 3.7 | 0.0 | 0.0 |
| direct hub→order time saved (%) | 11.6 | 11.1 | 8.4 | 5.3 | 1.2 | 0.0 | 0.0 |

The LP only helps when hubs fill up. With spare capacity, greedy nearest-hub
assignment is already optimal and both methods return the same plan. The
full scenario table ([`scenarios.csv`](docs/results/scenarios.csv): 200 and
400 orders × 2–5 hubs × slack 1.05, 1.25 and 2.0 × 5 seeds = 120 scenarios)
gives a 12.8 % ± 5.8 % mean saving at slack 1.05.

In 2 of the 120 scenarios the LP plan was slightly *worse* after routing
(−2.6 % and −1.8 %). The LP minimises direct hub-to-order time, which is only
a proxy for the routed cost.

### Hub placement: Weber vs p-median

![Placement](docs/results/placement_k.png)

Both models are scored on the same thing: the demand-weighted road travel
time from each of 300 clustered orders to its nearest hub. Results are means
over 5 seeds, in hours:

| k | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| p-median (64 grid candidates) | **216.5** | **146.9** | **103.8** | 79.1 | 67.5 |
| Weber (Weiszfeld, snapped) | 220.8 | 164.7 | 106.3 | **77.3** | **64.4** |
| mean distance between the two models' hubs (m) | 1,152 | 1,405 | 639 | 508 | 519 |

Returns diminish: going from 1 to 2 hubs cuts the objective by about 32 %,
and going from 4 to 5 cuts it by about 15 %. With few hubs, p-median wins,
because it sees the roads and the Weber model's straight lines cut across
blocks, one-way streets and rail lines. With 4–5 hubs, Weber wins instead,
because p-median can only choose among 64 sites on a roughly 1.2 km grid,
while Weber places hubs freely. The two models put their hubs 0.5–1.4 km
apart.

## Testing

Three separate questions are tested:

* **Feasibility.** `validate.check` independently recomputes each plan. It
  checks that each order is delivered exactly once, that no vehicle exceeds
  its capacity, that every route starts and ends at its hub, and that the
  reported cost equals the cost recomputed from the matrix. It runs on every
  result: in the tests, in the pipeline (`assert_feasible` on each hub) and in
  every benchmark row. Hand-made broken plans are rejected.
* **Optimality.** Gaps are measured against CVRPLIB best known costs, against
  MTZ optima on small instances, and against brute force: exact permutation
  TSP for routes of up to 8 stops, and set-partition CVRP for up to 7
  customers.
* **Algorithms.**
  * Dijkstra and A* match SciPy on 1,000 random pairs, including unreachable
    targets.
  * Property tests (Hypothesis) check that every local-search move's O(1)
    delta equals the cost change after re-scoring, on random asymmetric
    matrices.
  * The LP comes back 0/1 and matches brute-force assignment on tiny instances.
  * Weiszfeld agrees with SciPy, and p-median matches enumeration.

GitHub Actions runs the test suite and a quick version of every experiment,
including small CVRPLIB instances, on each push.

Answers to the spec's interview questions, tied to these measurements:
[`docs/interview_notes.md`](docs/interview_notes.md).

## Known limits

* **Synthetic orders.** No real order data is used.
* **Fixed speeds per road type.** There is no traffic and no time of day.
* **No time windows** (VRPTW) in the MVP, and no split deliveries, driver
  shifts or real-time re-routing.
* **Hub capacity counts orders, not parcel size.** This keeps the assignment
  a pure LP. Vehicle capacity does use parcel sizes.
* **LP vs greedy compares direct hub→order time.** The routed cost is
  measured afterwards and can occasionally favour greedy.
* **Part of the city.** The study area is the 5 km radius around MG Road, not
  all of Bengaluru. `--city "Bengaluru, India"` loads the whole city, but the
  download is slow.
* **Pure Python heuristics.** They are about 3× slower per shortest-path
  query than SciPy's C code.

## Data credits

* Map data © OpenStreetMap contributors, available under the Open Database
  License (ODbL).
* CVRPLIB instances (Augerat et al. 1995; Uchoa et al. 2017), via
  [CVRPLIB](http://vrp.galgos.inf.puc-rio.br/) and the VROOM benchmark
  mirror. See [`data/cvrplib/README.md`](data/cvrplib/README.md).
