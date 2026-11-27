# RouteLP plan: bengaluru-n300-k4-pmedian-slack1.05-s0

Orders are SYNTHETIC (seeded random draws on residential road nodes).

* Road graph: 26,337 nodes, 69,589 directed edges
* Hub placement: p-median (optimal)
* LP assignment integral: True (max distance from 0/1: 0.00e+00)

| Assignment | hub->order time (h) | routing time (h) | vehicles |
|---|---:|---:|---:|
| lp | 23.89 | 8.33 | 26 |
| greedy | 27.66 | 9.46 | 26 |

LP saves **12.0%** of routed driving time against greedy nearest-hub assignment (13.6% of direct hub->order time).

## Hubs (LP plan)

| hub | road node | orders | vehicles | driving (min) | status |
|---|---:|---:|---:|---:|---|
| 0 | 1551 | 79 | 6 | 139.3 | feasible |
| 1 | 6039 | 79 | 7 | 139.6 | feasible |
| 2 | 7072 | 79 | 8 | 86.8 | feasible |
| 3 | 26287 | 63 | 5 | 134.0 | feasible |

## Timings (s)

* load: 0.39
* placement: 0.68
* matrix: 0.80
* plan_lp: 1.30
* plan_greedy: 1.32
