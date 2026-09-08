# CVRPLIB instances

Benchmark instances for the capacitated vehicle routing problem from
[CVRPLIB](http://vrp.galgos.inf.puc-rio.br/), mirrored from the
[VROOM benchmark scripts](https://github.com/VROOM-Project/vroom-scripts/tree/master/benchmarks/CVRP).

* `A/`, `P/` – Augerat et al. (1995), 15–100 customers, all proven optimal.
* `X/` – Uchoa et al. (2017), the 100–200 customer part of the X set.

`bks.csv` lists the best known solution cost of each instance and whether it
is proven optimal. Distances follow the TSPLIB `EUC_2D` convention: Euclidean
distance rounded to the nearest integer.
