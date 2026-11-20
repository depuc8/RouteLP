"""Benchmark experiments from the spec. Each writes a CSV and a chart.

    python -m routelp.experiments cvrplib     # heuristic layers + OR-Tools on CVRPLIB
    python -m routelp.experiments exact       # MTZ vs heuristic as n grows
    python -m routelp.experiments shortest    # Dijkstra vs A* vs SciPy on the city
    python -m routelp.experiments matrix      # matrix build, 1..N worker processes
    python -m routelp.experiments assignment  # LP vs greedy as hub capacity tightens
    python -m routelp.experiments placement   # Weber vs p-median, k = 1..5
    python -m routelp.experiments all

Every experiment runs several seeds and reports mean and spread. Every
routing result passes the feasibility checker before it is recorded.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from . import cvrplib
from .validate import assert_feasible

SEEDS = [0, 1, 2]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def machine_info() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:
        commit = "unknown"
    cpu = platform.processor() or platform.machine()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "cores": os.cpu_count(), "python": platform.python_version(),
            "os": platform.platform(), "commit": commit}


def _pool(workers):
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("forkserver"))


# ------------------------------------------------------------------ CVRPLIB
def _cvrplib_job(args):
    name, solver_name, seed, time_limit = args
    from .routing.heuristic import HeuristicSolver
    from .routing.ortools_solver import ORToolsSolver

    inst = cvrplib.load(name)
    if solver_name == "ortools":
        solver = ORToolsSolver()
    else:
        solver = HeuristicSolver(solver_name)
    tl = time_limit if solver_name in ("sa", "ortools") else None
    sol = solver.solve(inst, time_limit=tl, seed=seed)
    assert_feasible(inst, sol)
    return {"instance": name, "set": name[0], "n": inst.n_customers, "solver": sol.solver,
            "seed": seed, "cost": sol.cost, "bks": inst.bks,
            "gap_pct": 100 * (sol.cost - inst.bks) / inst.bks, "runtime_s": sol.runtime_s,
            "vehicles": sol.n_vehicles, "time_limit_s": tl}


def exp_cvrplib(out: Path, quick=False, time_limit=10.0, workers=8):
    names = (["A-n32-k5", "A-n33-k5", "P-n16-k8", "P-n19-k2"] if quick
             else cvrplib.list_instances())
    seeds = [0] if quick else SEEDS
    tl = 1.0 if quick else time_limit
    solvers = ["savings", "ls", "sa"] + ([] if quick else ["ortools"])
    jobs = [(n, s, seed, tl) for n in names for s in solvers
            for seed in (seeds if s in ("sa", "ls") else [0])]
    with _pool(workers) as ex:
        rows = list(ex.map(_cvrplib_job, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(out / "cvrplib.csv", index=False)

    per = df.groupby(["instance", "set", "n", "solver"]).agg(
        gap_mean=("gap_pct", "mean"), gap_std=("gap_pct", "std"), best_gap=("gap_pct", "min"),
        runtime_s=("runtime_s", "mean")).reset_index()
    per.to_csv(out / "cvrplib_per_instance.csv", index=False)
    summ = per.groupby(["set", "solver"]).agg(instances=("instance", "nunique"),
                                              mean_gap=("gap_mean", "mean"),
                                              max_gap=("gap_mean", "max"),
                                              runtime_s=("runtime_s", "mean")).reset_index()
    allrow = per.groupby("solver").agg(instances=("instance", "nunique"), mean_gap=("gap_mean", "mean"),
                                       max_gap=("gap_mean", "max"), runtime_s=("runtime_s", "mean")).reset_index()
    allrow["set"] = "all"
    summ = pd.concat([summ, allrow])
    summ.to_csv(out / "cvrplib_summary.csv", index=False)

    plt = _plt()
    order = [s for s in ["savings", "savings+ls", "savings+ls+sa", "ortools"] if s in set(per.solver)]
    fig, ax = plt.subplots(figsize=(7, 4))
    sets = sorted(per.set.unique())
    w = 0.8 / len(order)
    for i, s in enumerate(order):
        vals = [per[(per.set == st) & (per.solver == s)].gap_mean for st in sets]
        ax.bar(np.arange(len(sets)) + i * w, [v.mean() for v in vals], w,
               yerr=[v.std() for v in vals], capsize=3, label=s)
    ax.set_xticks(np.arange(len(sets)) + w * (len(order) - 1) / 2)
    ax.set_xticklabels([f"set {s} ({per[per.set == s].instance.nunique()} inst.)" for s in sets])
    ax.set_ylabel("gap to best known (%)")
    ax.set_title(f"Heuristic layers vs OR-Tools on CVRPLIB ({tl:g}s limit, {len(seeds)} seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cvrplib_gap.png")
    plt.close(fig)
    return summ


# -------------------------------------------------------------- exact
def _exact_job(args):
    n, seed, time_limit = args
    from .routing.exact import MTZSolver
    from .routing.heuristic import HeuristicSolver

    base = cvrplib.load("A-n80-k10")
    rng = np.random.default_rng(seed)
    cust = sorted(rng.choice(np.arange(1, base.n_customers + 1), size=n, replace=False).tolist())
    inst = base.subset(cust, name=f"A-n80-k10-sub{n}-s{seed}")
    ex = MTZSolver().solve(inst, time_limit=time_limit)
    if ex.routes:
        assert_feasible(inst, ex)
    h = HeuristicSolver("sa", iters_per_customer=3000).solve(inst, seed=seed)
    assert_feasible(inst, h)
    return {"n": n, "seed": seed, "mtz_status": ex.status, "mtz_cost": ex.cost,
            "mtz_gap_pct": None if ex.gap is None else 100 * ex.gap,
            "mtz_bound": ex.meta.get("dual_bound"), "mtz_runtime_s": ex.runtime_s,
            "heur_cost": h.cost, "heur_runtime_s": h.runtime_s,
            "heur_vs_opt_pct": 100 * (h.cost - ex.cost) / ex.cost if ex.status == "optimal" else None}


def exp_exact(out: Path, quick=False, time_limit=60.0, workers=4):
    sizes = [5, 8] if quick else [5, 8, 10, 12, 14, 16, 18, 20, 22, 25, 30, 35]
    seeds = [0] if quick else SEEDS
    tl = 10.0 if quick else time_limit
    jobs = [(n, s, tl) for n in sizes for s in seeds]
    with _pool(workers) as ex:
        df = pd.DataFrame(list(ex.map(_exact_job, jobs)))
    df.to_csv(out / "exact.csv", index=False)
    g = df.groupby("n").agg(mtz_time=("mtz_runtime_s", "mean"), mtz_time_std=("mtz_runtime_s", "std"),
                            solved=("mtz_status", lambda s: (s == "optimal").mean()),
                            heur_time=("heur_runtime_s", "mean"),
                            heur_vs_opt=("heur_vs_opt_pct", "mean")).reset_index()
    g.to_csv(out / "exact_summary.csv", index=False)

    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].errorbar(g.n, g.mtz_time, yerr=g.mtz_time_std, marker="o", capsize=3, label="MTZ (HiGHS)")
    ax[0].plot(g.n, g.heur_time, marker="s", label="savings+LS+SA")
    ax[0].axhline(tl, ls="--", c="grey", lw=1)
    ax[0].text(g.n.min(), tl * 1.1, f"time limit {tl:g}s", fontsize=8, color="grey")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("customers"); ax[0].set_ylabel("runtime (s)")
    ax[0].set_title("Exact model stops scaling; heuristic stays fast")
    ax[0].legend()
    ax[1].bar(g.n, 100 * g.solved, width=1.5)
    ax[1].set_xlabel("customers"); ax[1].set_ylabel("proved optimal within limit (%)")
    ax[1].set_title(f"MTZ instances solved ({len(seeds)} seeds per size)")
    fig.tight_layout()
    fig.savefig(out / "exact_scaling.png")
    plt.close(fig)
    return g


# ----------------------------------------------------------- shortest paths
def exp_shortest(out: Path, quick=False, pairs=1000):
    from scipy.sparse.csgraph import dijkstra as sp_dijkstra

    from .pipeline import CityConfig, load_city
    from .shortest_paths import AStar, Dijkstra

    g = load_city(CityConfig(city="grid" if quick else "bengaluru"))
    rng = np.random.default_rng(0)
    P = rng.integers(0, g.n_nodes, size=(100 if quick else pairs, 2))
    dij, ast = Dijkstra(g), AStar(g)
    csr = g.to_scipy()
    rows = []
    mismatches = 0
    for s, t in P.tolist():
        t0 = time.perf_counter(); rd = dij.query(s, t); td = time.perf_counter() - t0
        t0 = time.perf_counter(); ra = ast.query(s, t); ta = time.perf_counter() - t0
        t0 = time.perf_counter(); ref = sp_dijkstra(csr, indices=s)[t]; ts = time.perf_counter() - t0
        ok = np.isclose(rd.cost, ref, rtol=1e-12) and np.isclose(ra.cost, ref, rtol=1e-12)
        mismatches += not ok
        rows.append({"s": s, "t": t, "cost_s": ref, "dijkstra_expanded": rd.expanded,
                     "astar_expanded": ra.expanded, "dijkstra_ms": 1e3 * td, "astar_ms": 1e3 * ta,
                     "scipy_ms": 1e3 * ts, "match": ok})
    df = pd.DataFrame(rows)
    df.to_csv(out / "shortest.csv", index=False)
    summ = pd.DataFrame([{
        "graph_nodes": g.n_nodes, "graph_edges": g.n_edges, "pairs": len(df), "mismatches": mismatches,
        "dijkstra_expanded_mean": df.dijkstra_expanded.mean(), "astar_expanded_mean": df.astar_expanded.mean(),
        "expansion_ratio": df.astar_expanded.sum() / df.dijkstra_expanded.sum(),
        "dijkstra_ms_mean": df.dijkstra_ms.mean(), "astar_ms_mean": df.astar_ms.mean(),
        "scipy_ms_mean": df.scipy_ms.mean()}])
    summ.to_csv(out / "shortest_summary.csv", index=False)

    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(df.cost_s / 60, df.dijkstra_expanded, s=4, alpha=0.5, label="Dijkstra")
    ax[0].scatter(df.cost_s / 60, df.astar_expanded, s=4, alpha=0.5, label="A*")
    ax[0].set_xlabel("shortest travel time (min)"); ax[0].set_ylabel("nodes expanded")
    ax[0].set_title(f"Nodes expanded per query ({g.n_nodes:,}-node graph)")
    ax[0].legend()
    means = [df.dijkstra_ms.mean(), df.astar_ms.mean(), df.scipy_ms.mean()]
    ax[1].bar(["our Dijkstra", "our A*", "SciPy (C), full\nsingle-source"], means,
              yerr=[df.dijkstra_ms.std(), df.astar_ms.std(), df.scipy_ms.std()], capsize=3)
    ax[1].set_ylabel("ms per query")
    ax[1].set_title(f"Query time, {len(df)} random pairs")
    fig.tight_layout()
    fig.savefig(out / "shortest_paths.png")
    plt.close(fig)
    return summ


# ------------------------------------------------------------------ matrix
def exp_matrix(out: Path, quick=False, n_points=1200):
    from .matrix import travel_time_matrix
    from .orders import generate_orders
    from .pipeline import CityConfig, load_city

    g = load_city(CityConfig(city="grid" if quick else "bengaluru"))
    pts = generate_orders(g, 60 if quick else n_points, seed=0).nodes
    cores = os.cpu_count() or 1
    ws = [w for w in (1, 2, 4, 8, 12, 16, 24, 32) if w <= cores]
    reps = 1 if quick else 3
    rows = []
    ref = None
    for w in ws:
        for r in range(reps):
            t0 = time.perf_counter()
            M = travel_time_matrix(g, pts, workers=w, chunk=4)
            dt = time.perf_counter() - t0
            if ref is None:
                ref = M
            assert np.array_equal(M, ref)
            rows.append({"workers": w, "rep": r, "seconds": dt, "points": len(pts)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "matrix.csv", index=False)
    g1 = df.groupby("workers").seconds.agg(["mean", "std"]).reset_index()
    g1["speedup"] = g1["mean"].iloc[0] / g1["mean"]
    g1.to_csv(out / "matrix_summary.csv", index=False)

    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(g1.workers, g1.speedup, marker="o", label="measured")
    ax.plot(g1.workers, g1.workers, ls="--", c="grey", label="linear")
    ax.set_xlabel("worker processes"); ax.set_ylabel("speed-up vs 1 process")
    ax.set_title(f"{len(pts)}x{len(pts)} travel-time matrix ({cores} logical cores)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "matrix_speedup.png")
    plt.close(fig)
    return g1


# -------------------------------------------------------------- assignment
def exp_assignment(out: Path, quick=False, workers=8):
    from .pipeline import CityConfig
    from .scenarios import run_scenarios, scenario_grid

    base = CityConfig(city="grid" if quick else "bengaluru", route_iters=300 if quick else 1500)
    cfgs = scenario_grid(base, n_orders=[60 if quick else 300], n_hubs=[3 if quick else 4],
                         hub_slack=[1.0, 1.25, 2.0] if quick else [1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 4.0],
                         seed=[0] if quick else [0, 1, 2, 3, 4])
    df = run_scenarios(cfgs, workers=workers, progress=False)
    df.to_csv(out / "assignment.csv", index=False)
    g = df.groupby("hub_slack").agg(saving=("saving_pct", "mean"), saving_std=("saving_pct", "std"),
                                    assign_saving=("assign_saving_pct", "mean"),
                                    assign_saving_std=("assign_saving_pct", "std"),
                                    integral=("lp_integral", "mean")).reset_index()
    g.to_csv(out / "assignment_summary.csv", index=False)

    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(g.hub_slack, g.saving, yerr=g.saving_std, marker="o", capsize=3,
                label="routed driving time")
    ax.errorbar(g.hub_slack, g.assign_saving, yerr=g.assign_saving_std, marker="s", capsize=3,
                label="direct hub->order time")
    ax.set_xscale("log")
    ax.set_xticks(g.hub_slack); ax.set_xticklabels([f"{s:g}" for s in g.hub_slack])
    ax.set_xlabel("hub capacity / fair share  (1.0 = hubs exactly full)")
    ax.set_ylabel("LP saving vs greedy (%)")
    ax.set_title("LP assignment helps most when hubs fill up")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "assignment_lp_vs_greedy.png")
    plt.close(fig)
    return g


# --------------------------------------------------------------- placement
def _road_objective(g, hubs, orders):
    from .matrix import travel_time_matrix

    T = travel_time_matrix(g, hubs, orders.nodes, workers=1)
    return float((orders.sizes * T.min(0)).sum())


def _placement_job(args):
    k, seed, quick = args
    from .orders import generate_orders
    from .pipeline import CityConfig, load_city
    from .placement import ContinuousPlacement, PMedianPlacement
    from .matrix import travel_time_matrix

    g = load_city(CityConfig(city="grid" if quick else "bengaluru"))
    orders = generate_orders(g, 100 if quick else 300, seed=seed, clustered=True, size_range=(1, 8))
    rows = []
    pl_w = ContinuousPlacement().place(g, orders.nodes, orders.sizes, k, seed=seed)
    pl_p = PMedianPlacement(25 if quick else 64,
                            matrix_fn=lambda s, t: travel_time_matrix(g, s, t, workers=1)).place(
        g, orders.nodes, orders.sizes, k, seed=seed)
    xy = np.column_stack([g.x, g.y])
    for pl in (pl_w, pl_p):
        rows.append({"k": k, "seed": seed, "method": pl.method,
                     "road_objective_h": _road_objective(g, pl.hubs, orders) / 3600,
                     "status": pl.status, "runtime_s": pl.runtime_s,
                     "snap_m": pl.meta.get("mean_snap_m")})
    # How far apart are the two models' hubs? (match each Weber hub to nearest p-median hub)
    d = np.hypot(*(xy[pl_w.hubs][:, None, :] - xy[pl_p.hubs][None, :, :]).transpose(2, 0, 1))
    from scipy.optimize import linear_sum_assignment

    r, c = linear_sum_assignment(d)
    for row in rows:
        row["hub_disagreement_m"] = float(d[r, c].mean())
    return rows


def exp_placement(out: Path, quick=False, workers=8):
    ks = [1, 2] if quick else [1, 2, 3, 4, 5]
    seeds = [0] if quick else [0, 1, 2, 3, 4]
    with _pool(workers) as ex:
        rows = [r for rs in ex.map(_placement_job, [(k, s, quick) for k in ks for s in seeds]) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(out / "placement.csv", index=False)
    g = df.groupby(["k", "method"]).agg(obj=("road_objective_h", "mean"), obj_std=("road_objective_h", "std"),
                                        disagreement_m=("hub_disagreement_m", "mean")).reset_index()
    g.to_csv(out / "placement_summary.csv", index=False)

    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for m, sub in g.groupby("method"):
        ax.errorbar(sub.k, sub.obj, yerr=sub.obj_std, marker="o", capsize=3, label=m)
    ax.set_xlabel("hubs k"); ax.set_ylabel("demand-weighted road time to nearest hub (h)")
    ax.set_title("Diminishing returns per extra hub")
    ax.set_xticks(ks)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "placement_k.png")
    plt.close(fig)
    return g


EXPERIMENTS = {"cvrplib": exp_cvrplib, "exact": exp_exact, "shortest": exp_shortest,
               "matrix": exp_matrix, "assignment": exp_assignment, "placement": exp_placement}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("which", choices=[*EXPERIMENTS, "all"])
    p.add_argument("--quick", action="store_true", help="tiny settings for CI")
    p.add_argument("--out", default="results/bench")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([machine_info()]).to_csv(out / "machine.csv", index=False)
    names = list(EXPERIMENTS) if a.which == "all" else [a.which]
    for name in names:
        t0 = time.perf_counter()
        res = EXPERIMENTS[name](out, quick=a.quick)
        print(f"== {name} ({time.perf_counter() - t0:.0f}s)")
        print(res.to_string(index=False))


if __name__ == "__main__":
    main()
