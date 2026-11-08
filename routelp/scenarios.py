"""Scenario runner: many seeds and settings across worker processes.

Each scenario is a full city plan. Scenarios run in parallel, one per
process; inside a scenario the matrix is built serially so the pools do not
nest. All results land in one CSV table.
"""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import multiprocessing as mp

import pandas as pd

from .pipeline import CityConfig, load_city, run_city

_GRAPH = {}


def _run(cfg: CityConfig) -> dict:
    key = (cfg.city, cfg.radius_m, cfg.seed if cfg.city == "grid" else None)
    if key not in _GRAPH:
        _GRAPH[key] = load_city(cfg)
    return run_city(cfg, graph=_GRAPH[key]).summary()


def scenario_grid(base: CityConfig, **axes) -> list[CityConfig]:
    names = list(axes)
    return [replace(base, **dict(zip(names, combo)), workers=1)
            for combo in itertools.product(*(axes[n] for n in names))]


def run_scenarios(configs: list[CityConfig], workers: int | None = None,
                  progress: bool = True) -> pd.DataFrame:
    if configs and configs[0].city != "grid":
        load_city(configs[0])  # download / cache once before fanning out
    workers = workers or os.cpu_count() or 1
    rows = []
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = {ex.submit(_run, c): c for c in configs}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if progress:
                c = futs[f]
                print(f"[{i}/{len(configs)}] {c.key()} saving={rows[-1]['saving_pct']:.1f}%", flush=True)
    return pd.DataFrame(rows).sort_values(["n_orders", "n_hubs", "hub_slack", "seed"]).reset_index(drop=True)
