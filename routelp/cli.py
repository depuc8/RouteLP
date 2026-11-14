"""Command line entry point: ``routelp plan``, ``routelp scenarios``, ``routelp bench``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _ints(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",")]


def cmd_plan(a):
    from .pipeline import CityConfig, run_city
    from .report import cost_report
    from .viz import folium_map, static_map

    cfg = CityConfig(city=a.city, radius_m=a.radius, n_orders=a.orders, n_hubs=a.hubs,
                     placement=a.placement, hub_slack=a.slack, vehicle_capacity=a.vehicle_capacity,
                     routing=a.routing, route_iters=a.route_iters, seed=a.seed, workers=a.workers)
    res = run_city(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(cost_report(res))
    (out / "summary.json").write_text(json.dumps(res.summary(), indent=2, default=str))
    folium_map(res, "lp", out / "routes_lp.html")
    folium_map(res, "greedy", out / "routes_greedy.html")
    static_map(res, "lp", out / "routes_lp.png")
    print(cost_report(res))
    print(f"wrote {out}/report.md, routes_lp.html, routes_greedy.html, routes_lp.png")


def cmd_scenarios(a):
    from .pipeline import CityConfig
    from .scenarios import run_scenarios, scenario_grid

    base = CityConfig(city=a.city, radius_m=a.radius, routing=a.routing, route_iters=a.route_iters,
                      placement=a.placement, vehicle_capacity=a.vehicle_capacity)
    cfgs = scenario_grid(base, n_orders=_ints(a.orders), n_hubs=_ints(a.hubs),
                         hub_slack=_floats(a.slack), seed=_ints(a.seeds))
    df = run_scenarios(cfgs, workers=a.workers or None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    cols = ["n_orders", "n_hubs", "hub_slack", "saving_pct"]
    print(df.groupby(cols[:3])["saving_pct"].agg(["mean", "std", "min", "max"]).round(2))
    print(f"wrote {a.out} ({len(df)} scenarios)")


def cmd_bench(a):
    from . import experiments

    experiments.main([a.which, *(["--quick"] if a.quick else []), "--out", a.out])


def main(argv=None):
    p = argparse.ArgumentParser(prog="routelp", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def city_args(sp):
        sp.add_argument("--city", default="bengaluru",
                        help='"bengaluru" (OSM, radius around MG Road), "grid", or an OSM place name')
        sp.add_argument("--radius", type=float, default=5000.0)
        sp.add_argument("--placement", choices=["pmedian", "weber"], default="pmedian")
        sp.add_argument("--vehicle-capacity", type=int, default=60)
        sp.add_argument("--routing", choices=["savings", "ls", "sa"], default="sa")
        sp.add_argument("--route-iters", type=int, default=1500,
                        help="SA iterations per customer (deterministic for a seed)")
        sp.add_argument("--workers", type=int, default=0)

    sp = sub.add_parser("plan", help="plan one city scenario and draw the routes")
    city_args(sp)
    sp.add_argument("--orders", type=int, default=300)
    sp.add_argument("--hubs", type=int, default=4)
    sp.add_argument("--slack", type=float, default=1.05)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default="results/plan")
    sp.set_defaults(fn=cmd_plan)

    sp = sub.add_parser("scenarios", help="run many seeds/settings in parallel into one table")
    city_args(sp)
    sp.add_argument("--orders", default="200,400")
    sp.add_argument("--hubs", default="2,3,4,5")
    sp.add_argument("--slack", default="1.05,1.25,2.0")
    sp.add_argument("--seeds", default="0-4")
    sp.add_argument("--out", default="results/scenarios.csv")
    sp.set_defaults(fn=cmd_scenarios)

    sp = sub.add_parser("bench", help="run a benchmark experiment (see routelp.experiments)")
    sp.add_argument("which", default="all", nargs="?")
    sp.add_argument("--quick", action="store_true")
    sp.add_argument("--out", default="results/bench")
    sp.set_defaults(fn=cmd_bench)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
