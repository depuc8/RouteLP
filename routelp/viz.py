"""Route maps (Folium, interactive) and static route plots (Matplotlib).

Map data (c) OpenStreetMap contributors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .graph import RoadGraph
from .shortest_paths import AStar

OSM_CREDIT = "Map data &copy; OpenStreetMap contributors"
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b",
          "#e377c2", "#bcbd22", "#7f7f7f"]


def road_path(g: RoadGraph, stops: list[int], astar: AStar | None = None) -> list[int]:
    """Road-node sequence through consecutive stops, via A*."""
    astar = astar or AStar(g)
    path: list[int] = [stops[0]]
    for a, b in zip(stops, stops[1:]):
        if a == b:
            continue
        path.extend(astar.query(a, b).path[1:])
    return path


def plan_paths(g: RoadGraph, plan):
    """[(hub index, route index, road-node path)] for every route of a CityPlan."""
    astar = AStar(g)
    out = []
    for j, hp in enumerate(plan.hubs):
        ids = hp.instance.node_ids
        for r, route in enumerate(hp.solution.routes):
            out.append((j, r, road_path(g, [int(ids[i]) for i in route], astar)))
    return out


def folium_map(result, plan_name: str = "lp", path: str | Path | None = None):
    import folium

    g = result.graph
    plan = result.plans[plan_name]
    centre = [float(np.mean(g.lat)), float(np.mean(g.lon))]
    m = folium.Map(location=centre, zoom_start=13, tiles=None)
    folium.TileLayer("OpenStreetMap", attr=OSM_CREDIT).add_to(m)
    for j, r, nodes in plan_paths(g, plan):
        color = COLORS[r % len(COLORS)]
        folium.PolyLine([(g.lat[n], g.lon[n]) for n in nodes], color=color, weight=3,
                        opacity=0.8, tooltip=f"hub {j} vehicle {r}").add_to(m)
    for j, hp in enumerate(plan.hubs):
        for i in hp.orders:
            n = result.orders.nodes[i]
            folium.CircleMarker((g.lat[n], g.lon[n]), radius=3, color="#333", fill=True,
                                tooltip=f"synthetic order {i}, size {result.orders.sizes[i]}, hub {j}").add_to(m)
        folium.Marker((g.lat[hp.hub], g.lon[hp.hub]), tooltip=f"hub {j}",
                      icon=folium.Icon(color="black", icon="home")).add_to(m)
    title = (f"RouteLP {plan_name.upper()} plan: {len(result.orders)} synthetic orders, "
             f"{len(plan.hubs)} hubs, {plan.vehicles} vehicles, {plan.cost / 3600:.1f} h driving")
    m.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;top:10px;left:50px;z-index:9999;background:white;'
        f'padding:6px 10px;font:14px sans-serif;border-radius:4px">{title}</div>'))
    if path:
        m.save(str(path))
    return m


def static_map(result, plan_name: str = "lp", path: str | Path | None = None, ax=None):
    """Matplotlib picture of the road network and routes (for the README)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    g = result.graph
    plan = result.plans[plan_name]
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    segs = np.stack([np.column_stack([g.lon[rows], g.lat[rows]]),
                     np.column_stack([g.lon[g.indices], g.lat[g.indices]])], axis=1)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(9, 9), dpi=130)
    ax.add_collection(LineCollection(segs, colors="#d0d0d0", linewidths=0.4, zorder=1))
    for j, r, nodes in plan_paths(g, plan):
        ax.plot(g.lon[nodes], g.lat[nodes], color=COLORS[(j * 3 + r) % len(COLORS)], lw=1.4,
                alpha=0.85, zorder=2)
    on = result.orders.nodes
    ax.scatter(g.lon[on], g.lat[on], s=6, c="#222", zorder=3, label="synthetic orders")
    hubs = [hp.hub for hp in plan.hubs]
    ax.scatter(g.lon[hubs], g.lat[hubs], s=160, marker="*", c="gold", edgecolors="k", zorder=4,
               label="hubs")
    ax.set_aspect(1 / np.cos(np.radians(np.mean(g.lat))))
    ax.autoscale()
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{plan_name.upper()} plan: {len(on)} synthetic orders, {len(hubs)} hubs, "
                 f"{plan.vehicles} vehicles, {plan.cost / 3600:.1f} h total driving", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.text(0.01, 0.01, "Map data © OpenStreetMap contributors", transform=ax.transAxes,
            fontsize=7, color="#555")
    if own:
        fig.tight_layout()
        if path:
            fig.savefig(path)
        plt.close(fig)
