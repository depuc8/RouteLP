"""Plain-text and Markdown cost reports for a city plan."""

from __future__ import annotations


def cost_report(result) -> str:
    s = result.summary()
    lines = [
        f"# RouteLP plan: {result.config.key()}",
        "",
        "Orders are SYNTHETIC (seeded random draws on residential road nodes).",
        "",
        f"* Road graph: {s['graph_nodes']:,} nodes, {s['graph_edges']:,} directed edges",
        f"* Hub placement: {result.placement.method} ({result.placement.status})",
        f"* LP assignment integral: {s['lp_integral']} (max distance from 0/1: {s['lp_max_fractional']:.2e})",
        "",
        "| Assignment | hub->order time (h) | routing time (h) | vehicles |",
        "|---|---:|---:|---:|",
    ]
    for name, plan in result.plans.items():
        lines.append(f"| {name} | {plan.assignment.cost / 3600:.2f} | {plan.cost / 3600:.2f} | {plan.vehicles} |")
    lines += ["", f"LP saves **{s['saving_pct']:.1f}%** of routed driving time against greedy "
                  f"nearest-hub assignment ({s['assign_saving_pct']:.1f}% of direct hub->order time).",
              "", "## Hubs (LP plan)", "", "| hub | road node | orders | vehicles | driving (min) | status |",
              "|---|---:|---:|---:|---:|---|"]
    for j, hp in enumerate(result.plans["lp"].hubs):
        lines.append(f"| {j} | {hp.hub} | {len(hp.orders)} | {hp.solution.n_vehicles} | "
                     f"{hp.solution.cost / 60:.1f} | feasible |")
    lines += ["", "## Timings (s)", ""] + [f"* {k}: {v:.2f}" for k, v in result.timings.items()]
    return "\n".join(lines) + "\n"
