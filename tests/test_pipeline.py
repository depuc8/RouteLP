import numpy as np

from routelp.pipeline import CityConfig, run_city
from routelp.validate import check


def test_grid_pipeline_end_to_end():
    cfg = CityConfig(city="grid", n_orders=60, n_hubs=3, routing="ls", workers=2,
                     n_candidates=15, vehicle_capacity=30, seed=1)
    r = run_city(cfg)
    s = r.summary()
    assert s["lp_integral"]
    assert s["assign_cost_lp_s"] <= s["assign_cost_greedy_s"] + 1e-6
    for plan in r.plans.values():
        served = sorted(i for h in plan.hubs for i in h.orders)
        assert served == list(range(60))
        for h in plan.hubs:
            assert check(h.instance, h.solution) == []
            assert h.instance.node_ids[0] == h.hub
    assert np.isfinite(r.matrix).all()


def test_weber_placement_pipeline():
    cfg = CityConfig(city="grid", n_orders=40, n_hubs=2, placement="weber", routing="savings",
                     workers=1, vehicle_capacity=30)
    r = run_city(cfg)
    assert len(r.placement.hubs) == 2


def test_seeded_city_plan_is_reproducible():
    cfg = CityConfig(city="grid", n_orders=50, n_hubs=2, workers=1, route_iters=200,
                     vehicle_capacity=30, n_candidates=12, seed=4)
    a, b = run_city(cfg), run_city(cfg)
    assert a.summary()["route_cost_lp_s"] == b.summary()["route_cost_lp_s"]
    assert [h.solution.routes for h in a.plans["lp"].hubs] == [h.solution.routes for h in b.plans["lp"].hubs]
