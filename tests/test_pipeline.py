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
