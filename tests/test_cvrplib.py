from routelp import cvrplib


def test_load_a_n32_k5():
    inst = cvrplib.load("A-n32-k5")
    assert inst.n_customers == 31
    assert inst.capacity == 100
    assert inst.demand[0] == 0
    assert inst.demand.sum() == 410
    assert inst.bks == 784
    assert inst.min_vehicles == 5
    assert (inst.dist == inst.dist.T).all()
    # depot (82, 76) to customer 2 at (96, 44): sqrt(14^2 + 32^2) = 34.93 -> 35
    assert inst.dist[0, 1] == 35


def test_list_instances():
    names = cvrplib.list_instances(("A",), max_customers=40)
    assert "A-n32-k5" in names and "A-n80-k10" not in names
    assert len(cvrplib.list_instances()) == 72
