import pytest

from routelp.graph import grid_graph


@pytest.fixture(scope="session")
def grid():
    return grid_graph(rows=18, cols=22, seed=3)
