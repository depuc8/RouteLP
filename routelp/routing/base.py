"""Routing solver interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..model import CVRPInstance, Solution


class RoutingSolver(ABC):
    """Solve one CVRP instance (depot at index 0)."""

    name = "base"

    @abstractmethod
    def solve(self, inst: CVRPInstance, time_limit: float | None = None,
              seed: int = 0) -> Solution: ...
