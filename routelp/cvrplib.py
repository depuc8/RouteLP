"""Loader for CVRPLIB / TSPLIB ``.vrp`` files and their best known solutions."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

from .model import CVRPInstance

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cvrplib"


def _euc_2d(coords: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    # TSPLIB EUC_2D: nint(sqrt(dx^2 + dy^2)); CVRPLIB best known costs use it.
    return np.floor(np.sqrt((diff ** 2).sum(-1)) + 0.5)


def parse_vrp(text: str, name: str | None = None) -> CVRPInstance:
    header: dict[str, str] = {}
    sections: dict[str, list[list[str]]] = {}
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line == "EOF":
            continue
        m = re.match(r"^([A-Z_]+)\s*:\s*(.*)$", line)
        if m and not line.endswith("SECTION"):
            header[m.group(1)] = m.group(2).strip()
            current = None
            continue
        if line.endswith("SECTION"):
            current = line.split()[0]
            sections[current] = []
            continue
        if current is not None:
            sections[current].append(line.split())

    dim = int(header["DIMENSION"])
    cap = int(header["CAPACITY"])
    wtype = header.get("EDGE_WEIGHT_TYPE", "EUC_2D")
    if wtype != "EUC_2D":
        raise NotImplementedError(f"EDGE_WEIGHT_TYPE {wtype}")
    coords = np.zeros((dim, 2))
    for row in sections["NODE_COORD_SECTION"]:
        coords[int(row[0]) - 1] = float(row[1]), float(row[2])
    demand = np.zeros(dim, dtype=np.int64)
    for row in sections["DEMAND_SECTION"]:
        demand[int(row[0]) - 1] = int(row[1])
    depots = [int(r[0]) for r in sections.get("DEPOT_SECTION", [["1"]]) if int(r[0]) > 0]
    depot = depots[0] - 1
    order = [depot] + [i for i in range(dim) if i != depot]
    coords, demand = coords[order], demand[order]
    nm = name or header.get("NAME", "instance")
    k = re.search(r"-k(\d+)", nm)
    return CVRPInstance(nm, _euc_2d(coords), demand, cap, coords=coords,
                        min_vehicles=int(k.group(1)) if k else None)


def best_known() -> dict[str, tuple[float, bool]]:
    with open(DATA_DIR / "bks.csv") as f:
        return {r["instance"]: (float(r["best_known_cost"]), r["proven_optimal"] == "true")
                for r in csv.DictReader(f)}


def load(name: str) -> CVRPInstance:
    """Load an instance by name, e.g. ``load("A-n32-k5")``."""
    matches = list(DATA_DIR.glob(f"*/{name}.vrp"))
    if not matches:
        raise FileNotFoundError(name)
    inst = parse_vrp(matches[0].read_text(), name)
    inst.bks = best_known().get(name, (None, False))[0]
    return inst


def list_instances(sets=("A", "P", "X"), max_customers: int | None = None) -> list[str]:
    bks = best_known()
    names = sorted(p.stem for s in sets for p in (DATA_DIR / s).glob("*.vrp"))
    if max_customers is not None:
        names = [n for n in names if int(re.search(r"-n(\d+)", n).group(1)) - 1 <= max_customers]
    return [n for n in names if n in bks]
