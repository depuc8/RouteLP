"""Road network: loading, travel times and a compact CSR representation.

A :class:`RoadGraph` stores a directed graph as compressed sparse rows
(``indptr``, ``indices``, ``weights``) with weights in **seconds of travel
time**. Node coordinates are kept both as WGS84 lon/lat (for maps and the A*
heuristic) and as projected UTM metres (for all geometric work: never measure
distance in degrees).

Graphs come from OpenStreetMap via OSMnx (:func:`load_osm`) or from a
synthetic grid (:func:`grid_graph`) that tests and CI use offline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

# Free-flow speeds in km/h by OSM highway type. Indian urban traffic is slow,
# so these sit well below posted limits. Unknown types fall back to DEFAULT.
SPEED_KMH: dict[str, float] = {
    "motorway": 60.0,
    "motorway_link": 40.0,
    "trunk": 45.0,
    "trunk_link": 35.0,
    "primary": 35.0,
    "primary_link": 30.0,
    "secondary": 30.0,
    "secondary_link": 25.0,
    "tertiary": 25.0,
    "tertiary_link": 20.0,
    "unclassified": 20.0,
    "residential": 18.0,
    "living_street": 10.0,
    "service": 12.0,
    "road": 20.0,
}
DEFAULT_SPEED_KMH = 20.0
RESIDENTIAL_TYPES = {"residential", "living_street"}
EARTH_RADIUS_M = 6_371_009.0  # same mean radius OSMnx uses for edge lengths


def road_speed_kmh(highway) -> float:
    """Speed for an OSM ``highway`` tag (which may be a list of tags)."""
    if isinstance(highway, (list, tuple)):
        speeds = [SPEED_KMH.get(h, DEFAULT_SPEED_KMH) for h in highway]
        return max(speeds) if speeds else DEFAULT_SPEED_KMH
    return SPEED_KMH.get(highway, DEFAULT_SPEED_KMH)


@dataclass
class RoadGraph:
    """Directed road graph in CSR form with travel times in seconds."""

    indptr: np.ndarray  # (V+1,) int64
    indices: np.ndarray  # (E,) int64, head node of each edge
    weights: np.ndarray  # (E,) float64, travel time in seconds
    lon: np.ndarray  # (V,) degrees
    lat: np.ndarray  # (V,) degrees
    x: np.ndarray  # (V,) projected metres (UTM)
    y: np.ndarray  # (V,) projected metres (UTM)
    residential: np.ndarray  # (V,) bool, node touches a residential street
    max_speed_ms: float  # top speed on any edge, metres per second
    osm_ids: np.ndarray | None = None
    crs: str = ""
    name: str = ""
    _adj: list | None = field(default=None, repr=False, compare=False)

    @property
    def n_nodes(self) -> int:
        return len(self.indptr) - 1

    @property
    def n_edges(self) -> int:
        return len(self.indices)

    def __getstate__(self):
        # Ship only the arrays to worker processes, not cached adjacency lists.
        state = self.__dict__.copy()
        state["_adj"] = None
        state.pop("_kdtree", None)
        return state

    def adjacency(self) -> list[list[tuple[int, float]]]:
        """Adjacency lists of (head, seconds); cached, fast for pure-Python loops."""
        if self._adj is None:
            ip = self.indptr.tolist()
            idx = self.indices.tolist()
            w = self.weights.tolist()
            self._adj = [list(zip(idx[ip[u]: ip[u + 1]], w[ip[u]: ip[u + 1]]))
                         for u in range(self.n_nodes)]
        return self._adj

    def to_scipy(self) -> sp.csr_matrix:
        """The graph as a SciPy CSR matrix (parallel edges keep the minimum)."""
        n = self.n_nodes
        rows = np.repeat(np.arange(n), np.diff(self.indptr))
        coo = sp.coo_matrix((self.weights, (rows, self.indices)), shape=(n, n))
        # Sum would merge parallel edges wrongly; keep the cheapest instead.
        order = np.lexsort((coo.data, coo.col, coo.row))
        r, c, d = coo.row[order], coo.col[order], coo.data[order]
        keep = np.ones(len(r), dtype=bool)
        keep[1:] = (r[1:] != r[:-1]) | (c[1:] != c[:-1])
        return sp.csr_matrix((d[keep], (r[keep], c[keep])), shape=(n, n))

    def haversine_m(self, u: int, v: int) -> float:
        """Great-circle distance in metres between nodes u and v."""
        return _haversine(self.lon[u], self.lat[u], self.lon[v], self.lat[v])

    def nearest_node(self, x: float, y: float) -> int:
        """Nearest graph node to a projected point (UTM metres)."""
        from scipy.spatial import cKDTree

        tree = getattr(self, "_kdtree", None)
        if tree is None:
            tree = cKDTree(np.column_stack([self.x, self.y]))
            object.__setattr__(self, "_kdtree", tree)
        return int(tree.query([x, y])[1])

    # ---------------------------------------------------------------- caching
    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path, indptr=self.indptr, indices=self.indices, weights=self.weights,
            lon=self.lon, lat=self.lat, x=self.x, y=self.y,
            residential=self.residential, max_speed_ms=self.max_speed_ms,
            osm_ids=self.osm_ids if self.osm_ids is not None else np.array([]),
            crs=self.crs, name=self.name,
        )

    @classmethod
    def load(cls, path: str | Path) -> "RoadGraph":
        z = np.load(path, allow_pickle=False)
        osm = z["osm_ids"]
        return cls(
            indptr=z["indptr"], indices=z["indices"], weights=z["weights"],
            lon=z["lon"], lat=z["lat"], x=z["x"], y=z["y"],
            residential=z["residential"], max_speed_ms=float(z["max_speed_ms"]),
            osm_ids=osm if osm.size else None, crs=str(z["crs"]), name=str(z["name"]),
        )


def _haversine(lon1, lat1, lon2, lat2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def from_edges(n: int, tails, heads, seconds, lon, lat, x, y, residential,
               max_speed_ms: float, **kw) -> RoadGraph:
    """Build a CSR :class:`RoadGraph` from edge arrays."""
    tails = np.asarray(tails, dtype=np.int64)
    heads = np.asarray(heads, dtype=np.int64)
    seconds = np.asarray(seconds, dtype=np.float64)
    order = np.argsort(tails, kind="stable")
    tails, heads, seconds = tails[order], heads[order], seconds[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, tails + 1, 1)
    indptr = np.cumsum(indptr)
    return RoadGraph(indptr, heads, seconds, np.asarray(lon, float), np.asarray(lat, float),
                     np.asarray(x, float), np.asarray(y, float),
                     np.asarray(residential, bool), float(max_speed_ms), **kw)


# --------------------------------------------------------------------- OSM
def load_osm(place: str | None = None, point: tuple[float, float] | None = None,
             dist_m: float = 5000.0, cache_dir: str | Path = "data/cache") -> RoadGraph:
    """Download (or load from cache) an OSM drive network.

    Give either ``place`` (e.g. ``"Bengaluru, India"``) or ``point`` as
    ``(lat, lon)`` with a radius ``dist_m``. The largest strongly connected
    component is kept so that every node can reach every other.
    """
    import osmnx as ox

    if (place is None) == (point is None):
        raise ValueError("give exactly one of place or point")
    key = (place or f"{point[0]:.4f}_{point[1]:.4f}_{int(dist_m)}").replace(",", "").replace(" ", "_")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{key}.npz"
    if cached.exists():
        return RoadGraph.load(cached)

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache_dir / "osmnx")
    if place is not None:
        G = ox.graph_from_place(place, network_type="drive", simplify=True)
    else:
        G = ox.graph_from_point(point, dist=dist_m, network_type="drive", simplify=True)
    G = ox.truncate.largest_component(G, strongly=True)
    Gp = ox.project_graph(G)  # UTM metres

    nodes = list(G.nodes)
    index = {nid: i for i, nid in enumerate(nodes)}
    lon = np.array([G.nodes[n]["x"] for n in nodes])
    lat = np.array([G.nodes[n]["y"] for n in nodes])
    x = np.array([Gp.nodes[n]["x"] for n in nodes])
    y = np.array([Gp.nodes[n]["y"] for n in nodes])
    residential = np.zeros(len(nodes), dtype=bool)

    tails, heads, secs = [], [], []
    vmax = 0.0
    for u, v, data in G.edges(data=True):
        hw = data.get("highway", "road")
        speed = road_speed_kmh(hw) / 3.6
        vmax = max(vmax, speed)
        tails.append(index[u])
        heads.append(index[v])
        secs.append(float(data["length"]) / speed)
        tags = set(hw) if isinstance(hw, list) else {hw}
        if tags & RESIDENTIAL_TYPES:
            residential[index[u]] = residential[index[v]] = True

    g = from_edges(len(nodes), tails, heads, secs, lon, lat, x, y, residential, vmax,
                   osm_ids=np.array(nodes, dtype=np.int64), crs=str(Gp.graph["crs"]),
                   name=place or f"point {point} r={dist_m:.0f}m")
    g.save(cached)
    return g


# ------------------------------------------------------------- synthetic
def grid_graph(rows: int = 20, cols: int = 20, spacing_m: float = 150.0,
               one_way_frac: float = 0.15, seed: int = 0) -> RoadGraph:
    """A jittered city-like grid for offline tests.

    Roads are two-way except a random fraction that is one-way, which makes
    travel times asymmetric like a real city. Every fourth row/column is a
    faster "primary" road. The result is strongly connected.
    """
    rng = np.random.default_rng(seed)
    n = rows * cols
    gx, gy = np.meshgrid(np.arange(cols) * spacing_m, np.arange(rows) * spacing_m)
    x = gx.ravel() + rng.uniform(-0.2, 0.2, n) * spacing_m
    y = gy.ravel() + rng.uniform(-0.2, 0.2, n) * spacing_m
    # Rough lon/lat around central Bengaluru so maps and haversine still work.
    lat0, lon0 = 12.9716, 77.5946
    lat = lat0 + y / 111_320.0
    lon = lon0 + x / (111_320.0 * math.cos(math.radians(lat0)))

    def nid(r, c):
        return r * cols + c

    tails, heads, secs = [], [], []
    residential = np.zeros(n, dtype=bool)
    vmax = 0.0
    for r in range(rows):
        for c in range(cols):
            for dr, dc in ((0, 1), (1, 0)):
                r2, c2 = r + dr, c + dc
                if r2 >= rows or c2 >= cols:
                    continue
                u, v = nid(r, c), nid(r2, c2)
                major = (dr == 0 and r % 4 == 0) or (dc == 0 and c % 4 == 0)
                speed = (SPEED_KMH["primary"] if major else SPEED_KMH["residential"]) / 3.6
                vmax = max(vmax, speed)
                length = _haversine(lon[u], lat[u], lon[v], lat[v]) * rng.uniform(1.0, 1.3)
                t = length / speed
                # Keep the outer ring two-way so the graph stays strongly connected.
                border = r in (0, rows - 1) or c in (0, cols - 1) or r2 in (0, rows - 1) or c2 in (0, cols - 1)
                if not major:
                    residential[u] = residential[v] = True
                if not border and not major and rng.random() < one_way_frac:
                    if rng.random() < 0.5:
                        u, v = v, u
                    tails.append(u); heads.append(v); secs.append(t)
                else:
                    tails += [u, v]; heads += [v, u]; secs += [t, t * rng.uniform(1.0, 1.1)]
    g = from_edges(n, tails, heads, secs, lon, lat, x, y, residential, vmax, name="grid")
    return largest_scc(g)


def largest_scc(g: RoadGraph) -> RoadGraph:
    """Restrict a graph to its largest strongly connected component."""
    from scipy.sparse.csgraph import connected_components

    ncomp, labels = connected_components(g.to_scipy(), directed=True, connection="strong")
    if ncomp == 1:
        return g
    big = np.bincount(labels).argmax()
    keep = labels == big
    new_id = -np.ones(g.n_nodes, dtype=np.int64)
    new_id[keep] = np.arange(keep.sum())
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    m = keep[rows] & keep[g.indices]
    return from_edges(int(keep.sum()), new_id[rows[m]], new_id[g.indices[m]], g.weights[m],
                      g.lon[keep], g.lat[keep], g.x[keep], g.y[keep], g.residential[keep],
                      g.max_speed_ms,
                      osm_ids=None if g.osm_ids is None else g.osm_ids[keep],
                      crs=g.crs, name=g.name)
