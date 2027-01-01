"""
A simplified road network for Sundsvall and its surroundings.

The nodes are real places and junctions (approximate coordinates); the edges are
the main roads between them, each with a road class and speed limit. Roads get
gentle, repeatable curves so trips turn and slow down like on real streets.

This is a hand-drawn approximation, not OpenStreetMap: what matters for GPS
spoofing detection is realistic *driving* (speeds, acceleration, turns, stops),
not the exact shape of every street.
"""

import heapq
import math
from dataclasses import dataclass

import numpy as np

from .geo import heading_deg, to_latlon, to_xy

SPEED_LIMIT_KMH = {"street": 40, "urban": 50, "main": 70, "highway": 90, "motorway": 110}

# id: (name, lat, lon)
NODES = {
    "T": ("Stora torget", 62.3912, 17.3069),
    "C": ("Sundsvall C", 62.3866, 17.3130),
    "E1": ("Esplanaden syd", 62.3880, 17.3030),
    "E2": ("Esplanaden nord", 62.3945, 17.3045),
    "N1": ("Norrmalm", 62.3975, 17.3060),
    "S2": ("Södra vägen", 62.3830, 17.3060),
    "S1": ("Södermalm", 62.3790, 17.2990),
    "H": ("Haga", 62.3990, 17.2930),
    "MU": ("Mittuniversitetet", 62.3925, 17.2840),
    "SJ": ("Sundsvalls sjukhus", 62.4055, 17.2870),
    "V1": ("Västra vägen", 62.4030, 17.2720),
    "NK": ("Nacksta", 62.3990, 17.2620),
    "BV": ("Bosvedjan", 62.4210, 17.2560),
    "SK": ("Skönsberg", 62.4100, 17.3300),
    "AB": ("Alnöbron väst", 62.4125, 17.3460),
    "AE": ("Alnöbron öst", 62.4170, 17.3720),
    "AV": ("Alnö, Vi", 62.4170, 17.4060),
    "E4S": ("E4 Sundsvallsbron syd", 62.3720, 17.3300),
    "E4C": ("E4 Sundsvallsbron nord", 62.4040, 17.3390),
    "E4N": ("E4 Birstamotet", 62.4450, 17.3350),
    "BI": ("Birsta", 62.4500, 17.3290),
    "TI": ("Timrå", 62.4870, 17.3260),
    "E4M": ("E4 Midlandamotet", 62.5100, 17.3700),
    "ML": ("Midlanda flygplats", 62.5281, 17.4439),
    "HA1": ("E4 Gimån", 62.5700, 17.6500),
    "HA": ("Härnösand", 62.6323, 17.9379),
    "E4S2": ("E4 Skottsund", 62.3400, 17.3450),
    "NJ": ("Njurunda", 62.3100, 17.3600),
    "KV": ("Kvissleby", 62.2960, 17.3760),
}

EDGES = [
    ("T", "E1", "street"), ("T", "E2", "street"), ("T", "C", "urban"),
    ("E1", "S2", "urban"), ("S2", "C", "urban"), ("S2", "S1", "urban"),
    ("E1", "MU", "urban"), ("E2", "N1", "urban"), ("E2", "H", "urban"),
    ("H", "MU", "street"), ("H", "SJ", "urban"), ("MU", "NK", "urban"),
    ("NK", "V1", "urban"), ("V1", "SJ", "urban"), ("SJ", "BV", "urban"),
    ("N1", "SJ", "urban"), ("N1", "SK", "urban"), ("SK", "E4C", "main"),
    ("C", "E4S", "main"), ("S1", "E4S", "main"), ("E4S", "E4C", "highway"),
    ("E4C", "E4N", "highway"), ("E4N", "BI", "urban"), ("SK", "BI", "main"),
    ("BV", "BI", "main"), ("E4N", "TI", "highway"), ("TI", "E4M", "highway"),
    ("E4M", "ML", "main"), ("E4M", "HA1", "motorway"), ("HA1", "HA", "motorway"),
    ("E4S", "E4S2", "highway"), ("E4S2", "NJ", "highway"), ("NJ", "KV", "main"),
    ("SK", "AB", "urban"), ("AB", "AE", "main"), ("AE", "AV", "main"),
]

# Places where taxi trips start and end, with how popular they are
POPULAR = {"T": 10, "C": 9, "SJ": 6, "BI": 6, "MU": 5, "S1": 4, "SK": 3, "H": 3, "NK": 3,
           "BV": 2, "AV": 2, "N1": 3, "ML": 2, "TI": 1, "NJ": 1, "KV": 1, "HA": 1}


@dataclass
class Path:
    """A route as a polyline: points every few metres, with the road class of each piece."""
    x: np.ndarray            # metres east, one per point
    y: np.ndarray            # metres north
    limit_kmh: np.ndarray    # speed limit of the piece that starts at each point
    junction: np.ndarray     # True where the route passes a junction (a node)

    @property
    def length_m(self) -> float:
        return float(np.sum(np.hypot(np.diff(self.x), np.diff(self.y))))


def _curve(x0, y0, x1, y1, seed: int, step_m: float = 8.0):
    """Points from (x0, y0) to (x1, y1) along a gentle, repeatable curve."""
    length = math.hypot(x1 - x0, y1 - y0)
    n = max(2, int(length / step_m) + 1)
    t = np.linspace(0.0, 1.0, n)
    rng = np.random.default_rng(seed)
    amplitude = min(0.05 * length, 180.0)
    # Two gentle bends, zero at both ends so roads meet at the junctions
    offset = (amplitude * rng.uniform(-1, 1) * np.sin(np.pi * t)
              + 0.4 * amplitude * rng.uniform(-1, 1) * np.sin(2 * np.pi * t))
    nx, ny = -(y1 - y0) / max(length, 1e-9), (x1 - x0) / max(length, 1e-9)
    return x0 + (x1 - x0) * t + nx * offset, y0 + (y1 - y0) * t + ny * offset


class RoadNetwork:
    def __init__(self):
        self.xy = {k: tuple(float(v) for v in to_xy(lat, lon)) for k, (_, lat, lon) in NODES.items()}
        self.graph: dict[str, list[tuple[str, float, str]]] = {k: [] for k in NODES}
        self.shapes: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for i, (a, b, road) in enumerate(EDGES):
            xs, ys = _curve(*self.xy[a], *self.xy[b], seed=1000 + i)
            self.shapes[(a, b)] = (xs, ys)
            self.shapes[(b, a)] = (xs[::-1], ys[::-1])
            length = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
            minutes = length / (SPEED_LIMIT_KMH[road] / 3.6) / 60
            self.graph[a].append((b, minutes, road))
            self.graph[b].append((a, minutes, road))

    def route(self, start: str, end: str) -> list[tuple[str, str, str]]:
        """Fastest route as a list of (from, to, road class), by Dijkstra on travel time."""
        best = {start: 0.0}
        came: dict[str, tuple[str, str]] = {}
        queue = [(0.0, start)]
        while queue:
            cost, node = heapq.heappop(queue)
            if node == end:
                break
            if cost > best.get(node, math.inf):
                continue
            for nxt, minutes, road in self.graph[node]:
                new = cost + minutes
                if new < best.get(nxt, math.inf):
                    best[nxt], came[nxt] = new, (node, road)
                    heapq.heappush(queue, (new, nxt))
        if end not in came and start != end:
            raise ValueError(f"No route from {start} to {end}")
        legs, node = [], end
        while node != start:
            prev, road = came[node]
            legs.append((prev, node, road))
            node = prev
        return legs[::-1]

    def path(self, start: str, end: str, start_offset=(0.0, 0.0), end_offset=(0.0, 0.0)) -> Path:
        """The route as a dense polyline. Offsets move the first/last point to a nearby
        address, reached along a short street from the node."""
        xs, ys, limits, junctions = [], [], [], []

        def add(px, py, road, is_junction_start):
            if xs:
                px, py = px[1:], py[1:]          # the first point repeats the last one
            xs.extend(px)
            ys.extend(py)
            limits.extend([SPEED_LIMIT_KMH[road]] * len(px))
            flags = [False] * len(px)
            if is_junction_start and flags:
                flags[0] = False
            junctions.extend(flags)

        sx, sy = self.xy[start]
        if any(start_offset):
            add(*_curve(sx + start_offset[0], sy + start_offset[1], sx, sy, seed=hash(start_offset) % 2**31), "street", False)
        legs = self.route(start, end)
        for a, b, road in legs:
            if xs:
                junctions[-1] = True                # passing node a
            add(*self.shapes[(a, b)], road, True)
        ex, ey = self.xy[end]
        if any(end_offset):
            if xs:
                junctions[-1] = True
            add(*_curve(ex, ey, ex + end_offset[0], ey + end_offset[1], seed=hash(end_offset) % 2**31), "street", False)
        if not xs:                                   # start == end, no offsets: a tiny hop
            xs, ys, limits, junctions = [sx, sx + 1], [sy, sy + 1], [40, 40], [False, False]
        return Path(np.array(xs), np.array(ys), np.array(limits, dtype=float), np.array(junctions))

    def latlon(self, node: str) -> tuple[float, float]:
        return NODES[node][1], NODES[node][2]


def headings(path: Path) -> np.ndarray:
    """Compass heading of each piece of the path."""
    return heading_deg(np.diff(path.x), np.diff(path.y))


__all__ = ["RoadNetwork", "Path", "NODES", "EDGES", "POPULAR", "SPEED_LIMIT_KMH", "to_latlon"]
