"""
Realistic driving: how a taxi moves along a route, second by second, and a whole
shift of trips for one car.

Speed along a route is planned like a real driver would:
  * at most the speed limit (times the driver's own habit, ± a few percent),
  * slower in curves and at turns – sideways acceleration stays below 2 m/s²,
  * red lights: a share of junctions make the car stop for 5–45 seconds,
  * smooth speed changes: at most 1.8 m/s² speeding up and 2.5 m/s² braking,
  * standing still at the start and the end.

The result is the *true* movement. GPS noise and attacks are added later
(`gps.py`, `attacks.py`), so the truth is always known.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .geo import heading_deg
from .roads import NODES, POPULAR, Path, RoadNetwork

ACCEL = 1.8          # m/s² speeding up
BRAKE = 2.5          # m/s² braking
LATERAL = 2.0        # m/s² sideways, in curves
RED_LIGHT_SHARE = 0.35
RANKS = ["T", "C", "SJ", "BI"]          # taxi ranks where free cars wait


def curvature_speed(path: Path, lateral: float = LATERAL) -> np.ndarray:
    """Highest comfortable speed (m/s) at each point, from the curve radius there."""
    x, y = path.x, path.y
    n = len(x)
    limit = np.full(n, np.inf)
    k = 3                                    # compare points about 24 m apart
    if n < 2 * k + 1:
        return limit
    ax, ay = x[:-2 * k], y[:-2 * k]
    bx, by = x[k:-k], y[k:-k]
    cx, cy = x[2 * k:], y[2 * k:]
    # Radius of the circle through three points
    ab = np.hypot(bx - ax, by - ay)
    bc = np.hypot(cx - bx, cy - by)
    ca = np.hypot(ax - cx, ay - cy)
    cross = np.abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = np.where(cross > 1e-6, ab * bc * ca / (2 * cross), np.inf)
    limit[k:-k] = np.sqrt(lateral * radius)
    return np.maximum(limit, 3.0)            # never plan below ~11 km/h in a turn


@dataclass
class Drive:
    """True movement, one row per second."""
    t: np.ndarray            # seconds from the start of this drive
    x: np.ndarray
    y: np.ndarray
    speed: np.ndarray        # m/s
    distance: np.ndarray     # metres driven so far


def plan_speeds(path: Path, rng: np.random.Generator, habit: float) -> tuple[np.ndarray, np.ndarray]:
    """Speed (m/s) at each path point, and seconds to stand still at each point."""
    vmax = path.limit_kmh / 3.6 * habit
    vmax = np.minimum(vmax, curvature_speed(path))
    dwell = np.zeros(len(vmax))
    stops = path.junction & (rng.random(len(vmax)) < RED_LIGHT_SHARE)
    vmax[stops] = 0.0
    dwell[stops] = rng.uniform(5, 45, stops.sum())
    vmax[0] = vmax[-1] = 0.0
    ds = np.hypot(np.diff(path.x), np.diff(path.y))
    v = vmax.copy()
    for i in range(1, len(v)):               # can't speed up faster than ACCEL
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * ACCEL * ds[i - 1]))
    for i in range(len(v) - 2, -1, -1):      # must be able to brake in time
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * BRAKE * ds[i]))
    return v, dwell


def drive(path: Path, rng: np.random.Generator, habit: float = 1.0) -> Drive:
    """Drive along the path: true position every second.

    Between two path points the speed changes evenly (constant acceleration), so the
    position inside a piece follows s = v0·τ + ½·a·τ², not a straight line in time."""
    v, dwell = plan_speeds(path, rng, habit)
    ds = np.hypot(np.diff(path.x), np.diff(path.y))
    v0, v1 = v[:-1], v[1:]
    both_zero = (v0 + v1) < 1e-6
    v1 = np.where(both_zero, 0.5, v1)                  # a piece must be driven somehow
    seg_t = 2 * ds / (v0 + v1)
    acc = (v1 ** 2 - v0 ** 2) / np.maximum(2 * ds, 1e-9)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    # Each piece starts after standing still at its first point
    start = np.concatenate([[0.0], np.cumsum(seg_t + dwell[:-1])])[:-1] + dwell[:-1]
    total = start[-1] + seg_t[-1]
    t = np.arange(0.0, np.floor(total) + 1.0)
    i = np.clip(np.searchsorted(start, t, side="right") - 1, 0, len(ds) - 1)
    tau = np.clip(t - start[i], 0.0, seg_t[i])         # negative = still standing at the light
    dist = s[i] + v0[i] * tau + 0.5 * acc[i] * tau ** 2
    dist = np.minimum(np.maximum.accumulate(dist), s[-1])
    if dist[-1] < s[-1]:                                # finish exactly at the end
        t = np.append(t, t[-1] + 1.0)
        dist = np.append(dist, s[-1])
    x = np.interp(dist, s, path.x)
    y = np.interp(dist, s, path.y)
    speed = np.concatenate([[0.0], np.diff(dist)])
    return Drive(t=t, x=x, y=y, speed=speed, distance=dist)


def _pick(rng: np.random.Generator, exclude: str | None = None) -> str:
    names = [k for k in POPULAR if k != exclude]
    weights = np.array([POPULAR[k] for k in names], dtype=float)
    return str(rng.choice(names, p=weights / weights.sum()))


def _address(rng: np.random.Generator, node: str) -> tuple[float, float]:
    """A nearby street address: up to ~350 m from the node (none at the airport/ranks)."""
    if node in ("ML",):
        return (0.0, 0.0)
    r, a = rng.uniform(60, 350), rng.uniform(0, 2 * np.pi)
    return (float(r * np.cos(a)), float(r * np.sin(a)))


@dataclass
class ShiftPlan:
    rows: list = field(default_factory=list)
    t: float = 0.0
    distance: float = 0.0
    trip: int = 0


def simulate_shift(car_id: int, day: int, hours: float, seed: int, net: RoadNetwork | None = None) -> pd.DataFrame:
    """One car's shift: drive to a customer, wait, drive the customer, wait at a rank, repeat.
    Returns the true movement, one row per second."""
    net = net or RoadNetwork()
    rng = np.random.default_rng(seed)
    habit = float(np.clip(rng.normal(1.0, 0.06), 0.88, 1.12))     # this driver's speed habit
    plan = ShiftPlan()
    here = str(rng.choice(RANKS))
    here_off = (0.0, 0.0)
    end_t = hours * 3600

    def stand(seconds: float, phase: str):
        x0, y0 = net.xy[here][0] + here_off[0], net.xy[here][1] + here_off[1]
        n = int(seconds)
        for i in range(1, n + 1):             # rows cover (t, t + n], one per second
            plan.rows.append((plan.t + i, x0, y0, 0.0, plan.distance, phase, plan.trip, here))
        plan.t += n

    def go(to: str, to_off, phase: str):
        nonlocal here, here_off
        path = net.path(here, to, start_offset=here_off, end_offset=to_off)
        d = drive(path, rng, habit)
        for i in range(1, len(d.t)):          # the first row repeats where we stand
            plan.rows.append((plan.t + d.t[i], d.x[i], d.y[i], d.speed[i],
                              plan.distance + d.distance[i], phase, plan.trip, to))
        plan.t += d.t[-1]
        plan.distance += d.distance[-1]
        here, here_off = to, to_off

    stand(rng.uniform(60, 600), "idle")
    while plan.t < end_t:
        plan.trip += 1
        pickup = _pick(rng)
        go(pickup, _address(rng, pickup), "approach")
        stand(rng.uniform(20, 180), "pickup")
        drop = _pick(rng, exclude=pickup)
        go(drop, _address(rng, drop), "customer")
        stand(rng.uniform(10, 40), "dropoff")
        if rng.random() < 0.5:                # drive back to a rank, or wait where you are
            rank = str(rng.choice(RANKS))
            if rank != here:
                go(rank, (0.0, 0.0), "to_rank")
        stand(rng.uniform(120, 1200), "idle")

    df = pd.DataFrame(plan.rows, columns=["t", "x", "y", "speed_ms", "odo_true_m", "phase", "trip_id", "place"])
    df["car_id"], df["day"] = car_id, day
    return df


__all__ = ["drive", "plan_speeds", "simulate_shift", "curvature_speed", "NODES", "heading_deg"]
