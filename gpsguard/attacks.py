"""
GPS spoofing attacks, added to a car's stream of phone reports.

Why a taxi driver might fake GPS
  * to look nearer to customers and get more rides (jump, offset, drift),
  * to make the receipt's GPS distance longer (inflate),
  * to hide where the car really is (freeze, replay, time shift).

Each attack affects one time window and has a *strength* in natural units, so
a detector can later be measured on weak and strong versions of the same attack:

  jump        teleport 500–5000 m away for 10–90 s                  strength: metres
  offset      whole track moved 30–400 m for 2–10 min              strength: metres
  drift       position slides away at 0.3–3 m/s for 2–10 min       strength: m/s
  replay      an old recording of the car is played back           strength: metres from the true track at the start
  freeze      position stops changing for 1–10 min                  strength: seconds
  inflate     zigzag 10–60 m sideways to add distance               strength: metres of zigzag
  time_shift  the true track, but 10–120 s late                     strength: seconds

Spoofing tools differ. Half the attacks use a *naive* tool (speed 0 and the
same accuracy in every report, as many mock-location apps do); the other half
use a *careful* tool that reports believable speed and accuracy, and eases an
offset, replay or time shift in and out over 20–60 s instead of jumping. A
detector must not rely on the naive tool's fingerprint or a sudden hop.

The taximeter is the car's own hardware, so attacks never change it.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .geo import to_latlon, to_xy

ATTACKS = ["jump", "offset", "drift", "replay", "freeze", "inflate", "time_shift"]
UNITS = {"jump": "m", "offset": "m", "drift": "m/s", "replay": "m", "freeze": "s",
         "inflate": "m", "time_shift": "s"}
# (strength range, window length range in seconds, phases it is used in)
SETTINGS = {
    "jump":       ((500, 5000), (10, 90),   ("approach", "idle", "to_rank")),
    "offset":     ((30, 400),   (120, 600), ("approach", "idle", "to_rank")),
    "drift":      ((0.3, 3.0),  (120, 600), ("approach", "customer", "to_rank")),
    "replay":     ((0, 0),      (120, 600), ("approach", "customer", "to_rank")),
    "freeze":     ((60, 600),   (60, 600),  ("customer", "approach", "to_rank")),
    "inflate":    ((10, 60),    (180, 900), ("customer",)),
    "time_shift": ((10, 120),   (120, 600), ("approach", "customer", "to_rank")),
}


@dataclass
class Attack:
    kind: str
    start: float            # seconds (report time)
    end: float
    strength: float
    naive_tool: bool


def _segments(phase: np.ndarray, allowed: tuple[str, ...]) -> list[tuple[int, int]]:
    """Runs of consecutive reports whose phase is one of `allowed`."""
    ok = np.isin(phase, allowed)
    edges = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def apply_attack(df: pd.DataFrame, attack: Attack, rng: np.random.Generator, attack_id: int) -> pd.DataFrame:
    """Return a copy of the stream with one attack applied in its window."""
    df = df.copy()
    t = df.t.to_numpy()
    x, y = to_xy(df.lat.to_numpy(), df.lon.to_numpy())
    x, y = np.array(x), np.array(y)
    w = (t >= attack.start) & (t < attack.end)
    if not w.any():
        return df
    idx = np.flatnonzero(w)
    tw = t[idx]
    fx, fy = x[idx].copy(), y[idx].copy()
    s = attack.strength
    angle = rng.uniform(0, 2 * np.pi)

    if attack.kind in ("jump", "offset"):
        fx += s * np.cos(angle)
        fy += s * np.sin(angle)
    elif attack.kind == "drift":
        elapsed = tw - tw[0]
        turn = angle + rng.uniform(-0.3, 0.3) * elapsed / max(elapsed[-1], 1)   # slides, slightly bending
        fx += s * elapsed * np.cos(turn)
        fy += s * elapsed * np.sin(turn)
    elif attack.kind == "freeze":
        fx[:], fy[:] = fx[0], fy[0]
        if not attack.naive_tool:                       # a careful tool adds a little noise
            fx += rng.normal(0, 1.0, len(fx))
            fy += rng.normal(0, 1.0, len(fy))
    elif attack.kind == "inflate":
        elapsed = tw - tw[0]
        period = rng.uniform(15, 60)
        hx, hy = np.gradient(fx), np.gradient(fy)       # sideways = across the direction of travel
        norm = np.hypot(hx, hy)
        norm[norm < 1e-6] = 1.0
        side = s * np.sin(2 * np.pi * elapsed / period) * np.minimum(1, elapsed / 10)
        fx += -hy / norm * side
        fy += hx / norm * side
    elif attack.kind == "time_shift":
        fx = np.interp(tw - s, t, x)
        fy = np.interp(tw - s, t, y)
    elif attack.kind == "replay":
        # Play back an earlier stretch of this car's own recording, starting where
        # the recording came closest to where the car is now
        before = np.flatnonzero(t < attack.start - 600)
        if len(before) < len(idx) + 10:
            return df                                   # nothing recorded yet to replay
        candidates = before[: len(before) - len(idx)]
        dist = np.hypot(x[candidates] - fx[0], y[candidates] - fy[0])
        src = candidates[np.argmin(dist)]
        src_t = t[src] + (tw - tw[0])
        fx = np.interp(src_t, t, x)
        fy = np.interp(src_t, t, y)
        s = float(np.min(dist))                         # how far the replay starts from the truth

    # A careful tool eases in and out over 20–60 s instead of jumping, so there is no
    # tell-tale hop at the start and end (a teleport stays abrupt: that is the point of it)
    if not attack.naive_tool and attack.kind in ("offset", "replay", "time_shift"):
        ramp = rng.uniform(20, 60)
        elapsed, left = tw - tw[0], tw[-1] - tw
        blend = np.clip(np.minimum(elapsed, left) / ramp, 0, 1)
        fx = x[idx] + (fx - x[idx]) * blend
        fy = y[idx] + (fy - y[idx]) * blend

    # Speed and accuracy the tool reports
    if attack.naive_tool:
        speed = np.zeros(len(idx))
        accuracy = np.full(len(idx), float(rng.choice([3.0, 5.0, 10.0])))
    else:
        speed = careful_speed(tw, fx, fy, rng)
        accuracy = np.clip(rng.normal(5.0, 1.2, len(idx)), 3.0, 12.0)

    lat, lon = to_latlon(fx, fy)
    df.loc[idx, "lat"] = np.round(lat, 7)
    df.loc[idx, "lon"] = np.round(lon, 7)
    df.loc[idx, "speed_kmh"] = np.round(speed, 1)
    df.loc[idx, "accuracy_m"] = np.round(accuracy, 1)
    df.loc[idx, "label"] = attack.kind
    df.loc[idx, "attack_id"] = attack_id
    df.loc[idx, "attack_strength"] = round(s, 2)
    df.loc[idx, "naive_tool"] = attack.naive_tool
    return df


def careful_speed(t: np.ndarray, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The speed a careful tool reports (km/h): from its fake track smoothed over ~15 s, like an
    app playing back a planned route, with Doppler-like noise. (Speed taken straight from noisy
    positions would jump around far more than a real phone's – an unrealistic giveaway.)"""
    if len(t) < 2:
        return np.zeros(len(t))
    # Velocity = slope of a straight-line fit of position against time over ±7.5 s
    # (a plain moving average jumps whenever a report enters or leaves the window)
    tc = t - t[0]

    def sums(v):
        return np.concatenate([[0.0], np.cumsum(v)])
    lo = np.searchsorted(t, t - 7.5)
    hi = np.searchsorted(t, t + 7.5, side="right")
    n = np.maximum(hi - lo, 1).astype(float)
    st, stt = sums(tc), sums(tc * tc)
    mt = (st[hi] - st[lo]) / n
    var_t = np.maximum((stt[hi] - stt[lo]) / n - mt ** 2, 1e-6)

    def slope(v):
        sv, stv = sums(v), sums(tc * v)
        return ((stv[hi] - stv[lo]) / n - mt * (sv[hi] - sv[lo]) / n) / var_t
    v = np.hypot(slope(x - x[0]), slope(y - y[0]))
    noisy = np.where(v < 0.5, np.abs(rng.normal(0, 0.25, len(t))), v + rng.normal(0, 0.4, len(t)))
    return np.clip(noisy, 0, None) * 3.6


def plan_attacks(df: pd.DataFrame, rng: np.random.Generator, share: float = 0.3,
                 kinds: list[str] | None = None) -> list[Attack]:
    """Choose attacks for one car's day: roughly `share` of its trips get one."""
    kinds = kinds or ATTACKS
    phase = df.phase.to_numpy()
    t = df.t.to_numpy()
    trips = df.trip_id.unique()
    planned: list[Attack] = []
    busy_until = -np.inf
    for trip in trips:
        if rng.random() >= share:
            continue
        kind = str(rng.choice(kinds))
        (lo, hi), (wlo, whi), phases = SETTINGS[kind]
        in_trip = (df.trip_id.to_numpy() == trip)
        options = [(a, b) for a, b in _segments(np.where(in_trip, phase, ""), phases) if t[b - 1] - t[a] >= wlo]
        if not options:
            continue
        a, b = options[rng.integers(len(options))]
        length = min(rng.uniform(wlo, whi), t[b - 1] - t[a])
        start = rng.uniform(t[a], t[b - 1] - length) if t[b - 1] - length > t[a] else t[a]
        if start < busy_until:
            continue
        strength = rng.uniform(lo, hi)
        if kind == "freeze":
            length = strength = min(strength, length)
        planned.append(Attack(kind, float(start), float(start + length), float(strength), bool(rng.random() < 0.5)))
        busy_until = start + length + 60
    return planned


def attack_stream(df: pd.DataFrame, seed: int, share: float = 0.3, kinds: list[str] | None = None) -> pd.DataFrame:
    """Add attacks to one car's day. Adds the columns label, attack_id, attack_strength, naive_tool."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["label"] = "normal"
    df["attack_id"] = -1
    df["attack_strength"] = np.nan
    df["naive_tool"] = False
    base = int(df.car_id.iloc[0]) * 100_000 + int(df.day.iloc[0]) * 1_000
    for n, attack in enumerate(plan_attacks(df, rng, share, kinds)):
        df = apply_attack(df, attack, rng, base + n)
    return df


__all__ = ["ATTACKS", "UNITS", "SETTINGS", "Attack", "apply_attack", "plan_attacks", "attack_stream"]
