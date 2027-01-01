"""
What the driver's phone actually reports, and what the taximeter measures.

From the true movement (`trips.py`) this makes the stream a detector really sees:

GPS reports
  * one report every 1, 2 or 4 seconds (it depends on the phone), with a little
    timing jitter, and about 3 % of reports lost on the way;
  * noise: a slowly wandering error (a few metres, changing over about a minute)
    plus small random jitter – a standing car "moves" a few metres;
  * reported speed (from the phone's Doppler measurement) and accuracy estimate.

Harmless disturbances – a good detector must NOT raise an alarm for these
  * multipath: near tall buildings in the city centre the position can be
    15–60 m off for 5–25 seconds (the phone usually reports worse accuracy then);
  * outages: in a parking garage or under a bridge there are no reports for
    30–180 seconds, and the first fixes afterwards are less accurate.

Taximeter
  * the car's own distance counter, independent of the phone: true distance with
    a small calibration error (±1 %), in steps of 10 m. This second sensor is
    what makes cross-checking possible.
"""

import numpy as np
import pandas as pd

from .geo import ORIGIN, to_latlon, to_xy

CENTRE_RADIUS_M = 900          # multipath happens within this distance of Stora torget
GARAGES = {"C": 0.5, "BI": 0.5, "SJ": 0.3}   # places with parking garages, and how often cars use them


def _wandering(n: int, rng: np.random.Generator, sigma: float, tau_s: float, dt: np.ndarray) -> np.ndarray:
    """A slowly varying error (first-order Gauss–Markov process), one value per report."""
    out = np.empty(n)
    out[0] = rng.normal(0, sigma)
    phi = np.exp(-dt / tau_s)
    noise = rng.normal(0, 1, n)
    for i in range(1, n):
        out[i] = phi[i] * out[i - 1] + sigma * np.sqrt(1 - phi[i] ** 2) * noise[i]
    return out


def report(truth: pd.DataFrame, seed: int, interval_s: float | None = None) -> pd.DataFrame:
    """Turn one car's true movement (one row per second) into phone reports + taximeter readings."""
    rng = np.random.default_rng(seed)
    interval = interval_s or float(rng.choice([1.0, 2.0, 4.0], p=[0.2, 0.5, 0.3]))
    t_end = float(truth.t.iloc[-1])
    times = np.arange(float(truth.t.iloc[0]), t_end, interval)
    times = times + rng.uniform(-0.15, 0.15, len(times)) * interval
    times = np.clip(np.sort(times), truth.t.iloc[0], t_end)

    # True state at the report times
    x = np.interp(times, truth.t, truth.x)
    y = np.interp(times, truth.t, truth.y)
    speed = np.interp(times, truth.t, truth.speed_ms)
    odo = np.interp(times, truth.t, truth.odo_true_m)
    idx = np.clip(np.searchsorted(truth.t.values, times), 0, len(truth) - 1)
    phase = truth.phase.values[idx]
    trip = truth.trip_id.values[idx]
    place = truth.place.values[idx]
    n = len(times)
    dt = np.concatenate([[interval], np.diff(times)])

    # Normal noise: slowly wandering error + white jitter
    ex = _wandering(n, rng, 3.0, 60.0, dt) + rng.normal(0, 1.5, n)
    ey = _wandering(n, rng, 3.0, 60.0, dt) + rng.normal(0, 1.5, n)
    accuracy = np.clip(rng.normal(5.0, 1.2, n), 3.0, 12.0)
    benign = np.full(n, "", dtype=object)
    keep = rng.random(n) > 0.03                          # 3 % of reports lost

    # Multipath in the city centre: short bursts of large, slowly turning error
    near_centre = np.hypot(x, y) < CENTRE_RADIUS_M
    i = 0
    while i < n:
        if near_centre[i] and rng.random() < dt[i] / 300:     # about once per 5 minutes in the centre
            length_s = rng.uniform(5, 25)
            size = rng.uniform(15, 60)
            angle = rng.uniform(0, 2 * np.pi)
            j = i
            while j < n and times[j] - times[i] < length_s:
                frac = (times[j] - times[i]) / length_s
                bump = np.sin(np.pi * frac)                   # grows and fades
                turn = angle + 0.8 * frac
                ex[j] += size * bump * np.cos(turn)
                ey[j] += size * bump * np.sin(turn)
                if rng.random() < 0.8:                        # usually the phone knows it is worse
                    accuracy[j] = max(accuracy[j], size * bump * rng.uniform(0.6, 1.2))
                benign[j] = "multipath"
                j += 1
            i = j
        i += 1

    # Outages in parking garages while waiting, and now and then under a bridge
    waiting = np.isin(phase, ["idle", "pickup"])
    starts = np.flatnonzero(np.diff(np.concatenate([[False], waiting])) == 1)
    for s in starts:
        if GARAGES.get(place[s], 0.0) > rng.random():
            length_s = rng.uniform(30, 180)
            gap = (times >= times[s]) & (times < times[s] + length_s)
            keep &= ~gap
            after = np.flatnonzero(times >= times[s] + length_s)[:5]
            ex[after] += rng.normal(0, 15, len(after))           # the first fixes are rough
            ey[after] += rng.normal(0, 15, len(after))
            accuracy[after] = np.maximum(accuracy[after], rng.uniform(15, 40, len(after)))
            benign[gap | np.isin(np.arange(n), after)] = "outage"
    moving = speed > 8
    bridge = moving & (rng.random(n) < dt / 2400)                # ~once per 40 min of driving
    for s in np.flatnonzero(bridge):
        gap = (times >= times[s]) & (times < times[s] + rng.uniform(5, 15))
        keep &= ~gap
        benign[gap] = "outage"

    lat, lon = to_latlon(x + ex, y + ey)
    reported_speed = np.clip(speed + rng.normal(0, 0.4, n), 0, None) * 3.6
    calibration = 1 + rng.normal(0, 0.01)
    odometer = np.floor(odo * calibration / 10) * 10
    tlat, tlon = to_latlon(x, y)

    out = pd.DataFrame({
        "car_id": truth.car_id.iloc[0], "day": truth.day.iloc[0], "t": np.round(times, 2),
        "lat": np.round(lat, 7), "lon": np.round(lon, 7),
        "speed_kmh": np.round(reported_speed, 1), "accuracy_m": np.round(accuracy, 1),
        "odometer_m": odometer.astype(int),
        "phase": phase, "trip_id": trip, "benign": benign,
        "true_lat": np.round(tlat, 7), "true_lon": np.round(tlon, 7),
    })
    return out[keep].reset_index(drop=True)


__all__ = ["report", "ORIGIN", "to_xy"]
