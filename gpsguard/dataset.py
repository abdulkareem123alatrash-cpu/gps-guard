"""
Build a dataset: many cars, many days, phone reports with attacks and labels.

Every car-day gets its own seed derived from one master seed, so the same
settings always give exactly the same data, and each car-day can be rebuilt on
its own. Detectors are later trained and tested on *different* cars and days,
never on neighbouring reports from the same drive (that would leak).

Columns
  car_id, day, t            which car, which day, seconds since the shift began
  lat, lon                  what the phone reports (maybe spoofed)
  speed_kmh, accuracy_m     what the phone reports
  odometer_m                the taximeter's distance counter (never spoofed)
  phase, trip_id            what the car was doing: idle, approach, pickup, customer, dropoff, to_rank
  benign                    harmless disturbance: "", "multipath" or "outage"
  label                     "normal" or the attack: jump, offset, drift, replay, freeze, inflate, time_shift
  attack_id, attack_strength, naive_tool   details of the attack (-1 / empty when normal)
  true_lat, true_lon        where the car really was – for evaluation only, never for detection
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .attacks import attack_stream
from .gps import report
from .roads import RoadNetwork
from .trips import simulate_shift


def car_day(car_id: int, day: int, hours: float, seed: int, attack_share: float = 0.3,
            net: RoadNetwork | None = None) -> pd.DataFrame:
    """One car's shift on one day, as phone reports with attacks."""
    ss = np.random.SeedSequence([seed, car_id, day])
    truth_seed, gps_seed, attack_seed = (int(s.generate_state(1)[0]) for s in ss.spawn(3))
    truth = simulate_shift(car_id, day, hours, seed=truth_seed, net=net)
    reports = report(truth, seed=gps_seed)
    return attack_stream(reports, seed=attack_seed, share=attack_share)


def build(cars: int = 12, days: int = 7, hours: float = 4.0, seed: int = 2027,
          attack_share: float = 0.3, progress=None) -> pd.DataFrame:
    net = RoadNetwork()
    parts = []
    for car in range(1, cars + 1):
        for day in range(1, days + 1):
            parts.append(car_day(car, day, hours, seed, attack_share, net))
            if progress:
                progress(car, day)
    return pd.concat(parts, ignore_index=True)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Reports and attacks per label – the table in the README."""
    rows = []
    for label, part in df.groupby("label", sort=False):
        attacks = part[part.attack_id >= 0].groupby("attack_id")
        rows.append({
            "label": label,
            "reports": len(part),
            "share_%": round(100 * len(part) / len(df), 2),
            "attacks": attacks.ngroups if label != "normal" else 0,
            "median_seconds": round(float(attacks.t.agg(lambda s: s.max() - s.min()).median()), 0) if label != "normal" else None,
            "naive_tool_%": round(100 * part.naive_tool.mean(), 0) if label != "normal" else None,
        })
    order = ["normal", "jump", "offset", "drift", "replay", "freeze", "inflate", "time_shift"]
    return pd.DataFrame(rows).set_index("label").reindex([o for o in order if o in set(df.label)])


def save(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip" if path.suffix == ".gz" else None)
    return path


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, na_values={"attack_strength": [""]})
    df["naive_tool"] = df.naive_tool.astype(str).str.lower().eq("true")
    return df
