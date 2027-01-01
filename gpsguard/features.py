"""
Features for machine learning: many small signals per report, from the past only.

A single rule asks one question with one threshold. A model can weigh many weak
signals together – maybe enough to see attacks no single rule catches. Every
feature uses only reports up to "now", so it can run live.

Groups of features (windows of 30 s, 60 s and 4 min)
  taximeter   how far the car drove vs how far the GPS moved, in a straight line
              and along its path
  speed       the phone's reported speed vs the taximeter's speed vs the speed
              from the GPS positions
  shape       how far the positions stray from a straight line (zigzag), and how
              often the track turns left-right-left
  phone       accuracy level and spread, reports per minute, gaps
  rules       every measurement behind the rules of step 2 (jumps, frozen runs,
              speed-profile correlation and lag …) and the rule flags themselves

Deliberately *not* used: what the car was doing (phase) and where it was. In the
simulation attacks only happen in some phases, so a model could learn "attacks
happen on customer trips" – a shortcut that would not hold in reality.
"""

import numpy as np
import pandas as pd

from .geo import to_xy
from .rules import RULES, Thresholds, detect

WINDOWS = (30, 60, 240)


def _window_sums(t: np.ndarray, values: np.ndarray, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """Sum of values and count of reports in the window (t - seconds, t]."""
    cs = np.concatenate([[0.0], np.cumsum(values)])
    start = np.searchsorted(t, t - seconds, side="right")
    idx = np.arange(1, len(t) + 1)
    return cs[idx] - cs[start], (idx - start).astype(float)


def _rolling(t: np.ndarray, values: np.ndarray, seconds: float, how: str) -> np.ndarray:
    index = pd.Timestamp(0) + pd.to_timedelta(t, unit="s")
    r = pd.Series(values, index=index).rolling(f"{int(seconds)}s")
    return getattr(r, how)().to_numpy()


def features(day: pd.DataFrame, rules: pd.DataFrame | None = None, th: Thresholds | None = None) -> pd.DataFrame:
    """All features for one car's day (sorted by time). Returns one row per report."""
    day = day.sort_values("t")
    rules = rules if rules is not None else detect(day, th)
    t = day.t.to_numpy(float)
    x, y = (np.asarray(a) for a in to_xy(day.lat.to_numpy(), day.lon.to_numpy()))
    x, y = x - x[0], y - y[0]                      # keep numbers small for the variance sums
    acc = day.accuracy_m.to_numpy(float)
    reported = day.speed_kmh.to_numpy(float) / 3.6
    odo = day.odometer_m.to_numpy(float)
    dt = np.diff(t, prepend=t[0] - 2.0)
    step = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    odo_step = np.diff(odo, prepend=odo[0])
    f: dict[str, np.ndarray] = {}

    # Turn direction of each step (for zigzag): signed change of heading, only when really moving
    heading = np.arctan2(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    turn = np.angle(np.exp(1j * np.diff(heading, prepend=heading[0])))
    moving = step > 3.0
    turn = np.where(moving & np.concatenate([[False], moving[:-1]]), turn, 0.0)
    sign = np.sign(np.where(np.abs(turn) > np.radians(5), turn, 0.0))
    flips = np.concatenate([[0.0], (sign[1:] * sign[:-1] < 0).astype(float)])

    for w in WINDOWS:
        start = np.searchsorted(t, t - w, side="right")
        start = np.maximum(start - 1, 0)           # include the last report before the window
        span = np.maximum(t - t[start], 1.0)
        driven = odo - odo[start]
        moved = np.hypot(x - x[start], y - y[start])
        raw_path, n = _window_sums(t, step, w)
        rep_sum, _ = _window_sums(t, reported, w)
        acc_sum, _ = _window_sums(t, acc, w)
        acc_sq, _ = _window_sums(t, acc ** 2, w)
        f[f"driven_{w}"] = driven
        f[f"moved_minus_driven_{w}"] = moved - driven
        f[f"moved_over_driven_{w}"] = moved / np.maximum(driven, 20.0)
        f[f"path_minus_driven_{w}"] = raw_path - driven
        f[f"path_over_driven_{w}"] = raw_path / np.maximum(driven, 20.0)
        f[f"odo_speed_{w}"] = driven / span
        f[f"reported_minus_odo_speed_{w}"] = rep_sum / np.maximum(n, 1) - driven / span
        f[f"reported_minus_gps_speed_{w}"] = rep_sum / np.maximum(n, 1) - raw_path / span
        mean_acc = acc_sum / np.maximum(n, 1)
        f[f"accuracy_mean_{w}"] = mean_acc
        f[f"accuracy_std_{w}"] = np.sqrt(np.clip(acc_sq / np.maximum(n, 1) - mean_acc ** 2, 0, None))
        f[f"reports_per_min_{w}"] = 60 * n / w

    for w in (30, 60):
        # Spread across the main direction of travel: the smallest eigenvalue of the
        # positions' covariance in the window. A straight drive ≈ GPS noise; zigzag is wider.
        sx, n = _window_sums(t, x, w)
        sy, _ = _window_sums(t, y, w)
        sxx, _ = _window_sums(t, x * x, w)
        syy, _ = _window_sums(t, y * y, w)
        sxy, _ = _window_sums(t, x * y, w)
        n = np.maximum(n, 1)
        cxx = sxx / n - (sx / n) ** 2
        cyy = syy / n - (sy / n) ** 2
        cxy = sxy / n - (sx / n) * (sy / n)
        half_trace = (cxx + cyy) / 2
        lam_min = half_trace - np.sqrt(np.clip(((cxx - cyy) / 2) ** 2 + cxy ** 2, 0, None))
        f[f"sideways_spread_{w}"] = np.sqrt(np.clip(lam_min, 0, None))
        f[f"sideways_over_accuracy_{w}"] = f[f"sideways_spread_{w}"] / np.maximum(acc, 3.0)
        flip_sum, _ = _window_sums(t, flips, w)
        turns_sum, _ = _window_sums(t, np.abs(turn), w)
        f[f"turn_flips_{w}"] = flip_sum
        f[f"turn_per_100m_{w}"] = 100 * turns_sum / np.maximum(f[f"driven_{w}"] if w in WINDOWS else 1, 20.0)

    f["unexplained_step_max_30"] = _rolling(t, step - odo_step, 30, "max")
    f["gap_max_60"] = _rolling(t, dt, 60, "max")
    f["accuracy_now"] = acc
    f["reported_speed_now"] = reported
    for col in rules.columns:
        if col.startswith(("sig_", "value_", "rule_")):
            f[col] = rules[col].to_numpy(float)
    out = pd.DataFrame(f, index=day.index)
    return out.replace([np.inf, -np.inf], np.nan).fillna(-1.0)


def feature_table(df: pd.DataFrame, th: Thresholds | None = None, progress=None) -> pd.DataFrame:
    """Features for every car-day, plus the rules' own alarm column (for comparison)."""
    parts = []
    for i, (_, day) in enumerate(df.groupby(["car_id", "day"], sort=False)):
        rules = detect(day, th)
        feats = features(day, rules)
        feats["rules_alarm"] = rules.alarm.to_numpy()
        parts.append(feats)
        if progress:
            progress(i)
    return pd.concat(parts)


def feature_columns(table: pd.DataFrame, with_rules: bool = True) -> list[str]:
    cols = [c for c in table.columns if c != "rules_alarm"]
    if not with_rules:
        cols = [c for c in cols if not c.startswith(("sig_", "value_", "rule_"))]
    return cols


__all__ = ["features", "feature_table", "feature_columns", "RULES", "WINDOWS"]
