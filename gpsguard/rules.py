"""
A rule-based detector: physics checks, and the phone's GPS against the taximeter.

Every rule looks only at the past (the reports up to "now"), so the same code can
run live in TaxiFlow in step 4. Each rule answers one question a traffic controller
would understand:

  hop        Did the GPS jump further than the car actually drove?           (jump, offset, replay start)
  frozen     Has the position stayed *exactly* the same for many reports?    (naive freeze)
  tool       Does the phone show a spoofing tool's fingerprint – the same
             accuracy every time, or "standing still" while the taximeter runs? (naive tools)
  farther    Has the GPS moved further, in a straight line, than the
             taximeter says the car drove?                                   (drift, replay)
             Blind spot: a slow drift *sideways* while driving straight adds
             almost nothing to the straight-line distance.
  longer     Is the GPS path much longer than the distance driven?           (inflate)
  still      Is the taximeter running while the GPS hardly moves?            (freeze, replay)
  lag        Does the GPS speed follow the taximeter's speed, but late?      (time shift)
  mismatch   Do the GPS speed and the taximeter's speed not match at all?    (replay)

Real GPS is noisy: a standing car "moves" a few metres, multipath near tall
buildings can be 60 m off, and a garage exit gives rough fixes. The margins below
use the phone's own accuracy estimate and were set on cars 1–6 only; the results
are reported on cars 7–12, which the thresholds never saw.
"""

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .geo import to_xy

RULES = ["hop", "frozen", "tool", "farther", "longer", "still", "lag", "mismatch"]

REASONS_SV = {
    "hop": "GPS hoppade {value:.0f} m som bilen inte körde",
    "frozen": "Positionen har stått exakt still i {value:.0f} rapporter",
    "tool": "Telefonen visar ett förfalskningsverktygs fingeravtryck",
    "farther": "GPS har flyttat sig {value:.0f} m längre än taxametern kört",
    "longer": "GPS-sträckan är {value:.0f} % längre än den körda",
    "still": "Taxametern går men GPS står nästan still",
    "lag": "GPS ligger {value:.0f} s efter taxametern",
    "mismatch": "GPS-farten stämmer inte med taxameterns fart",
}


@dataclass
class Thresholds:
    hop_margin_m: float = 50.0          # an unexplained jump must be larger than this …
    hop_accuracy_factor: float = 3.0    # … and larger than 3 × the phone's combined accuracy
    frozen_reports: int = 8             # identical positions in a row
    same_accuracy_reports: int = 12     # identical accuracy values in a row
    standing_window_s: float = 30.0     # phone says ≤ 2 km/h while the taximeter drove ≥ 100 m
    standing_speed_kmh: float = 2.0
    standing_odometer_m: float = 100.0
    window_s: float = 120.0             # window for the distance checks
    farther_margin_m: float = 60.0
    farther_share: float = 0.10
    longer_share: float = 0.25          # GPS path > 125 % of the distance driven + 120 m
    longer_margin_m: float = 120.0
    still_odometer_m: float = 200.0     # taximeter ≥ 200 m but GPS path < 30 % of it
    still_share: float = 0.30
    lag_window_s: int = 180             # speed comparison window
    lag_max_s: int = 150
    lag_min_s: int = 10
    lag_correlation: float = 0.85
    lag_gain: float = 0.25              # the best lag must beat "no lag" by this much
    mismatch_correlation: float = 0.30
    moving_mps: float = 4.0             # speed checks only when the car really drives …
    moving_std_mps: float = 1.5         # … and its speed varies enough to compare
    check_every_s: int = 10


def _runs(values: np.ndarray) -> np.ndarray:
    """For each element: how many equal values in a row end here (1 = differs from the previous)."""
    same = np.concatenate([[False], values[1:] == values[:-1]])
    run = np.ones(len(values), dtype=int)
    for i in np.flatnonzero(same):
        run[i] = run[i - 1] + 1
    return run


def _moving_average(v: np.ndarray, n: int) -> np.ndarray:
    """Mean of the last n values (trailing, so it never looks ahead)."""
    if n <= 1:
        return v
    cs = np.concatenate([[0.0], np.cumsum(v)])
    idx = np.arange(1, len(v) + 1)
    start = np.maximum(idx - n, 0)
    return (cs[idx] - cs[start]) / (idx - start)


def _backward_diff(v: np.ndarray) -> np.ndarray:
    """Change since the previous second (np.gradient would peek at the next one)."""
    return np.diff(v, prepend=v[0])


def detect(day: pd.DataFrame, th: Thresholds | None = None) -> pd.DataFrame:
    """Run every rule on one car's reports (one car, one day, sorted by time).
    Returns one row per report: a column per rule, the value behind it, `alarm` and `reason`."""
    th = th or Thresholds()
    day = day.sort_values("t")
    t = day.t.to_numpy(float)
    x, y = (np.asarray(a) for a in to_xy(day.lat.to_numpy(), day.lon.to_numpy()))
    acc = day.accuracy_m.to_numpy(float)
    speed = day.speed_kmh.to_numpy(float)
    odo = day.odometer_m.to_numpy(float)
    n = len(t)
    out = {r: np.zeros(n, dtype=bool) for r in RULES}
    value = {r: np.zeros(n) for r in RULES}

    # hop: GPS step minus the distance the taximeter counted in the same time
    step = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    odo_step = np.diff(odo, prepend=odo[0])
    combined_acc = np.sqrt(acc ** 2 + np.concatenate([[acc[0]], acc[:-1]]) ** 2)
    margin = np.maximum(th.hop_margin_m, th.hop_accuracy_factor * combined_acc) + 10   # 10 m = taximeter step
    unexplained = step - odo_step
    out["hop"] = unexplained > margin
    value["hop"] = unexplained

    # frozen: exactly the same position many times in a row
    frozen_run = _runs(day.lat.to_numpy() * 1e7 + day.lon.to_numpy())
    out["frozen"] = frozen_run >= th.frozen_reports
    value["frozen"] = frozen_run

    # tool: same accuracy again and again, or "standing" while the taximeter runs
    same_acc = _runs(acc) >= th.same_accuracy_reports
    start = np.searchsorted(t, t - th.standing_window_s)
    max_speed = np.array([speed[s:i + 1].max() for s, i in zip(start, range(n))])
    standing = (max_speed <= th.standing_speed_kmh) & (odo - odo[start] >= th.standing_odometer_m)
    out["tool"] = same_acc | standing
    signals = {"unexplained_m": unexplained, "frozen_run": frozen_run.astype(float),
               "same_accuracy_run": _runs(acc).astype(float), "standing_while_driving": standing.astype(float)}

    # farther / longer / still: the last two minutes, GPS against the taximeter.
    # Raw positions with the phone's accuracy as margin (smoothing across a gap in the
    # reports would mix points hundreds of metres apart).
    start = np.searchsorted(t, t - th.window_s)
    covered = (t - t[start]) >= 0.8 * th.window_s
    driven = odo - odo[start]
    moved = np.hypot(x - x[start], y - y[start])
    slack = np.maximum(th.farther_margin_m, th.farther_share * driven) + 2 * (acc + acc[start])
    out["farther"] = covered & (moved > driven + slack)
    value["farther"] = moved - driven
    # Path length with a dead band: it only grows once the position has clearly left the
    # last counted point, so a standing car's jitter – or a multipath burst the phone
    # knows about – adds (almost) nothing
    cum = np.zeros(n)
    ax_, ay_ = x[0], y[0]
    for i in range(1, n):
        d = np.hypot(x[i] - ax_, y[i] - ay_)
        if d > max(15.0, 2.0 * acc[i]):
            cum[i] = cum[i - 1] + d
            ax_, ay_ = x[i], y[i]
        else:
            cum[i] = cum[i - 1]
    path = cum - cum[start]
    out["longer"] = covered & (driven >= 300) & (path > (1 + th.longer_share) * driven + th.longer_margin_m)
    value["longer"] = np.where(driven > 0, 100 * (path / np.maximum(driven, 1) - 1), 0)
    out["still"] = covered & (driven >= th.still_odometer_m) & (path < th.still_share * driven)
    signals.update({"driven_120": driven, "moved_minus_driven_120": moved - driven,
                    "path_minus_driven_120": path - driven})

    # lag / mismatch: compare speed profiles on a one-second grid
    grid = np.arange(np.ceil(t[0]), np.floor(t[-1]) + 1)
    if len(grid) > th.lag_window_s + th.lag_max_s + 2:
        # Only reports up to each second are used: interpolation between two reports
        # needs the later one, so the grid stops at the last report and values at a
        # second depend on the report at or before it (step-wise, not interpolated)
        last = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, n - 1)
        v_odo = _moving_average(_backward_diff(odo[last]), 15)
        v_gps = _moving_average(np.hypot(_backward_diff(x[last]), _backward_diff(y[last])), 15)
        # Gaps in the reports (garages, tunnels): no speed comparison across them
        has_report = np.zeros(len(grid), dtype=bool)
        has_report[np.clip(np.searchsorted(grid, t), 0, len(grid) - 1)] = True
        gap = pd.Series(~has_report).rolling(10, min_periods=1).sum().to_numpy() >= 10
        W, L = th.lag_window_s, th.lag_max_s
        odo_windows = sliding_window_view(v_odo, W)          # odo_windows[s] = v_odo[s : s + W]
        lags = np.arange(0, L + 1, 2)
        lag_flag = np.zeros(len(grid), dtype=bool)
        mis_flag = np.zeros(len(grid), dtype=bool)
        lag_val = np.zeros(len(grid))
        best_lag = np.full(len(grid), np.nan)
        corr_best = np.full(len(grid), np.nan)
        corr_zero = np.full(len(grid), np.nan)
        for end in range(W + L, len(grid), th.check_every_s):
            a = v_gps[end - W:end]
            if gap[end - W:end].any():
                continue
            ref = v_odo[end - W:end]
            if ref.mean() < th.moving_mps or ref.std() < th.moving_std_mps:
                continue
            b = odo_windows[end - W - lags]                  # taximeter speed, shifted back by each lag
            a_c = a - a.mean()
            b_c = b - b.mean(axis=1, keepdims=True)
            denom = np.sqrt((a_c ** 2).sum() * (b_c ** 2).sum(axis=1))
            corr = np.where(denom > 0, (b_c @ a_c) / np.maximum(denom, 1e-9), 0)
            best = int(np.argmax(corr))
            sl = slice(end, min(end + th.check_every_s, len(grid)))
            best_lag[sl], corr_best[sl], corr_zero[sl] = lags[best], corr[best], corr[0]
            if lags[best] >= th.lag_min_s and corr[best] >= th.lag_correlation and corr[best] - corr[0] >= th.lag_gain:
                lag_flag[sl], lag_val[sl] = True, lags[best]
            elif corr.max() < th.mismatch_correlation:
                mis_flag[sl] = True
        g = np.clip(np.searchsorted(grid, t, side="right") - 1, 0, len(grid) - 1)
        out["lag"], value["lag"], out["mismatch"] = lag_flag[g], lag_val[g], mis_flag[g]
        signals.update({"best_lag_s": best_lag[g], "corr_best": corr_best[g], "corr_zero": corr_zero[g]})
    else:
        signals.update({k: np.full(n, np.nan) for k in ("best_lag_s", "corr_best", "corr_zero")})

    res = pd.DataFrame({f"rule_{r}": out[r] for r in RULES}, index=day.index)
    for r in ("hop", "frozen", "farther", "longer", "lag"):
        res[f"value_{r}"] = value[r]
    for k, v in signals.items():
        res[f"sig_{k}"] = v
    res["alarm"] = np.any([out[r] for r in RULES], axis=0)
    res["reason"] = ""
    for r in reversed(RULES):                                # the first rule in RULES wins
        hit = out[r]
        vals = value[r][hit]
        res.loc[hit, "reason"] = [REASONS_SV[r].format(value=v) for v in vals]
    return res


def detect_all(df: pd.DataFrame, th: Thresholds | None = None) -> pd.DataFrame:
    """Run the detector on every car-day of a dataset; returns df with the rule columns added."""
    parts = [detect(day, th) for _, day in df.groupby(["car_id", "day"], sort=False)]
    return df.join(pd.concat(parts))


def thresholds_dict(th: Thresholds) -> dict:
    return {f.name: getattr(th, f.name) for f in fields(th)}
