"""Step 2: every rule fires on the attack it is meant for, and stays quiet on normal driving."""

import numpy as np
import pandas as pd
import pytest

from gpsguard.evaluate import episodes, score, strength_curve
from gpsguard.geo import to_latlon
from gpsguard.rules import RULES, detect


def make_day(seconds=900, interval=2.0, moving=True, seed=1, noise=3.0):
    """A synthetic drive on a straight road: speed varies between 8 and 20 m/s (so speed
    profiles can be compared), reports every `interval` s, a consistent taximeter."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, interval) + 0.0
    speed = (14 + 6 * np.sin(2 * np.pi * t / 70) + 2 * np.sin(2 * np.pi * t / 23)) if moving else np.zeros_like(t)
    dist = np.concatenate([[0.0], np.cumsum(speed[1:] * np.diff(t))])
    x = dist + rng.normal(0, noise, len(t))
    y = rng.normal(0, noise, len(t))
    lat, lon = to_latlon(x, y)
    return pd.DataFrame({
        "car_id": 1, "day": 1, "t": t, "lat": lat, "lon": lon,
        "speed_kmh": speed * 3.6, "accuracy_m": np.round(rng.normal(5, 1, len(t)).clip(3, 9), 1),
        "odometer_m": np.floor(dist / 10) * 10, "true_x": dist,
    })


def set_xy(day, mask, x, y):
    day = day.copy()
    lat, lon = to_latlon(x, y)
    day.loc[mask, "lat"], day.loc[mask, "lon"] = lat, lon
    return day


def xy(day):
    from gpsguard.geo import to_xy
    x, y = to_xy(day.lat.to_numpy(), day.lon.to_numpy())
    return np.asarray(x), np.asarray(y)


def fired(result, mask=None):
    part = result if mask is None else result[mask]
    return {r for r in RULES if part[f"rule_{r}"].any()}


# ---------- Quiet on normal driving ----------

def test_normal_driving_raises_no_alarm():
    assert fired(detect(make_day())) == set()


def test_a_standing_car_with_gps_jitter_raises_no_alarm():
    assert fired(detect(make_day(moving=False, noise=4))) == set()


def test_a_gap_in_the_reports_while_driving_is_not_an_alarm():
    """Regression test: smoothing across a garage/tunnel gap once looked like a jump."""
    day = make_day(interval=4)
    day = day[(day.t < 300) | (day.t > 330)].reset_index(drop=True)
    assert fired(detect(day)) == set()


# ---------- Each rule on its own attack ----------

def test_hop_catches_a_teleport():
    day = make_day()
    x, y = xy(day)
    w = (day.t >= 400) & (day.t < 420)
    day = set_xy(day, w, x[w] + 300, y[w])
    result = detect(day)
    assert result.rule_hop[w].any() and result.value_hop.max() > 250


def test_frozen_catches_an_exactly_repeated_position():
    day = make_day()
    w = (day.t >= 400) & (day.t < 430)
    day.loc[w, "lat"] = day.lat[w].iloc[0]
    day.loc[w, "lon"] = day.lon[w].iloc[0]
    assert "frozen" in fired(detect(day), w)


def test_tool_catches_the_same_accuracy_again_and_again():
    day = make_day()
    w = (day.t >= 400) & (day.t < 440)
    day.loc[w, "accuracy_m"] = 5.0
    assert "tool" in fired(detect(day), w)


def test_tool_catches_standing_still_while_the_taximeter_runs():
    day = make_day()
    w = (day.t >= 400) & (day.t < 460)
    day.loc[w, "speed_kmh"] = 0.0
    assert "tool" in fired(detect(day), w)


def test_farther_catches_a_drift_while_the_car_waits():
    day = make_day(moving=False)
    x, y = xy(day)
    w = (day.t >= 300) & (day.t < 600)
    elapsed = day.t[w] - 300
    day = set_xy(day, w, x[w] + 1.0 * elapsed, y[w])          # "drives" away at 1 m/s while parked
    assert "farther" in fired(detect(day), w)


def test_farther_catches_a_drift_ahead_of_the_car():
    day = make_day()
    x, y = xy(day)
    w = (day.t >= 300) & (day.t < 600)
    day = set_xy(day, w, x[w] + 2.0 * (day.t[w] - 300), y[w])   # runs ahead of where the car is
    assert "farther" in fired(detect(day), w)


def test_a_slow_sideways_drift_while_driving_straight_is_a_known_blind_spot():
    """Straight-line distance hardly changes when the drift is sideways: 2 m/s across a
    14 m/s drive adds under 1 %. Documented, not hidden – the machine learning step has to do better."""
    day = make_day()
    x, y = xy(day)
    w = (day.t >= 300) & (day.t < 600)
    day = set_xy(day, w, x[w], y[w] + 2.0 * (day.t[w] - 300))
    assert "farther" not in fired(detect(day), w)


def test_longer_catches_a_zigzag_that_inflates_the_distance():
    day = make_day()
    x, y = xy(day)
    w = (day.t >= 300) & (day.t < 600)
    day = set_xy(day, w, x[w], y[w] + 80 * np.sin(2 * np.pi * (day.t[w] - 300) / 30))
    result = detect(day)
    assert "longer" in fired(result, w) and result.value_longer[w].max() > 25


def test_still_catches_gps_that_stops_while_the_car_drives():
    day = make_day()
    x, y = xy(day)
    w = (day.t >= 300) & (day.t < 500)
    rng = np.random.default_rng(3)
    x0 = x[w][0]
    day = set_xy(day, w, x0 + rng.normal(0, 2, w.sum()), rng.normal(0, 2, w.sum()))
    assert "still" in fired(detect(day), w)


def test_lag_catches_a_time_shift_and_measures_it():
    day = make_day(seconds=1200)
    t = day.t.to_numpy()
    w = (day.t >= 500) & (day.t < 900)
    shifted = np.interp(t[w] - 40, t, day.true_x.to_numpy())
    day = set_xy(day, w, shifted, np.zeros(w.sum()))
    result = detect(day)
    assert "lag" in fired(result, w)
    assert result.value_lag[w & result.rule_lag].median() == pytest.approx(40, abs=6)


def test_mismatch_or_distance_rules_catch_a_replay_of_another_drive():
    day = make_day(seconds=1200)
    other = make_day(seconds=1200, seed=9)
    t = day.t.to_numpy()
    w = (day.t >= 500) & (day.t < 900)
    # Another drive's speed profile (shifted in phase), placed where this car is
    fake = np.interp(t[w] * 1.7 % 1100, other.t, other.true_x) - np.interp(500 * 1.7 % 1100, other.t, other.true_x)
    day = set_xy(day, w, day.true_x[w].iloc[0] + fake, np.zeros(w.sum()))
    assert fired(detect(day), w) & {"mismatch", "farther", "still", "longer", "hop"}


def test_the_reason_is_written_for_traffic_control():
    day = make_day()
    x, y = xy(day)
    w = (day.t >= 400) & (day.t < 420)
    day = set_xy(day, w, x[w] + 1500, y[w])
    reasons = detect(day).reason
    assert reasons.str.contains("GPS hoppade").any() and reasons.str.contains(r"\d+ m").any()


# ---------- Scoring ----------

def scored_toy():
    """Two attacks (one caught, one missed) and one false alarm, on one car-day."""
    t = np.arange(0, 3000, 2.0)
    df = pd.DataFrame({"car_id": 1, "day": 1, "t": t, "label": "normal", "attack_id": -1,
                       "attack_strength": np.nan, "naive_tool": False, "benign": ""})
    for r in RULES:
        df[f"rule_{r}"] = False
    df.loc[(t >= 500) & (t < 700), ["label", "attack_id", "attack_strength"]] = ["offset", 1, 100.0]
    df.loc[(t >= 1500) & (t < 1600), ["label", "attack_id", "attack_strength"]] = ["drift", 2, 0.2]
    df.loc[(t >= 540) & (t < 560), "rule_farther"] = True       # caught, 40 s after the start
    df.loc[(t >= 2500) & (t < 2520), "rule_longer"] = True      # nothing going on: a false alarm
    df.loc[(t >= 2510) & (t < 2530), "benign"] = "multipath"
    df["alarm"] = df[[f"rule_{r}" for r in RULES]].any(axis=1)
    return df


def test_alarms_merge_into_episodes():
    eps = episodes(scored_toy())
    assert len(eps) == 2 and eps.iloc[0].rules == ["farther"]


def test_score_counts_caught_attacks_delay_and_false_alarms_with_cause():
    s = score(scored_toy())
    att = s["attacks"].set_index("kind")
    assert att.loc["offset", "caught"] and not att.loc["drift", "caught"]
    assert att.loc["offset", "delay_s"] == pytest.approx(40)
    assert s["caught_share"] == 0.5
    assert len(s["false_alarms"]) == 1 and s["false_by_cause"] == {"multipath": 1}
    assert s["false_per_hour"] == pytest.approx(1 / (2998 / 3600))


def test_strength_curve_bins_attacks():
    att = pd.DataFrame({"kind": "drift", "strength": np.linspace(0.1, 3, 20), "caught": [False] * 10 + [True] * 10})
    curve = strength_curve(att, "drift", bins=4)
    assert len(curve) == 4 and curve.caught.iloc[0] == 0 and curve.caught.iloc[-1] == 1
