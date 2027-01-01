"""Step 3: features use only the past, see what they should, and models are judged fairly."""

import numpy as np
import pandas as pd
import pytest

from gpsguard import ml
from gpsguard.features import feature_columns, features
from gpsguard.geo import to_latlon
from gpsguard.rules import RULES


def make_day(seconds=900, interval=2.0, seed=1, noise=3.0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, interval) + 0.0
    speed = 14 + 6 * np.sin(2 * np.pi * t / 70) + 2 * np.sin(2 * np.pi * t / 23)
    dist = np.concatenate([[0.0], np.cumsum(speed[1:] * np.diff(t))])
    lat, lon = to_latlon(dist + rng.normal(0, noise, len(t)), rng.normal(0, noise, len(t)))
    return pd.DataFrame({"car_id": 1, "day": 1, "t": t, "lat": lat, "lon": lon, "speed_kmh": speed * 3.6,
                         "accuracy_m": np.round(rng.normal(5, 1, len(t)).clip(3, 9), 1),
                         "odometer_m": np.floor(dist / 10) * 10, "true_x": dist})


def test_features_are_finite_numbers_for_every_report():
    f = features(make_day())
    assert len(f) == 450 and np.isfinite(f.to_numpy()).all()
    assert len(feature_columns(f)) > 50


def test_features_use_only_the_past():
    """Changing what happens later must not change any feature of earlier reports –
    otherwise the detector could not run live."""
    day = make_day()
    later = day.copy()
    late = later.t > 600
    later.loc[late, "lat"] += 0.01                 # something dramatic after t = 600
    later.loc[late, "speed_kmh"] = 0.0
    a, b = features(day), features(later)
    early = day.t <= 600
    pd.testing.assert_frame_equal(a[early], b[early])


def test_zigzag_widens_the_sideways_spread():
    day = make_day()
    zig = day.copy()
    w = (day.t >= 300) & (day.t < 600)
    lat, lon = to_latlon(day.true_x[w], 40 * np.sin(2 * np.pi * (day.t[w] - 300) / 30))
    zig.loc[w, "lat"], zig.loc[w, "lon"] = lat, lon
    inside = w & (day.t > 340)
    assert features(zig).sideways_spread_30[inside].median() > 3 * features(day).sideways_spread_30[inside].median()


def test_reported_speed_against_the_taximeter_sees_a_time_shift():
    day = make_day()
    late = day.copy()
    t = day.t.to_numpy()
    w = (day.t >= 300) & (day.t < 600)
    late.loc[w, "speed_kmh"] = np.interp(t[w] - 8, t, day.speed_kmh)     # the phone's speed, 8 s old
    gap_normal = np.abs(features(day).reported_minus_odo_speed_30[w]).mean()
    gap_late = np.abs(features(late).reported_minus_odo_speed_30[w]).mean()
    assert gap_late > 2 * gap_normal


def test_smoothing_is_per_car_day_and_uses_only_the_past():
    score = np.array([0, 0, 9, 0, 0, 0, 9, 9, 9], dtype=float)
    groups = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2])
    s = ml.smooth(score, groups)
    assert s[2] == pytest.approx(3.0) and s[1] == 0            # the spike does not leak backwards
    assert s[5] == 0                                           # a new car-day starts fresh
    assert s[8] == pytest.approx(9.0)


def toy_frame():
    t = np.arange(0, 7200, 2.0)
    df = pd.DataFrame({"car_id": 5, "day": 1, "t": t, "label": "normal", "attack_id": -1,
                       "attack_strength": np.nan, "naive_tool": False, "benign": ""})
    df.loc[(t >= 1000) & (t < 1300), ["label", "attack_id"]] = ["offset", 1]
    score = np.zeros(len(t))
    score[(t >= 1050) & (t < 1100)] = 0.9                       # the attack
    score[(t >= 3000) & (t < 3010)] = 0.6                       # a false alarm at a lower score
    score[(t >= 5000) & (t < 5010)] = 0.4                       # and another, lower still
    return df, score


def test_calibration_picks_the_lowest_threshold_within_the_budget():
    df, score = toy_frame()
    loose = ml.calibrate(df, score, budget=1.1)                 # 1.1 false alarms per hour allowed: both fit (2 in 2 h)
    strict = ml.calibrate(df, score, budget=0.4)                # 0.4 per hour: none of them may fire
    assert loose <= 0.4 and 0.6 < strict <= 0.9
    assert ml.false_per_hour(df, score >= strict) == 0


def test_the_training_sample_keeps_every_attack_and_thins_normal_driving():
    df, _ = toy_frame()
    sample = ml.training_sample(df, np.ones(len(df), dtype=bool), normal_share=0.1, seed=0)
    attacks = (df.label != "normal").to_numpy()
    assert sample[attacks].all()
    assert 0.05 < sample[~attacks].mean() < 0.15


def test_alarm_frames_have_what_the_scoring_needs():
    df, score = toy_frame()
    frame = ml.with_alarm(df, score > 0.5)
    assert {"alarm", *[f"rule_{r}" for r in RULES]} <= set(frame.columns)


def test_an_alarm_that_never_stops_cannot_hide_its_false_alarms():
    df, score = toy_frame()
    always = np.ones(len(df), dtype=bool)
    from gpsguard import evaluate
    s = evaluate.score(ml.with_alarm(df, always))
    assert s["normal_alarm_share"] > 0.99 and s["false_per_hour"] > 0
    assert not ml.within_budget(df, always, budget=100)
