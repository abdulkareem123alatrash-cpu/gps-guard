"""Step 4: the live detector that TaxiFlow calls."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from gpsguard import ml
from gpsguard.features import feature_columns, features
from gpsguard.geo import to_latlon, to_xy
from gpsguard.live import LiveDetector


def drive(seconds=600, interval=2.0, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, interval) + 0.0
    speed = 14 + 6 * np.sin(2 * np.pi * t / 70)
    dist = np.concatenate([[0.0], np.cumsum(speed[1:] * np.diff(t))])
    lat, lon = to_latlon(dist + rng.normal(0, 3, len(t)), rng.normal(0, 3, len(t)))
    return pd.DataFrame({"t": t, "lat": lat, "lon": lon, "speed_kmh": speed * 3.6,
                         "accuracy_m": np.round(rng.normal(5, 1, len(t)).clip(3, 9), 1),
                         "odometer_m": np.floor(dist / 10) * 10})


def teleport_at_the_end(reports, metres=1500):
    out = reports.copy()
    last = out.t > out.t.max() - 6
    x, y = to_xy(out.lat[last].to_numpy(), out.lon[last].to_numpy())
    out.loc[last, "lat"], out.loc[last, "lon"] = to_latlon(np.asarray(x) + metres, np.asarray(y))
    return out


def test_normal_driving_is_judged_clean():
    verdict = LiveDetector().check(drive())
    assert verdict is not None and not verdict.alarm


def test_a_teleport_is_caught_at_once_with_a_reason():
    verdict = LiveDetector().check(teleport_at_the_end(drive()))
    assert verdict.alarm and verdict.source == "regler" and "hop" in verdict.rules
    assert "GPS hoppade" in verdict.reason


def test_too_little_history_or_no_taximeter_gives_no_verdict():
    assert LiveDetector().check(drive(seconds=60)) is None
    assert LiveDetector().check(drive().drop(columns="odometer_m")) is None
    assert LiveDetector().check(drive().assign(odometer_m=np.nan)) is None


def test_a_missing_model_file_means_rules_only(tmp_path):
    detector = LiveDetector(tmp_path / "nothing.pkl")
    assert not detector.has_model and detector.check(drive()) is not None


def test_with_a_model_the_score_is_reported_and_can_raise_an_alarm(tmp_path):
    reports = drive()
    table = features(reports)
    table["rules_alarm"] = False
    cols = feature_columns(table)
    X = table[cols].to_numpy(np.float32)
    y = np.zeros(len(X), dtype=int)
    y[::2] = 1                                           # a nonsense model: all we test is the plumbing
    model = ml.Detectors(cols, RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y),
                         IsolationForest(n_estimators=5, random_state=0).fit(X), 0.5, 0.5, 0.0)
    path = tmp_path / "model.pkl"
    import pickle
    path.write_bytes(pickle.dumps(model))
    detector = LiveDetector(path)
    verdict = detector.check(reports)
    assert detector.has_model and verdict.score is not None
    assert verdict.alarm and verdict.source == "modell"      # threshold 0: the model always alarms
