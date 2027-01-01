"""Step 1: the simulator must drive, measure and attack the way its documentation says."""

import numpy as np
import pandas as pd
import pytest

from gpsguard import geo
from gpsguard.attacks import ATTACKS, SETTINGS, Attack, apply_attack, attack_stream
from gpsguard.dataset import build, car_day, load, save, summary
from gpsguard.gps import report
from gpsguard.roads import NODES, SPEED_LIMIT_KMH, RoadNetwork
from gpsguard.trips import ACCEL, BRAKE, drive, simulate_shift


@pytest.fixture(scope="module")
def net():
    return RoadNetwork()


@pytest.fixture(scope="module")
def clean():
    """One car-day without attacks (shared by many tests: it takes a moment to build)."""
    return car_day(car_id=1, day=1, hours=4, seed=11, attack_share=0.0)


# ---------- Geometry and roads ----------

@pytest.mark.parametrize("node, max_error", [("BI", 0.0005), ("ML", 0.0005), ("HA", 0.003)])
def test_the_flat_map_is_accurate_to_a_fraction_of_a_percent(node, max_error):
    lat, lon = NODES[node][1], NODES[node][2]
    x, y = geo.to_xy(lat, lon)
    flat = np.hypot(x, y)
    true = geo.haversine_m(*geo.ORIGIN, lat, lon)
    assert abs(flat - true) / true < max_error


def test_map_coordinates_round_trip():
    lat, lon = geo.to_latlon(*geo.to_xy(62.45, 17.33))
    assert lat == pytest.approx(62.45) and lon == pytest.approx(17.33)


def test_every_place_can_be_reached(net):
    for node in NODES:
        assert net.route("T", node) or node == "T"


def test_a_route_is_longer_than_the_straight_line_and_ends_at_the_address(net):
    path = net.path("T", "BI", end_offset=(200.0, -100.0))
    bx, by = net.xy["BI"]
    straight = np.hypot(bx, by)
    assert path.length_m > straight
    assert path.x[-1] == pytest.approx(bx + 200) and path.y[-1] == pytest.approx(by - 100)


# ---------- Driving ----------

@pytest.mark.parametrize("a, b", [("T", "BI"), ("C", "ML"), ("MU", "AV"), ("S1", "SJ")])
def test_driving_keeps_to_speed_limits_and_comfortable_acceleration(net, a, b):
    path = net.path(a, b)
    d = drive(path, np.random.default_rng(1), habit=1.1)
    assert d.speed.max() * 3.6 <= max(SPEED_LIMIT_KMH.values()) * 1.1 + 0.1
    acc = np.diff(d.speed)
    assert acc.max() <= ACCEL + 1e-6 and acc.min() >= -BRAKE - 1e-6
    assert d.distance[-1] == pytest.approx(path.length_m)
    assert d.speed[0] == 0 and d.speed[-1] <= 2.5          # starts still, ends braking


def test_red_lights_make_cars_stop_on_the_way(net):
    path = net.path("S1", "BI")
    stops = []
    for seed in range(5):
        d = drive(path, np.random.default_rng(seed))
        inside = d.speed[20:-20]
        stops.append(np.sum(inside < 0.2))
    assert max(stops) > 5


def test_a_shift_is_continuous_and_the_odometer_only_grows(net):
    df = simulate_shift(1, 1, 2, seed=5, net=net)
    assert (np.diff(df.t) == 1).all()
    assert (np.diff(df.odo_true_m) >= 0).all()
    assert df.t.iloc[-1] >= 2 * 3600
    assert {"idle", "approach", "pickup", "customer"} <= set(df.phase)


# ---------- What the phone reports ----------

def test_normal_gps_error_is_a_few_metres(clean):
    quiet = clean[clean.benign == ""]
    err = geo.haversine_m(quiet.lat, quiet.lon, quiet.true_lat, quiet.true_lon)
    assert 2 < np.median(err) < 8 and np.quantile(err, 0.99) < 25


def test_multipath_only_happens_in_the_centre_and_is_large(clean):
    mp = clean[clean.benign == "multipath"]
    assert len(mp) > 0
    x, y = geo.to_xy(mp.true_lat, mp.true_lon)
    assert np.hypot(x, y).max() < 1000
    err = geo.haversine_m(mp.lat, mp.lon, mp.true_lat, mp.true_lon)
    assert err.max() > 15


def test_outages_leave_gaps_of_at_least_half_a_minute(net):
    gaps = []
    for seed in range(4):
        truth = simulate_shift(2, 1, 4, seed=seed, net=net)
        rep = report(truth, seed=seed, interval_s=2.0)
        gaps.append(np.diff(rep.t).max())
    assert max(gaps) >= 30


def test_reports_come_at_the_phone_interval_and_some_are_lost(net):
    truth = simulate_shift(3, 1, 2, seed=9, net=net)
    rep = report(truth, seed=9, interval_s=2.0)
    typical = np.median(np.diff(rep.t))
    assert typical == pytest.approx(2.0, abs=0.35)
    expected = (truth.t.iloc[-1] - truth.t.iloc[0]) / 2.0
    assert 0.85 * expected < len(rep) < 0.99 * expected


def test_the_taximeter_counts_the_true_distance_within_calibration(net):
    truth = simulate_shift(4, 1, 2, seed=3, net=net)
    rep = report(truth, seed=3)
    assert (np.diff(rep.odometer_m) >= 0).all()
    assert rep.odometer_m.iloc[-1] == pytest.approx(truth.odo_true_m.iloc[-1], rel=0.04)
    assert (rep.odometer_m % 10 == 0).all()


# ---------- Attacks ----------

def moving_window(df: pd.DataFrame, seconds: float = 240):
    """A stretch of a customer trip late enough in the shift that there is something to replay."""
    seg = df[(df.phase == "customer") & (df.t > 3600)]
    long_trips = [tid for tid, g in seg.groupby("trip_id") if g.t.max() - g.t.min() > seconds * 1.5]
    trip = seg[seg.trip_id == long_trips[0]]
    start = trip.t.iloc[len(trip) // 4]
    return float(start), float(start + seconds)


def attacked(clean, kind, strength, naive=False, seconds=240):
    start, end = moving_window(clean, seconds)
    base = clean.assign(label="normal", attack_id=-1, attack_strength=np.nan, naive_tool=False)
    out = apply_attack(base, Attack(kind, start, end, strength, naive), np.random.default_rng(3), 7)
    window = (base.t >= start) & (base.t < end)
    return base, out, window


def moved_m(a, b):
    """Distance between the positions in two equally long sets of reports, row by row."""
    return pd.Series(geo.haversine_m(a.lat.to_numpy(), a.lon.to_numpy(), b.lat.to_numpy(), b.lon.to_numpy()))


@pytest.mark.parametrize("kind, strength", [("jump", 2000), ("offset", 150), ("drift", 1.5), ("replay", 0),
                                            ("freeze", 120), ("inflate", 40), ("time_shift", 45)])
def test_an_attack_changes_only_its_window_and_is_labelled(clean, kind, strength):
    base, out, window = attacked(clean, kind, strength)
    assert (out.loc[window, "label"] == kind).all()
    assert (out.loc[~window, "label"] == "normal").all()
    pd.testing.assert_frame_equal(out.loc[~window, ["lat", "lon", "speed_kmh"]], base.loc[~window, ["lat", "lon", "speed_kmh"]])
    assert (out.odometer_m == base.odometer_m).all()              # the taximeter is never spoofed
    assert moved_m(out[window], base[window]).max() > 5


def test_jump_and_offset_move_the_car_by_their_strength(clean):
    for kind, strength in (("jump", 2000), ("offset", 150)):
        base, out, window = attacked(clean, kind, strength)
        assert np.median(moved_m(out[window], base[window])) == pytest.approx(strength, rel=0.02)


def test_drift_grows_steadily(clean):
    base, out, window = attacked(clean, "drift", 1.5, seconds=300)
    d = moved_m(out[window], base[window]).to_numpy()
    assert d[-1] > 300 and d[0] < 10
    assert np.corrcoef(np.arange(len(d)), d)[0, 1] > 0.99


def test_freeze_stops_the_position(clean):
    base, out, window = attacked(clean, "freeze", 120, naive=True)
    assert out.loc[window, ["lat", "lon"]].nunique().max() == 1
    assert (out.loc[window, "speed_kmh"] == 0).all()


def test_time_shift_reports_where_the_car_was_earlier(clean):
    base, out, window = attacked(clean, "time_shift", 45)
    t = base.t.to_numpy()
    inside = np.flatnonzero(window.to_numpy())
    middle = inside[(t[inside] > t[inside[0]] + 60) & (t[inside] < t[inside[-1]] - 60)]   # past the easing in/out
    for i in middle[::10]:
        earlier = np.argmin(np.abs(t - (t[i] - 45)))
        assert moved_m(out.iloc[[i]], base.iloc[[earlier]]).iloc[0] < 60


def test_inflate_makes_the_gps_distance_longer(clean):
    base, out, window = attacked(clean, "inflate", 40, seconds=300)

    def length(df):
        x, y = geo.to_xy(df.lat.to_numpy(), df.lon.to_numpy())
        return np.hypot(np.diff(x), np.diff(y)).sum()
    assert length(out[window]) > 1.1 * length(base[window])


def test_a_careful_tool_eases_in_instead_of_jumping(clean):
    base, out, window = attacked(clean, "offset", 300, naive=False)
    moved = moved_m(out[window], base[window]).to_numpy()
    assert moved[0] < 30 and moved.max() > 280               # starts near the truth, reaches the full offset
    _, naive, window = attacked(clean, "offset", 300, naive=True)
    assert moved_m(naive[window], base[window]).iloc[0] > 280  # the naive tool jumps at once


def test_the_naive_tool_leaves_a_fingerprint_the_careful_one_does_not(clean):
    _, naive, window = attacked(clean, "offset", 150, naive=True)
    assert (naive.loc[window, "speed_kmh"] == 0).all() and naive.loc[window, "accuracy_m"].nunique() == 1
    _, careful, window = attacked(clean, "offset", 150, naive=False)
    assert careful.loc[window, "speed_kmh"].max() > 20 and careful.loc[window, "accuracy_m"].nunique() > 5


def test_planned_attacks_have_strengths_in_range_and_never_overlap(clean):
    df = attack_stream(clean, seed=4, share=0.9)
    attacks = df[df.attack_id >= 0].groupby("attack_id")
    assert attacks.ngroups >= 4
    spans = sorted((g.t.min(), g.t.max()) for _, g in attacks)
    assert all(a_end < b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))
    for _, g in attacks:
        kind = g.label.iloc[0]
        lo, hi = SETTINGS[kind][0]
        if kind != "replay":
            assert lo - 1e-6 <= g.attack_strength.iloc[0] <= hi + 1e-6


# ---------- The dataset ----------

def test_the_same_seed_gives_the_same_data():
    a = build(cars=2, days=1, hours=1, seed=5)
    b = build(cars=2, days=1, hours=1, seed=5)
    pd.testing.assert_frame_equal(a, b)
    assert not build(cars=2, days=1, hours=1, seed=6).equals(a)


def test_summary_and_file_round_trip(tmp_path):
    df = build(cars=3, days=2, hours=2, seed=8, attack_share=0.6)
    table = summary(df)
    assert table.loc["normal", "reports"] + table.drop(index="normal").reports.sum() == len(df)
    assert set(table.index) - {"normal"} <= set(ATTACKS)
    back = load(save(df, tmp_path / "gps.csv.gz"))
    pd.testing.assert_frame_equal(back[["lat", "lon", "label", "naive_tool"]], df[["lat", "lon", "label", "naive_tool"]])
