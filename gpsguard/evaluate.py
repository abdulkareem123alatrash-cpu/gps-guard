"""
Honest scoring of a detector.

Attacks are rare (under 4 % of reports), so "accuracy" would be meaningless: never
raising an alarm scores 96 %. What traffic control cares about instead:

  * Detection rate per attack: an attack counts as caught if any alarm goes off
    while it runs or within 60 s after it ends (window-based rules need a moment).
  * Delay: seconds from the attack's start to the first alarm.
  * False alarms per hour: alarm episodes (alarms less than 30 s apart merged into
    one) that have nothing to do with an attack. Anything up to 6 minutes after an
    attack still counts as caused by it – the speed check looks back that far
    (a 3-minute window, shifted by up to 2.5 minutes).
    Each false alarm is put down to its cause: multipath, an outage, or nothing.
  * The share of normal time under alarm – so a detector can't hide many false
    alarms in a few endless ones.

Scores are split by attack kind, by strength, and by tool (naive or careful).
Thresholds are set on the development cars (1–6); the numbers that matter are
on the test cars (7–12), which never influenced any threshold.
"""

import numpy as np
import pandas as pd

from .rules import RULES

DEV_CARS = range(1, 7)
TEST_CARS = range(7, 13)
CAUGHT_AFTER_S = 60
CAUSED_AFTER_S = 360          # the speed check looks back up to 3 min + 2.5 min lag + smoothing
MERGE_GAP_S = 30


def split(df: pd.DataFrame, part: str) -> pd.DataFrame:
    cars = DEV_CARS if part == "dev" else TEST_CARS
    return df[df.car_id.isin(cars)]


def attacks(df: pd.DataFrame) -> pd.DataFrame:
    """One row per attack: where, when, what and how strong."""
    hit = df[df.attack_id >= 0]
    return hit.groupby("attack_id").agg(
        car_id=("car_id", "first"), day=("day", "first"), kind=("label", "first"),
        start=("t", "min"), end=("t", "max"), strength=("attack_strength", "first"),
        naive_tool=("naive_tool", "first")).reset_index()


def episodes(df: pd.DataFrame) -> pd.DataFrame:
    """Alarm reports merged into episodes per car-day, with the rules that fired."""
    rows = []
    for (car, day), part in df[df.alarm].groupby(["car_id", "day"], sort=False):
        t = part.t.to_numpy()
        breaks = np.flatnonzero(np.diff(t) > MERGE_GAP_S)
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [len(t) - 1]])
        rule_cols = part[[f"rule_{r}" for r in RULES]].to_numpy()
        for s, e in zip(starts, ends):
            fired = [r for r, any_ in zip(RULES, rule_cols[s:e + 1].any(axis=0)) if any_]
            rows.append({"car_id": car, "day": day, "start": t[s], "end": t[e], "rules": fired})
    return pd.DataFrame(rows, columns=["car_id", "day", "start", "end", "rules"])


def score(df: pd.DataFrame) -> dict:
    """All the numbers for one set of car-days that already has detector columns."""
    att = attacks(df)
    eps = episodes(df)
    hours = df.groupby(["car_id", "day"]).t.agg(lambda s: s.max() - s.min()).sum() / 3600

    # Was each attack caught, and how fast?
    caught, delay, by_rules = [], [], []
    alarm_t = {key: part.t.to_numpy() for key, part in df[df.alarm].groupby(["car_id", "day"])}
    for a in att.itertuples():
        times = alarm_t.get((a.car_id, a.day), np.array([]))
        inside = times[(times >= a.start) & (times <= a.end + CAUGHT_AFTER_S)]
        caught.append(len(inside) > 0)
        delay.append(float(inside.min() - a.start) if len(inside) else np.nan)
        window = df[(df.car_id == a.car_id) & (df.day == a.day) & (df.t >= a.start) & (df.t <= a.end + CAUGHT_AFTER_S)]
        by_rules.append([r for r in RULES if window[f"rule_{r}"].any()])
    att["caught"], att["delay_s"], att["rules"] = caught, delay, by_rules

    # Which alarms have nothing to do with an attack? Alarm reports inside an attack's
    # window (10 s before to 6 min after) are set aside first; only the rest is merged
    # into false-alarm episodes. (Merging first would let one alarm that never stops
    # hide all its false alarms inside an episode that happens to touch an attack.)
    related = np.zeros(len(df), dtype=bool)
    keys = (df.car_id.to_numpy(), df.day.to_numpy(), df.t.to_numpy())
    for a in att.itertuples():
        related |= (keys[0] == a.car_id) & (keys[1] == a.day) & (keys[2] >= a.start - 10) & (keys[2] <= a.end + CAUSED_AFTER_S)
    alarm = df.alarm.to_numpy(bool)
    normal_alarm_share = float(alarm[~related].mean()) if (~related).any() else 0.0
    false_eps = []
    benign = df[df.benign != ""]
    for e in episodes(df[~related]).itertuples():
        near = benign[(benign.car_id == e.car_id) & (benign.day == e.day)
                      & (benign.t >= e.start - 30) & (benign.t <= e.end + 30)].benign
        cause = near.mode().iloc[0] if len(near) else "nothing"
        false_eps.append({"car_id": e.car_id, "day": e.day, "start": e.start, "end": e.end,
                          "rules": e.rules, "cause": cause})
    false_eps = pd.DataFrame(false_eps, columns=["car_id", "day", "start", "end", "rules", "cause"])

    per_kind = att.groupby("kind").agg(attacks=("caught", "size"), caught=("caught", "mean"),
                                       median_delay_s=("delay_s", "median"))
    per_tool = att.groupby(["kind", "naive_tool"]).caught.mean().unstack()
    rule_false = {r: int(sum(r in rs for rs in false_eps.rules)) for r in RULES}
    rule_caught = {r: int(sum(r in rs for rs in att.rules)) for r in RULES}

    # Report-level numbers as well, for comparison with machine learning later
    is_attack = df.label != "normal"
    tp = int((df.alarm & is_attack).sum())
    fp = int((df.alarm & ~is_attack).sum())
    fn = int((~df.alarm & is_attack).sum())

    return {
        "hours": float(hours), "attacks": att, "false_alarms": false_eps,
        "per_kind": per_kind, "per_tool": per_tool,
        "caught_share": float(att.caught.mean()) if len(att) else float("nan"),
        "false_per_hour": len(false_eps) / hours,
        "normal_alarm_share": normal_alarm_share,
        "false_by_cause": false_eps.cause.value_counts().to_dict(),
        "rule_false": rule_false, "rule_caught": rule_caught,
        "report_precision": tp / max(tp + fp, 1), "report_recall": tp / max(tp + fn, 1),
    }


def strength_curve(att: pd.DataFrame, kind: str, bins: int = 4) -> pd.DataFrame:
    """Detection rate in strength bins for one attack kind (equal-count bins)."""
    part = att[att.kind == kind].dropna(subset=["strength"])
    if len(part) < bins:
        return pd.DataFrame(columns=["low", "high", "attacks", "caught"])
    part = part.assign(bin=pd.qcut(part.strength, bins, duplicates="drop"))
    table = part.groupby("bin", observed=True).agg(attacks=("caught", "size"), caught=("caught", "mean"))
    table["low"] = [b.left for b in table.index]
    table["high"] = [b.right for b in table.index]
    return table.reset_index(drop=True)[["low", "high", "attacks", "caught"]]


# ---------- A controlled experiment: how weak an attack can we still catch? ----------

SWEEP = {
    "jump":       [100, 250, 500, 1000, 2500],
    "offset":     [20, 50, 100, 200, 400],
    "drift":      [0.1, 0.3, 0.6, 1.2, 2.5],
    "freeze":     [30, 60, 120, 240, 480],
    "inflate":    [5, 10, 20, 40, 60],
    "time_shift": [5, 10, 20, 45, 90],
}
SWEEP_WINDOW_S = {"jump": 45, "offset": 300, "drift": 300, "inflate": 300, "time_shift": 300}
HISTORY_S = 400            # the detector needs this much before an attack (the speed check looks back 5.5 min)


def sweep(clean_days: list[pd.DataFrame], detector, repeats: int = 40, seed: int = 99,
          kinds: dict | None = None) -> pd.DataFrame:
    """Insert each attack at each strength `repeats` times per tool into clean car-days,
    at random places where that attack makes sense, and record whether it was caught.
    Only a slice around each attack is run through the detector, to keep it fast."""
    from .attacks import SETTINGS, Attack, apply_attack

    rng = np.random.default_rng(seed)
    rows = []
    for kind, strengths in (kinds or SWEEP).items():
        phases = SETTINGS[kind][2]
        for strength in strengths:
            length = strength if kind == "freeze" else SWEEP_WINDOW_S[kind]
            for naive in (True, False):
                done = 0
                while done < repeats:
                    day = clean_days[rng.integers(len(clean_days))]
                    t = day.t.to_numpy()
                    ok = np.isin(day.phase.to_numpy(), phases)
                    candidates = np.flatnonzero(ok & (t > t[0] + HISTORY_S + 600))
                    if not len(candidates):
                        continue
                    start = float(t[candidates[rng.integers(len(candidates))]])
                    if not ok[(t >= start) & (t < start + length)].all():
                        continue                                  # the whole attack must fit in the phase
                    piece = day[(t >= start - HISTORY_S) & (t <= start + length + CAUGHT_AFTER_S)]
                    piece = piece.assign(label="normal", attack_id=-1, attack_strength=np.nan, naive_tool=False)
                    hit = apply_attack(piece.reset_index(drop=True), Attack(kind, start, start + length, strength, naive), rng, 1)
                    if not (hit.attack_id == 1).any():
                        continue
                    result = detector(hit)
                    # A detector returns its frame (with `alarm`) or several alarms by name
                    results = result if isinstance(result, dict) else {"rules": result.alarm.to_numpy()}
                    for name, alarm in results.items():
                        after = np.asarray(alarm, dtype=bool) & (hit.t.to_numpy() >= start)
                        caught = bool(after.any())
                        delay = float(hit.t.to_numpy()[after].min() - start) if caught else np.nan
                        rows.append({"detector": name, "kind": kind, "strength": strength, "naive_tool": naive,
                                     "caught": caught, "delay_s": delay})
                    done += 1
    return pd.DataFrame(rows)
