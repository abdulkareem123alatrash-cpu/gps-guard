"""Evaluate the rule-based detector on the test cars (7–12), which no threshold has seen.

    python scripts/evaluate_rules.py            (about a minute)

Writes results/rules.json, results/rules_sweep.csv and the figures in docs/figures/.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from gpsguard.dataset import build, car_day, load, save  # noqa: E402
from gpsguard.evaluate import TEST_CARS, score, split, sweep  # noqa: E402
from gpsguard.plots import detection_by_kind, strength_curves  # noqa: E402
from gpsguard.roads import RoadNetwork  # noqa: E402
from gpsguard.rules import Thresholds, detect, detect_all, thresholds_dict  # noqa: E402

DATA = ROOT / "data" / "gps.csv.gz"
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"


def main() -> None:
    started = time.time()
    if not DATA.exists():
        print("Bygger datasetet först …")
        save(build(), DATA)
    df = load(DATA)
    th = Thresholds()

    # 1. The realistic mix of attacks in the dataset, test cars only
    test = detect_all(split(df, "test"), th)
    s = score(test)
    print(f"Testbilar: {s['hours']:.0f} timmar, {len(s['attacks'])} attacker")
    print(f"  upptäckta: {100 * s['caught_share']:.1f} %   falsklarm: {s['false_per_hour']:.3f} per timme {s['false_by_cause']}")
    print(s["per_kind"].round(2).to_string())

    # 2. False alarms on the same test car-days with no attacks at all
    net = RoadNetwork()
    days = int(df.day.max())
    clean = [car_day(car, day, 4.0, 2027, attack_share=0.0, net=net) for car in TEST_CARS for day in range(1, days + 1)]
    clean_scored = score(detect_all(pd.concat(clean, ignore_index=True), th))
    print(f"Rena körningar: {clean_scored['hours']:.0f} timmar, falsklarm {clean_scored['false_per_hour']:.3f} per timme "
          f"{clean_scored['false_by_cause']}")

    # 3. How weak an attack can we still catch?
    sw = sweep(clean, lambda d: detect(d, th), repeats=40)
    curve = sw.groupby(["kind", "strength", "naive_tool"]).caught.mean().unstack().round(3)
    print(curve.to_string())

    RESULTS.mkdir(exist_ok=True)
    sw.to_csv(RESULTS / "rules_sweep.csv", index=False)
    summary = {
        "thresholds": thresholds_dict(th),
        "test_hours": round(s["hours"], 1),
        "test_attacks": len(s["attacks"]),
        "caught_share": round(s["caught_share"], 4),
        "false_alarms_per_hour": round(s["false_per_hour"], 4),
        "false_alarms_by_cause": s["false_by_cause"],
        "clean_hours": round(clean_scored["hours"], 1),
        "clean_false_alarms_per_hour": round(clean_scored["false_per_hour"], 4),
        "clean_false_alarms": len(clean_scored["false_alarms"]),
        "median_delay_s": round(float(s["attacks"].delay_s.median()), 1),
        "per_kind": {k: {"attacks": int(r.attacks), "caught": round(float(r.caught), 3),
                         "median_delay_s": None if pd.isna(r.median_delay_s) else round(float(r.median_delay_s), 1)}
                     for k, r in s["per_kind"].iterrows()},
        "per_tool": {k: {("naive" if c else "careful"): (None if pd.isna(v) else round(float(v), 3)) for c, v in row.items()}
                     for k, row in s["per_tool"].iterrows()},
        "rules_in_caught_attacks": s["rule_caught"],
        "report_precision": round(s["report_precision"], 3),
        "report_recall": round(s["report_recall"], 3),
    }
    (RESULTS / "rules.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    detection_by_kind(s["per_tool"], FIGURES / "rules_detection.png",
                      f"Regeldetektorn på testbilarna: {100 * s['caught_share']:.0f} % av attackerna upptäcks")
    strength_curves(sw, FIGURES / "rules_strength.png", "Hur svag attack upptäcker reglerna?")
    print(f"Klart på {time.time() - started:.0f} s. Resultat i {RESULTS}, figurer i {FIGURES}")


if __name__ == "__main__":
    main()
