"""Train and judge the machine learning detectors (step 3).

    python scripts/train_ml.py          (about three minutes)

Cars 1–4 train, cars 5–6 choose thresholds, cars 7–12 test. Writes results/ml.json,
results/ml_sweep.csv, the figures in docs/figures/ and the trained models in
models/ (not in git: rebuilt by this script).
"""

import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from gpsguard import evaluate, ml  # noqa: E402
from gpsguard.dataset import build, car_day, load, save  # noqa: E402
from gpsguard.features import feature_columns, feature_table, features  # noqa: E402
from gpsguard.plots import detector_strength_curves, importance_chart  # noqa: E402
from gpsguard.roads import RoadNetwork  # noqa: E402
from gpsguard.rules import detect  # noqa: E402

DATA = ROOT / "data" / "gps.csv.gz"
RESULTS, FIGURES, MODELS = ROOT / "results", ROOT / "docs" / "figures", ROOT / "models"


def say(text: str) -> None:
    print(text, flush=True)


def main() -> None:
    started = time.time()
    if not DATA.exists():
        say("Bygger datasetet först …")
        save(build(), DATA)
    df = load(DATA)
    say("Räknar egenskaper för alla bil-dagar …")
    table = feature_table(df)
    cols = feature_columns(table)
    say(f"  {len(cols)} egenskaper per rapport")

    say("Läckage: samma modell bedömd på två sätt …")
    leak = ml.leakage_demo(df, table, cols)
    say(f"  slumpvis uppdelning: average precision {leak['random_split_ap']}   "
        f"uppdelning per bil: {leak['split_by_car_ap']}")

    det = ml.fit_all(df, table, cols, progress=say)

    # Test cars: the realistic mix of attacks
    test = df.car_id.isin(evaluate.TEST_CARS).to_numpy()
    alarms = det.alarms(table[test], ml.car_day_groups(df[test]))
    results = {}
    for name, alarm in alarms.items():
        s = evaluate.score(ml.with_alarm(df[test], alarm))
        tool = s["attacks"].groupby(["kind", "naive_tool"]).caught.mean().unstack()
        results[name] = {
            "caught_share": round(s["caught_share"], 4),
            "false_alarms_per_hour": round(s["false_per_hour"], 4),
            "false_alarms_by_cause": s["false_by_cause"],
            "median_delay_s": round(float(s["attacks"].delay_s.median()), 1),
            "careful_tool": {k: round(float(v), 3) for k, v in tool[False].items()},
            "naive_tool": {k: round(float(v), 3) for k, v in tool[True].items()},
        }
        say(f"{name:10s} upptäckta {100 * s['caught_share']:.1f} %   falsklarm {s['false_per_hour']:.3f}/h")

    # The same test car-days with no attacks: false alarms only
    net = RoadNetwork()
    days = int(df.day.max())
    clean = [car_day(car, day, 4.0, 2027, attack_share=0.0, net=net) for car in evaluate.TEST_CARS for day in range(1, days + 1)]
    clean_df = pd.concat(clean, ignore_index=True).assign(label="normal", attack_id=-1, attack_strength=np.nan, naive_tool=False)
    clean_table = feature_table(clean_df)
    for name, alarm in det.alarms(clean_table, ml.car_day_groups(clean_df)).items():
        results[name]["clean_false_alarms_per_hour"] = round(evaluate.score(ml.with_alarm(clean_df, alarm))["false_per_hour"], 4)

    # How weak an attack can each detector catch?
    say("Styrkeexperiment (alla detektorer på samma attacker) …")

    def all_detectors(piece: pd.DataFrame) -> dict:
        rules = detect(piece)
        feats = features(piece, rules)
        feats["rules_alarm"] = rules.alarm.to_numpy()
        return det.alarms(feats, np.zeros(len(piece), dtype=int))

    sw = evaluate.sweep(clean, all_detectors, repeats=40)

    # Which features matter? Permutation importance on the calibration cars
    say("Vilka egenskaper betyder mest …")
    cal = df.car_id.isin(ml.CALIBRATION_CARS).to_numpy()
    sample = ml.training_sample(df, cal, normal_share=0.05, seed=1)
    X = table.loc[sample, cols].to_numpy(np.float32)
    y = (df.label[sample] != "normal").to_numpy()
    imp = permutation_importance(det.forest, X, y, scoring="average_precision", n_repeats=3, random_state=0, n_jobs=-1)
    importance = pd.Series(imp.importances_mean, index=cols)

    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    sw.to_csv(RESULTS / "ml_sweep.csv", index=False)
    with open(MODELS / "detectors.pkl", "wb") as fh:
        pickle.dump(det, fh)
    summary = {
        "split": {"train_cars": "1-4", "threshold_cars": "5-6", "test_cars": "7-12"},
        "false_alarm_budget_per_hour": ml.BUDGET_PER_HOUR,
        "thresholds": {"forest": det.forest_threshold, "isolation": det.isolation_threshold,
                       "combined_forest": det.combined_threshold},
        "features": len(cols),
        "leakage": leak,
        "test": results,
        "top_features": {k: round(float(v), 4) for k, v in importance.sort_values(ascending=False).head(15).items()},
    }
    (RESULTS / "ml.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    curve = sw[~sw.naive_tool].groupby(["kind", "strength", "detector"]).caught.mean().unstack().round(2)
    say(curve.to_string())
    detector_strength_curves(sw, FIGURES / "ml_strength.png", "Regler mot maskininlärning: hur svaga attacker fångas?")
    importance_chart(importance, FIGURES / "ml_importance.png", "Random Forest: de egenskaper som betyder mest")
    say(f"Klart på {time.time() - started:.0f} s.")


if __name__ == "__main__":
    main()
