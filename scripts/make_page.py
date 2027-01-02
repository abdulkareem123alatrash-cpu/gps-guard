"""
Build the results page, docs/index.html (served by GitHub Pages).

    python scripts/make_page.py

Needs results/ml_sweep.csv (from train_ml.py) and data/gps.csv.gz (from
generate_dataset.py). The page's hero replays one real zigzag attack from the
test cars: car 11, day 3, with the careful tool. The text on the page quotes the
numbers in results/; if you rerun the experiments, check that they still match.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gpsguard import dataset, rules
from gpsguard.geo import to_xy

ROOT = Path(__file__).resolve().parent.parent
HERO_CAR, HERO_DAY, HERO_KIND = 11, 3, "inflate"


def hero(data: pd.DataFrame) -> dict:
    day = data[(data.car_id == HERO_CAR) & (data.day == HERO_DAY)].reset_index(drop=True)
    attacks = day[(day.label == HERO_KIND) & (~day.naive_tool)]
    first = attacks.attack_id.iloc[0]
    attack = day[day.attack_id == first]
    t0, t1 = attack.t.min(), attack.t.max()
    found = rules.detect(day, rules.Thresholds())
    alarmed = found[found.alarm.to_numpy() & (day.t >= t0).to_numpy() & (day.t <= t1 + 360).to_numpy()]
    alarm_i = alarmed.index[0]
    # Close in on the first minutes of the attack, so the zigzag can be seen
    window = day[(day.t >= t0 - 30) & (day.t <= day.t[alarm_i] + 40)]
    x, y = to_xy(window.lat.to_numpy(), window.lon.to_numpy())
    tx, ty = to_xy(window.true_lat.to_numpy(), window.true_lon.to_numpy())
    x0, y0 = tx.min(), ty.min()
    points = [{"t": round(t - t0, 1), "x": round(a - x0, 1), "y": round(b - y0, 1),
               "tx": round(c - x0, 1), "ty": round(e - y0, 1), "o": round(o, 1)}
              for t, a, b, c, e, o in zip(window.t, x, y, tx, ty, window.odometer_m)]
    return {"points": points, "alarm_t": round(day.t[alarm_i] - t0, 1), "reason": found.reason[alarm_i]}


def sweep(results: pd.DataFrame) -> dict:
    careful = results[(~results.naive_tool) & results.detector.isin(["rules", "combined", "isolation"])]
    out = {}
    for kind, part in careful.groupby("kind"):
        table = part.groupby(["detector", "strength"]).caught.mean().round(3).unstack(0)
        out[kind] = {"strength": [float(s) for s in table.index],
                     **{d: table[d].tolist() for d in table.columns}}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=ROOT / "data" / "gps.csv.gz")
    parser.add_argument("--out", default=ROOT / "docs" / "index.html")
    args = parser.parse_args()
    template = (ROOT / "scripts" / "page_template.html").read_text(encoding="utf-8")
    page = (template
            .replace("__HERO__", json.dumps(hero(dataset.load(args.data)), ensure_ascii=False))
            .replace("__SWEEP__", json.dumps(sweep(pd.read_csv(ROOT / "results" / "ml_sweep.csv")))))
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
