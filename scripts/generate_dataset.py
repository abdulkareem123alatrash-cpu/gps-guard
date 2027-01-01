"""Build the dataset: python scripts/generate_dataset.py [--cars 12] [--days 10] [--hours 4] [--seed 2027]"""

import argparse
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere, no install needed

from gpsguard.dataset import build, save, summary

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate taxi GPS data with spoofing attacks.")
    parser.add_argument("--cars", type=int, default=12)
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--hours", type=float, default=4.0, help="length of each shift")
    parser.add_argument("--seed", type=int, default=2027, help="same seed = same data")
    parser.add_argument("--attack-share", type=float, default=0.3, help="share of trips with an attack")
    parser.add_argument("--out", default=str(ROOT / "data" / "gps.csv.gz"))
    args = parser.parse_args()

    started = time.time()
    df = build(args.cars, args.days, args.hours, args.seed, args.attack_share,
               progress=lambda car, day: print(f"\r  bil {car}/{args.cars}, dag {day}/{args.days}", end="", flush=True))
    path = save(df, args.out)
    print(f"\n{len(df):,} rapporter från {args.cars * args.days} bil-dagar på {time.time() - started:.0f} s → {path}")
    print(summary(df).to_string())
    print("\nOfarliga störningar:", df.benign.replace("", "ingen").value_counts().to_dict())


if __name__ == "__main__":
    main()
