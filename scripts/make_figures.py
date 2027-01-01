"""Draw the figures in docs/figures/ from one simulated car-day."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # run from anywhere, no install needed

from gpsguard.dataset import car_day
from gpsguard.plots import attack_gallery, noise_figure, shift_map

OUT = Path(__file__).resolve().parent.parent / "docs" / "figures"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clean = car_day(car_id=3, day=2, hours=4, seed=2027, attack_share=0.0)
    shift_map(clean, OUT / "shift.png")
    noise_figure(clean, OUT / "noise.png")
    attack_gallery(clean, OUT / "attacks.png")
    print(f"Figures saved in {OUT}")


if __name__ == "__main__":
    main()
