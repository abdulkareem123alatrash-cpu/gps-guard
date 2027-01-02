"""
Live checking for a running system such as TaxiFlow.

Give it a car's recent reports (the last ten minutes or so) and it answers: does
the GPS look spoofed right now, and why? The rules of step 2 always run – they
need no training. If a trained model is available (models/detectors.pkl from
`python scripts/train_ml.py`), the Random Forest of step 3 runs as well, with the
threshold chosen for the combined detector.

Reports need: t (seconds), lat, lon, speed_kmh, accuracy_m and odometer_m (the
taximeter). Without the taximeter most checks have nothing to compare against,
so no verdict is given.
"""

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .features import features
from .rules import REASONS_SV, RULES, Thresholds, detect

REQUIRED = ["t", "lat", "lon", "speed_kmh", "accuracy_m", "odometer_m"]
MIN_HISTORY_S = 120          # less history than this: too early to judge
RECENT_S = 8                 # an alarm counts if it fires in the last few seconds


@dataclass
class Verdict:
    alarm: bool
    reason: str = ""
    source: str = ""                      # "regler" or "modell"
    score: float | None = None            # the model's probability, if it ran
    rules: list = field(default_factory=list)


class LiveDetector:
    def __init__(self, model_path: str | Path | None = None, thresholds: Thresholds | None = None):
        self.thresholds = thresholds or Thresholds()
        self.model = None
        if model_path and Path(model_path).exists():
            with open(model_path, "rb") as fh:
                self.model = pickle.load(fh)
            self.model.forest.n_jobs = 1                 # one car at a time: threads only cost time
            self.model.isolation.n_jobs = 1

    @property
    def has_model(self) -> bool:
        return self.model is not None

    def check(self, reports: pd.DataFrame) -> Verdict | None:
        """Judge the newest reports of one car. None = not enough data to judge."""
        if any(c not in reports.columns for c in REQUIRED):
            return None
        day = reports[REQUIRED].dropna().sort_values("t").drop_duplicates("t").reset_index(drop=True)
        if len(day) < 10 or day.t.iloc[-1] - day.t.iloc[0] < MIN_HISTORY_S:
            return None
        rules = detect(day, self.thresholds)
        recent = day.t.to_numpy() >= day.t.iloc[-1] - RECENT_S
        fired = [r for r in RULES if rules.loc[recent, f"rule_{r}"].any()]
        score = None
        if self.model is not None:
            feats = features(day, rules)
            X = feats.loc[recent, self.model.columns].to_numpy(np.float32)
            score = float(self.model.forest.predict_proba(X)[:, 1].mean()) if len(X) else None
        if fired:
            # Explain with the most telling rule that fired (RULES is in order of priority)
            first = fired[0]
            row = rules.loc[recent & rules[f"rule_{first}"].to_numpy()].iloc[-1]
            value = row.get(f"value_{first}", 0.0)
            reason = REASONS_SV[first].format(value=value if pd.notna(value) else 0.0)
            return Verdict(True, reason, "regler", score, fired)
        if score is not None and score >= self.model.combined_threshold:
            return Verdict(True, f"Modellen bedömer GPS-spåret som förfalskat ({100 * score:.0f} % säker)",
                           "modell", score, [])
        return Verdict(False, score=score)
