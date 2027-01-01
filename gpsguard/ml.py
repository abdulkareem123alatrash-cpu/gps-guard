"""
Machine learning detectors, trained and judged without leaking.

Three groups of cars, never mixed:
  cars 1–4   train the models
  cars 5–6   choose each model's alarm threshold
  cars 7–12  the final test (also used by the rules in step 2)

Models
  forest     Random Forest, supervised: learns from labelled attacks
  isolation  Isolation Forest, unsupervised: learns only what *normal* driving looks
             like and flags anything unusual – it never sees an attack in training
  combined   the rules of step 2 OR the forest

Fair comparison: every detector gets the same false-alarm budget. Its threshold is
the lowest one that keeps false alarms on cars 5–6 at or under BUDGET_PER_HOUR
(0.03 per hour, about what the rules produce) and under 0.5 % of normal time. A
detector can't look better just by raising more alarms.

A model's score is smoothed over the last three reports (only the past), so a
single odd report doesn't raise an alarm on its own.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score

from . import evaluate
from .rules import RULES

TRAIN_CARS = range(1, 5)
CALIBRATION_CARS = range(5, 7)
BUDGET_PER_HOUR = 0.03
SMOOTH_REPORTS = 3


def rows(df: pd.DataFrame, cars) -> np.ndarray:
    return df.car_id.isin(list(cars)).to_numpy()


def training_sample(df: pd.DataFrame, mask: np.ndarray, normal_share: float, seed: int) -> np.ndarray:
    """All attack reports in `mask`, plus a random share of the normal ones."""
    rng = np.random.default_rng(seed)
    attack = mask & (df.label != "normal").to_numpy()
    normal = mask & ~attack & (rng.random(len(df)) < normal_share)
    return attack | normal


def train_forest(X: np.ndarray, y: np.ndarray, seed: int = 0) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt",
                                   class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    return model.fit(X, y)


def train_isolation(X_normal: np.ndarray, seed: int = 0) -> IsolationForest:
    return IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=-1).fit(X_normal)


def smooth(score: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Mean of the last SMOOTH_REPORTS scores within each car-day (past only)."""
    s = pd.Series(score)
    return s.groupby(groups).transform(lambda v: v.rolling(SMOOTH_REPORTS, min_periods=1).mean()).to_numpy()


def car_day_groups(df: pd.DataFrame) -> np.ndarray:
    return (df.car_id.astype(int) * 1000 + df.day.astype(int)).to_numpy()


def with_alarm(df: pd.DataFrame, alarm: np.ndarray) -> pd.DataFrame:
    """A frame the step-2 scoring understands: the alarm, and no rule columns set."""
    out = df[["car_id", "day", "t", "label", "attack_id", "attack_strength", "naive_tool", "benign"]].copy()
    for r in RULES:
        out[f"rule_{r}"] = False
    out["alarm"] = alarm
    return out


MAX_NORMAL_ALARM_SHARE = 0.005      # and at most 0.5 % of normal time under alarm


def false_per_hour(df: pd.DataFrame, alarm: np.ndarray) -> float:
    return evaluate.score(with_alarm(df, alarm))["false_per_hour"]


def within_budget(df: pd.DataFrame, alarm: np.ndarray, budget: float) -> bool:
    s = evaluate.score(with_alarm(df, alarm))
    return s["false_per_hour"] <= budget and s["normal_alarm_share"] <= MAX_NORMAL_ALARM_SHARE


def calibrate(df: pd.DataFrame, score: np.ndarray, budget: float = BUDGET_PER_HOUR,
              also: np.ndarray | None = None) -> float:
    """Lowest threshold whose false alarms stay within the budget (per hour, and as a share
    of normal time). `also` = alarms raised anyway (the rules, for the combined detector).
    Candidates are actual score values from the top 10 %, so the answer is a real cut-off."""
    also = np.zeros(len(df), dtype=bool) if also is None else also
    top = np.unique(score[score >= np.quantile(score, 0.90)])
    candidates = top if len(top) <= 80 else np.unique(np.quantile(top, np.linspace(0, 1, 80)))
    lo, hi = 0, len(candidates) - 1
    if not within_budget(df, also | (score >= candidates[hi]), budget):
        return float(candidates[hi])                  # even the strictest is over budget
    while lo < hi:                                    # false alarms fall as the threshold rises
        mid = (lo + hi) // 2
        if within_budget(df, also | (score >= candidates[mid]), budget):
            hi = mid
        else:
            lo = mid + 1
    return float(candidates[lo])


@dataclass
class Detectors:
    columns: list
    forest: RandomForestClassifier
    isolation: IsolationForest
    forest_threshold: float
    isolation_threshold: float
    combined_threshold: float

    def scores(self, table: pd.DataFrame, groups: np.ndarray) -> dict:
        X = table[self.columns].to_numpy(np.float32)
        forest = smooth(self.forest.predict_proba(X)[:, 1], groups)
        isolation = smooth(-self.isolation.score_samples(X), groups)
        return {"forest": forest, "isolation": isolation}

    def alarms(self, table: pd.DataFrame, groups: np.ndarray) -> dict:
        s = self.scores(table, groups)
        rules = table.rules_alarm.to_numpy(bool)
        return {
            "rules": rules,
            "forest": s["forest"] >= self.forest_threshold,
            "isolation": s["isolation"] >= self.isolation_threshold,
            "combined": rules | (s["forest"] >= self.combined_threshold),
        }


def fit_all(df: pd.DataFrame, table: pd.DataFrame, columns: list, seed: int = 0, progress=print) -> Detectors:
    """Train on cars 1–4, choose thresholds on cars 5–6."""
    train = training_sample(df, rows(df, TRAIN_CARS), normal_share=0.15, seed=seed)
    X = table.loc[train, columns].to_numpy(np.float32)
    y = (df.label[train] != "normal").to_numpy()
    progress(f"  tränar Random Forest på {train.sum():,} rapporter ({y.sum():,} under attack)")
    forest = train_forest(X, y, seed)
    normal_train = rows(df, TRAIN_CARS) & (df.label == "normal").to_numpy()
    rng = np.random.default_rng(seed)
    pick = np.flatnonzero(normal_train)
    pick = rng.choice(pick, size=min(len(pick), 150_000), replace=False)
    progress(f"  tränar Isolation Forest på {len(pick):,} normala rapporter (ser aldrig en attack)")
    isolation = train_isolation(table.iloc[pick][columns].to_numpy(np.float32), seed)

    cal = rows(df, CALIBRATION_CARS)
    cal_df, cal_table = df[cal], table[cal]
    groups = car_day_groups(cal_df)
    tmp = Detectors(columns, forest, isolation, np.inf, np.inf, np.inf)
    s = tmp.scores(cal_table, groups)
    progress("  väljer trösklar på bil 5–6 för samma falsklarmsbudget")
    ft = calibrate(cal_df, s["forest"])
    it = calibrate(cal_df, s["isolation"])
    ct = calibrate(cal_df, s["forest"], also=cal_table.rules_alarm.to_numpy(bool))
    return Detectors(columns, forest, isolation, ft, it, ct)


def leakage_demo(df: pd.DataFrame, table: pd.DataFrame, columns: list, seed: int = 0) -> dict:
    """The same model judged two ways: a random split of reports (neighbouring reports from
    the same drive end up on both sides) vs a split by car. Report-level average precision."""
    rng = np.random.default_rng(seed)
    sample = training_sample(df, np.ones(len(df), dtype=bool), normal_share=0.15, seed=seed)
    idx = np.flatnonzero(sample)
    y_all = (df.label != "normal").to_numpy()
    X_all = table[columns].to_numpy(np.float32)
    # Random split
    train_mask = rng.random(len(idx)) < 0.7
    m = train_forest(X_all[idx[train_mask]], y_all[idx[train_mask]], seed)
    random_ap = average_precision_score(y_all[idx[~train_mask]], m.predict_proba(X_all[idx[~train_mask]])[:, 1])
    # Split by car: train on cars 1–6, test on cars 7–12
    tr = idx[df.car_id.to_numpy()[idx] <= 6]
    te = idx[df.car_id.to_numpy()[idx] >= 7]
    m = train_forest(X_all[tr], y_all[tr], seed)
    grouped_ap = average_precision_score(y_all[te], m.predict_proba(X_all[te])[:, 1])
    return {"random_split_ap": round(float(random_ap), 3), "split_by_car_ap": round(float(grouped_ap), 3)}
