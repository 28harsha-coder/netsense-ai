"""Classical ML models.

- Supervised: RandomForest classifier -> predicts *which* attack type (needs labels).
- Unsupervised: IsolationForest -> flags *anything unusual*, trained on normal
  traffic only. Useful in a real lab where labelled attacks are rare.
"""

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.pipeline import Pipeline

from .config import RANDOM_SEED
from .features import build_preprocessor


def build_classifier() -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",  # attacks are rare -> weight them up
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )),
    ])


def build_isolation_forest(contamination: float = 0.02) -> Pipeline:
    return Pipeline([
        ("prep", build_preprocessor()),
        ("iso", IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=RANDOM_SEED,
        )),
    ])
