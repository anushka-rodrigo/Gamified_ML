"""Load the saved models and score a game."""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import pandas as pd

from .config import DECISION_THRESHOLD, GRADBOOST_PATH, LOGREG_PATH
from .features import GameInput, Vocab, build_row


@dataclass
class Bundle:
    name: str
    model: object
    features: list[str]


def load_bundles() -> dict[str, Bundle]:
    """Each .joblib is {'model': fitted estimator, 'features': ordered column list}."""
    out = {}
    for name, path in (("Logistic Regression", LOGREG_PATH), ("Gradient Boosting", GRADBOOST_PATH)):
        try:
            d = joblib.load(path)
        except Exception as e:   # almost always a scikit-learn version mismatch
            raise RuntimeError(
                f"Could not load {path.name}: {e}\n"
                "The models were saved with scikit-learn 1.5.1. Install requirements.txt "
                "or re-run the notebook's save cell with your current version."
            ) from e
        out[name] = Bundle(name, d["model"], list(d["features"]))
    return out


def score(bundle: Bundle, game: GameInput, vocab: Vocab) -> float:
    """Model score in [0, 1]. Trained with class_weight='balanced', so it is NOT a calibrated
    probability: ~0.5 is the decision line, and it runs higher than the 26% base rate."""
    X = build_row(game, bundle.features, vocab)
    return float(bundle.model.predict_proba(X)[0, 1])


def verdict(s: float, threshold: float = DECISION_THRESHOLD) -> str:
    return "Likely highly rated (≥ 4.0)" if s >= threshold else "Likely not highly rated"


def score_all(bundles: dict[str, Bundle], game: GameInput, vocab: Vocab) -> pd.DataFrame:
    rows = []
    for n, b in bundles.items():
        s = score(b, game, vocab)
        rows.append({"Model": n, "Score": s, "Verdict": verdict(s)})
    return pd.DataFrame(rows)
