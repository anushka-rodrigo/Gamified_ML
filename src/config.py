"""Paths and constants shared by the app. No heavy imports here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "processed" / "model_data.csv"

LOGREG_PATH = MODEL_DIR / "logreg_final.joblib"
GRADBOOST_PATH = MODEL_DIR / "gradboost_final.joblib"

# Notebook constants (Decisions 1, 2, 5, 7), kept here for display only
HIGH_THRESHOLD = 4.0
MIN_RATINGS = 10
CUTOFF_YEAR = 2015
DECISION_THRESHOLD = 0.5   # default cut used for the "likely highly rated" verdict

MIN_YEAR, MAX_YEAR = 1980, 2020   # training data stops at 2020

# Reference results from the README (random vs time split). Static, from the notebook.
RESULTS = [
    {"Setup": "Random split", "Model": "Logistic Regression", "ROC-AUC": 0.816, "PR-AUC": 0.602},
    {"Setup": "Random split", "Model": "Gradient Boosting",   "ROC-AUC": 0.829, "PR-AUC": 0.607},
    {"Setup": "Time split (train ≤2015, test 2016-20)", "Model": "Logistic Regression", "ROC-AUC": 0.707, "PR-AUC": 0.407},
    {"Setup": "Time split (train ≤2015, test 2016-20)", "Model": "Gradient Boosting",   "ROC-AUC": 0.696, "PR-AUC": 0.386},
]
