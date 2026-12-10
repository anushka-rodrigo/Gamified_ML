"""Helpers that read the processed dataset for the Explore page."""
from __future__ import annotations

import pandas as pd

from .config import DATA_PATH


def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def rate_by_year(data: pd.DataFrame, min_games: int = 15) -> pd.Series:
    g = data.groupby("release_year")["high_rated"].agg(["mean", "size"])
    return (g[g["size"] >= min_games]["mean"] * 100).rename("% highly rated")


def rate_by_flag(data: pd.DataFrame, prefix: str, min_games: int = 30, top: int = 15) -> pd.Series:
    """% highly rated for each one-hot column starting with `prefix` (genre_, plat_, esrb_)."""
    rows = {}
    for c in data.columns:
        if c.startswith(prefix) and not c.endswith(("all_rare", "experience")):
            m = data[c] == 1
            if m.sum() >= min_games:
                rows[c[len(prefix):].replace("_", " ")] = data.loc[m, "high_rated"].mean() * 100
    return pd.Series(rows, name="% highly rated").sort_values(ascending=False).head(top)


def rate_by_n_genres(data: pd.DataFrame) -> pd.Series:
    g = data.groupby(data["n_genres"].clip(upper=5))["high_rated"].mean() * 100
    return g.rename("% highly rated")
