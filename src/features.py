"""Turn a handful of user inputs into the exact feature row the models expect.

Mirrors the notebook's "Clean and Build Dataset" stage, but works on a single
hypothetical game and never needs the 76 MB raw CSV. The vocabulary (which genres,
platforms, developers and publishers have their own column) is read from the
processed dataset's column names, so it can't drift from what the models saw.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ESRB_CHOICES = ["Missing", "Everyone", "Everyone 10+", "Teen", "Mature", "Adults Only"]
_ESRB_COL = {
    "Missing": "esrb_Missing", "Everyone": "esrb_Everyone", "Everyone 10+": "esrb_Everyone_10",
    "Teen": "esrb_Teen", "Mature": "esrb_Mature", "Adults Only": "esrb_Adults_Only",
}

# Same cleaning rule the notebook applied to column names
def clean_name(s: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]+", "_", s).strip("_")


@dataclass
class Vocab:
    """Which one-hot columns exist, derived from the processed dataset's columns."""
    genres: list[str] = field(default_factory=list)       # column suffixes, e.g. 'Action'
    platforms: list[str] = field(default_factory=list)
    developers: list[str] = field(default_factory=list)
    publishers: list[str] = field(default_factory=list)
    dev_experience: dict[str, float] = field(default_factory=dict)   # suffix -> log1p(games)
    pub_experience: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def label(suffix: str) -> str:
        return suffix.replace("_", " ")


def _suffixes(columns, prefix: str, skip: tuple[str, ...]) -> list[str]:
    return [c[len(prefix):] for c in columns
            if c.startswith(prefix) and c[len(prefix):] not in skip]


def build_vocab(data: pd.DataFrame) -> Vocab:
    cols = list(data.columns)
    v = Vocab(
        genres=_suffixes(cols, "genre_", ("all_rare",)),
        platforms=_suffixes(cols, "plat_", ("all_rare",)),
        developers=_suffixes(cols, "dev_", ("all_rare", "experience")),
        publishers=_suffixes(cols, "pub_", ("all_rare", "experience")),
    )
    # A studio's experience = log1p(its game count in the full dataset). In the processed data
    # a game's value is the MAX over its studios, so the MIN over games listing a studio is the
    # best available estimate (exact whenever that studio is the biggest on some game).
    for kind, names, exp_col, out in (("dev", v.developers, "dev_experience", v.dev_experience),
                                      ("pub", v.publishers, "pub_experience", v.pub_experience)):
        for n in names:
            m = data[f"{kind}_{n}"] == 1
            if m.any():
                out[n] = float(data.loc[m, exp_col].min())
    return v


@dataclass
class GameInput:
    release_year: int
    genres: list[str] = field(default_factory=list)       # vocab suffixes (may include unlisted ones)
    platforms: list[str] = field(default_factory=list)
    esrb: str = "Missing"
    has_website: bool = False
    has_achievements: bool = False
    developers: list[str] = field(default_factory=list)   # known studios (only matter for the LR model)
    publishers: list[str] = field(default_factory=list)
    n_genres: int | None = None         # real count; defaults to len(genres)
    n_platforms: int | None = None
    dev_games: int = 1                  # number of games the developer has made
    pub_games: int = 1


def build_row(g: GameInput, features: list[str], vocab: Vocab) -> pd.DataFrame:
    """One-row DataFrame with exactly `features` in order. Unknown columns stay 0."""
    row = dict.fromkeys(features, 0)

    def put(col, val):
        if col in row:          # the lean GB model has no dev_/pub_ one-hots; skip silently
            row[col] = val

    put("release_year", int(g.release_year))
    put("n_genres", g.n_genres if g.n_genres is not None else len(g.genres))
    put("n_platforms", g.n_platforms if g.n_platforms is not None else len(g.platforms))
    put("has_website", int(g.has_website))
    put("has_achievements", int(g.has_achievements))
    put(_ESRB_COL[g.esrb], 1)

    for prefix, chosen, known in (("genre", g.genres, vocab.genres), ("plat", g.platforms, vocab.platforms),
                                  ("dev", g.developers, vocab.developers), ("pub", g.publishers, vocab.publishers)):
        hits = [c for c in chosen if c in known]
        for c in hits:
            put(f"{prefix}_{c}", 1)
        put(f"{prefix}_all_rare", int(len(hits) == 0))   # notebook: 1 when no value made the cut

    # Studio experience: from known studios when picked, otherwise from the entered game count
    dev_exp = max((vocab.dev_experience.get(d, 0.0) for d in g.developers), default=None)
    pub_exp = max((vocab.pub_experience.get(p, 0.0) for p in g.publishers), default=None)
    put("dev_experience", dev_exp if dev_exp is not None else math.log1p(max(g.dev_games, 0)))
    put("pub_experience", pub_exp if pub_exp is not None else math.log1p(max(g.pub_games, 0)))

    return pd.DataFrame([row], columns=features)
