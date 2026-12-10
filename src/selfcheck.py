"""Sanity check: rebuild each game's feature row from user-style inputs and compare it with
the row the notebook saved in model_data.csv. Run from the repo root:  python -m src.selfcheck"""
import numpy as np

from .data import load_data
from .features import GameInput, build_row, build_vocab
from .predict import load_bundles


def row_to_input(r, vocab) -> GameInput:
    esrb_map = {"esrb_Missing": "Missing", "esrb_Everyone": "Everyone", "esrb_Everyone_10": "Everyone 10+",
                "esrb_Teen": "Teen", "esrb_Mature": "Mature", "esrb_Adults_Only": "Adults Only"}
    esrb = next(v for k, v in esrb_map.items() if r[k] == 1)
    pick = lambda prefix, names: [n for n in names if r[f"{prefix}_{n}"] == 1]
    return GameInput(
        release_year=int(r["release_year"]),
        genres=pick("genre", vocab.genres), platforms=pick("plat", vocab.platforms), esrb=esrb,
        has_website=bool(r["has_website"]), has_achievements=bool(r["has_achievements"]),
        developers=pick("dev", vocab.developers), publishers=pick("pub", vocab.publishers),
        n_genres=int(r["n_genres"]), n_platforms=int(r["n_platforms"]),
        dev_games=int(round(np.expm1(r["dev_experience"]))), pub_games=int(round(np.expm1(r["pub_experience"]))),
    )


def main(n: int = 500):
    data, bundles = load_data(), load_bundles()
    vocab = build_vocab(data)
    sample = data.sample(n, random_state=0)
    for name, b in bundles.items():
        bad = 0
        for _, r in sample.iterrows():
            built = build_row(row_to_input(r, vocab), b.features, vocab).iloc[0]
            truth = r[b.features]
            # experience may differ slightly when a game's biggest studio isn't in the vocab; compare the rest exactly
            cols = [c for c in b.features if not c.endswith("_experience")]
            bad += int(not np.array_equal(built[cols].astype(float).values, truth[cols].astype(float).values))
        print(f"{name}: {n - bad}/{n} rows rebuilt exactly (excluding *_experience)")
        assert bad == 0, "feature builder drifted from the notebook"
    print("OK")


if __name__ == "__main__":
    main()
