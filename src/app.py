"""Gamified ML: Streamlit app.   Run from the repo root:  streamlit run src/app.py"""
import sys
from pathlib import Path

# make `src` importable when launched as `streamlit run src/app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src import config
from src.data import load_data, rate_by_flag, rate_by_n_genres, rate_by_year
from src.features import ESRB_CHOICES, GameInput, Vocab, build_vocab
from src.predict import load_bundles, score_all

st.set_page_config(page_title="Gamified ML", page_icon="🎮", layout="wide")


@st.cache_resource
def get_models():
    return load_bundles()


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource
def get_vocab():
    return build_vocab(get_data())


try:
    bundles, data, vocab = get_models(), get_data(), get_vocab()
except Exception as e:
    st.error(str(e))
    st.stop()

st.title("🎮 Gamified ML")
st.caption("Can metadata alone predict whether a video game is highly rated (user rating ≥ 4.0 / 5)?")

tab_predict, tab_explore, tab_about = st.tabs(["Predict", "Explore", "How far to trust this"])

# ───────────────────────── Predict ─────────────────────────
with tab_predict:
    st.write("Describe a game using **pre-release information only**. Both saved models score it.")
    left, right = st.columns([1, 1], gap="large")

    with left:
        year = st.slider("Release year", config.MIN_YEAR, config.MAX_YEAR, 2010)
        genres = st.multiselect("Genres", vocab.genres, format_func=Vocab.label)
        platforms = st.multiselect("Platforms", vocab.platforms, format_func=Vocab.label)
        esrb = st.selectbox("ESRB rating", ESRB_CHOICES)
        c1, c2 = st.columns(2)
        has_website = c1.checkbox("Has an official website")
        has_ach = c2.checkbox("Has achievements")

        with st.expander("Studio size (advanced)"):
            st.caption(
                "The notebook measures studio size as the log of how many games a developer or "
                "publisher has made. Enter a count, or pick known studios (the logistic regression "
                "also uses these as individual features; picking some overrides the count)."
            )
            d1, d2 = st.columns(2)
            dev_games = d1.number_input("Developer: games made", 1, 5000, 3)
            pub_games = d2.number_input("Publisher: games made", 1, 5000, 3)
            devs = st.multiselect("Known developers", vocab.developers, format_func=Vocab.label)
            pubs = st.multiselect("Known publishers", vocab.publishers, format_func=Vocab.label)

    game = GameInput(
        release_year=year, genres=genres, platforms=platforms, esrb=esrb,
        has_website=has_website, has_achievements=has_ach,
        developers=devs, publishers=pubs,
        n_genres=max(len(genres), 1), n_platforms=max(len(platforms), 1),
        dev_games=int(dev_games), pub_games=int(pub_games),
    )

    with right:
        res = score_all(bundles, game, vocab)
        base = data["high_rated"].mean()
        for _, r in res.iterrows():
            st.metric(r["Model"], f"{r['Score']:.2f}", r["Verdict"], delta_color="off")
            st.progress(min(max(r["Score"], 0.0), 1.0))
        st.info(
            f"Scores are **not calibrated probabilities**. The models were trained with "
            f"`class_weight='balanced'`, so 0.5 is the decision line even though only "
            f"{base:.0%} of the training games are highly rated. Treat this as a rough lean, "
            f"not a forecast: on future games the models reach ≈0.70 ROC-AUC."
        )
        if year >= 2016:
            st.warning("Games from 2016 on are where the models are weakest (time-split test).")
        if not genres and not platforms:
            st.caption("Tip: pick at least one genre and platform for a more meaningful score.")

# ───────────────────────── Explore ─────────────────────────
with tab_explore:
    st.write(f"**{len(data):,} rated games** (≥ {config.MIN_RATINGS} ratings). "
             f"{data['high_rated'].mean():.0%} are highly rated.")
    a, b = st.columns(2)
    with a:
        st.subheader("Era dominates")
        st.line_chart(rate_by_year(data))
        st.caption("Largely survivorship bias: the old games still being rated are the remembered classics.")
    with b:
        st.subheader("More genre tags, lower rating")
        st.bar_chart(rate_by_n_genres(data))
        st.caption("5 = five or more genres.")
    c, d = st.columns(2)
    with c:
        st.subheader("By genre")
        st.bar_chart(rate_by_flag(data, "genre_", min_games=30, top=20), horizontal=True)
    with d:
        st.subheader("By platform")
        st.bar_chart(rate_by_flag(data, "plat_", min_games=30, top=20), horizontal=True)
    st.subheader("By ESRB rating")
    st.bar_chart(rate_by_flag(data, "esrb_", min_games=30, top=10), horizontal=True)

# ───────────────────────── About ─────────────────────────
with tab_about:
    st.subheader("Held-out results")
    st.dataframe(pd.DataFrame(config.RESULTS), hide_index=True)
    st.markdown(
        """
- **Random vs time split.** Predicting *future* games from *past* ones drops ROC-AUC from ≈0.83 to ≈0.70.
  This is distribution shift, and tuning doesn't fix it.
- **Metadata can't see quality.** The models miss indie standouts and over-rate retro classics
  that land just under 4.0.
- **Leakage is the trap.** Columns like `rating_top` and `added_status_*` push AUC to 0.94 but are
  consequences of the rating, so they are deliberately excluded.
- **Snapshot data (2019-2020).** Only games with ≥ 10 user ratings are modelled (~2% of the raw data).
  Associations, not causes.
        """
    )
    st.caption("Full write-up: reports/Gamified_ML_Project_Report.pdf")
