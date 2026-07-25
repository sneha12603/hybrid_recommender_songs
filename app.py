"""
Spotify Hybrid Recommender — Streamlit app.

Loads the single artifacts file produced by `transformed_filtered.ipynb`
(hybrid_recommender_artifacts.joblib) and serves song recommendations.

For songs WITH listening-history data, uses the real hybrid score
(content + collaborative). For songs with NO listening-history data
(never played, or filtered out earlier), falls back to a content-only
recommendation over the full catalog — same behaviour as the reference
repo's app.py, which is why a song like "Whenever, Wherever" can still
show up even though it has no interaction data.

Folder layout expected:
    app.py
    requirements.txt
    hybrid_recommender_artifacts.joblib

To get that file: run transformed_filtered.ipynb in Colab, it downloads
hybrid_recommender_artifacts.joblib — put it right next to this app.py
before deploying.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

ARTIFACTS_PATH = Path(__file__).parent / "hybrid_recommender_artifacts.joblib"


# ---------------------------------------------------------------------------
# Hybrid recommender (songs with listening-history data)
# ---------------------------------------------------------------------------
class HybridRecommenderSystem:
    def __init__(self, number_of_recommendations: int, weight_content_based: float):
        self.number_of_recommendations = number_of_recommendations
        self.weight_content_based = weight_content_based
        self.weight_collaborative = 1 - weight_content_based

    def __calculate_content_based_similarities(self, song_name, artist_name, songs_data, transformed_matrix):
        song_row = songs_data.loc[(songs_data["name"] == song_name) & (songs_data["artist"] == artist_name)]
        song_index = song_row.index[0]
        input_vector = transformed_matrix[song_index].reshape(1, -1)
        return cosine_similarity(input_vector, transformed_matrix)

    def __calculate_collaborative_filtering_similarities(self, song_name, artist_name, track_ids, songs_data, interaction_matrix):
        song_row = songs_data.loc[(songs_data["name"] == song_name) & (songs_data["artist"] == artist_name)]
        input_track_id = song_row["track_id"].values.item()
        ind = np.where(track_ids == input_track_id)[0].item()
        input_array = interaction_matrix[ind]
        return cosine_similarity(input_array, interaction_matrix)

    def __normalize_similarities(self, similarity_scores):
        minimum = np.min(similarity_scores)
        maximum = np.max(similarity_scores)
        return (similarity_scores - minimum) / (maximum - minimum)

    def __weighted_combination(self, content_based_scores, collaborative_filtering_scores):
        return (self.weight_content_based * content_based_scores) + (self.weight_collaborative * collaborative_filtering_scores)

    def give_recommendations(self, song_name, artist_name, songs_data, track_ids, transformed_matrix, interaction_matrix):
        content_based_similarities = self.__calculate_content_based_similarities(
            song_name=song_name, artist_name=artist_name,
            songs_data=songs_data, transformed_matrix=transformed_matrix)

        collaborative_filtering_similarities = self.__calculate_collaborative_filtering_similarities(
            song_name=song_name, artist_name=artist_name,
            track_ids=track_ids, songs_data=songs_data, interaction_matrix=interaction_matrix)

        normalized_content_based_similarities = self.__normalize_similarities(content_based_similarities)
        normalized_collaborative_filtering_similarities = self.__normalize_similarities(collaborative_filtering_similarities)

        weighted_scores = self.__weighted_combination(
            content_based_scores=normalized_content_based_similarities,
            collaborative_filtering_scores=normalized_collaborative_filtering_similarities)

        recommendation_indices = np.argsort(weighted_scores.ravel())[-self.number_of_recommendations - 1:][::-1]
        recommendation_track_ids = track_ids[recommendation_indices]
        top_scores = np.sort(weighted_scores.ravel())[-self.number_of_recommendations - 1:][::-1]

        scores_df = pd.DataFrame({"track_id": recommendation_track_ids.tolist(), "score": top_scores})

        top_k_songs = (
            songs_data
            .loc[songs_data["track_id"].isin(recommendation_track_ids)]
            .merge(scores_df, on="track_id")
            .sort_values(by="score", ascending=False)
            .reset_index(drop=True)
        )
        return top_k_songs


# ---------------------------------------------------------------------------
# Content-only fallback (songs with no listening-history data)
# ---------------------------------------------------------------------------
def content_based_recommendations(song_name, artist_name, songs_data, transformed_matrix, k=10):
    song_row = songs_data.loc[(songs_data["name"] == song_name) & (songs_data["artist"] == artist_name)]
    song_index = song_row.index[0]
    input_vector = transformed_matrix[song_index].reshape(1, -1)
    similarity_scores = cosine_similarity(input_vector, transformed_matrix)

    top_indices = np.argsort(similarity_scores.ravel())[-k - 1:][::-1]
    top_scores = np.sort(similarity_scores.ravel())[-k - 1:][::-1]

    top_k_songs = (
        songs_data.iloc[top_indices]
        .assign(similarity_score=top_scores)
        .sort_values(by="similarity_score", ascending=False)
        .reset_index(drop=True)
    )
    return top_k_songs


# ---------------------------------------------------------------------------
# Load artifacts (cached so it only happens once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    artifacts = joblib.load(ARTIFACTS_PATH)
    return (
        artifacts["songs_data_aligned"],
        artifacts["track_ids"],
        artifacts["transformed_matrix"],
        artifacts["interaction_matrix"],
        artifacts["songs_data_full"],
        artifacts["transformed_matrix_full"],
    )


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Spotify Hybrid Recommender", page_icon="🎧", layout="centered")
st.title("🎧 Spotify Hybrid Recommender")
st.caption("Content-based + collaborative filtering, blended with an adjustable weight.")

if not ARTIFACTS_PATH.exists():
    st.error(
        "No `hybrid_recommender_artifacts.joblib` found next to app.py. Run "
        "`transformed_filtered.ipynb`, download that file, and place it here."
    )
    st.stop()

(
    songs_data_aligned,
    track_ids,
    transformed_matrix,
    interaction_matrix,
    songs_data_full,
    transformed_matrix_full,
) = load_artifacts()

# Build a friendly "Song — Artist" label for the dropdown, mapped back to the
# lowercase (name, artist) pair the recommender expects internally.
# Uses the FULL catalog so songs with no listening data are still searchable.
songs_data_full = songs_data_full.copy()
songs_data_full["display_label"] = (
    songs_data_full["name"].str.title() + " — " + songs_data_full["artist"].str.title()
)
label_to_pair = dict(zip(songs_data_full["display_label"], zip(songs_data_full["name"], songs_data_full["artist"])))

# quick lookup: which (name, artist) pairs have listening-history data (hybrid-eligible)?
hybrid_eligible_pairs = set(zip(songs_data_aligned["name"], songs_data_aligned["artist"]))

selected_label = st.selectbox(
    "Pick a song you like",
    options=sorted(label_to_pair.keys()),
    index=None,
    placeholder="Start typing a song name...",
)

col1, col2 = st.columns(2)
with col1:
    num_recs = st.slider("Number of recommendations", min_value=3, max_value=20, value=10)
with col2:
    weight_content = st.slider(
        "Content-based ↔ Collaborative weight", min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="0 = pure listening-behavior similarity, 1 = pure audio-feature similarity. "
             "Only applies when the song has listening-history data.",
    )

if st.button("Get recommendations", type="primary", disabled=selected_label is None):
    song_name, artist_name = label_to_pair[selected_label]
    is_hybrid_eligible = (song_name, artist_name) in hybrid_eligible_pairs

    with st.spinner("Finding songs..."):
        if is_hybrid_eligible:
            hybrid = HybridRecommenderSystem(number_of_recommendations=num_recs, weight_content_based=weight_content)
            recommendations = hybrid.give_recommendations(
                song_name=song_name,
                artist_name=artist_name,
                songs_data=songs_data_aligned,
                track_ids=track_ids,
                transformed_matrix=transformed_matrix,
                interaction_matrix=interaction_matrix,
            )
        else:
            recommendations = content_based_recommendations(
                song_name=song_name,
                artist_name=artist_name,
                songs_data=songs_data_full,
                transformed_matrix=transformed_matrix_full,
                k=num_recs,
            )

    st.subheader(f"Because you like *{selected_label}*")
    if not is_hybrid_eligible:
        st.info(
            "This song doesn't have enough listening-history data yet, so these are "
            "content-based recommendations (based on audio features and tags only)."
        )

    for _, row in recommendations.iterrows():
        with st.container(border=True):
            st.markdown(f"**{row['name'].title()}** — {row['artist'].title()}")
            preview_url = row.get("spotify_preview_url")
            if isinstance(preview_url, str) and preview_url:
                st.audio(preview_url)
            else:
                st.caption("No preview available")
