# 🎧 Spotify Hybrid Recommender

A hybrid music recommendation system that blends **content-based filtering** (audio features, tags, artist) with **collaborative filtering** (real listening behavior), combined into a single weighted score. Built end-to-end in Google Colab and deployed as an interactive Streamlit app.

**🔗 Live demo:** [sneha12603-hybrid-recommender-songs-app-hwhndu.streamlit.app](https://sneha12603-hybrid-recommender-songs-app-hwhndu.streamlit.app)

---

## How it works

Two recommendation signals are combined:

- **Content-based similarity** — cosine similarity over audio features (danceability, energy, tempo, loudness, etc.), one-hot encoded categorical fields (artist, key, time signature), TF-IDF encoded tags, and frequency-encoded release year.
- **Collaborative filtering similarity** — cosine similarity over a track × user play-count matrix built from real listening history.

Both similarity scores are min-max normalized, then combined:

```
hybrid_score = w * content_score + (1 - w) * collaborative_score
```

`w` is adjustable in the app, so recommendations can lean more toward "sounds like this" or "listened to alongside this."

**Fallback for cold-start songs:** collaborative filtering only works for songs with existing listening history. For songs with no interaction data, the app automatically falls back to pure content-based recommendations over the full song catalog, so every song in the dataset is still searchable.

## Project structure

| File | Purpose |
|---|---|
| `EDA_Spotify_Dataset.ipynb` | Exploratory analysis of the song and listening-history data |
| `content_filtering.ipynb` | Prototyping the content-based feature pipeline |
| `collaborative_filtering.ipynb` | Prototyping the track × user interaction matrix |
| `transformed_filtered.ipynb` | Builds and aligns the final content + collaborative matrices, saves them as one artifacts file |
| `hybrid_recommender.ipynb` | Loads the artifacts, defines the hybrid recommender class, demo recommendations |
| `app.py` | Streamlit app serving the recommender |
| `requirements.txt` | Python dependencies |
| `hybrid_recommender_artifacts.joblib` | Saved model artifacts (song data, matrices, transformer) the app loads at runtime |

## Tech stack

Python · pandas · scikit-learn · category_encoders · Dask (for large-scale interaction data) · scipy (sparse matrices) · Streamlit

## Dataset

[Million Song Dataset — Spotify + Last.fm](https://www.kaggle.com/datasets/undefinenull/million-song-dataset-spotify-lastfm) (Kaggle), combining Spotify audio features with Last.fm listening history.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Make sure `hybrid_recommender_artifacts.joblib` is in the same folder as `app.py` — generate it by running `transformed_filtered.ipynb` in Colab.

## Acknowledgements

Architecture inspired by [Himanshu-1703/spotify-hybrid-recommender-system](https://github.com/Himanshu-1703/spotify-hybrid-recommender-system), adapted to run entirely in Colab notebooks.
