"""
The Final Flick — Emotion-Smart Movie Recommender
--------------------------------------------------
Run: streamlit run app.py
"""

import os
import random
import datetime
from functools import lru_cache

import pandas as pd
import requests
import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
MOVIE_FILE = "movie.csv"
WATCHLIST_FILE = "watchlist.csv"
MODEL_ID = "dima806/facial_emotions_image_detection"
PLACEHOLDER = "https://via.placeholder.com/300x450/17171D/9A9AA5?text=No+Poster"

LIFT_GENRE_MAP: dict[str, list[str]] = {
    "Sad": ["Comedy", "Romance", "Family"],
    "Angry": ["Comedy", "Family"],
    "Fear": ["Fantasy", "Animation"],
    "Happy": ["Adventure", "Action"],
    "Neutral": ["Drama", "Thriller"],
    "Surprise": ["Mystery", "Sci-Fi"],
    "Disgust": ["Fantasy"],
    "Confused": ["Comedy"],
}
MOOD_INTENT_OPTIONS = ["Lift my mood", "Match my mood"]

# ──────────────────────────────────────────────
# PAGE CONFIG + STYLE (must come before other st calls)
# ──────────────────────────────────────────────
st.set_page_config(page_title="The Final Flick", layout="wide")

if os.path.exists("style.css"):
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# SESSION STATE DEFAULTS
# ──────────────────────────────────────────────
_defaults = {
    "camera_active": False,
    "camera_image": None,
    "from_camera": False,
    "detected_mood": None,
    "mood_intent": MOOD_INTENT_OPTIONS[0],
    "roulette_pool": [],
    "roulette_pick": None,
}
for key, val in _defaults.items():
    st.session_state.setdefault(key, val)

# ──────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────
@st.cache_data
def load_movies(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    str_cols = df.select_dtypes("object").columns
    df[str_cols] = df[str_cols].apply(lambda c: c.str.strip())
    return df


def load_watchlist() -> pd.DataFrame:
    if os.path.exists(WATCHLIST_FILE):
        return pd.read_csv(WATCHLIST_FILE)
    return pd.DataFrame(columns=df.columns)


def save_watchlist(wl: pd.DataFrame) -> None:
    wl.to_csv(WATCHLIST_FILE, index=False)


df = load_movies(MOVIE_FILE)

# ──────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────
@st.cache_resource
def load_emotion_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    return processor, model


def detect_emotion(image: Image.Image) -> str:
    processor, model = load_emotion_model()
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.nn.functional.softmax(logits, dim=1)
    label_id = probs.argmax().item()
    return model.config.id2label[label_id].capitalize()

# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────
@lru_cache(maxsize=512)
def resolve_poster(url: str) -> str:
    """Return url if it's a live image, else the placeholder. Cached per session."""
    if not url or str(url).strip() in {"", "0", "None", "N/A", "nan"}:
        return PLACEHOLDER
    try:
        r = requests.head(url, timeout=3, allow_redirects=True)
        if r.status_code == 200 and "image" in r.headers.get("Content-Type", ""):
            return url
    except requests.RequestException:
        pass
    return PLACEHOLDER


def add_to_watchlist(movie_row: pd.Series) -> None:
    wl = load_watchlist()
    if movie_row["movie_name"] in wl["movie_name"].values:
        st.toast(f"'{movie_row['movie_name']}' is already in your Watchlist.")
        return
    wl = pd.concat([wl, movie_row.to_frame().T], ignore_index=True)
    save_watchlist(wl)
    st.toast(f"Added '{movie_row['movie_name']}' to Watchlist")


def get_daily_pick(movies: pd.DataFrame) -> pd.Series:
    seed = datetime.date.today().toordinal()
    return movies.sample(1, random_state=seed).iloc[0]


def apply_filters(
    movies: pd.DataFrame,
    manual_mood: str,
    manual_genre: str,
    detected_mood: str | None,
    mood_intent: str,
) -> pd.DataFrame:
    result = movies.copy()
    if detected_mood:
        if mood_intent == "Lift my mood":
            genres_regex = "|".join(LIFT_GENRE_MAP.get(detected_mood, []))
            if genres_regex:
                result = result[result["Genres"].str.contains(genres_regex, case=False, na=False)]
        else:
            result = result[result["Emotions"].str.lower() == detected_mood.lower()]
    elif manual_mood != "Any":
        result = result[result["Emotions"] == manual_mood]

    if manual_genre != "Any":
        result = result[result["Genres"].str.contains(manual_genre, case=False, na=False)]
    return result


def render_movie_card(row: pd.Series, key_prefix: str, show_actions: bool = True) -> None:
    poster = resolve_poster(row["Poster_URL"])
    genres = [g.strip() for g in str(row["Genres"]).split(",") if g.strip()]
    badges = "".join(f"<span class='badge'>{g}</span>" for g in genres)

    st.markdown(f"""
    <div class="movie-card">
        <div class="poster-wrap"><img src="{poster}"></div>
        <div class="movie-title">{row['movie_name']}</div>
        <div class="movie-meta">{row['Rating']} · {row['Duration']} min · {row['Language']}</div>
        <div class="badge-row">{badges}</div>
        <div class="movie-desc">{row['Descriptions']}</div>
    </div>
    """, unsafe_allow_html=True)

    if show_actions:
        b1, b2, b3 = st.columns(3)
        if b1.button("Save", key=f"save_{key_prefix}"):
            add_to_watchlist(row)
        b2.link_button("Trailer", row["Trailer_URL"] or "#")
        if b3.button("Roulette", key=f"roulette_add_{key_prefix}"):
            pool_names = {m["movie_name"] for m in st.session_state.roulette_pool}
            if row["movie_name"] not in pool_names:
                st.session_state.roulette_pool.append(row.to_dict())
                st.toast("Added to Roulette pool")
            else:
                st.toast("Already in Roulette pool")

# ──────────────────────────────────────────────
# UI — HEADER
# ──────────────────────────────────────────────
st.title("The Final Flick")
st.caption("Emotion-aware recommendations, matched to how you actually feel.")

# ──────────────────────────────────────────────
# UI — SIDEBAR: MOOD DETECTION
# ──────────────────────────────────────────────
st.sidebar.markdown('<div class="section-label">Detect Your Mood</div>', unsafe_allow_html=True)

if st.sidebar.button("Open Camera"):
    st.session_state.camera_active = True
    st.rerun()

uploaded_img = None
if st.session_state.camera_active:
    cam = st.sidebar.camera_input("Take a photo", label_visibility="collapsed")
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Retake"):
        st.session_state.camera_image = None
        st.rerun()
    if col2.button("Close"):
        st.session_state.camera_active = False
        st.session_state.camera_image = None
        st.rerun()
    if cam:
        st.session_state.camera_image = cam
        st.session_state.camera_active = False
        st.session_state.from_camera = True
        st.rerun()

file = st.sidebar.file_uploader("Or upload a photo", type=["jpg", "jpeg", "png"])
if file:
    st.session_state.camera_image = file
    st.session_state.from_camera = True

if st.session_state.camera_image:
    uploaded_img = st.session_state.camera_image
    st.sidebar.image(uploaded_img, use_container_width=True)

if uploaded_img and st.session_state.from_camera:
    try:
        img = Image.open(uploaded_img).convert("RGB")
        with st.spinner("Reading your expression…"):
            mood = detect_emotion(img)
        st.session_state.detected_mood = mood
        st.sidebar.success(f"Detected mood: **{mood}**")
    except Exception as e:
        st.sidebar.error(f"Could not process image: {e}")
        st.session_state.detected_mood = None

if st.session_state.detected_mood:
    st.sidebar.markdown('<div class="section-label">Use This Mood To</div>', unsafe_allow_html=True)
    st.session_state.mood_intent = st.sidebar.radio(
        "Mood intent",
        MOOD_INTENT_OPTIONS,
        index=MOOD_INTENT_OPTIONS.index(st.session_state.mood_intent),
        label_visibility="collapsed",
    )

if st.sidebar.button("Reset All Filters"):
    st.session_state.update({
        "from_camera": False,
        "camera_image": None,
        "detected_mood": None,
        "roulette_pool": [],
        "roulette_pick": None,
    })
    st.rerun()

# ──────────────────────────────────────────────
# UI — SIDEBAR: MANUAL FILTERS
# ──────────────────────────────────────────────
st.sidebar.markdown('<div class="section-label">Manual Filters</div>', unsafe_allow_html=True)

all_moods = ["Any"] + sorted(df["Emotions"].dropna().unique())
all_genres = ["Any"] + sorted({
    g.strip() for row in df["Genres"].dropna() for g in row.split(",")
})

manual_mood = st.sidebar.selectbox("Mood", all_moods, disabled=bool(st.session_state.detected_mood))
manual_genre = st.sidebar.selectbox("Genre", all_genres)

if st.session_state.detected_mood:
    st.sidebar.caption("Manual mood is disabled while a detected mood is active. Reset to use it.")

# ──────────────────────────────────────────────
# UI — SIDEBAR: DAILY PICK
# ──────────────────────────────────────────────
st.sidebar.markdown('<div class="section-label">Pick of the Day</div>', unsafe_allow_html=True)
daily = get_daily_pick(df)
st.sidebar.markdown(f"""
<div class="movie-card">
    <div class="poster-wrap"><img src="{resolve_poster(daily['Poster_URL'])}"></div>
    <div class="movie-title">{daily['movie_name']}</div>
    <div class="movie-meta">{daily['Genres']}</div>
</div>
""", unsafe_allow_html=True)
st.sidebar.link_button("Watch Trailer", daily["Trailer_URL"] or "#", use_container_width=True)

# ──────────────────────────────────────────────
# FILTER MOVIES
# ──────────────────────────────────────────────
filtered_df = apply_filters(
    df, manual_mood, manual_genre,
    st.session_state.detected_mood, st.session_state.mood_intent,
)

# ──────────────────────────────────────────────
# UI — MAIN: TABS
# ──────────────────────────────────────────────
tab_browse, tab_watchlist, tab_roulette = st.tabs(["Browse", "Watchlist", "Roulette"])

# --- Browse tab ---
with tab_browse:
    st.caption(f"{len(filtered_df)} movie(s) found")
    if filtered_df.empty:
        st.warning("No movies match your current filters. Try resetting or changing the genre.")
    else:
        cols = st.columns(3)
        for i, (_, row) in enumerate(filtered_df.iterrows()):
            with cols[i % 3]:
                render_movie_card(row, key_prefix=str(i))

# --- Watchlist tab ---
with tab_watchlist:
    wl = load_watchlist()
    if wl.empty:
        st.info("Your watchlist is empty. Save movies from the Browse tab.")
    else:
        wcols = st.columns(3)
        for i, (_, r) in enumerate(wl.iterrows()):
            with wcols[i % 3]:
                render_movie_card(r, key_prefix=f"wl_{i}", show_actions=False)

# --- Roulette tab ---
with tab_roulette:
    st.caption(f"{len(st.session_state.roulette_pool)} movie(s) in pool")

    if st.button("Spin"):
        if not st.session_state.roulette_pool:
            st.warning("Add movies to the Roulette pool from the Browse tab first.")
        else:
            st.session_state.roulette_pick = random.choice(st.session_state.roulette_pool)

    if st.session_state.roulette_pick:
        pick = st.session_state.roulette_pick
        pcol, _ = st.columns([1, 2])
        with pcol:
            render_movie_card(pd.Series(pick), key_prefix="pick", show_actions=False)
            rc1, rc2 = st.columns(2)
            if rc1.button("Save", key="roulette_save"):
                add_to_watchlist(pd.Series(pick))
            if rc2.button("Remove", key="roulette_remove"):
                st.session_state.roulette_pool = [
                    m for m in st.session_state.roulette_pool
                    if m["movie_name"] != pick["movie_name"]
                ]
                st.session_state.roulette_pick = None
                st.rerun()

    if st.session_state.roulette_pool:
        st.markdown('<div class="section-label">In The Pool</div>', unsafe_allow_html=True)
        pcols = st.columns(4)
        for i, m in enumerate(st.session_state.roulette_pool):
            with pcols[i % 4]:
                render_movie_card(pd.Series(m), key_prefix=f"pool_{i}", show_actions=False)

    if st.button("Clear Pool"):
        st.session_state.roulette_pool = []
        st.session_state.roulette_pick = None
        st.rerun()
