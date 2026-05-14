"""
The Final Flick — Emotion-Smart Movie Recommender
--------------------------------------------------
Detects your mood via webcam / uploaded photo / manual select,
then recommends movies from a curated dataset.

Run:
    streamlit run app.py
"""

import os
import random
import datetime

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────

MOVIE_FILE     = "movie.csv"
WATCHLIST_FILE = "watchlist.csv"
MODEL_ID       = "dima806/facial_emotions_image_detection"
PLACEHOLDER    = "https://via.placeholder.com/300x450?text=No+Image"

# Maps detected facial emotion → genres that fit each mood-intent option.
# "Lift my mood"  → genres known to shift the emotion positively.
# "Match my mood" → handled separately (filter by detected emotion label).
LIFT_GENRE_MAP: dict[str, list[str]] = {
    "Sad":      ["Comedy", "Romance", "Family"],
    "Angry":    ["Comedy", "Family"],
    "Fear":     ["Fantasy", "Animation"],
    "Happy":    ["Adventure", "Action"],
    "Neutral":  ["Drama", "Thriller"],
    "Surprise": ["Mystery", "Sci-Fi"],
    "Disgust":  ["Fantasy"],
    "Confused": ["Comedy"],
}

MOOD_INTENT_OPTIONS = ["Lift my mood", "Match my mood"]

# ──────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ──────────────────────────────────────────────

st.set_page_config(page_title="🎬 The Final Flick", layout="wide")

# ──────────────────────────────────────────────
# SESSION STATE DEFAULTS
# ──────────────────────────────────────────────

_defaults = {
    "camera_active":  False,
    "camera_image":   None,
    "from_camera":    False,
    "detected_mood":  None,
    "mood_intent":    MOOD_INTENT_OPTIONS[0],
    "roulette_pool":  [],
    "roulette_pick":  None,
}
for key, val in _defaults.items():
    st.session_state.setdefault(key, val)

# ──────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────

@st.cache_data
def load_movies(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Normalise: strip whitespace from string columns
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
    model     = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    return processor, model


def detect_emotion(image: Image.Image) -> str:
    """Return the top predicted emotion label for a PIL image."""
    processor, model = load_emotion_model()
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs    = torch.nn.functional.softmax(logits, dim=1)
    label_id = probs.argmax().item()
    return model.config.id2label[label_id].capitalize()

# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def safe_poster(url) -> str:
    """Return url if valid, else a placeholder image URL."""
    if pd.isna(url) or str(url).strip() in {"", "0", "None", "N/A"}:
        return PLACEHOLDER
    return str(url)


def add_to_watchlist(movie_row: pd.Series) -> None:
    wl = load_watchlist()
    if movie_row["movie_name"] in wl["movie_name"].values:
        st.info(f"'{movie_row['movie_name']}' is already in your Watchlist.")
        return
    wl = pd.concat([wl, movie_row.to_frame().T], ignore_index=True)
    save_watchlist(wl)
    st.success(f"✅ '{movie_row['movie_name']}' added to Watchlist!")


def get_daily_pick(movies: pd.DataFrame) -> pd.Series:
    """Deterministic daily pick — same movie for the whole calendar day."""
    seed = datetime.date.today().toordinal()
    return movies.sample(1, random_state=seed).iloc[0]


def apply_filters(
    movies: pd.DataFrame,
    manual_mood: str,
    manual_genre: str,
    detected_mood: str | None,
    mood_intent: str,
) -> pd.DataFrame:
    """
    Filter priority:
    1. Camera/upload emotion (lift or match)
    2. Manual mood selectbox
    3. Manual genre selectbox
    Camera emotion overrides the manual mood selector to avoid conflicts.
    """
    result = movies.copy()

    if detected_mood:
        if mood_intent == "Lift my mood":
            genres_regex = "|".join(LIFT_GENRE_MAP.get(detected_mood, []))
            if genres_regex:
                result = result[result["Genres"].str.contains(genres_regex, case=False, na=False)]
        else:  # Match my mood
            result = result[result["Emotions"].str.lower() == detected_mood.lower()]
    elif manual_mood != "Any":
        result = result[result["Emotions"] == manual_mood]

    if manual_genre != "Any":
        result = result[result["Genres"].str.contains(manual_genre, case=False, na=False)]

    return result

# ──────────────────────────────────────────────
# UI — HEADER
# ──────────────────────────────────────────────

st.title("🎬 The Final Flick")
st.caption("Emotion-smart movie recommendations — no more decision fatigue 🎭")

# ──────────────────────────────────────────────
# UI — SIDEBAR: CAMERA / UPLOAD
# ──────────────────────────────────────────────

st.sidebar.header("📸 Detect Your Mood")

# --- Camera toggle ---
if st.sidebar.button("Open Camera"):
    st.session_state.camera_active = True
    st.rerun()

uploaded_img = None

if st.session_state.camera_active:
    cam = st.sidebar.camera_input("Take a Photo")

    col1, col2 = st.sidebar.columns(2)
    if col1.button("🔁 Retake"):
        st.session_state.camera_image = None
        st.rerun()
    if col2.button("❌ Close"):
        st.session_state.camera_active = False
        st.session_state.camera_image  = None
        st.rerun()

    if cam:
        st.session_state.camera_image  = cam
        st.session_state.camera_active = False
        st.session_state.from_camera   = True
        st.rerun()

# --- File uploader (always visible) ---
file = st.sidebar.file_uploader("Or Upload a Photo", type=["jpg", "jpeg", "png"])
if file:
    st.session_state.camera_image = file
    st.session_state.from_camera  = True

if st.session_state.camera_image:
    uploaded_img = st.session_state.camera_image
    st.sidebar.image(uploaded_img, use_container_width=True)

# ──────────────────────────────────────────────
# UI — SIDEBAR: EMOTION DETECTION
# ──────────────────────────────────────────────

if uploaded_img and st.session_state.from_camera:
    try:
        img  = Image.open(uploaded_img).convert("RGB")
        with st.spinner("Detecting mood…"):
            mood = detect_emotion(img)
        st.session_state.detected_mood = mood
        st.sidebar.success(f"Detected emotion: **{mood}**")
    except Exception as e:
        st.sidebar.error(f"Could not process image: {e}")
        st.session_state.detected_mood = None

if st.session_state.detected_mood:
    st.sidebar.markdown("### 🎭 How should we use your mood?")
    st.session_state.mood_intent = st.sidebar.radio(
        "Mood intent",
        MOOD_INTENT_OPTIONS,
        index=MOOD_INTENT_OPTIONS.index(st.session_state.mood_intent),
        label_visibility="collapsed",
    )

# ──────────────────────────────────────────────
# UI — SIDEBAR: RESET
# ──────────────────────────────────────────────

if st.sidebar.button("🔄 Reset All Filters"):
    st.session_state.update({
        "from_camera":   False,
        "camera_image":  None,
        "detected_mood": None,
        "roulette_pool": [],
        "roulette_pick": None,
    })
    st.rerun()

# ──────────────────────────────────────────────
# UI — SIDEBAR: MANUAL FILTERS
# ──────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.header("🎯 Manual Filters")

all_moods  = ["Any"] + sorted(df["Emotions"].dropna().unique())
all_genres = ["Any"] + sorted({
    g.strip()
    for row in df["Genres"].dropna()
    for g in row.split(",")
})

manual_mood  = st.sidebar.selectbox("Mood",  all_moods,  disabled=bool(st.session_state.detected_mood))
manual_genre = st.sidebar.selectbox("Genre", all_genres)

if st.session_state.detected_mood:
    st.sidebar.caption("⚠️ Manual mood disabled while camera mood is active. Reset to use it.")

# ──────────────────────────────────────────────
# FILTER MOVIES
# ──────────────────────────────────────────────

filtered_df = apply_filters(
    df,
    manual_mood,
    manual_genre,
    st.session_state.detected_mood,
    st.session_state.mood_intent,
)

# ──────────────────────────────────────────────
# UI — MAIN: MOVIE CARDS
# ──────────────────────────────────────────────

st.header("🎥 Movies For You")
st.caption(f"{len(filtered_df)} movie(s) found")

if filtered_df.empty:
    st.warning("No movies match your current filters. Try resetting or changing the genre.")
else:
    cols = st.columns(3)
    for i, (_, row) in enumerate(filtered_df.iterrows()):
        with cols[i % 3]:
            st.image(safe_poster(row["Poster_URL"]), use_container_width=True)
            st.markdown(f"### {row['movie_name']}")
            st.caption(f"⭐ {row['Rating']}  ·  {row['Duration']} min  ·  🌐 {row['Language']}")
            st.write(f"🎭 *{row['Genres']}*")
            st.write(row["Descriptions"])

            b1, b2, b3 = st.columns(3)

            if b1.button("💾 Save", key=f"save_{i}"):
                add_to_watchlist(row)

            b2.markdown(f"[▶ Trailer]({row['Trailer_URL']})", unsafe_allow_html=True)

            if b3.button("🎡 Roulette", key=f"roulette_add_{i}"):
                pool_names = {m["movie_name"] for m in st.session_state.roulette_pool}
                if row["movie_name"] not in pool_names:
                    st.session_state.roulette_pool.append(row.to_dict())
                    st.success("Added to Roulette pool!")
                else:
                    st.info("Already in Roulette pool.")

# ──────────────────────────────────────────────
# UI — SIDEBAR: WATCHLIST
# ──────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.header("📜 My Watchlist")

if st.sidebar.button("View Watchlist"):
    wl = load_watchlist()
    if wl.empty:
        st.sidebar.info("Your watchlist is empty.")
    else:
        for _, r in wl.iterrows():
            st.sidebar.write(f"🎬 {r['movie_name']}")

# ──────────────────────────────────────────────
# UI — SIDEBAR: ROULETTE
# ──────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.header("🎲 Movie Roulette")
st.sidebar.caption(f"{len(st.session_state.roulette_pool)} movie(s) in pool")

if st.sidebar.button("🎡 Spin!"):
    if not st.session_state.roulette_pool:
        st.sidebar.warning("Add movies to the Roulette pool first.")
    else:
        st.session_state.roulette_pick = random.choice(st.session_state.roulette_pool)

if st.session_state.roulette_pick:
    pick = st.session_state.roulette_pick
    st.sidebar.success(f"🎬 **{pick['movie_name']}**")
    st.sidebar.image(safe_poster(pick["Poster_URL"]), use_container_width=True)
    st.sidebar.caption(f"⭐ {pick['Rating']}  ·  {pick['Genres']}")
    st.sidebar.markdown(f"[▶ Watch Trailer]({pick['Trailer_URL']})", unsafe_allow_html=True)

    rc1, rc2 = st.sidebar.columns(2)

    if rc1.button("💾 Save", key="roulette_save"):
        add_to_watchlist(pd.Series(pick))

    if rc2.button("❌ Remove", key="roulette_remove"):
        st.session_state.roulette_pool = [
            m for m in st.session_state.roulette_pool
            if m["movie_name"] != pick["movie_name"]
        ]
        st.session_state.roulette_pick = None
        st.rerun()

    if st.sidebar.button("🧹 Clear Roulette Pool"):
        st.session_state.roulette_pool = []
        st.session_state.roulette_pick = None
        st.rerun()

# ──────────────────────────────────────────────
# UI — SIDEBAR: DAILY PICK
# ──────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.header("🌟 Pick of the Day")

daily = get_daily_pick(df)
st.sidebar.info(f"**{daily['movie_name']}**  \n_{daily['Genres']}_")
st.sidebar.image(safe_poster(daily["Poster_URL"]), use_container_width=True)
st.sidebar.markdown(f"[▶ Watch Trailer]({daily['Trailer_URL']})", unsafe_allow_html=True)
