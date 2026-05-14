# 🎬 The Final Flick

> **Emotion-smart movie recommendations — no more decision fatigue.**

The Final Flick detects your current mood (via webcam, photo upload, or manual selection) and recommends movies tailored to how you feel — either to *match* your mood or *lift* it.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📸 **Mood Detection** | Detects your facial emotion using a HuggingFace model (`dima806/facial_emotions_image_detection`) |
| 🎭 **Smart Filtering** | Choose to *lift* your mood or *match* it — the genre selection adapts automatically |
| 🎯 **Manual Filters** | Filter by mood label or genre independently |
| 🎡 **Movie Roulette** | Can't decide? Add candidates and spin to pick one randomly |
| 💾 **Watchlist** | Save movies to a local CSV watchlist |
| 🌟 **Pick of the Day** | A deterministic daily movie suggestion (same pick all day, changes at midnight) |

---

## 🗂 Project Structure

```
the-final-flick/
├── app.py             # Main Streamlit application
├── movie.csv          # Movie dataset (53 curated films)
├── watchlist.csv      # Auto-generated; stores your saved movies
├── requirements.txt   # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/your-username/the-final-flick.git
cd the-final-flick
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

> **Note:** The first run downloads the HuggingFace emotion model (~90 MB). This is cached automatically for subsequent runs.

---

## 📦 Requirements

```
streamlit
pandas
torch
transformers
Pillow
```

A full pinned `requirements.txt` is included in the repo.

---

## 🤖 Emotion Model

Uses [`dima806/facial_emotions_image_detection`](https://huggingface.co/dima806/facial_emotions_image_detection) — a fine-tuned Vision Transformer (ViT) that classifies 7 facial expressions:

`Angry` · `Disgust` · `Fear` · `Happy` · `Neutral` · `Sad` · `Surprise`

### Mood → Genre mapping (Lift my mood)

| Detected Emotion | Suggested Genres |
|---|---|
| Sad | Comedy, Romance, Family |
| Angry | Comedy, Family |
| Fear | Fantasy, Animation |
| Happy | Adventure, Action |
| Neutral | Drama, Thriller |
| Surprise | Mystery, Sci-Fi |
| Disgust | Fantasy |

---

## 📸 Usage

1. **Open Camera** or **Upload a Photo** in the sidebar to detect your mood automatically.
2. Choose whether you want to **Lift** or **Match** your mood.
3. Optionally filter by genre.
4. Browse recommendations, add to Watchlist, or throw a few into the **Roulette** pool and spin.

---

## 🛠 Tech Stack

- **Frontend / UI:** [Streamlit](https://streamlit.io/)
- **Data:** Pandas + CSV
- **Emotion Detection:** HuggingFace Transformers + PyTorch
- **Image Processing:** Pillow

---

## 🙏 Acknowledgements

- Emotion model by [dima806](https://huggingface.co/dima806) on HuggingFace
- Movie poster images via [TMDB](https://www.themoviedb.org/)

---

## 📄 License

MIT — free to use and modify.
