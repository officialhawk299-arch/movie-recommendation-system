import base64
import os

import pandas as pd
import pickle
import requests
import streamlit as st

# =========================================================
# CONFIG
# =========================================================
# Prefer an environment variable so the key never lives in source control.
# Falls back to your current value so this still runs out-of-the-box.
# When you deploy on Streamlit Cloud, swap this for st.secrets["TMDB_API_KEY"]
# (Cloud reads st.secrets, not OS env vars, by default).
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "4d2b551aca73df5f5756b87b1d1f7b59")
TMDB_BASE_URL = "https://api.themoviedb.org/3"

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")


# =========================================================
# DATA LOADING
# cache_resource (not cache_data): movies/similarity are large,
# read-only, and never mutated. cache_resource hands back the SAME
# object on every rerun instead of re-pickling/copying it the way
# cache_data would -- the right tool for big static objects.
# =========================================================
@st.cache_resource(show_spinner="Loading movie catalogue...")
def load_data():
    movies_dict = pickle.load(open("movies_dict.pkl", "rb"))
    movies_df = pd.DataFrame(movies_dict)
    # Defensive: guarantees positional alignment with the similarity
    # matrix even if the pickle was ever saved with a non-default index.
    movies_df = movies_df.reset_index(drop=True)
    similarity_matrix = pickle.load(open("similarity.pkl", "rb"))
    return movies_df, similarity_matrix


movies, similarity = load_data()


# =========================================================
# PLACEHOLDER POSTER -- built once locally, zero network calls,
# so a missing poster never shows a broken-image icon.
# =========================================================
def _build_placeholder():
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='300' height='450'>"
        "<rect width='100%' height='100%' fill='#1a1a2e'/>"
        "<text x='50%' y='48%' font-size='42' text-anchor='middle' "
        "font-family='sans-serif'>🎬</text>"
        "<text x='50%' y='60%' font-size='16' fill='#9c9cab' text-anchor='middle' "
        "font-family='sans-serif'>No poster yet</text>"
        "</svg>"
    )
    encoded = base64.b64encode(svg.encode()).decode()
    return f"data:image/svg+xml;base64,{encoded}"


PLACEHOLDER_POSTER = _build_placeholder()


# =========================================================
# TMDB DETAILS
# cache_data (not cache_resource): this returns a small, plain dict
# -- cheap to copy/hash, and the ttl lets ratings drift back into
# sync with TMDB occasionally instead of being cached forever.
# =========================================================
@st.cache_data(ttl=60 * 60, show_spinner=False)
def fetch_movie_details(movie_id):
    """
    One request gets everything a card needs: poster, rating, genres,
    overview. TMDB's /movie/{id} endpoint already returns genre NAMES
    (not just ids) in the same payload, so there's no second
    /genre/list call to make -- this redesign added rating + genre +
    synopsis to the card without adding a single extra HTTP request.
    """
    try:
        response = requests.get(
            f"{TMDB_BASE_URL}/movie/{movie_id}",
            params={"api_key": TMDB_API_KEY},
            timeout=5,
        )
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException:
        # Network hiccup, bad key, rate limit -- fail soft, not loud.
        return {
            "poster": PLACEHOLDER_POSTER,
            "rating": None,
            "overview": "Details unavailable right now.",
            "year": "—",
            "genres": [],
        }

    poster_path = data.get("poster_path")
    poster = (
        f"https://image.tmdb.org/t/p/w500{poster_path}"
        if poster_path
        else PLACEHOLDER_POSTER
    )

    release_date = data.get("release_date") or ""
    year = release_date[:4] if release_date else "—"

    overview = data.get("overview") or "No synopsis available."
    if len(overview) > 110:
        overview = overview[:107].rsplit(" ", 1)[0] + "…"

    genres = [g["name"] for g in data.get("genres", [])][:2]

    return {
        "poster": poster,
        "rating": data.get("vote_average"),  # 0 / None both mean "show no rating"
        "overview": overview,
        "year": year,
        "genres": genres,
    }


# =========================================================
# RECOMMENDATION ENGINE
# =========================================================
def recommend(movie_index):
    """
    movie_index is the selected row's POSITION in `movies`, passed
    straight from the selectbox -- see the UI section for why a
    title-text lookup (the original approach) is unsafe with
    duplicate titles in this dataset.

    Cost: similarity[movie_index] is a length-N row (N = number of
    movies, ~4800 for the TMDB-5000 set). Sorting it is O(N log N)
    and is the local compute cost; the real-world bottleneck is the
    10 sequential TMDB requests that follow.
    """
    distances = similarity[movie_index]

    similar = sorted(
        enumerate(distances),
        key=lambda pair: pair[1],
        reverse=True,
    )[1:11]

    recommendations = []
    for idx, _score in similar:
        row = movies.iloc[idx]
        details = fetch_movie_details(row["movie_id"])
        recommendations.append(
            {"title": row["title"], "movie_id": row["movie_id"], **details}
        )

    return recommendations


# =========================================================
# STYLE
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

    :root {
        --accent-red: #ff416c;
        --accent-orange: #ff4b2b;
        --accent-gold: #ffcf5c;
        --text-primary: #f5f5f7;
        --text-muted: #a3a3b0;
        --card-bg: rgba(255, 255, 255, 0.045);
        --card-border: rgba(255, 255, 255, 0.09);
    }

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Film grain blended straight into the background gradient --
       cheaper and more reliable than a pseudo-element layer, since
       Streamlit's internal DOM structure can shift between versions. */
    .stApp {
        background-image:
            url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2' stitchTiles='stitch'/></filter><rect width='100%25' height='100%25' filter='url(%23n)'/></svg>"),
            radial-gradient(circle at top, #1a1a2e 0%, #0e1117 40%, #000000 100%);
        background-blend-mode: overlay, normal;
        color: var(--text-primary);
    }

    /* ---------- HERO ---------- */
    .hero { text-align: center; margin: 10px 0 30px; }

    .eyebrow {
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 3px;
        font-size: 12px;
        color: var(--accent-gold);
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    h1 {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 64px !important;
        letter-spacing: 2px;
        font-weight: 400;
        background: linear-gradient(90deg, var(--accent-orange), var(--accent-red));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 6px;
    }

    .subtitle { color: var(--text-muted); font-size: 15px; margin: 0; }

    /* ---------- SEARCH ---------- */
    .search-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        letter-spacing: 2px;
        color: var(--text-muted);
        margin-bottom: 6px;
    }

    .stSelectbox > div > div {
        background-color: rgba(255, 255, 255, 0.07);
        border: 1px solid var(--card-border);
        color: var(--text-primary);
        border-radius: 10px;
    }

    /* ---------- BUTTON (ticket-stub shape: the signature element) ---------- */
    .stButton > button {
        position: relative;
        background: linear-gradient(90deg, var(--accent-orange), var(--accent-red));
        color: white;
        border: none;
        padding: 11px 28px;
        border-radius: 8px;
        font-weight: 700;
        letter-spacing: 0.5px;
        transition: 0.25s ease;
    }

    .stButton > button:hover {
        transform: scale(1.04);
        box-shadow: 0 0 22px rgba(255, 75, 75, 0.55);
    }

    /* the two notches that read as a torn ticket edge */
    .stButton > button::before,
    .stButton > button::after {
        content: "";
        position: absolute;
        top: 50%;
        width: 14px;
        height: 14px;
        background: #0e1117;
        border-radius: 50%;
        transform: translateY(-50%);
    }
    .stButton > button::before { left: -7px; }
    .stButton > button::after  { right: -7px; }

    /* ---------- CARDS ---------- */
    .movie-card {
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 14px;
        overflow: hidden;
        backdrop-filter: blur(6px);
        transition: 0.3s ease;
    }

    .movie-card:hover {
        transform: translateY(-6px);
        border-color: rgba(255, 75, 75, 0.4);
        box-shadow: 0 16px 32px rgba(0, 0, 0, 0.5);
    }

    .poster-wrap { position: relative; overflow: hidden; }

    .poster-wrap img {
        width: 100%;
        display: block;
        aspect-ratio: 2 / 3;
        object-fit: cover;
    }

    .rating-badge {
        position: absolute;
        top: 10px;
        right: 10px;
        background: rgba(5, 5, 10, 0.75);
        border: 1px solid var(--accent-gold);
        color: var(--accent-gold);
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 600;
        padding: 3px 8px;
        border-radius: 20px;
    }

    .overview-overlay {
        position: absolute;
        inset: auto 0 0 0;
        background: linear-gradient(to top, rgba(0,0,0,0.95) 40%, transparent);
        padding: 16px 10px 10px;
        font-size: 11.5px;
        line-height: 1.4;
        color: #d8d8e0;
        transform: translateY(100%);
        opacity: 0;
        transition: 0.35s ease;
    }

    .movie-card:hover .overview-overlay {
        transform: translateY(0);
        opacity: 1;
    }

    .card-footer { padding: 10px 12px 14px; }

    .movie-title {
        font-size: 14px;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.3;
        margin-bottom: 6px;
        min-height: 36px;
    }

    .meta-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

    .year {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        color: var(--text-muted);
    }

    .genre-pill {
        font-size: 10px;
        padding: 2px 8px;
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.06);
        color: var(--text-muted);
        border: 1px solid var(--card-border);
    }

    /* ---------- FOOTER ---------- */
    .footer {
        text-align: center;
        margin-top: 50px;
        padding-top: 18px;
        border-top: 1px solid var(--card-border);
        color: var(--text-muted);
        font-size: 12px;
    }
    .footer a { color: var(--accent-gold); text-decoration: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# UI
# =========================================================
st.markdown(
    """
    <div class="hero">
        <p class="eyebrow">🎬 Personalized picks</p>
        <h1>Movie Recommender</h1>
        <p class="subtitle">Pick a film you like — we'll line up ten more worth your time.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="search-label">🎟️ SEARCH A TITLE</p>', unsafe_allow_html=True)

# Selecting by row POSITION (not by title text) fixes a real bug in
# the original code: this dataset has duplicate titles -- e.g. two
# unrelated films both called "The Host". `movies['title'] == movie`
# silently grabs whichever row comes first -- wrong recommendations,
# no error raised. Indexing by position removes that ambiguity and
# also drops an O(N) scan per click, since the row is already known.
selected_index = st.selectbox(
    "Search a movie",
    options=movies.index,
    format_func=lambda i: movies.iloc[i]["title"],
    label_visibility="collapsed",
)

if st.button("🎟 Get My Picks"):
    with st.spinner("Rolling the reels..."):
        recommendations = recommend(selected_index)

    st.markdown("### 🍿 Recommended for you")

    cols = st.columns(5)
    for i, movie in enumerate(recommendations):
        with cols[i % 5]:
            tmdb_url = f"https://www.themoviedb.org/movie/{movie['movie_id']}"
            rating_text = f"★ {movie['rating']:.1f}" if movie["rating"] else "★ —"
            genre_html = "".join(
                f'<span class="genre-pill">{g}</span>' for g in movie["genres"]
            )

            st.markdown(
                f"""
                <a href="{tmdb_url}" target="_blank" style="text-decoration:none;">
                    <div class="movie-card">
                        <div class="poster-wrap">
                            <img src="{movie['poster']}">
                            <div class="rating-badge">{rating_text}</div>
                            <div class="overview-overlay"><p>{movie['overview']}</p></div>
                        </div>
                        <div class="card-footer">
                            <div class="movie-title">{movie['title']}</div>
                            <div class="meta-row">
                                <span class="year">{movie['year']}</span>
                                {genre_html}
                            </div>
                        </div>
                    </div>
                </a>
                """,
                unsafe_allow_html=True,
            )

st.markdown(
    """
    <div class="footer">
        Posters and details via <a href="https://www.themoviedb.org" target="_blank">TMDB</a>.
        This product uses the TMDB API but is not endorsed or certified by TMDB.
    </div>
    """,
    unsafe_allow_html=True,
)