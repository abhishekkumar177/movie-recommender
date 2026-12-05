import datetime
import hashlib
import html
import random

import numpy as np
import pickle
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(page_title="MovieAddict", page_icon="🎬", layout="wide")

# ==================================================
# CONSTANTS
# ==================================================
GENRE_COLORS = {
    "Action": "#ff5a5f", "Adventure": "#ff9f1c", "Animation": "#2ec4b6",
    "Comedy": "#ffd23f", "Crime": "#b86bff", "Documentary": "#94a3b8",
    "Drama": "#4cc9f0", "Family": "#80ed99", "Fantasy": "#d08cff",
    "History": "#d4a373", "Horror": "#ff4d6d", "Music": "#f15bb5",
    "Mystery": "#8c9eff", "Romance": "#ff7eb6", "Science Fiction": "#00f5d4",
    "Thriller": "#ff8c42", "War": "#c2a878", "Western": "#e0b084",
}
GENRE_LIST = list(GENRE_COLORS.keys())

MOODS = {
    "😂 Feel-good": ["Comedy", "Family", "Animation"],
    "😱 Edge of my seat": ["Thriller", "Horror", "Mystery"],
    "💥 Adrenaline": ["Action", "Adventure", "War"],
    "💘 Romantic": ["Romance", "Drama"],
    "🚀 Mind-bending": ["Science Fiction", "Fantasy", "Mystery"],
    "🕵️ Dark & gripping": ["Crime", "Thriller", "Drama"],
}

POSTER_GRADIENTS = [
    ("#ff3d7f", "#7c3aed"), ("#ffb627", "#ff3d7f"), ("#22d3ee", "#6366f1"),
    ("#34d399", "#0ea5e9"), ("#f97316", "#e11d48"), ("#a78bfa", "#22d3ee"),
    ("#facc15", "#f97316"), ("#fb7185", "#8b5cf6"),
]

NAV = ["🏠 Home", "🎯 For You", "🔎 Search", "🔥 Trending", "🎭 Genres & Moods", "💖 Watchlist"]

# ==================================================
# LOAD ARTIFACTS
# ==================================================
@st.cache_resource
def load_artifacts():
    movies = pickle.load(open("movies.pkl", "rb")).reset_index(drop=True)
    vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
    X = pickle.load(open("count_matrix.pkl", "rb"))

    def parse_genres(text):
        text = str(text).lower()
        return [g for g in GENRE_LIST if g.lower() in text]

    movies["_genres"] = movies["genres"].apply(parse_genres) if "genres" in movies.columns else [[] for _ in range(len(movies))]
    return movies, vectorizer, X


movies, vectorizer, X = load_artifacts()
TITLES = movies["title"].tolist()
TITLE_TO_IDX = {}
for _i, _t in enumerate(TITLES):
    TITLE_TO_IDX.setdefault(_t, _i)

HAS_POP = "popularity" in movies.columns
POP_ORDER = (
    movies["popularity"].sort_values(ascending=False).index.tolist()
    if HAS_POP else list(range(len(movies)))
)

# ==================================================
# OPTIONAL POSTERS (TMDB) – add TMDB_API_KEY to Streamlit secrets to enable
# ==================================================
@st.cache_data(show_spinner=False, ttl=60 * 60 * 24)
def poster_url(title):
    try:
        key = st.secrets.get("TMDB_API_KEY")
        if not key:
            return None
        import requests
        r = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params={"api_key": key, "query": title}, timeout=4,
        ).json()
        path = r["results"][0].get("poster_path")
        return f"https://image.tmdb.org/t/p/w342{path}" if path else None
    except Exception:
        return None


# ==================================================
# MOVIE HELPERS
# ==================================================
def info(i):
    row = movies.iloc[i]
    year = None
    for col in ("release_date", "year", "release_year"):
        if col in movies.columns and str(row[col]) not in ("nan", "NaT", "None", ""):
            year = str(row[col])[:4]
            break
    rating = None
    for col in ("vote_average", "rating"):
        if col in movies.columns:
            try:
                rating = float(row[col])
            except (TypeError, ValueError):
                pass
            break
    overview = str(row["overview"]) if "overview" in movies.columns and str(row["overview"]) != "nan" else ""
    return {"title": row["title"], "genres": row["_genres"], "year": year, "rating": rating, "overview": overview}


def similar_to(indices, top_n):
    """One movie -> similar movies. Several movies -> a blended 'taste mix'."""
    profile = np.asarray(X[indices].mean(axis=0))
    scores = cosine_similarity(profile, X).flatten()
    scores[indices] = -1
    top = np.argsort(scores)[::-1][:top_n]
    return [(int(i), float(scores[i])) for i in top]


def search_by_description(query, top_n):
    scores = cosine_similarity(vectorizer.transform([query]), X).flatten()
    top = scores.argsort()[::-1][:top_n]
    return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


def search_by_title(query, top_n):
    mask = movies["title"].str.contains(query, case=False, na=False, regex=False)
    return [(int(i), None) for i in movies[mask].index[:top_n]]


def by_genres(genres, top_n, shuffle_seed=None, pool=60):
    wanted = set(genres)
    ordered = [i for i in POP_ORDER if wanted & set(movies.at[i, "_genres"])]
    if shuffle_seed is not None:
        ordered = ordered[:pool]
        random.Random(shuffle_seed).shuffle(ordered)
    return [(int(i), None) for i in ordered[:top_n]]


def trending(top_n):
    return [(int(i), None) for i in POP_ORDER[:top_n]]


# ==================================================
# WATCHLIST STATE
# ==================================================
if "watchlist" not in st.session_state:
    st.session_state.watchlist = []
if "mood_seed" not in st.session_state:
    st.session_state.mood_seed = 1
if "surprise" not in st.session_state:
    st.session_state.surprise = None


def toggle_watch(title):
    wl = st.session_state.watchlist
    if title in wl:
        wl.remove(title)
    else:
        wl.append(title)


def clear_watch():
    st.session_state.watchlist = []


def surprise_me():
    st.session_state.surprise = random.randrange(len(movies))


# ==================================================
# STYLING
# ==================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Figtree:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Figtree', sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 8% -10%, rgba(255,61,127,.22), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(34,211,238,.16), transparent 60%),
    radial-gradient(900px 600px at 50% 110%, rgba(124,58,237,.22), transparent 60%),
    #0c0a1d;
  color: #f3f0ff;
}
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4 { font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -.01em; }

/* sidebar */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #17122f 0%, #0f0b24 100%);
  border-right: 1px solid rgba(255,255,255,.07);
}

/* brand */
.brand { font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:2.3rem; line-height:1.1; margin:0; }
.brand span { background: linear-gradient(90deg,#ff3d7f,#ffb627,#22d3ee); -webkit-background-clip:text; background-clip:text; color:transparent; }
.tagline { color:#b9b2da; margin:.2rem 0 1rem; }

/* nav pills (horizontal radio) */
div[role="radiogroup"][aria-orientation="horizontal"], div[data-testid="stRadio"] > div[role="radiogroup"] { gap:.5rem; flex-wrap:wrap; }
div[data-testid="stRadio"] label[data-baseweb="radio"] {
  background: rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.1);
  padding:.45rem .95rem; border-radius:999px; transition: all .15s ease; cursor:pointer;
}
div[data-testid="stRadio"] label[data-baseweb="radio"]:hover { background: rgba(255,255,255,.12); }
div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
  background: linear-gradient(90deg,#ff3d7f,#7c3aed); border-color: transparent; box-shadow: 0 6px 20px rgba(255,61,127,.35);
}
div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child { display:none; }

/* hero */
.hero { border-radius:22px; padding:2rem 2.2rem; margin:.4rem 0 1.4rem; position:relative; overflow:hidden;
  box-shadow: 0 20px 60px rgba(0,0,0,.45); border:1px solid rgba(255,255,255,.12); }
.hero::after { content:""; position:absolute; inset:0; background:linear-gradient(90deg, rgba(8,6,22,.78) 0%, rgba(8,6,22,.25) 70%); }
.hero > * { position:relative; z-index:1; }
.hero .pick { font-weight:600; color:#fff; opacity:.9; margin-bottom:.4rem; }
.hero h2 { font-size:2.4rem; margin:.1rem 0 .6rem; color:#fff; }
.hero p { max-width:620px; color:#eae6ff; margin:.6rem 0 0; }

/* stat row */
.stats { display:flex; gap:.8rem; flex-wrap:wrap; margin:0 0 1.2rem; }
.stat { flex:1; min-width:140px; padding:.8rem 1rem; border-radius:16px; background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.09); }
.stat b { display:block; font-family:'Bricolage Grotesque',sans-serif; font-size:1.7rem; }
.stat:nth-child(1) b { color:#ff7eb6; } .stat:nth-child(2) b { color:#ffd23f; }
.stat:nth-child(3) b { color:#22d3ee; } .stat:nth-child(4) b { color:#80ed99; }
.stat small { color:#b9b2da; }

/* poster cards */
.poster { height:250px; border-radius:16px; padding:.8rem; display:flex; flex-direction:column; justify-content:space-between;
  position:relative; overflow:hidden; background-size:cover; background-position:center;
  box-shadow: 0 10px 28px rgba(0,0,0,.4); transition: transform .18s ease, box-shadow .18s ease; margin-bottom:.45rem; }
.poster:hover { transform: translateY(-4px); box-shadow: 0 16px 36px rgba(0,0,0,.55); }
.poster::before { content:""; position:absolute; inset:0; background:linear-gradient(180deg, rgba(0,0,0,0) 35%, rgba(6,4,18,.88) 100%); }
.poster > * { position:relative; z-index:1; }
.badges { display:flex; gap:.35rem; justify-content:space-between; }
.badge { background:rgba(8,6,22,.65); backdrop-filter: blur(4px); padding:.15rem .55rem; border-radius:999px; font-size:.78rem; font-weight:600; }
.badge.match { color:#80ed99; } .badge.star { color:#ffd23f; }
.ptitle { font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:1.12rem; line-height:1.15; color:#fff; text-shadow:0 2px 8px rgba(0,0,0,.6); }
.pyear { color:#d9d3f5; font-size:.8rem; margin:.15rem 0 .35rem; }
.chip { display:inline-block; padding:.08rem .5rem; margin:0 .25rem .25rem 0; border-radius:999px; font-size:.72rem; font-weight:600; border:1px solid; }

/* buttons */
.stButton > button, .stDownloadButton > button {
  border-radius:12px; border:1px solid rgba(255,255,255,.16); background:rgba(255,255,255,.07); color:#f3f0ff; font-weight:600; transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color:#ff3d7f; background:rgba(255,61,127,.18); color:#fff; }
.stButton > button:focus-visible { outline:2px solid #22d3ee; outline-offset:2px; }

/* section headings */
.sec { display:flex; align-items:center; gap:.6rem; margin:1.6rem 0 .8rem; }
.sec .bar { width:6px; height:26px; border-radius:4px; }
.sec h3 { margin:0; font-size:1.45rem; }

@media (prefers-reduced-motion: reduce) { .poster { transition:none; } .poster:hover { transform:none; } }
</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# UI COMPONENTS
# ==================================================
def gradient_for(title):
    h = int(hashlib.md5(title.encode()).hexdigest(), 16)
    a, b = POSTER_GRADIENTS[h % len(POSTER_GRADIENTS)]
    return f"linear-gradient({120 + (h % 5) * 25}deg, {a}, {b})"


def chips_html(genres, limit=3):
    out = ""
    for g in genres[:limit]:
        c = GENRE_COLORS.get(g, "#94a3b8")
        out += f"<span class='chip' style='color:{c};border-color:{c}66;background:{c}22'>{html.escape(g)}</span>"
    return out


def section(title, color="#ff3d7f"):
    st.markdown(
        f"<div class='sec'><div class='bar' style='background:{color}'></div><h3>{html.escape(title)}</h3></div>",
        unsafe_allow_html=True,
    )


def poster_card(i, score=None):
    m = info(i)
    img = poster_url(m["title"])
    bg = f"url('{img}')" if img else gradient_for(m["title"])
    badges = ""
    if score is not None:
        badges += f"<span class='badge match'>{max(0, min(99, round(score * 100)))}% match</span>"
    if m["rating"]:
        badges += f"<span class='badge star'>★ {m['rating']:.1f}</span>"
    year = f"<div class='pyear'>{m['year']}</div>" if m["year"] else ""
    return (
        f"<div class='poster' style=\"background-image:{bg}\">"
        f"<div class='badges'>{badges}</div>"
        f"<div><div class='ptitle'>{html.escape(m['title'])}</div>{year}{chips_html(m['genres'])}</div>"
        f"</div>"
    )


def grid(rows, prefix, ncols=4):
    if not rows:
        st.info("No movies found. Try a different keyword, genre, or movie.")
        return
    for start in range(0, len(rows), ncols):
        cols = st.columns(ncols)
        for col, (i, score) in zip(cols, rows[start:start + ncols]):
            title = TITLES[i]
            with col:
                st.markdown(poster_card(i, score), unsafe_allow_html=True)
                saved = title in st.session_state.watchlist
                st.button(
                    "✓ In watchlist" if saved else "＋ Add to watchlist",
                    key=f"{prefix}_{i}", on_click=toggle_watch, args=(title,),
                    use_container_width=True,
                )


def hero(i):
    m = info(i)
    a, b = POSTER_GRADIENTS[int(hashlib.md5(m["title"].encode()).hexdigest(), 16) % len(POSTER_GRADIENTS)]
    img = poster_url(m["title"])
    bg = f"background-image:url('{img}');background-size:cover;background-position:center 20%;" if img else f"background:linear-gradient(120deg,{a},{b});"
    meta = " ".join(x for x in [m["year"], f"★ {m['rating']:.1f}" if m["rating"] else None] if x)
    overview = f"<p>{html.escape(m['overview'][:230])}{'…' if len(m['overview']) > 230 else ''}</p>" if m["overview"] else ""
    st.markdown(
        f"<div class='hero' style=\"{bg}\">"
        f"<div class='pick'>Tonight's pick {('· ' + meta) if meta else ''}</div>"
        f"<h2>{html.escape(m['title'])}</h2>{chips_html(m['genres'], 4)}{overview}</div>",
        unsafe_allow_html=True,
    )
    c1, c2, _ = st.columns([1.3, 1.3, 4])
    saved = m["title"] in st.session_state.watchlist
    c1.button("✓ In watchlist" if saved else "＋ Add to watchlist", key="hero_add",
              on_click=toggle_watch, args=(m["title"],), use_container_width=True)
    c2.button("🎲 Surprise me", key="hero_surprise", on_click=surprise_me, use_container_width=True)


# ==================================================
# SIDEBAR
# ==================================================
st.sidebar.markdown("### ⚙️ Settings")
top_n = st.sidebar.slider("Results per list", 4, 16, 8, step=4)
ncols = st.sidebar.select_slider("Cards per row", options=[3, 4, 5, 6], value=4)
st.sidebar.markdown(f"💖 **{len(st.session_state.watchlist)}** in your watchlist")
st.sidebar.markdown("---")
st.sidebar.markdown(
    """
**Team Golden Dawn**

- Abhishek Kumar
- Aditya Raj
- Adarsh Yadav

[GitHub repo](https://github.com/abhishekkumar177/movie-recommender)
"""
)

# ==================================================
# HEADER + NAV
# ==================================================
st.markdown("<h1 class='brand'>🎬 Movie<span>Addict</span></h1>", unsafe_allow_html=True)
st.markdown("<div class='tagline'>Tell us what you love. We'll find what to watch next.</div>", unsafe_allow_html=True)
page = st.radio("Navigate", NAV, horizontal=True, label_visibility="collapsed", key="nav")

# ==================================================
# PAGES
# ==================================================
if page == "🏠 Home":
    if st.session_state.surprise is not None:
        featured = st.session_state.surprise
    else:
        day = datetime.date.today().toordinal()
        featured = POP_ORDER[day % min(50, len(POP_ORDER))]
    hero(featured)

    all_genres = {g for gs in movies["_genres"] for g in gs}
    st.markdown(
        f"""<div class='stats'>
        <div class='stat'><b>{len(movies):,}</b><small>movies</small></div>
        <div class='stat'><b>{len(all_genres)}</b><small>genres</small></div>
        <div class='stat'><b>{len(MOODS)}</b><small>moods to browse</small></div>
        <div class='stat'><b>{len(st.session_state.watchlist)}</b><small>in your watchlist</small></div>
        </div>""",
        unsafe_allow_html=True,
    )

    section("Trending now", "#ff3d7f")
    grid(trending(top_n), "home_trend", ncols)

    day_seed = datetime.date.today().toordinal()
    genre_of_day = GENRE_LIST[day_seed % len(GENRE_LIST)]
    section(f"{genre_of_day} picks of the day", GENRE_COLORS[genre_of_day])
    grid(by_genres([genre_of_day], top_n, shuffle_seed=day_seed), "home_gotd", ncols)

elif page == "🎯 For You":
    section("Movies you love", "#22d3ee")
    st.caption("Pick one movie to find similar ones. Pick up to five and we'll blend your taste into one list.")
    picks = st.multiselect("Choose movies", TITLES, placeholder="Start typing a movie name", label_visibility="collapsed")
    picks = picks[:5]
    if picks:
        idxs = [TITLE_TO_IDX[t] for t in picks]
        results = similar_to(idxs, top_n * 2)
        wanted = st.multiselect("Filter by genre", GENRE_LIST, placeholder="All genres")
        if wanted:
            results = [(i, s) for i, s in results if set(wanted) & set(movies.at[i, "_genres"])]
        results = results[:top_n]
        label = "Because you like " + ", ".join(picks) if len(picks) <= 2 else f"Your taste mix of {len(picks)} movies"
        section(label, "#ff3d7f")
        grid(results, "fy", ncols)
    else:
        st.info("Choose a movie above to get recommendations. Or try Surprise me on the Home page.")

elif page == "🔎 Search":
    section("Search the catalog", "#ffd23f")
    mode = st.radio("Search by", ["Plot or keywords", "Genre", "Title"], horizontal=True, key="search_mode")
    if mode == "Genre":
        q = st.multiselect("Genres", GENRE_LIST, placeholder="Pick one or more genres")
        if q:
            grid(by_genres(q, top_n), "s_genre", ncols)
    else:
        hint = "Try: a heist crew plans one last job" if mode == "Plot or keywords" else "Try: Batman"
        q = st.text_input("Search", placeholder=hint, label_visibility="collapsed")
        if q.strip():
            rows = search_by_description(q, top_n) if mode == "Plot or keywords" else search_by_title(q, top_n)
            grid(rows, "s_text", ncols)

elif page == "🔥 Trending":
    section("Popular right now", "#ff9f1c")
    grid(trending(top_n), "trend", ncols)

elif page == "🎭 Genres & Moods":
    section("What's your mood?", "#b86bff")
    mood = st.radio("Mood", list(MOODS.keys()), horizontal=True, label_visibility="collapsed", key="mood")
    c1, _ = st.columns([1, 5])
    c1.button("🔀 Shuffle", on_click=lambda: st.session_state.update(mood_seed=random.randrange(10**6)), key="shuffle")
    grid(by_genres(MOODS[mood], top_n, shuffle_seed=st.session_state.mood_seed), "mood", ncols)

    section("Top movies by genre", "#2ec4b6")
    genre = st.selectbox("Genre", GENRE_LIST, label_visibility="collapsed")
    grid(by_genres([genre], top_n), "genre", ncols)

else:  # Watchlist
    section("Your watchlist", "#ff7eb6")
    wl = st.session_state.watchlist
    if not wl:
        st.info("Nothing saved yet. Use Add to watchlist on any movie card.")
    else:
        grid([(TITLE_TO_IDX[t], None) for t in wl if t in TITLE_TO_IDX], "wl", ncols)
        c1, c2, _ = st.columns([1.4, 1.4, 4])
        c1.download_button("⬇ Download list", "\n".join(wl), file_name="my_watchlist.txt", use_container_width=True)
        c2.button("🗑 Clear all", on_click=clear_watch, use_container_width=True)

        section("Because of your watchlist", "#22d3ee")
        grid(similar_to([TITLE_TO_IDX[t] for t in wl if t in TITLE_TO_IDX][-5:], top_n), "wl_rec", ncols)

# ==================================================
# FOOTER
# ==================================================
st.markdown("---")
st.caption("Built with CountVectorizer and cosine similarity · Streamlit · Golden Dawn internship project")
