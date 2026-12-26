import pandas as pd
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.themes import tag_themes

st.set_page_config(page_title="ReviewLens", layout="wide")

BASE_COLS = ["Time", "Rating", "Review", "sentiment", "confidence"]


def load_sample():
    sample = pd.read_csv("data/sample/sample_reviews.csv")
    return sample.rename(columns={"review": "Review", "rating": "Rating"})


@st.cache_data(ttl=300)
def load_feedback(url):
    """Read Google Form responses published as CSV. Needs Rating and Review columns."""
    form = pd.read_csv(url)
    data = form[["Rating", "Review"]].copy()
    data["Rating"] = pd.to_numeric(data["Rating"], errors="coerce")
    data = data[data["Rating"].between(1, 5)].dropna()
    data["Review"] = data["Review"].astype(str)
    if "Timestamp" in form.columns:  # Google Forms adds this to every response
        data.insert(0, "Time", form.loc[data.index, "Timestamp"])
    return data


def feedback_url():
    try:
        return st.secrets.get("FEEDBACK_CSV_URL")
    except FileNotFoundError:
        return None


def read_upload(file):
    try:
        return pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="latin-1")


@st.cache_data(max_entries=5)
def score(data):
    """Add VADER sentiment and keyword themes to a Review (+ optional Rating) table."""
    analyzer = SentimentIntensityAnalyzer()
    compound = data["Review"].map(lambda t: analyzer.polarity_scores(t)["compound"])
    out = data.copy()
    out["sentiment"] = "NEUTRAL"
    out.loc[compound >= 0.05, "sentiment"] = "POSITIVE"
    out.loc[compound <= -0.05, "sentiment"] = "NEGATIVE"
    out["confidence"] = compound.abs()
    return out.assign(**tag_themes(out["Review"]))


st.sidebar.header("Your data")
upload = st.sidebar.file_uploader("Upload a CSV of reviews", type="csv")

live = None
url = feedback_url()
if upload is None and url:
    try:
        live = load_feedback(url)
    except Exception:  # bad link, network problem or renamed form question
        st.sidebar.warning("Could not load the feedback form responses, so sample data is shown.")

if upload is None and live is not None and not live.empty:
    df = score(live)
    source = "feedback form responses"
elif upload is None:
    df = score(load_sample())
    source = "sample reviews"
else:
    try:
        raw = read_upload(upload)
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        st.error("Could not read that file. Please check that it is a CSV with a header row.")
        st.stop()
    cols = list(raw.columns)
    guess = next((i for i, c in enumerate(cols) if "review" in c.lower() or "text" in c.lower()), 0)
    text_col = st.sidebar.selectbox("Review text column", cols, index=guess)
    options = ["(none)"] + cols
    guess = next((i for i, c in enumerate(options) if "rating" in c.lower() or "star" in c.lower()), 0)
    rating_col = st.sidebar.selectbox("Star rating column (1-5, optional)", options, index=guess)

    data = pd.DataFrame({"Review": raw[text_col]})
    if rating_col != "(none)":
        rating = pd.to_numeric(raw[rating_col], errors="coerce")
        if rating.dropna().between(1, 5).all() and rating.notna().any():
            data["Rating"] = rating
        else:
            st.sidebar.warning("That column is not a 1-5 rating, so it is ignored.")
    data = data.dropna()
    data["Review"] = data["Review"].astype(str)
    if data.empty:
        st.error("No reviews found in the selected column.")
        st.stop()
    df = score(data)
    source = "uploaded reviews"

has_rating = "Rating" in df.columns
theme_cols = [c for c in df.columns if c not in BASE_COLS]

if has_rating:
    st.sidebar.header("Filters")
    low, high = st.sidebar.slider("Star rating", 1, 5, (1, 5))
    df = df[(df["Rating"] >= low) & (df["Rating"] <= high)]

st.title("ReviewLens")
if source == "sample reviews":
    st.info(
        "This is sample data (made-up cafe reviews) to show how your results will look. "
        "Upload your CSV in the sidebar, with a review column and an optional 1-5 rating."
    )
st.caption(f"Sentiment and themes from {len(df)} {source}")
if source != "sample reviews":
    st.info(
        "Reviews are scored with VADER, a quick rule-based English model. "
        "It is less reliable on long or mixed reviews. Themes are tuned for cafe reviews."
    )
if df.empty:
    st.warning("No reviews match this filter.")
    st.stop()

neg = df[df["sentiment"] == "NEGATIVE"]
pos = df[df["sentiment"] == "POSITIVE"]

c1, c2, c3 = st.columns(3)
c1.metric("Total reviews", len(df))
c2.metric("Negative", f"{len(neg) / len(df):.0%}")
if has_rating:
    c3.metric("Average rating", f"{df['Rating'].mean():.2f}")

left, right = st.columns(2)

with left:
    st.subheader("Sentiment split")
    st.bar_chart(df["sentiment"].value_counts())

with right:
    st.subheader("What reviews talk about")
    st.bar_chart(pd.DataFrame({
        "Negative": neg[theme_cols].sum(),
        "Positive": pos[theme_cols].sum(),
    }))
    st.caption("Keyword matching. A review can count under more than one theme.")

columns = [c for c in ["Time", "Rating", "sentiment", "confidence", "Review"] if c in df.columns]

if has_rating:
    st.subheader("Does the model agree with the stars?")
    st.write(pd.crosstab(df["Rating"], df["sentiment"]))

    st.subheader("Where the model and the stars disagree")
    wrong = df[
        ((df["Rating"] <= 2) & (df["sentiment"] == "POSITIVE"))
        | ((df["Rating"] >= 4) & (df["sentiment"] == "NEGATIVE"))
    ].sort_values("confidence", ascending=False)
    st.write(f"{len(wrong)} reviews, most confident first (3-star reviews are left out)")
    st.dataframe(wrong[columns], hide_index=True, width="stretch")

st.subheader("Negative reviews by theme")
choice = st.selectbox("Filter by theme", ["All"] + theme_cols)
shown = neg if choice == "All" else neg[neg[choice]]
st.write(f"{len(shown)} negative reviews")
st.dataframe(shown[columns], hide_index=True, width="stretch")
