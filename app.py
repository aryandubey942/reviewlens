import pandas as pd
import streamlit as st

st.set_page_config(page_title="ReviewLens", layout="wide")


@st.cache_data(ttl=300)
def load_data():
    return pd.read_csv("data/processed/reviews_scored.csv")


df = load_data()
base_cols = ["Rating", "Review", "sentiment", "confidence"]
theme_cols = [c for c in df.columns if c not in base_cols]

st.sidebar.header("Filters")
low, high = st.sidebar.slider("Star rating", 1, 5, (1, 5))
df = df[(df["Rating"] >= low) & (df["Rating"] <= high)]

neg = df[df["sentiment"] == "NEGATIVE"]

st.title("ReviewLens")
st.caption(f"Sentiment and themes from {len(df)} Starbucks reviews (filtered by star rating in the sidebar)")

c1, c2, c3 = st.columns(3)
c1.metric("Total reviews", len(df))
c2.metric("Negative", f"{(df['sentiment'] == 'NEGATIVE').mean():.0%}")
c3.metric("Average rating", f"{df['Rating'].mean():.2f}")

left, right = st.columns(2)

with left:
    st.subheader("Sentiment split")
    st.bar_chart(df["sentiment"].value_counts())

pos = df[df["sentiment"] == "POSITIVE"]

with right:
    st.subheader("What reviews talk about")
    compare = pd.DataFrame({
        "Negative": neg[theme_cols].sum(),
        "Positive": pos[theme_cols].sum(),
    })
    st.bar_chart(compare)
    st.caption("Keyword matching. A review can count under more than one theme.")

st.subheader("Does the model agree with the stars?")
st.write(pd.crosstab(df["Rating"], df["sentiment"]))
st.caption("Each row is a star rating. A 1-2 star review labelled POSITIVE, or a 4-5 star review labelled NEGATIVE, is a disagreement worth reading.")
st.subheader("Where the model and the stars disagree")
wrong = df[
    ((df["Rating"] <= 2) & (df["sentiment"] == "POSITIVE"))
    | ((df["Rating"] >= 4) & (df["sentiment"] == "NEGATIVE"))
].sort_values("confidence", ascending=False)
st.write(f"{len(wrong)} reviews, most confident first (3-star reviews are left out)")
st.dataframe(wrong[["Rating", "sentiment", "confidence", "Review"]], hide_index=True, width="stretch")

st.subheader("Negative reviews by theme")
choice = st.selectbox("Filter by theme", ["All"] + theme_cols)
shown = neg if choice == "All" else neg[neg[choice]]
st.write(f"{len(shown)} negative reviews")
st.dataframe(shown[["Rating", "Review", "confidence"]], width="stretch")