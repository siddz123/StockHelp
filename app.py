import pandas as pd
import streamlit as st

from main import (
    fetch_seeking_alpha,
    fetch_yahoo_news,
    label,
    load_finbert,
    score_batch,
)

st.set_page_config(page_title="Stock Sentiment", page_icon="📈", layout="wide")


@st.cache_resource(show_spinner="Loading FinBERT model...")
def get_finbert():
    return load_finbert()


@st.cache_data(ttl=300, show_spinner=False)
def get_headlines(ticker: str):
    return fetch_yahoo_news(ticker) + fetch_seeking_alpha(ticker)


st.title("📈 Stock Sentiment Dashboard")
st.caption("FinBERT-powered news sentiment for any US stock ticker")

with st.form("ticker_form"):
    col1, col2 = st.columns([4, 1])
    ticker = col1.text_input(
        "Stock ticker",
        placeholder="AAPL, NVDA, TSLA, MSFT...",
        label_visibility="collapsed",
    ).strip().upper()
    submitted = col2.form_submit_button("Analyze", use_container_width=True)

if submitted and ticker:
    tokenizer, model, pos_idx, neg_idx = get_finbert()

    with st.spinner(f"Fetching news for {ticker}..."):
        headlines = get_headlines(ticker)

    if not headlines:
        st.warning(f"No headlines found for {ticker}.")
        st.stop()

    with st.spinner("Scoring headlines..."):
        scores = score_batch(
            [h["title"] for h in headlines], tokenizer, model, pos_idx, neg_idx
        )

    avg = sum(scores) / len(scores)
    pos = sum(1 for s in scores if s >= 0.05)
    neg_count = sum(1 for s in scores if s <= -0.05)
    neu = len(scores) - pos - neg_count
    avg_lbl, _ = label(avg)

    st.subheader(f"Results for {ticker}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Headlines", len(headlines))
    c2.metric("Avg score", f"{avg:+.3f}", avg_lbl)
    c3.metric("Positive", pos)
    c4.metric("Neutral", neu)
    c5.metric("Negative", neg_count)

    df = pd.DataFrame(
        [
            {
                "Source": h["source"],
                "Headline": h["title"],
                "Score": s,
                "Sentiment": label(s)[0],
            }
            for h, s in zip(headlines, scores)
        ]
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score", min_value=-1.0, max_value=1.0, format="%.2f"
            ),
            "Headline": st.column_config.TextColumn(width="large"),
        },
    )

    st.caption("Sources: Yahoo Finance, Seeking Alpha RSS · Model: ProsusAI/finbert")
elif submitted:
    st.warning("Please enter a ticker.")
