import pandas as pd
import streamlit as st

from main import (
    fetch_seeking_alpha,
    fetch_yahoo_news,
    label,
    load_finbert,
    score_batch,
)

st.set_page_config(page_title="Stock Sentiment", layout="wide")

st.markdown(
    """
    <style>
    /* Apply Georgia only to specific text elements — NOT universally —
       so icon-font widgets (Glide menu icons, etc.) keep their proper font */
    .stApp,
    h1, h2, h3, h4, h5, h6,
    p, label,
    .stMarkdown,
    [data-testid="stCaptionContainer"],
    .stTextInput input,
    .stButton button,
    [data-testid="stFormSubmitButton"] button,
    [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricDelta"] {
        font-family: Georgia, "Times New Roman", serif !important;
    }

    /* Page background — dark teal terminal everywhere */
    html, body,
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    .main,
    .block-container,
    section.main {
        background-color: #2b6777 !important;
        color: #f2f2f2 !important;
    }

    /* Kill the Streamlit chrome — header, theme toggle, hamburger menu, footer */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    #MainMenu,
    footer,
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"] {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }

    /* Title — Bloomberg-style header bar */
    h1 {
        font-size: 2.6rem !important;
        font-weight: bold !important;
        text-align: left !important;
        letter-spacing: 3px !important;
        text-transform: uppercase !important;
        color: #f2f2f2 !important;
        margin: 0 0 0.25rem 0 !important;
        padding: 0.5rem 0 0.75rem 0 !important;
        border-bottom: 2px solid #52ab98 !important;
    }
    h2, h3, h4 {
        color: #52ab98 !important;
        text-transform: uppercase !important;
        letter-spacing: 2px !important;
        font-size: 1.15rem !important;
        font-weight: bold !important;
        border-left: 3px solid #52ab98 !important;
        padding-left: 0.6rem !important;
        margin-top: 1.5rem !important;
    }

    /* Subtitle / caption */
    [data-testid="stCaptionContainer"] {
        color: #c8d8e4 !important;
        font-style: italic !important;
        font-size: 0.95rem !important;
        letter-spacing: 1px !important;
        margin: 0 0 1.5rem 0 !important;
    }

    /* Body / labels / paragraph text on dark bg */
    p, label, .stMarkdown {
        color: #f2f2f2 !important;
    }

    /* Input field */
    .stTextInput input {
        background-color: #f2f2f2 !important;
        border: 1px solid #52ab98 !important;
        border-radius: 0 !important;
        color: #2b6777 !important;
        font-weight: bold !important;
        letter-spacing: 2px !important;
        text-transform: uppercase !important;
    }

    /* Button — sage green, no hover fade */
    .stButton button,
    [data-testid="stFormSubmitButton"] button,
    button[kind="primaryFormSubmit"],
    button[kind="secondaryFormSubmit"] {
        background-color: #52ab98 !important;
        background-image: none !important;
        color: #ffffff !important;
        border: 1px solid #52ab98 !important;
        border-radius: 0 !important;
        font-weight: bold !important;
        letter-spacing: 2px !important;
        text-transform: uppercase !important;
        transition: none !important;
    }
    .stButton button:hover,
    .stButton button:focus,
    .stButton button:active,
    [data-testid="stFormSubmitButton"] button:hover,
    [data-testid="stFormSubmitButton"] button:focus,
    [data-testid="stFormSubmitButton"] button:active {
        background-color: #52ab98 !important;
        background-image: none !important;
        color: #ffffff !important;
        border: 1px solid #52ab98 !important;
        box-shadow: none !important;
        outline: none !important;
    }

    /* Metric tiles — terminal-style data cards */
    [data-testid="stMetric"] {
        background-color: #1f4d59 !important;
        padding: 14px 16px !important;
        border-radius: 0 !important;
        border: 1px solid #52ab98 !important;
        border-left: 4px solid #52ab98 !important;
    }
    [data-testid="stMetricValue"] {
        color: #f2f2f2 !important;
        font-size: 1.6rem !important;
        font-weight: bold !important;
    }
    [data-testid="stMetricLabel"] {
        color: #52ab98 !important;
        text-transform: uppercase !important;
        letter-spacing: 2px !important;
        font-size: 0.75rem !important;
        font-weight: bold !important;
    }
    [data-testid="stMetricDelta"] { color: #c8d8e4 !important; }

    /* Dataframe — Bloomberg-style data table */
    [data-testid="stDataFrame"] {
        border: 1px solid #52ab98 !important;
        --gdg-bg-cell: #1f4d59;
        --gdg-bg-cell-medium: #245766;
        --gdg-bg-header: #2b6777;
        --gdg-bg-header-has-focus: #52ab98;
        --gdg-bg-header-hovered: #3a8175;
        --gdg-bg-bubble: #52ab98;
        --gdg-bg-bubble-selected: #c8d8e4;
        --gdg-border-color: #52ab98;
        --gdg-drilldown-border: #52ab98;
        --gdg-link-color: #c8d8e4;
        --gdg-text-dark: #f2f2f2;
        --gdg-text-medium: #c8d8e4;
        --gdg-text-light: #c8d8e4;
        --gdg-text-bubble: #2b6777;
        --gdg-text-header: #f2f2f2;
        --gdg-text-group-header: #52ab98;
        --gdg-text-header-selected: #ffffff;
        --gdg-accent-color: #52ab98;
        --gdg-accent-fg: #ffffff;
        --gdg-accent-light: #245766;
        --gdg-horizontal-border-color: #52ab98;
        --gdg-font-family: Georgia, "Times New Roman", serif;
        --gdg-header-font-style: bold 13px;
        --gdg-base-font-style: 13px;
    }
    [data-testid="stDataFrame"] * {
        font-family: Georgia, "Times New Roman", serif !important;
    }

    /* Dataframe toolbar (search / download / fullscreen icon buttons) */
    [data-testid="stElementToolbar"],
    [data-testid="stElementToolbarButton"] {
        font-size: 14px !important;
        line-height: 1 !important;
    }
    [data-testid="stElementToolbar"] button,
    [data-testid="stElementToolbarButton"] button {
        width: 32px !important;
        height: 32px !important;
        padding: 4px !important;
        font-size: 14px !important;
        line-height: 1 !important;
        background-color: transparent !important;
        border: none !important;
        color: #f2f2f2 !important;
        letter-spacing: normal !important;
        text-transform: none !important;
    }
    [data-testid="stElementToolbar"] button:hover,
    [data-testid="stElementToolbarButton"] button:hover {
        background-color: #245766 !important;
        color: #52ab98 !important;
    }
    [data-testid="stElementToolbar"] svg,
    [data-testid="stElementToolbarButton"] svg {
        width: 16px !important;
        height: 16px !important;
    }

    /* Glide DataGrid column menu — leave fonts alone (so icons render properly),
       just ensure normal text spacing */
    [role="menuitem"] {
        letter-spacing: normal !important;
        text-transform: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading FinBERT model...")
def get_finbert():
    return load_finbert()


@st.cache_data(ttl=300, show_spinner=False)
def get_headlines(ticker: str):
    return fetch_yahoo_news(ticker) + fetch_seeking_alpha(ticker)


st.title("Stock Sentiment Dashboard")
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
