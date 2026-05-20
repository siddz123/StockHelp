# StockHelp

A finance-news sentiment analyzer for US stocks. Enter a ticker, get a FinBERT-scored sentiment dashboard of recent headlines — available as both a terminal app and a web dashboard.

## What it does

1. Fetches recent news headlines for any US stock ticker from **Yahoo Finance** and **Seeking Alpha** RSS.
2. Scores each headline with **FinBERT** (`ProsusAI/finbert`) — a BERT model fine-tuned on financial news, so it understands phrases like *"beats estimates"* or *"guidance miss"* that generic sentiment tools score as neutral.
3. Renders a dashboard with per-headline scores and an overall sentiment summary.

## Two interfaces

- **Terminal** (`main.py`) — `rich`-rendered table and summary panel in your shell.
- **Web** (`app.py`) — Streamlit dashboard with sortable table, visual score bars, and metric tiles.

## Tech stack

- Python 3.10+
- [`yfinance`](https://github.com/ranaroussi/yfinance) — Yahoo Finance news
- [`feedparser`](https://feedparser.readthedocs.io) — Seeking Alpha RSS
- [`transformers`](https://huggingface.co/docs/transformers) + [`torch`](https://pytorch.org) — FinBERT inference
- [`rich`](https://github.com/Textualize/rich) — terminal UI
- [`streamlit`](https://streamlit.io) + [`pandas`](https://pandas.pydata.org) — web UI

## Setup

```bash
git clone https://github.com/siddz123/StockHelp.git
cd StockHelp
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The first run downloads the FinBERT model (~400MB) into `~/.cache/huggingface/`. Subsequent runs use the cache.

## Usage

**Terminal:**
```bash
.venv/bin/python main.py
# Enter stock ticker: NVDA
```

**Web dashboard:**
```bash
.venv/bin/streamlit run app.py
# Opens http://localhost:8501 in your browser
```

## Sample output (terminal)

```
                Headlines for NVDA
┏━━━━┳───────────────────┳─────────────────────┳───────┳───────────────┓
┃  # ┃ Source            ┃ Headline            ┃ Score ┃ Sentiment     ┃
┡━━━━╇───────────────────╇─────────────────────╇───────╇───────────────┩
│  1 │ Yahoo Finance     │ Stocks Fall As      │ -0.91 │ Very Negative │
│  2 │ Motley Fool       │ Why Intel Stock     │ +0.28 │ Positive      │
│  3 │ Yahoo Finance     │ Nvidia to report... │ -0.67 │ Very Negative │
└────┴───────────────────┴─────────────────────┴───────┴───────────────┘
╭──────────── Sentiment Dashboard ────────────╮
│ Ticker: NVDA                                │
│ Average score: -0.256   Overall: Negative   │
│ Positive: 2   Neutral: 3   Negative: 5      │
╰─────────────────────────────────────────────╯
```

## Notes & limitations

- **US stocks only** — Yahoo Finance news coverage outside US tickers is spotty.
- **Free sources only** — paywalled outlets (WSJ, FT, CapitalIQ) are not scraped; their terms of service prohibit it.
- **Sentiment ≠ price prediction.** FinBERT measures the *tone* of a headline, not whether the stock will go up. Use as one input, not a trading signal.
- **First run is slow** (~10–30s for the model download); subsequent runs take ~2s.

## License

MIT
