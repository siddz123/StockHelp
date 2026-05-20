#!/usr/bin/env python3
import sys

import feedparser
import torch
import yfinance as yf
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from transformers import AutoModelForSequenceClassification, AutoTokenizer

FINBERT_MODEL = "ProsusAI/finbert"
console = Console()


def load_finbert():
    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL)
    model.eval()
    label2id = {v.lower(): k for k, v in model.config.id2label.items()}
    return tokenizer, model, label2id["positive"], label2id["negative"]


def fetch_yahoo_news(ticker: str) -> list[dict]:
    try:
        items = yf.Ticker(ticker).news or []
    except Exception as e:
        console.print(f"[red]Yahoo Finance error:[/red] {e}")
        return []

    headlines = []
    for item in items:
        content = item.get("content") if isinstance(item, dict) else None
        title = None
        publisher = None
        if isinstance(content, dict):
            title = content.get("title")
            provider = content.get("provider") or {}
            if isinstance(provider, dict):
                publisher = provider.get("displayName")
        title = title or item.get("title")
        publisher = publisher or item.get("publisher") or "Yahoo Finance"
        if title:
            headlines.append({"title": title, "source": publisher})
    return headlines


def fetch_seeking_alpha(ticker: str) -> list[dict]:
    url = f"https://seekingalpha.com/api/sa/combined/{ticker.upper()}.xml"
    try:
        feed = feedparser.parse(url)
    except Exception:
        return []
    return [{"title": e.title, "source": "Seeking Alpha"} for e in feed.entries[:15]]


def score_batch(texts: list[str], tokenizer, model, pos_idx: int, neg_idx: int) -> list[float]:
    inputs = tokenizer(texts, return_tensors="pt", truncation=True, padding=True, max_length=256)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.nn.functional.softmax(logits, dim=-1)
    return (probs[:, pos_idx] - probs[:, neg_idx]).tolist()


def label(s: float) -> tuple[str, str]:
    if s >= 0.5:
        return "Very Positive", "bright_green"
    if s >= 0.05:
        return "Positive", "green"
    if s > -0.05:
        return "Neutral", "white"
    if s > -0.5:
        return "Negative", "red"
    return "Very Negative", "bright_red"


def main() -> None:
    ticker = console.input("[bold cyan]Enter stock ticker:[/bold cyan] ").strip().upper()
    if not ticker:
        console.print("[red]No ticker entered.[/red]")
        sys.exit(1)

    with console.status("[cyan]Loading FinBERT model (first run downloads ~400MB)..."):
        tokenizer, model, pos_idx, neg_idx = load_finbert()

    with console.status(f"[cyan]Fetching news for {ticker}..."):
        headlines = fetch_yahoo_news(ticker) + fetch_seeking_alpha(ticker)

    if not headlines:
        console.print(f"[yellow]No headlines found for {ticker}.[/yellow]")
        sys.exit(0)

    with console.status("[cyan]Scoring headlines with FinBERT..."):
        scores = score_batch([h["title"] for h in headlines], tokenizer, model, pos_idx, neg_idx)

    table = Table(title=f"Headlines for {ticker}", show_lines=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Source", style="cyan", no_wrap=True)
    table.add_column("Headline")
    table.add_column("Score", justify="right")
    table.add_column("Sentiment", no_wrap=True)

    for i, (h, s) in enumerate(zip(headlines, scores), 1):
        lbl, color = label(s)
        title = h["title"] if len(h["title"]) <= 90 else h["title"][:87] + "..."
        table.add_row(
            str(i),
            h["source"],
            title,
            f"[{color}]{s:+.2f}[/{color}]",
            f"[{color}]{lbl}[/{color}]",
        )

    avg = sum(scores) / len(scores)
    avg_lbl, avg_color = label(avg)
    pos = sum(1 for s in scores if s >= 0.05)
    neg = sum(1 for s in scores if s <= -0.05)
    neu = len(scores) - pos - neg

    summary = (
        f"[bold]Ticker:[/bold] {ticker}\n"
        f"[bold]Headlines analyzed:[/bold] {len(scores)}   [dim](model: FinBERT)[/dim]\n"
        f"[bold]Average score:[/bold] [{avg_color}]{avg:+.3f}[/{avg_color}]   "
        f"[bold]Overall:[/bold] [{avg_color}]{avg_lbl}[/{avg_color}]\n"
        f"[green]Positive:[/green] {pos}   "
        f"[white]Neutral:[/white] {neu}   "
        f"[red]Negative:[/red] {neg}"
    )

    console.print(table)
    console.print(Panel(summary, title="Sentiment Dashboard", border_style=avg_color))


if __name__ == "__main__":
    main()
