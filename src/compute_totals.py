"""Compute per-ticker and per-day portfolio value (close_price * shares)."""
from __future__ import annotations

import argparse

import pandas as pd

from db import (
    init_db,
    load_holdings,
    load_prices,
    replace_daily_totals,
)


EMPTY_COLUMNS = ["date", "ticker", "close_price", "shares", "value", "currency"]


def shares_held_on_dates(
    transactions: list[dict], prices: pd.DataFrame
) -> pd.DataFrame:
    """Return a (ticker, date, shares) frame: the net shares held as of each
    price date, given a dated transaction log.

    Shares step up on buy dates and down on sell dates. For every price date we
    take the cumulative net position as of the most recent transaction on or
    before that date (a step function). Dates before a ticker's first
    transaction are omitted, so a ticker only contributes from its first
    purchase. After that, a fully sold-out stretch is kept as explicit 0-share
    rows rather than omitted: downstream pivots forward-fill across market
    holidays, so a missing row would carry the pre-sale value forward and
    overstate the portfolio until the next buy.
    """
    if not transactions or prices.empty:
        return pd.DataFrame(columns=["ticker", "date", "shares"])

    # Work in plain Python str/float. ISO dates (YYYY-MM-DD) sort chronologically
    # as strings, so we can carry the position forward with reindex + ffill and
    # avoid merge_asof / to_datetime — those choke on the PyArrow-backed dtypes
    # that pandas uses on Streamlit Cloud (Python 3.14).
    tx = pd.DataFrame(transactions)
    tx["date"] = tx["date"].astype(str)
    tx["ticker"] = tx["ticker"].astype(str)
    tx["delta"] = [
        s if a == "buy" else -s
        for s, a in zip(tx["shares"].astype(float), tx["action"])
    ]

    price_dates_by_ticker: dict[str, list[str]] = {
        str(t): sorted(str(d) for d in g["date"].unique())
        for t, g in prices.groupby("ticker")
    }

    out: list[tuple[str, str, float]] = []
    for ticker, g in tx.groupby("ticker"):
        pdates = price_dates_by_ticker.get(str(ticker))
        if not pdates:
            continue
        # Cumulative net position on each transaction date (chronological).
        cum = g.groupby("date")["delta"].sum().sort_index().cumsum()
        # Reindex onto (transaction ∪ price) dates, carry forward, then read off
        # the price dates. A buy on a non-trading day takes effect on the next
        # price date; days before the first buy stay NaN and are dropped.
        axis = sorted(set(cum.index) | set(pdates))
        held = cum.reindex(axis).ffill().reindex(pdates)
        held = held.dropna().clip(lower=0.0)
        out.extend((str(ticker), d, float(v)) for d, v in held.items())

    return pd.DataFrame(out, columns=["ticker", "date", "shares"])


def compute_daily_totals(
    holdings: pd.DataFrame | None = None,
    prices: pd.DataFrame | None = None,
    transactions: list[dict] | None = None,
) -> pd.DataFrame:
    """Compute close_price * shares per ticker per day.

    `holdings` and `prices` can be passed in for an in-memory, per-session
    computation (used by the multi-user web app so nothing is read from the
    shared DB). When omitted they fall back to the shared DB tables, which is
    what the CLI scripts rely on.

    When `transactions` (a dated buy/sell log) is supplied, the share count is
    date-aware: each ticker contributes shares held *as of that date*, so a
    holding only adds to the portfolio value from its buy date onward (and
    reflects later top-ups / partial sells). Without it, the current net
    `shares` from `holdings` is applied across the whole price history (the
    legacy "held throughout" behaviour, used for YAML/paste input).
    """
    if holdings is None:
        holdings = load_holdings()
    # With a transaction log, an empty `holdings` just means everything was
    # sold; history while it was held is still computable.
    if holdings.empty and not transactions:
        return pd.DataFrame(columns=EMPTY_COLUMNS)

    if prices is None:
        tickers = list(holdings["ticker"])
        tickers += [t["ticker"] for t in transactions or [] if t["ticker"] not in tickers]
        prices = load_prices(tickers=tickers)
    if prices.empty:
        return pd.DataFrame(columns=EMPTY_COLUMNS)

    prices = prices.rename(columns={"close": "close_price"})
    prices = prices[prices["close_price"].notna() & (prices["close_price"] > 0)]
    # Normalise join-key dtypes to plain str: on Streamlit Cloud pandas hands
    # back PyArrow-backed columns that don't merge cleanly with our str keys.
    prices = prices.copy()
    prices["ticker"] = prices["ticker"].astype(str)
    prices["date"] = prices["date"].astype(str)

    if transactions:
        shares_ts = shares_held_on_dates(transactions, prices)
        merged = prices.merge(shares_ts, on=["ticker", "date"], how="inner")
        # Currency per ticker: from the transactions themselves when present, so
        # fully sold-out tickers (absent from `holdings`) still get one instead
        # of NaN (which downstream TWD conversion would treat as USD).
        cur_map = {
            str(t["ticker"]): t["currency"] for t in transactions if t.get("currency")
        }
        for t, c in zip(holdings["ticker"], holdings["currency"]):
            cur_map.setdefault(str(t), c)
        merged["currency"] = merged["ticker"].map(cur_map)
    else:
        merged = prices.merge(
            holdings[["ticker", "shares", "currency"]],
            on="ticker",
            how="inner",
        )

    merged["value"] = merged["close_price"] * merged["shares"]
    return merged[["date", "ticker", "close_price", "shares", "value", "currency"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute daily_totals from prices x holdings")
    parser.parse_args()

    init_db()
    df = compute_daily_totals()
    n = replace_daily_totals(df)
    print(f"Wrote {n} daily_totals rows.")
    if not df.empty:
        print(f"Range: {df['date'].min()} → {df['date'].max()}")


if __name__ == "__main__":
    main()
