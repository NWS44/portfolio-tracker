"""Fetch daily OHLC from Yahoo Finance for US and TW tickers."""
from __future__ import annotations

import argparse
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

# yfinance (and its native dep curl_cffi) is only needed when we actually hit
# Yahoo to fetch prices. Importing it eagerly means an install/ABI problem on
# the host (e.g. Streamlit Cloud bumping its Python) takes down the ENTIRE app
# at import time — even though parsing holdings and rendering cached prices
# don't need it. So we import it lazily via `_get_yf()` and surface a clear
# error only when a fetch is attempted.
try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore


def _get_yf():
    """Import yfinance on demand. Raises a clear RuntimeError if it (or its
    native dependency curl_cffi) can't be imported in this environment."""
    try:
        import yfinance as yf
    except Exception as e:  # ImportError, or curl_cffi ABI errors, etc.
        raise RuntimeError(
            "yfinance is unavailable in this environment, so prices can't be "
            f"fetched right now ({type(e).__name__}: {e}). Cached prices in the "
            "database still display normally."
        ) from e
    return yf

from db import (
    DB_PATH,
    init_db,
    latest_fx_date,
    latest_price_date,
    load_holdings,
    replace_holdings,
    set_meta,
    set_meta_many,
    upsert_fx_rates,
    upsert_prices,
)

FX_TICKERS = {
    "USDTWD": "TWD=X",
}

# Re-fetch a small window before the last stored date so late corrections
# (split/dividend adjustments, late prints) overwrite stale rows.
INCREMENTAL_LOOKBACK_DAYS = 3

# Yahoo's chart API takes one symbol per request (yf.download is itself just
# threads over per-symbol requests), so we fetch tickers concurrently. Kept
# modest so a large portfolio doesn't trip Yahoo's rate limiting.
MAX_FETCH_WORKERS = 6

# Per-ticker "last fetched" timestamps live in the meta table under this
# prefix (Taipei time, 'YYYY-MM-DD HH:MM'), so staleness is judged per ticker:
# on the shared Streamlit Cloud DB, one user's refresh of their tickers says
# nothing about another user's tickers.
LAST_FETCH_KEY_PREFIX = "last_fetch:"

# Regular-session close per market, in the exchange's own time zone. Data is
# treated as settled a little after the close (closing auction / Yahoo lag).
MARKET_CLOSES = {
    "TW": ("Asia/Taipei", time(13, 30)),
    "US": ("America/New_York", time(16, 0)),
}
CLOSE_SETTLE = timedelta(minutes=20)
# Fallback fixed offsets if the tz database is unavailable (ignores US DST,
# which only shifts the detected close by an hour).
_FALLBACK_OFFSETS = {"Asia/Taipei": 8, "America/New_York": -5}


def _tz(name: str):
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name)
        except Exception:
            pass
    return timezone(timedelta(hours=_FALLBACK_OFFSETS.get(name, 0)))


def latest_settled_close(market: str, now: datetime) -> datetime | None:
    """Most recent weekday close (+ settle time) of `market` at or before `now`
    (aware datetime). Exchange holidays aren't modelled: on a holiday this
    returns that day's would-be close, which only costs one cheap incremental
    fetch."""
    if market not in MARKET_CLOSES:
        return None
    tz_name, close_t = MARKET_CLOSES[market]
    local_now = now.astimezone(_tz(tz_name))
    day = local_now.date()
    for _ in range(8):
        settled = datetime.combine(day, close_t, tzinfo=_tz(tz_name)) + CLOSE_SETTLE
        if day.weekday() < 5 and settled <= local_now:
            return settled
        day -= timedelta(days=1)
    return None


def _parse_taipei(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%d %H:%M").replace(tzinfo=_tz("Asia/Taipei"))
    except ValueError:
        return None


def stale_tickers(
    market_by_ticker: dict[str, str],
    last_fetch_by_ticker: dict[str, str],
    now: datetime | None = None,
) -> list[str]:
    """Tickers whose last fetch predates their market's latest settled close
    (or that were never fetched) — i.e. a new close exists that we don't have."""
    now = now or datetime.now(timezone.utc)
    out = []
    for ticker, market in market_by_ticker.items():
        last = _parse_taipei(last_fetch_by_ticker.get(ticker))
        close = latest_settled_close(market, now)
        if last is None or (close is not None and last < close):
            out.append(ticker)
    return out


def _taipei_now_str() -> str:
    """Return current Taipei time as 'YYYY-MM-DD HH:MM' (24hr)."""
    return datetime.now(_tz("Asia/Taipei")).strftime("%Y-%m-%d %H:%M")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOLDINGS = ROOT / "config" / "holdings.yaml"


def parse_holdings_yaml(content: str) -> list[dict]:
    """Parse holdings.yaml content (string) into a list of dicts."""
    data = yaml.safe_load(content) or {}
    rows = data.get("holdings", [])
    for r in rows:
        r.setdefault("cost_basis", None)
        r.setdefault("currency", "USD" if r.get("market") == "US" else "TWD")
    return rows


TX_REQUIRED_COLS = ("ticker", "market", "shares", "price", "action", "date")


def parse_transactions_csv(content: str) -> list[dict]:
    """Parse a CSV transaction log into a list of transaction dicts.

    Required columns (case-insensitive, comma-separated):
      ticker, market, shares, price, action, date

    Optional column:
      avg_buy_price — required on rows where action is 'sell'/'sale'.

    `action` accepts 'buy', 'b', 'sell', 'sale', or 's'. `date` is YYYY-MM-DD.
    Currency is inferred from market (US→USD, TW→TWD).
    """
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        return []

    headers = {h.strip().lower(): h for h in reader.fieldnames if h}
    missing = [c for c in TX_REQUIRED_COLS if c not in headers]
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {', '.join(missing)}. "
            f"Expected: {', '.join(TX_REQUIRED_COLS)}, [avg_buy_price]."
        )

    transactions: list[dict] = []
    for row_num, raw in enumerate(reader, start=2):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items()}
        if not row.get("ticker"):
            continue  # silently skip empty rows

        ticker = row["ticker"].upper()
        market = row.get("market", "").upper()
        if market not in ("US", "TW"):
            raise ValueError(f"Row {row_num}: market must be US or TW (got {market!r}).")

        try:
            shares = float(row["shares"])
            price = float(row["price"])
        except ValueError as e:
            raise ValueError(f"Row {row_num}: invalid shares/price — {e}")
        if shares <= 0:
            raise ValueError(f"Row {row_num}: shares must be positive.")
        # price == 0 is allowed (e.g. free RSU / stock grant with zero cost);
        # only a negative price is invalid.
        if price < 0:
            raise ValueError(f"Row {row_num}: price cannot be negative.")

        action_raw = row.get("action", "").lower()
        if action_raw in ("buy", "b"):
            action = "buy"
        elif action_raw in ("sell", "sale", "s"):
            action = "sell"
        else:
            raise ValueError(f"Row {row_num}: action must be buy/sell (got {action_raw!r}).")

        try:
            tx_date = datetime.strptime(row["date"], "%Y-%m-%d").date().isoformat()
        except ValueError:
            raise ValueError(f"Row {row_num}: date must be YYYY-MM-DD (got {row.get('date')!r}).")

        avg_buy_price = None
        if action == "sell":
            avg_str = row.get("avg_buy_price", "")
            if not avg_str:
                raise ValueError(
                    f"Row {row_num}: sell rows require an avg_buy_price column "
                    f"(the average cost of the shares being sold)."
                )
            try:
                avg_buy_price = float(avg_str)
            except ValueError:
                raise ValueError(f"Row {row_num}: invalid avg_buy_price {avg_str!r}.")
            if avg_buy_price < 0:
                raise ValueError(f"Row {row_num}: avg_buy_price cannot be negative.")

        transactions.append({
            "ticker": ticker,
            "market": market,
            "shares": shares,
            "price": price,
            "action": action,
            "date": tx_date,
            "avg_buy_price": avg_buy_price,
            "currency": "USD" if market == "US" else "TWD",
        })

    return transactions


def aggregate_transactions(transactions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Roll up a transaction log into current holdings + realized P&L per ticker.

    Net shares = buys − sells. Cost basis of remaining shares is the weighted
    average of buys minus the cost already removed by sells (sell_shares ×
    avg_buy_price). Tickers that net to zero are omitted from holdings but
    still appear in the realized P&L list.

    Raises ValueError if a sell ever takes the running position below zero
    (selling shares that were never bought). Same-day buys are applied before
    same-day sells.

    Returns (holdings_rows, realized_summary).
    """
    by_ticker: dict[str, dict] = {}
    running: dict[str, float] = {}
    ordered = sorted(
        transactions,
        key=lambda t: (t["ticker"], t["date"], 0 if t["action"] == "buy" else 1),
    )
    for tx in ordered:
        delta = tx["shares"] if tx["action"] == "buy" else -tx["shares"]
        running[tx["ticker"]] = running.get(tx["ticker"], 0.0) + delta
        if running[tx["ticker"]] < -1e-6:
            raise ValueError(
                f"{tx['ticker']}: sell on {tx['date']} exceeds shares held "
                f"(position would be {running[tx['ticker']]:,.4g}). "
                f"Check for a missing buy row or a typo in shares."
            )
        agg = by_ticker.setdefault(tx["ticker"], {
            "ticker": tx["ticker"],
            "market": tx["market"],
            "currency": tx["currency"],
            "bought_shares": 0.0,
            "buy_cost": 0.0,
            "sold_shares": 0.0,
            "sold_cost": 0.0,  # Σ sold_shares × avg_buy_price
            "proceeds": 0.0,   # Σ sold_shares × sale_price
        })
        if tx["action"] == "buy":
            agg["bought_shares"] += tx["shares"]
            agg["buy_cost"] += tx["shares"] * tx["price"]
        else:
            agg["sold_shares"] += tx["shares"]
            agg["sold_cost"] += tx["shares"] * (tx["avg_buy_price"] or 0.0)
            agg["proceeds"] += tx["shares"] * tx["price"]

    holdings: list[dict] = []
    realized: list[dict] = []
    for agg in by_ticker.values():
        net_shares = agg["bought_shares"] - agg["sold_shares"]
        if net_shares > 1e-9:
            remaining_cost = agg["buy_cost"] - agg["sold_cost"]
            cost_basis = remaining_cost / net_shares if net_shares > 0 else 0.0
            holdings.append({
                "ticker": agg["ticker"],
                "market": agg["market"],
                "shares": net_shares,
                "cost_basis": cost_basis,
                "currency": agg["currency"],
            })
        if agg["sold_shares"] > 0:
            realized.append({
                "ticker": agg["ticker"],
                "currency": agg["currency"],
                "shares_sold": agg["sold_shares"],
                "proceeds": agg["proceeds"],
                "cost": agg["sold_cost"],
                "realized_pl": agg["proceeds"] - agg["sold_cost"],
            })

    return holdings, realized


def load_holdings_yaml(path: Path = DEFAULT_HOLDINGS) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return parse_holdings_yaml(f.read())


def sync_holdings_from_yaml(path: Path = DEFAULT_HOLDINGS) -> int:
    rows = load_holdings_yaml(path)
    return replace_holdings(rows)


def sync_holdings_from_rows(rows: list[dict]) -> int:
    """Sync holdings from a parsed list of dicts (e.g. from uploaded YAML)."""
    return replace_holdings(rows)


PRICE_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume"]


def _quote_row_from_meta(ticker: str, meta: dict) -> pd.DataFrame:
    """Latest quote (regularMarketPrice at regularMarketTime) as a one-row
    price frame, read from the chart metadata Yahoo returns with every history
    request — so it costs no extra request (the old `.info` lookup was a
    separate, much slower quoteSummary call). The daily OHLC series can lag
    a few hours after the close; this fills that gap.
    Returns an empty DataFrame if the metadata has no usable quote."""
    price = meta.get("regularMarketPrice")
    market_time = meta.get("regularMarketTime")
    if not price or price <= 0 or not isinstance(market_time, (int, float)):
        return pd.DataFrame()
    tz = _tz(meta["exchangeTimezoneName"]) if meta.get("exchangeTimezoneName") else timezone.utc
    dt = datetime.fromtimestamp(market_time, tz=tz)
    return pd.DataFrame([{
        "ticker": ticker,
        "date": dt.strftime("%Y-%m-%d"),
        "open": meta.get("regularMarketOpen") or price,
        "high": meta.get("regularMarketDayHigh") or price,
        "low": meta.get("regularMarketDayLow") or price,
        "close": float(price),
        "volume": meta.get("regularMarketVolume") or 0,
    }])


def _history_to_rows(ticker: str, df: pd.DataFrame | None) -> pd.DataFrame:
    """yfinance history frame → long-form price rows for the DB. Drops rows
    with null or zero close (market holidays / bad data)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    # Exchange-local calendar date (the index is tz-aware in the exchange's tz).
    df["date"] = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in df["date"]]
    df["ticker"] = ticker
    for col in PRICE_COLUMNS:
        if col not in df.columns:
            df[col] = None
    df = df[PRICE_COLUMNS]
    return df[df["close"].notna() & (df["close"] > 0)]


def _fetch_history(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    period: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """One request for one ticker: daily history plus the chart metadata that
    comes back in the same response. Use either (start, end) or `period`."""
    yf = _get_yf()
    tk = yf.Ticker(ticker)
    kwargs = dict(auto_adjust=False, actions=False)
    if period:
        hist = tk.history(period=period, **kwargs)
    else:
        hist = tk.history(start=start, end=end, **kwargs)
    try:
        # Raw chart `meta` stored by history() itself. (get_history_metadata()
        # would fire an extra intraday request to add trading periods.)
        meta = dict(tk._lazy_load_price_history()._history_metadata or {})
    except Exception:
        meta = {}
    return _history_to_rows(ticker, hist), meta


def _download_one(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    period: str | None = None,
) -> pd.DataFrame:
    """Download one ticker's daily history as DB-ready rows (no live quote)."""
    return _fetch_history(ticker, start=start, end=end, period=period)[0]


def fetch_fx_rates(
    pairs: dict[str, str] | None = None,
    full_refresh: bool = False,
    max_history: bool = False,
) -> int:
    """Pull FX rates (default USDTWD via TWD=X). Stores daily close as the rate.
    First fetch (or max_history) pulls period='max'; otherwise incremental.
    """
    init_db()
    pairs = pairs or FX_TICKERS
    today = date.today()
    end = (today + timedelta(days=1)).isoformat()
    total = 0

    for pair, yf_symbol in pairs.items():
        period: str | None = None
        start: str | None = None

        if max_history:
            period = "max"
        else:
            last = latest_fx_date(pair)
            if last is None:
                period = "max"
            elif full_refresh:
                period = "max"
            else:
                last_d = datetime.strptime(last, "%Y-%m-%d").date()
                if last_d.isoformat() > today.isoformat():
                    print(f"[skip] FX {pair} — already current ({last})")
                    continue
                start = (last_d - timedelta(days=INCREMENTAL_LOOKBACK_DAYS)).isoformat()

        try:
            df = _download_one(yf_symbol, start=start, end=end if start else None, period=period)
        except Exception as e:
            print(f"[error] FX {pair}: {e}")
            continue

        if df.empty:
            label = f"period={period}" if period else f"{start} → {end}"
            print(f"[empty] FX {pair} — no rows ({label})")
            continue

        out = pd.DataFrame({
            "pair": pair,
            "date": df["date"],
            "rate": df["close"],
        }).dropna(subset=["rate"])
        out = out[out["rate"] > 0]
        n = upsert_fx_rates(out)
        total += n
        print(f"[ok]   FX {pair}: {n} rows ({out['date'].min()} → {out['date'].max()})")

    set_meta("last_fx_fetch", _taipei_now_str())
    return total


def fetch_for_tickers(
    tickers: list[str],
    full_refresh: bool = False,
    max_history: bool = False,
) -> int:
    """Pull prices for given tickers. By default:
    - first time we see a ticker → period='max' (all history Yahoo has)
    - subsequent runs → incremental from the last stored date
    full_refresh re-pulls the existing range; max_history forces period='max' for everyone.
    """
    init_db()
    today = date.today()
    end = (today + timedelta(days=1)).isoformat()
    tickers = list(dict.fromkeys(tickers))  # de-dup, keep order

    # 1. Decide each ticker's range (DB reads stay on this thread).
    plans: dict[str, tuple[str | None, str | None]] = {}  # ticker → (start, period)
    for t in tickers:
        last = None if (max_history or full_refresh) else latest_price_date(t)
        if last is None:
            plans[t] = (None, "max")
            continue
        last_d = datetime.strptime(last, "%Y-%m-%d").date()
        if last_d > today:
            print(f"[skip] {t} — already current ({last})")
            continue
        plans[t] = ((last_d - timedelta(days=INCREMENTAL_LOOKBACK_DAYS)).isoformat(), None)

    # 2. Fetch concurrently: one request per ticker returns both the history
    #    and the live quote (chart metadata).
    def _job(t: str):
        start, period = plans[t]
        try:
            df, meta = _fetch_history(t, start=start, end=end if start else None, period=period)
        except Exception as e:
            return t, None, e
        quote_df = _quote_row_from_meta(t, meta)
        if not quote_df.empty:
            quote_date = quote_df["date"].iloc[0]
            if df.empty or quote_date > df["date"].max():
                df = pd.concat([df, quote_df], ignore_index=True)
                print(f"[live] {t} — added live quote for {quote_date} (close={quote_df['close'].iloc[0]})")
        return t, df, None

    results = []
    if plans:
        with ThreadPoolExecutor(max_workers=min(MAX_FETCH_WORKERS, len(plans))) as pool:
            results = list(pool.map(_job, plans))

    # 3. Write results (SQLite writes on this thread).
    total = 0
    for t, df, err in results:
        if err is not None:
            print(f"[error] {t}: {err}")
            continue
        if df.empty:
            start, period = plans[t]
            label = f"period={period}" if period else f"{start} → {end}"
            print(f"[empty] {t} — no rows ({label})")
            continue
        n = upsert_prices(df)
        total += n
        print(f"[ok]   {t}: {n} rows ({df['date'].min()} → {df['date'].max()})")

    # Mark every attempted ticker as fetched (even on error/empty) so the
    # auto-refresh doesn't hammer Yahoo for a delisted or bad symbol.
    now_s = _taipei_now_str()
    set_meta_many({LAST_FETCH_KEY_PREFIX + t: now_s for t in tickers})
    set_meta("last_price_fetch", now_s)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch stock prices for holdings")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_HOLDINGS,
        help="Path to holdings.yaml",
    )
    parser.add_argument(
        "--full-refresh",
        action="store_true",
        help="Re-download full history (period='max') even if data exists",
    )
    parser.add_argument(
        "--max-history",
        action="store_true",
        help="Force period='max' for every ticker (alias of --full-refresh)",
    )
    parser.add_argument(
        "--tickers",
        nargs="*",
        help="Only fetch these tickers (default: all from holdings.yaml)",
    )
    args = parser.parse_args()

    init_db()
    n = sync_holdings_from_yaml(args.config)
    print(f"Synced {n} holdings from {args.config}")

    holdings = load_holdings()
    if args.tickers:
        tickers = args.tickers
    else:
        tickers = holdings["ticker"].tolist()
    if not tickers:
        print("No holdings found — edit config/holdings.yaml first.")
        return

    full = args.full_refresh or args.max_history
    rows = fetch_for_tickers(tickers, full_refresh=full, max_history=args.max_history)
    fx_rows = fetch_fx_rates(full_refresh=full, max_history=args.max_history)
    print(f"Done — wrote {rows} price rows and {fx_rows} FX rows to {DB_PATH}")


if __name__ == "__main__":
    main()
