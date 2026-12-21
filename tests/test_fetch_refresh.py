"""Tests for price fetching: close-based staleness (auto refresh), the live
quote taken from chart metadata, concurrent fetch bookkeeping, and the shared
pivot cache."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import db  # noqa: E402
import fetch_prices as fp  # noqa: E402

TPE = ZoneInfo("Asia/Taipei")
NY = ZoneInfo("America/New_York")


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_db(db_path=path)
    return path


# --- latest settled close / staleness ---------------------------------------

def test_tw_close_before_and_after_settle():
    mon_1300 = datetime(2026, 12, 21, 13, 0, tzinfo=TPE)   # Monday, before close
    mon_1400 = datetime(2026, 12, 21, 14, 0, tzinfo=TPE)   # after close + settle
    assert fp.latest_settled_close("TW", mon_1300) == datetime(2026, 12, 18, 13, 50, tzinfo=TPE)
    assert fp.latest_settled_close("TW", mon_1400) == datetime(2026, 12, 21, 13, 50, tzinfo=TPE)


def test_weekend_maps_to_friday_close():
    sun = datetime(2026, 12, 20, 12, 0, tzinfo=TPE)
    assert fp.latest_settled_close("TW", sun) == datetime(2026, 12, 18, 13, 50, tzinfo=TPE)


def test_us_close_uses_new_york_time_including_dst():
    # 2026-07-07 05:00 Taipei = 2026-07-06 17:00 EDT → Monday's close settled.
    now = datetime(2026, 7, 7, 5, 0, tzinfo=TPE)
    assert fp.latest_settled_close("US", now) == datetime(2026, 7, 6, 16, 20, tzinfo=NY)
    # 2026-07-07 04:00 Taipei = 16:00 EDT → not settled yet → previous Friday.
    now = datetime(2026, 7, 7, 4, 0, tzinfo=TPE)
    assert fp.latest_settled_close("US", now) == datetime(2026, 7, 3, 16, 20, tzinfo=NY)


def test_stale_tickers_per_ticker_and_market():
    now = datetime(2026, 12, 21, 14, 0, tzinfo=TPE)  # TW closed today; US last close Fri
    markets = {"0050.TW": "TW", "2330.TW": "TW", "VTI": "US", "NEW": "US"}
    last = {
        "0050.TW": "2026-12-21 10:00",   # before today's TW close → stale
        "2330.TW": "2026-12-21 13:55",   # after today's settled close → fresh
        "VTI": "2026-12-20 09:00",       # after Fri US close (Sat 05:20 TPE) → fresh
    }                                    # NEW never fetched → stale
    assert sorted(fp.stale_tickers(markets, last, now)) == ["0050.TW", "NEW"]


def test_unparseable_timestamp_counts_as_stale():
    now = datetime(2026, 12, 21, 14, 0, tzinfo=TPE)
    assert fp.stale_tickers({"X": "TW"}, {"X": "garbage"}, now) == ["X"]


# --- quote from chart metadata / history parsing ------------------------------

def test_quote_row_uses_exchange_local_date():
    # 16:00 New York on 2026-12-21 is already 12-22 in Taipei/UTC+8.
    t = int(datetime(2026, 12, 21, 16, 0, tzinfo=NY).timestamp())
    meta = {"regularMarketPrice": 301.5, "regularMarketTime": t,
            "exchangeTimezoneName": "America/New_York", "regularMarketDayHigh": 303.0}
    row = fp._quote_row_from_meta("VTI", meta).iloc[0]
    assert row["date"] == "2026-12-21"
    assert row["close"] == 301.5 and row["high"] == 303.0 and row["low"] == 301.5


@pytest.mark.parametrize("meta", [{}, {"regularMarketPrice": 0, "regularMarketTime": 1},
                                  {"regularMarketPrice": 10}])
def test_quote_row_empty_without_usable_quote(meta):
    assert fp._quote_row_from_meta("X", meta).empty


def test_history_to_rows_local_dates_and_drops_bad_closes():
    idx = pd.DatetimeIndex(
        [datetime(2026, 12, d, 9, 0, tzinfo=TPE) for d in (17, 18, 21)], name="Date"
    )
    hist = pd.DataFrame({"Open": [1, 2, 3], "High": [1, 2, 3], "Low": [1, 2, 3],
                         "Close": [10.0, 0.0, 12.0], "Adj Close": [10, 0, 12],
                         "Volume": [5, 5, 5]}, index=idx)
    rows = fp._history_to_rows("0050.TW", hist)
    assert rows["date"].tolist() == ["2026-12-17", "2026-12-21"]
    assert list(rows.columns) == fp.PRICE_COLUMNS


# --- fetch_for_tickers bookkeeping -------------------------------------------

def _hist(ticker, dates, close=100.0):
    return pd.DataFrame({"ticker": ticker, "date": dates, "open": close, "high": close,
                         "low": close, "close": close, "volume": 1})


def test_fetch_appends_newer_quote_and_marks_all_attempted(tmp_db, monkeypatch):
    quote_t = int(datetime(2026, 12, 21, 13, 30, tzinfo=TPE).timestamp())

    def fake_fetch(ticker, start=None, end=None, period=None):
        if ticker == "BAD":
            raise RuntimeError("boom")
        meta = {"regularMarketPrice": 123.0, "regularMarketTime": quote_t,
                "exchangeTimezoneName": "Asia/Taipei"}
        return _hist(ticker, ["2026-12-18"]), meta

    monkeypatch.setattr(fp, "_fetch_history", fake_fetch)
    n = fp.fetch_for_tickers(["0050.TW", "BAD"])
    prices = db.load_prices()
    assert n == 2
    assert prices[["date", "close"]].values.tolist() == [["2026-12-18", 100.0], ["2026-12-21", 123.0]]
    meta = db.get_meta_many(["last_fetch:0050.TW", "last_fetch:BAD", "last_price_fetch"])
    assert set(meta) == {"last_fetch:0050.TW", "last_fetch:BAD", "last_price_fetch"}


def test_fetch_skips_quote_already_covered_by_history(tmp_db, monkeypatch):
    quote_t = int(datetime(2026, 12, 18, 13, 30, tzinfo=TPE).timestamp())
    monkeypatch.setattr(fp, "_fetch_history", lambda t, **kw: (
        _hist(t, ["2026-12-18"], 100.0),
        {"regularMarketPrice": 999.0, "regularMarketTime": quote_t,
         "exchangeTimezoneName": "Asia/Taipei"},
    ))
    fp.fetch_for_tickers(["0050.TW"])
    assert db.load_prices()["close"].tolist() == [100.0]   # history bar kept


def test_incremental_fetch_starts_lookback_days_before_last(tmp_db, monkeypatch):
    db.upsert_prices(_hist("VTI", ["2026-12-10"]))
    seen = {}

    def fake_fetch(ticker, start=None, end=None, period=None):
        seen[ticker] = (start, period)
        return _hist(ticker, []), {}

    monkeypatch.setattr(fp, "_fetch_history", fake_fetch)
    fp.fetch_for_tickers(["VTI", "NEW"])
    assert seen["VTI"] == ("2026-12-07", None)
    assert seen["NEW"] == (None, "max")


def test_tickers_with_prices(tmp_db):
    db.upsert_prices(_hist("A", ["2026-12-18"]))
    assert db.tickers_with_prices(["A", "B"]) == {"A"}
    assert db.tickers_with_prices([]) == set()


# --- shared pivots -------------------------------------------------------------

def test_pivots_match_individual_pivot_tables():
    import app

    tt = pd.DataFrame({
        "date": ["d1", "d1", "d2", "d3"],
        "ticker": ["A", "B", "A", "B"],
        "value_twd": [1.0, 2.0, 3.0, 4.0],
        "shares": [1.0, 1.0, 1.0, 2.0],
    })
    pv = app.Pivots(tt)
    for col in ("value_twd", "shares"):
        expected = tt.pivot_table(index="date", columns="ticker", values=col,
                                  aggfunc="last").sort_index().ffill().fillna(0.0)
        pd.testing.assert_frame_equal(pv.filled0(col), expected, check_names=False)
    assert pv.filled0("shares") is pv.filled0("shares")  # cached
    assert "price_twd" not in pv.columns
