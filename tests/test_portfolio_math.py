"""Regression tests for the portfolio math: sold-out positions, market gain vs
cash flows, time-weighted return, and oversell validation."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from compute_totals import compute_daily_totals, shares_held_on_dates  # noqa: E402
from fetch_prices import aggregate_transactions  # noqa: E402

DATES = [f"2026-01-{d:02d}" for d in range(1, 11)]
FX = pd.DataFrame({"date": DATES, "rate": 30.0})


@pytest.fixture(scope="module")
def app():
    import app as _app  # noqa: E402  (pulls in streamlit at module load)
    return _app


def _px(ticker, closes):
    if not isinstance(closes, list):
        closes = [closes] * len(DATES)
    return pd.DataFrame({"ticker": ticker, "date": DATES, "close": closes})


def _tx(ticker, shares, price, action, d, avg=None, market="TW"):
    return {
        "ticker": ticker, "market": market, "shares": shares, "price": price,
        "action": action, "date": DATES[d], "avg_buy_price": avg,
        "currency": "TWD" if market == "TW" else "USD",
    }


def _totals_twd(app, txs, prices):
    rows = aggregate_transactions(txs)[0]
    holdings = pd.DataFrame(
        rows, columns=["ticker", "market", "shares", "cost_basis", "currency"]
    )
    totals = compute_daily_totals(holdings=holdings, prices=prices, transactions=txs)
    return app.attach_twd_value(totals, FX)


def test_sold_out_stretch_is_zero_not_forward_filled(app):
    # A: buy 10 day0, sell all day3, re-buy 5 day7. C held throughout.
    txs = [
        _tx("A", 10, 100, "buy", 0), _tx("A", 10, 100, "sell", 3, avg=100),
        _tx("A", 5, 100, "buy", 7), _tx("C", 1, 100, "buy", 0),
    ]
    tt = _totals_twd(app, txs, pd.concat([_px("A", 100.0), _px("C", 100.0)]))
    combined = app.combined_twd_series(tt, start_at_first=True).set_index("date")["value_twd"]
    assert combined[DATES[2]] == pytest.approx(1100)
    assert combined[DATES[4]] == pytest.approx(100)   # A sold out → only C
    assert combined[DATES[8]] == pytest.approx(600)


def test_shares_held_keeps_zero_rows_after_sell_out():
    txs = [
        {"ticker": "A", "shares": 10, "action": "buy", "date": DATES[1]},
        {"ticker": "A", "shares": 10, "action": "sell", "date": DATES[3]},
    ]
    held = shares_held_on_dates(txs, _px("A", 100.0))
    by_date = dict(zip(held["date"], held["shares"]))
    assert DATES[0] not in by_date        # before first buy → still absent
    assert by_date[DATES[2]] == 10
    assert by_date[DATES[5]] == 0         # sold out → explicit 0


def test_fully_sold_ticker_counts_while_held_with_its_own_currency(app):
    # B (TW) fully sold on day5 is not in current holdings, but its value must
    # count in TWD while held — not be dropped, nor treated as USD (× FX).
    txs = [
        _tx("A", 10, 100, "buy", 0),
        _tx("B", 10, 50, "buy", 0), _tx("B", 10, 60, "sell", 5, avg=50),
    ]
    tt = _totals_twd(app, txs, pd.concat([_px("A", 100.0), _px("B", 50.0)]))
    combined = app.combined_twd_series(tt, start_at_first=True).set_index("date")["value_twd"]
    assert combined[DATES[0]] == pytest.approx(1000 + 500)
    assert combined[DATES[6]] == pytest.approx(1000)


def test_sell_out_day_gain_uses_that_days_price(app):
    # Price 100 → 110 on the sell-out day: the 10 shares earned +100 that day.
    txs = [_tx("A", 10, 100, "buy", 0), _tx("A", 10, 110, "sell", 3, avg=100)]
    closes = [100.0, 100.0, 100.0, 110.0, 110.0, 110.0, 110.0, 110.0, 110.0, 110.0]
    tt = _totals_twd(app, txs, _px("A", closes))
    gain = app.market_gain_by_ticker(tt)["A"]
    assert gain[DATES[3]] == pytest.approx(100)
    assert gain.fillna(0).sum() == pytest.approx(100)


def test_buying_more_is_not_a_market_gain(app):
    # Flat price; a big purchase on the last day must show 0 gain.
    txs = [_tx("A", 10, 100, "buy", 0), _tx("A", 90, 100, "buy", 9)]
    tt = _totals_twd(app, txs, _px("A", 100.0))
    gain = app.market_gain_by_ticker(tt)["A"]
    assert gain.fillna(0).abs().sum() == pytest.approx(0)


def test_time_weighted_return_ignores_mid_window_deposit(app):
    # 1,000 invested; 100,000 added on day4 at 100; then +1% on day5.
    closes = [100.0] * 5 + [101.0] * 5
    txs = [_tx("A", 10, 100, "buy", 0), _tx("A", 1000, 100, "buy", 4)]
    tt = _totals_twd(app, txs, _px("A", closes))
    gain = app.market_gain_by_ticker(tt).sum(axis=1)
    prev_val = app._pivot0(tt, "value_twd").sum(axis=1).shift()
    assert app.time_weighted_return_pct(gain, prev_val) == pytest.approx(1.0)


def test_time_weighted_return_chains_daily_returns(app):
    gain = pd.Series([10.0, -11.0])          # +10% then -10%
    prev = pd.Series([100.0, 110.0])
    assert app.time_weighted_return_pct(gain, prev) == pytest.approx(-1.0)


def test_oversell_raises():
    with pytest.raises(ValueError, match="exceeds shares held"):
        aggregate_transactions([
            _tx("A", 10, 100, "buy", 0), _tx("A", 15, 120, "sell", 2, avg=100),
        ])


def test_sell_before_any_buy_raises():
    with pytest.raises(ValueError, match="exceeds shares held"):
        aggregate_transactions([
            _tx("A", 5, 120, "sell", 0, avg=100), _tx("A", 10, 100, "buy", 3),
        ])


def test_same_day_buy_then_sell_is_allowed_in_any_row_order():
    # Sell row listed before the buy row on the same date: buys apply first.
    holdings, realized = aggregate_transactions([
        _tx("A", 5, 120, "sell", 0, avg=100), _tx("A", 10, 100, "buy", 0),
    ])
    assert holdings[0]["shares"] == pytest.approx(5)
    assert realized[0]["realized_pl"] == pytest.approx(100)


def test_combined_series_handles_ticker_sold_out_before_window(app):
    # B is 0 for the whole window (sold before it); must not break the anchor.
    tt = pd.DataFrame({
        "date": DATES[:3] * 2,
        "ticker": ["A"] * 3 + ["B"] * 3,
        "value_twd": [100.0, 110.0, 120.0, 0.0, 0.0, 0.0],
    })
    for start_at_first in (True, False):
        out = app.combined_twd_series(tt, start_at_first=start_at_first)
        assert out["value_twd"].tolist() == [100.0, 110.0, 120.0]
