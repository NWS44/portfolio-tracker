"""Streamlit dashboard for the stock-price portfolio tracker."""
from __future__ import annotations

import copy
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_local_storage import LocalStorage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from compute_totals import compute_daily_totals  # noqa: E402
from db import (  # noqa: E402
    get_meta,
    get_meta_many,
    init_db,
    load_fx_rates,
    load_prices,
    tickers_with_prices,
)
from fetch_prices import (  # noqa: E402
    LAST_FETCH_KEY_PREFIX,
    aggregate_transactions,
    stale_tickers,
    fetch_for_tickers,
    fetch_fx_rates,
    parse_holdings_yaml,
    parse_transactions_csv,
)

LOCAL_HOLDINGS_PATH = ROOT / "config" / "holdings.yaml"

st.set_page_config(
    page_title="Portfolio Tracker",
    page_icon="🕹️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Retro arcade theme: pixel fonts (Press Start 2P for headings/buttons, VT323
# for body text and numbers), neon green/pink palette, chunky "8-bit" borders
# with hard drop-shadows, and a faint CRT scanline overlay.
# ---------------------------------------------------------------------------
NEON_GREEN = "#00ff9d"
NEON_RED = "#ff2e63"

GAME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=VT323&display=swap');

/* Explicit background so switching themes swaps the page color too. */
html, body, .stApp, [data-testid="stAppViewContainer"] { background: #0d0221; }
[data-testid="stHeader"] { background: #0d0221; }

/* Body text: VT323 is a readable pixel font, so bump the size up. */
html, body, .stMarkdown, .stCaption, [data-testid="stWidgetLabel"] p,
.stTextArea textarea, .stDataFrame, .stMetric {
    font-family: 'VT323', monospace !important;
    font-size: 1.15rem;
}

/* Headings, buttons, tabs: chunky arcade font. */
h1, h2, h3 {
    font-family: 'Press Start 2P', monospace !important;
    color: #00ff9d !important;
    text-shadow: 0 0 8px rgba(0, 255, 157, 0.7), 3px 3px 0 #ff2e63;
}
h1 { font-size: 1.7rem !important; line-height: 1.5 !important; }
h2 { font-size: 1.1rem !important; }
h3 { font-size: 0.9rem !important; }

/* Metric cards: 8-bit panels with hard pixel shadows. */
[data-testid="stMetric"] {
    background: #16163a;
    border: 3px solid #00ff9d;
    border-radius: 0;
    box-shadow: 5px 5px 0 #ff2e63;
    padding: 14px 16px;
    margin-bottom: 10px;
}
[data-testid="stMetricLabel"] p {
    font-family: 'Press Start 2P', monospace !important;
    font-size: 0.62rem !important;
    color: #9d9dff !important;
}
[data-testid="stMetricValue"] {
    font-family: 'VT323', monospace !important;
    font-size: 2.6rem !important;
    color: #fffb96 !important;
    text-shadow: 0 0 10px rgba(255, 251, 150, 0.5);
}
[data-testid="stMetricDelta"] {
    font-family: 'VT323', monospace !important;
    font-size: 1.3rem !important;
}

/* Buttons: arcade cabinet buttons that "press down" on click. */
.stButton > button, .stDownloadButton > button {
    font-family: 'Press Start 2P', monospace !important;
    font-size: 0.62rem !important;
    word-break: keep-all;
    overflow-wrap: normal;
    line-height: 1.7;
    border: 3px solid #00ff9d !important;
    border-radius: 0 !important;
    background: #16163a !important;
    color: #00ff9d !important;
    box-shadow: 4px 4px 0 #ff2e63;
    transition: none;
}
.stButton > button p, .stDownloadButton > button p {
    font-family: 'Press Start 2P', monospace !important;
    font-size: 0.62rem !important;
    word-break: keep-all !important;
    overflow-wrap: normal !important;
}
.stButton > button:hover {
    background: #00ff9d !important;
    color: #0d0221 !important;
}
.stButton > button:active {
    transform: translate(4px, 4px);
    box-shadow: none;
}
.stButton > button[kind="primary"] {
    border-color: #ff2e63 !important;
    color: #ff2e63 !important;
    box-shadow: 4px 4px 0 #00ff9d;
}
.stButton > button[kind="primary"]:hover {
    background: #ff2e63 !important;
    color: #0d0221 !important;
}

/* Tabs: stage-select bar. */
.stTabs [data-baseweb="tab"] {
    font-family: 'Press Start 2P', monospace !important;
    font-size: 0.6rem !important;
    color: #9d9dff;
}
.stTabs [aria-selected="true"] {
    color: #00ff9d !important;
}
.stTabs [data-baseweb="tab-highlight"] { background-color: #00ff9d; }

/* Sidebar: darker panel with a neon edge. */
[data-testid="stSidebar"] {
    background: #0a0118;
    border-right: 3px solid #00ff9d;
}

/* Toggle/radio labels readable in pixel style. */
.stRadio label, .stToggle label, .stMultiSelect label {
    font-family: 'VT323', monospace !important;
}

/* Faint CRT scanlines over the whole app. */
[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background: repeating-linear-gradient(
        0deg,
        rgba(0, 0, 0, 0.12) 0px,
        rgba(0, 0, 0, 0.12) 1px,
        transparent 1px,
        transparent 3px
    );
    z-index: 9999;
}
</style>
"""

NEON_COLORWAY = [
    "#00ff9d", "#ff2e63", "#fffb96", "#08f7fe", "#f5a623",
    "#bd93f9", "#ff79c6", "#50fa7b", "#ffb86c", "#8be9fd",
]

# ---------------------------------------------------------------------------
# Stock Exchange theme: professional trading-terminal look. Near-black panels,
# amber accents, Inter for labels, IBM Plex Mono for numbers, TradingView-style
# teal/red for gains/losses. No shadows, thin borders, uppercase labels.
# ---------------------------------------------------------------------------
AMBER = "#ffb000"
EXCH_GREEN = "#26a69a"
EXCH_RED = "#ef5350"
EXCH_COLORWAY = [
    "#ffb000", "#4f8ff7", "#26a69a", "#ef5350", "#ab7df6",
    "#00bcd4", "#ff8f40", "#9ccc65", "#ec407a", "#78909c",
]

EXCHANGE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"] { background: #0b0e14; }
[data-testid="stHeader"] { background: #0b0e14; }
[data-testid="stSidebar"] {
    background: #0e1320;
    border-right: 1px solid #232b38;
}

html, body, .stMarkdown, .stCaption, [data-testid="stWidgetLabel"] p {
    font-family: 'Inter', sans-serif !important;
}
.stDataFrame, .stTextArea textarea, code, pre {
    font-family: 'IBM Plex Mono', monospace !important;
}

h1, h2, h3 {
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
    color: #e8eaed !important;
    letter-spacing: 0.01em;
    text-shadow: none;
}
h1 {
    border-left: 8px solid #ffb000;
    padding-left: 14px !important;
    font-size: 2rem !important;
}
h2 { font-size: 1.25rem !important; }
h3 { font-size: 1.05rem !important; }

/* Metric cards: flat terminal panels with an amber index bar. */
[data-testid="stMetric"] {
    background: #11161f;
    border: 1px solid #232b38;
    border-left: 4px solid #ffb000;
    border-radius: 4px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
[data-testid="stMetricLabel"] p {
    font-family: 'Inter', sans-serif !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8b95a5 !important;
}
[data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 1.9rem !important;
    font-weight: 600 !important;
    color: #e8eaed !important;
}
[data-testid="stMetricDelta"] {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.95rem !important;
}

.stButton > button, .stDownloadButton > button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    background: #11161f !important;
    color: #ffb000 !important;
    border: 1px solid #ffb000 !important;
    border-radius: 3px !important;
    box-shadow: none;
}
.stButton > button:hover {
    background: #ffb000 !important;
    color: #0b0e14 !important;
}
.stButton > button[kind="primary"] {
    background: #ffb000 !important;
    color: #0b0e14 !important;
}
.stButton > button[kind="primary"]:hover { background: #ffc94d !important; }

.stTabs [data-baseweb="tab"] {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #8b95a5;
}
.stTabs [aria-selected="true"] { color: #ffb000 !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #ffb000; }

/* Inputs pick up the panel color instead of the arcade purple. */
.stTextArea textarea, [data-baseweb="select"] > div, [data-testid="stDateInput"] input {
    background-color: #11161f !important;
    border-color: #232b38 !important;
}
</style>
"""

# ---------------------------------------------------------------------------
# Solarized Light theme: easy-on-the-eyes paper look. Cream background, olive
# text, blue/orange accents. Lora serif for headings, Source Sans for body,
# JetBrains Mono for numbers. Light theme — needs explicit dark text overrides.
# ---------------------------------------------------------------------------
SOL_BG = "#fdf6e3"
SOL_PANEL = "#eee8d5"
SOL_INK = "#586e75"
SOL_HEAD = "#073642"
SOL_GREEN = "#859900"
SOL_RED = "#dc322f"
SOL_BLUE = "#268bd2"
SOL_COLORWAY = [
    "#268bd2", "#cb4b16", "#859900", "#d33682", "#6c71c4",
    "#2aa198", "#b58900", "#dc322f", "#586e75", "#93a1a1",
]

SOLARIZED_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@500;600;700&family=Source+Sans+3:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"] { background: #fdf6e3; color: #586e75; }
[data-testid="stHeader"] { background: #fdf6e3; }
[data-testid="stSidebar"] {
    background: #eee8d5;
    border-right: 1px solid #93a1a1;
}

html, body, .stMarkdown, .stCaption, [data-testid="stWidgetLabel"] p,
.stRadio label, .stToggle label, .stMultiSelect label {
    font-family: 'Source Sans 3', sans-serif !important;
    color: #586e75 !important;
}
.stDataFrame, .stTextArea textarea, code, pre, [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {
    font-family: 'JetBrains Mono', monospace !important;
}

h1, h2, h3 {
    font-family: 'Lora', serif !important;
    color: #073642 !important;
    text-shadow: none;
    letter-spacing: 0;
}
h1 { font-size: 2rem !important; font-weight: 700 !important; }
h2 { font-size: 1.3rem !important; font-weight: 600 !important; }
h3 { font-size: 1.05rem !important; font-weight: 600 !important; }

[data-testid="stMetric"] {
    background: #eee8d5;
    border: 1px solid #93a1a1;
    border-top: 3px solid #268bd2;
    border-radius: 2px;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: none;
}
[data-testid="stMetricLabel"] p {
    font-family: 'Source Sans 3', sans-serif !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #93a1a1 !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.85rem !important;
    color: #073642 !important;
}

.stButton > button, .stDownloadButton > button {
    font-family: 'Source Sans 3', sans-serif !important;
    font-weight: 600 !important;
    background: #fdf6e3 !important;
    color: #268bd2 !important;
    border: 1px solid #268bd2 !important;
    border-radius: 2px !important;
    box-shadow: none;
}
.stButton > button:hover {
    background: #268bd2 !important;
    color: #fdf6e3 !important;
}
.stButton > button[kind="primary"] {
    background: #cb4b16 !important;
    color: #fdf6e3 !important;
    border-color: #cb4b16 !important;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Lora', serif !important;
    font-size: 0.95rem !important;
    color: #93a1a1;
}
.stTabs [aria-selected="true"] { color: #073642 !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #268bd2; }

.stTextArea textarea, [data-baseweb="select"] > div, [data-testid="stDateInput"] input {
    background-color: #fdf6e3 !important;
    border-color: #93a1a1 !important;
    color: #586e75 !important;
}
</style>
"""

# ---------------------------------------------------------------------------
# Cyberpunk theme: deep violet-black, magenta + cyan neon, Orbitron headings,
# heavy glow. Sleeker / sharper than the pixel-art Retro Arcade.
# ---------------------------------------------------------------------------
CP_BG = "#0a0014"
CP_PANEL = "#1a0033"
CP_MAGENTA = "#ff00ff"
CP_CYAN = "#00ffff"
CP_UP = "#39ff14"
CP_DOWN = "#ff0055"
CP_COLORWAY = [
    "#ff00ff", "#00ffff", "#39ff14", "#ff0055", "#fffb00",
    "#ff8c00", "#bd00ff", "#00ff7f", "#ff1493", "#1e90ff",
]

CYBERPUNK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@400;500;600;700&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at top, #1a0033 0%, #0a0014 70%);
}
[data-testid="stHeader"] { background: #0a0014; }
[data-testid="stSidebar"] {
    background: #100020;
    border-right: 1px solid #ff00ff;
    box-shadow: 0 0 20px rgba(255, 0, 255, 0.3);
}

html, body, .stMarkdown, .stCaption, [data-testid="stWidgetLabel"] p,
.stRadio label, .stToggle label {
    font-family: 'Rajdhani', sans-serif !important;
    color: #e0d4ff !important;
    font-size: 1.02rem;
}
.stDataFrame, .stTextArea textarea, code, pre, [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 600 !important;
}

h1, h2, h3 {
    font-family: 'Orbitron', sans-serif !important;
    color: #00ffff !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    text-shadow: 0 0 6px rgba(0, 255, 255, 0.8), 0 0 14px rgba(255, 0, 255, 0.5);
}
h1 { font-size: 1.9rem !important; font-weight: 900 !important; }
h2 { font-size: 1.2rem !important; font-weight: 700 !important; }
h3 { font-size: 1rem !important; font-weight: 700 !important; }

[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(26,0,51,0.9), rgba(10,0,20,0.9));
    border: 1px solid #ff00ff;
    border-radius: 0;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: 0 0 10px rgba(255, 0, 255, 0.4), inset 0 0 20px rgba(0, 255, 255, 0.05);
    clip-path: polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 12px 100%, 0 calc(100% - 12px));
}
[data-testid="stMetricLabel"] p {
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.65rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #ff00ff !important;
    text-shadow: 0 0 4px rgba(255, 0, 255, 0.6);
}
[data-testid="stMetricValue"] {
    font-size: 2.1rem !important;
    color: #00ffff !important;
    text-shadow: 0 0 8px rgba(0, 255, 255, 0.6);
}

.stButton > button, .stDownloadButton > button {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    background: transparent !important;
    color: #00ffff !important;
    border: 1px solid #00ffff !important;
    border-radius: 0 !important;
    box-shadow: 0 0 8px rgba(0, 255, 255, 0.5), inset 0 0 8px rgba(0, 255, 255, 0.1);
    transition: all 0.15s;
}
.stButton > button:hover {
    background: #00ffff !important;
    color: #0a0014 !important;
    box-shadow: 0 0 16px #00ffff;
}
.stButton > button[kind="primary"] {
    color: #ff00ff !important;
    border-color: #ff00ff !important;
    box-shadow: 0 0 8px rgba(255, 0, 255, 0.6);
}
.stButton > button[kind="primary"]:hover {
    background: #ff00ff !important;
    color: #0a0014 !important;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.75rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8b7fb5;
}
.stTabs [aria-selected="true"] {
    color: #ff00ff !important;
    text-shadow: 0 0 6px rgba(255, 0, 255, 0.7);
}
.stTabs [data-baseweb="tab-highlight"] { background-color: #ff00ff; }

.stTextArea textarea, [data-baseweb="select"] > div, [data-testid="stDateInput"] input {
    background-color: #100020 !important;
    border-color: #ff00ff !important;
    color: #e0d4ff !important;
}
</style>
"""

# ---------------------------------------------------------------------------
# Broadsheet theme: vintage financial newspaper. Cream paper, deep red accent,
# Playfair Display serif headings, double-rule borders. Classic WSJ broadsheet.
# ---------------------------------------------------------------------------
BS_BG = "#f5f1e8"
BS_PANEL = "#ebe5d3"
BS_INK = "#1a1a1a"
BS_ACCENT = "#8b0000"
BS_GREEN = "#1f6b1f"
BS_RED = "#8b0000"
BS_COLORWAY = [
    "#8b0000", "#1f6b1f", "#1c4587", "#a85d2c", "#5d4e75",
    "#7a5230", "#2f4f4f", "#8b3a62", "#556b2f", "#4b3621",
]

BROADSHEET_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;900&family=PT+Serif:wght@400;700&family=Old+Standard+TT:wght@400;700&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"] { background: #f5f1e8; color: #1a1a1a; }
[data-testid="stHeader"] { background: #f5f1e8; }
[data-testid="stSidebar"] {
    background: #ebe5d3;
    border-right: 2px double #1a1a1a;
}

html, body, .stMarkdown, .stCaption, [data-testid="stWidgetLabel"] p,
.stRadio label, .stToggle label, .stMultiSelect label {
    font-family: 'PT Serif', serif !important;
    color: #1a1a1a !important;
}
.stDataFrame, .stTextArea textarea, code, pre {
    font-family: 'PT Serif', serif !important;
    color: #1a1a1a !important;
}

h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: #1a1a1a !important;
    text-shadow: none;
    letter-spacing: -0.01em;
}
h1 {
    font-size: 2.6rem !important;
    font-weight: 900 !important;
    border-bottom: 3px double #1a1a1a;
    padding-bottom: 6px;
    font-style: italic;
}
h2 { font-size: 1.4rem !important; font-weight: 700 !important; }
h3 { font-size: 1.1rem !important; font-weight: 700 !important; font-style: italic; }

[data-testid="stMetric"] {
    background: #ebe5d3;
    border: 1px solid #1a1a1a;
    border-top: 3px double #1a1a1a;
    border-bottom: 3px double #1a1a1a;
    border-radius: 0;
    padding: 14px 16px;
    margin-bottom: 10px;
    box-shadow: none;
}
[data-testid="stMetricLabel"] p {
    font-family: 'Old Standard TT', serif !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: #4a4a4a !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Playfair Display', serif !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
    color: #1a1a1a !important;
}
[data-testid="stMetricDelta"] {
    font-family: 'PT Serif', serif !important;
    font-size: 0.95rem !important;
}

.stButton > button, .stDownloadButton > button {
    font-family: 'Old Standard TT', serif !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    background: #f5f1e8 !important;
    color: #1a1a1a !important;
    border: 1px solid #1a1a1a !important;
    border-radius: 0 !important;
    box-shadow: 2px 2px 0 #1a1a1a;
}
.stButton > button:hover {
    background: #1a1a1a !important;
    color: #f5f1e8 !important;
}
.stButton > button[kind="primary"] {
    background: #8b0000 !important;
    color: #f5f1e8 !important;
    border-color: #8b0000 !important;
    box-shadow: 2px 2px 0 #1a1a1a;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'Old Standard TT', serif !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #4a4a4a;
}
.stTabs [aria-selected="true"] { color: #8b0000 !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #8b0000; }

.stTextArea textarea, [data-baseweb="select"] > div, [data-testid="stDateInput"] input {
    background-color: #f5f1e8 !important;
    border-color: #1a1a1a !important;
    color: #1a1a1a !important;
}
</style>
"""


def _register_plotly_template(
    name: str,
    *,
    plot_bg: str,
    grid: str,
    font_family: str,
    font_size: int,
    font_color: str,
    colorway: list[str],
) -> None:
    # Streamlit re-executes this module on every rerun, but pio.templates is
    # process-global: build each template once (deepcopy + validation is slow).
    if name in pio.templates:
        return
    t = copy.deepcopy(pio.templates["plotly_dark"])
    t.layout.paper_bgcolor = "rgba(0,0,0,0)"
    t.layout.plot_bgcolor = plot_bg
    t.layout.font = dict(family=font_family, size=font_size, color=font_color)
    t.layout.colorway = colorway
    t.layout.xaxis.gridcolor = grid
    t.layout.yaxis.gridcolor = grid
    pio.templates[name] = t


_register_plotly_template(
    "arcade",
    plot_bg="rgba(22,22,58,0.55)",
    grid="#2a2a5e",
    font_family="VT323, monospace",
    font_size=16,
    font_color="#e0e0ff",
    colorway=NEON_COLORWAY,
)
_register_plotly_template(
    "exchange",
    plot_bg="rgba(17,22,31,0.6)",
    grid="#1c2430",
    font_family="IBM Plex Mono, monospace",
    font_size=13,
    font_color="#c5ccd6",
    colorway=EXCH_COLORWAY,
)


def _register_light_plotly_template(
    name: str,
    *,
    paper: str,
    plot_bg: str,
    grid: str,
    font_family: str,
    font_size: int,
    font_color: str,
    colorway: list[str],
) -> None:
    if name in pio.templates:  # once per process; see _register_plotly_template
        return
    t = copy.deepcopy(pio.templates["plotly_white"])
    t.layout.paper_bgcolor = paper
    t.layout.plot_bgcolor = plot_bg
    t.layout.font = dict(family=font_family, size=font_size, color=font_color)
    t.layout.colorway = colorway
    t.layout.xaxis.gridcolor = grid
    t.layout.yaxis.gridcolor = grid
    pio.templates[name] = t


_register_light_plotly_template(
    "solarized",
    paper=SOL_BG,
    plot_bg=SOL_PANEL,
    grid="#d8d2bf",
    font_family="JetBrains Mono, monospace",
    font_size=13,
    font_color=SOL_INK,
    colorway=SOL_COLORWAY,
)
_register_plotly_template(
    "cyberpunk",
    plot_bg="rgba(26,0,51,0.5)",
    grid="#3a0a5e",
    font_family="Rajdhani, sans-serif",
    font_size=14,
    font_color="#e0d4ff",
    colorway=CP_COLORWAY,
)
_register_light_plotly_template(
    "broadsheet",
    paper=BS_BG,
    plot_bg=BS_PANEL,
    grid="#bfb89e",
    font_family="PT Serif, serif",
    font_size=13,
    font_color=BS_INK,
    colorway=BS_COLORWAY,
)

# Each theme bundles its CSS, plotly template name, gain/loss/accent colors
# (used by inline-styled values and chart traces), and the title string.
# Order matters: the first entry is the default selection.
THEMES = {
    "📊 Stock Exchange": {
        "css": EXCHANGE_CSS,
        "plotly": "exchange",
        "up": EXCH_GREEN,
        "down": EXCH_RED,
        "accent": AMBER,
        "colorway": EXCH_COLORWAY,
        "title": "📊 Portfolio Tracker",
    },
    "🕹️ Retro Arcade": {
        "css": GAME_CSS,
        "plotly": "arcade",
        "up": NEON_GREEN,
        "down": NEON_RED,
        "accent": "#08f7fe",
        "colorway": NEON_COLORWAY,
        "title": "🕹️ PORTFOLIO TRACKER",
    },
    "☀️ Solarized Light": {
        "css": SOLARIZED_CSS,
        "plotly": "solarized",
        "up": SOL_GREEN,
        "down": SOL_RED,
        "accent": SOL_BLUE,
        "colorway": SOL_COLORWAY,
        "title": "☀️ Portfolio Tracker",
    },
    "🌌 Cyberpunk": {
        "css": CYBERPUNK_CSS,
        "plotly": "cyberpunk",
        "up": CP_UP,
        "down": CP_DOWN,
        "accent": CP_CYAN,
        "colorway": CP_COLORWAY,
        "title": "🌌 PORTFOLIO TRACKER",
    },
    "📰 Broadsheet": {
        "css": BROADSHEET_CSS,
        "plotly": "broadsheet",
        "up": BS_GREEN,
        "down": BS_RED,
        "accent": BS_ACCENT,
        "colorway": BS_COLORWAY,
        "title": "📰 The Portfolio Tracker",
    },
}


HOLDINGS_COLUMNS = ["ticker", "market", "shares", "cost_basis", "currency"]

# Browser localStorage key. Holdings are persisted here (per browser, JSON of
# the parsed rows) so a returning visitor keeps their portfolio across reloads.
# localStorage is per-browser, so this preserves the multi-user isolation:
# each visitor only ever restores their OWN saved holdings.
LS_HOLDINGS_KEY = "portfolio_holdings_json"
LS_TRANSACTIONS_KEY = "portfolio_transactions_csv"
LS_THEME_KEY = "portfolio_theme"
LS_HIDE_SUMMARY_KEY = "portfolio_hide_summary"


def save_holdings_to_browser(ls: LocalStorage, rows: list[dict]) -> None:
    """Persist holdings to this browser's localStorage."""
    ls.setItem(LS_HOLDINGS_KEY, json.dumps(rows), key="ls_save_holdings")


def load_holdings_from_browser(ls: LocalStorage) -> list[dict] | None:
    """Read holdings back from localStorage; None if nothing saved/parseable."""
    stored = ls.getItem(LS_HOLDINGS_KEY)
    if not stored:
        return None
    try:
        rows = json.loads(stored)
        return rows or None
    except (ValueError, TypeError):
        return None


def clear_holdings_in_browser(ls: LocalStorage) -> None:
    """Remove the persisted holdings (both YAML rows and CSV transactions)
    from this browser's localStorage."""
    if ls.getItem(LS_HOLDINGS_KEY) is not None:  # deleteItem KeyErrors if absent
        ls.deleteItem(LS_HOLDINGS_KEY, key="ls_clear_holdings")
    if ls.getItem(LS_TRANSACTIONS_KEY) is not None:
        ls.deleteItem(LS_TRANSACTIONS_KEY, key="ls_clear_transactions")


def save_transactions_to_browser(ls: LocalStorage, csv_text: str) -> None:
    """Persist the raw transaction CSV text to this browser's localStorage so a
    returning visitor sees both the derived holdings AND realized P&L."""
    ls.setItem(LS_TRANSACTIONS_KEY, csv_text, key="ls_save_transactions")


def load_transactions_from_browser(ls: LocalStorage) -> str | None:
    """Read the saved transaction CSV back from localStorage; None if empty."""
    stored = ls.getItem(LS_TRANSACTIONS_KEY)
    return stored if isinstance(stored, str) and stored.strip() else None


def load_theme_from_browser(ls: LocalStorage) -> str | None:
    """Read the saved theme name from this browser's localStorage."""
    stored = ls.getItem(LS_THEME_KEY)
    return stored if isinstance(stored, str) and stored in THEMES else None


def save_theme_to_browser(ls: LocalStorage, theme_name: str) -> None:
    """Persist the selected theme to this browser's localStorage."""
    ls.setItem(LS_THEME_KEY, theme_name, key="ls_save_theme")


def load_hide_summary_from_browser(ls: LocalStorage) -> bool | None:
    """Read the saved Hide-totals flag from this browser's localStorage."""
    stored = ls.getItem(LS_HIDE_SUMMARY_KEY)
    if stored is None:
        return None
    return str(stored).lower() == "true"


def save_hide_summary_to_browser(ls: LocalStorage, hide: bool) -> None:
    """Persist the Hide-totals toggle to this browser's localStorage."""
    ls.setItem(LS_HIDE_SUMMARY_KEY, "true" if hide else "false", key="ls_save_hide_summary")


# IMPORTANT (multi-user): holdings are PER SESSION, never read from the shared
# DB. Streamlit's `st.cache_data` and the SQLite file are both process-global —
# shared across every visitor — so caching holdings there would let one user
# see another's portfolio. We keep holdings in `st.session_state` (per browser
# session) and derive a DataFrame from it on each run.
def session_holdings() -> pd.DataFrame:
    rows = st.session_state.get("holdings_rows") or []
    if not rows:
        return pd.DataFrame(columns=HOLDINGS_COLUMNS)
    df = pd.DataFrame(rows)
    for col in HOLDINGS_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return (
        df[HOLDINGS_COLUMNS]
        .sort_values(["market", "ticker"])
        .reset_index(drop=True)
    )


# Prices and FX are PUBLIC market data keyed by ticker/date — safe and useful
# to share across all sessions, so these stay cached (6h; they only change
# after market close).
@st.cache_data(ttl=21600)  # 6 hours
def get_prices(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    return load_prices(tickers=list(tickers), start=start, end=end)


@st.cache_data(ttl=21600)  # 6 hours
def get_fx_rates(pair: str = "USDTWD") -> pd.DataFrame:
    return load_fx_rates(pair=pair)


TEMPLATE_YAML = (
    "holdings:\n"
    "  - ticker: VTI\n"
    "    market: US\n"
    "    shares: 10\n"
    "    cost_basis: 250.00\n"
    "    currency: USD\n"
    "  - ticker: 0050.TW\n"
    "    market: TW\n"
    "    shares: 1000\n"
    "    cost_basis: 100.00\n"
    "    currency: TWD\n"
)

TEMPLATE_CSV = (
    "ticker,market,shares,price,action,date,avg_buy_price\n"
    "VTI,US,5,240.00,buy,2024-01-15,\n"
    "VTI,US,5,260.00,buy,2024-06-01,\n"
    "VTI,US,3,280.00,sell,2024-09-15,250.00\n"
    "0050.TW,TW,1000,100.00,buy,2023-08-01,\n"
)


def _ensure_holdings_loaded(ls: LocalStorage) -> bool:
    """Resolve holdings source: paste / upload → this session → this browser's
    localStorage → local file.
    Returns True if holdings are present in `st.session_state` for this session.
    Holdings are kept per session/per browser only (never in the shared DB) so
    concurrent users on the same Streamlit Cloud container don't see each
    other's data; localStorage is per-browser so a returning visitor keeps
    their own portfolio across reloads.
    Mobile-friendly: file uploaders are flaky on iOS Safari, so a paste
    text-area is provided as the primary input.
    """
    with st.sidebar:
        st.subheader("Your holdings")

        rows = None
        source = None
        # Transactions-based input also yields a realized P&L breakdown that
        # plain YAML/holdings input can't produce; we stash it so the main view
        # can surface it.
        realized: list[dict] | None = None
        # If the active source is the CSV log, we hold onto the raw text so it
        # can be persisted to this browser's localStorage.
        applied_csv_text: str | None = None

        tab_paste, tab_upload, tab_csv = st.tabs(["📋 Paste", "📁 Upload", "📑 CSV"])

        with tab_paste:
            st.caption("Template (tap the copy icon → paste below → edit values):")
            st.code(TEMPLATE_YAML, language="yaml")

            text = st.text_area(
                "Paste your YAML here",
                height=220,
                help="Works on any device including iOS / Android browsers.",
                key="holdings_text_input",
            )

            col_apply, col_load = st.columns(2)
            with col_apply:
                apply_paste = st.button("Apply", width="stretch", type="primary")
            with col_load:
                # Use on_click so the callback runs BEFORE the next rerun renders
                # the textarea widget; setting session_state in the same run
                # would conflict with the already-rendered widget.
                st.button(
                    "Load template",
                    width="stretch",
                    on_click=lambda: st.session_state.update(holdings_text_input=TEMPLATE_YAML),
                )

            if apply_paste and text.strip():
                try:
                    rows = parse_holdings_yaml(text)
                    if not rows:
                        st.error("YAML parsed but no `holdings:` entries found.")
                        rows = None
                    else:
                        st.session_state["holdings_rows"] = rows
                        st.session_state.pop("realized_pl", None)
                        st.session_state.pop("transactions", None)
                        applied_csv_text = ""  # clear CSV when YAML is applied
                        source = "pasted"
                except Exception as e:
                    st.error(f"Could not parse YAML: {e}")
                    return False

        with tab_upload:
            # Allow broader extensions; iOS often saves YAML as .txt or has no
            # MIME type for unknown extensions, so accepting anything text-y helps.
            uploaded = st.file_uploader(
                "Upload holdings.yaml / .yml / .txt",
                type=["yaml", "yml", "txt", "yamlk"],
                accept_multiple_files=False,
                help="If your phone won't show .yaml files, switch to the Paste tab.",
            )
            if rows is None and uploaded is not None:
                try:
                    content = uploaded.getvalue().decode("utf-8", errors="replace")
                    parsed = parse_holdings_yaml(content)
                    if not parsed:
                        st.error("File parsed but no `holdings:` entries found.")
                    else:
                        rows = parsed
                        st.session_state["holdings_rows"] = rows
                        st.session_state["holdings_text"] = content
                        st.session_state.pop("realized_pl", None)
                        st.session_state.pop("transactions", None)
                        applied_csv_text = ""
                        source = "uploaded"
                except Exception as e:
                    st.error(f"Could not parse uploaded file: {e}")
                    return False

        with tab_csv:
            st.caption(
                "Transaction log — one row per buy/sell. Sell rows need the "
                "**avg_buy_price** of the sold shares so realized P&L can be "
                "computed."
            )
            st.code(TEMPLATE_CSV, language="text")

            csv_text = st.text_area(
                "Paste your CSV here",
                height=220,
                key="transactions_text_input",
            )

            csv_col_apply, csv_col_load = st.columns(2)
            with csv_col_apply:
                apply_csv = st.button(
                    "Apply",
                    width="stretch",
                    type="primary",
                    key="apply_csv_btn",
                )
            with csv_col_load:
                st.button(
                    "Load template",
                    width="stretch",
                    key="load_csv_template",
                    on_click=lambda: st.session_state.update(
                        transactions_text_input=TEMPLATE_CSV
                    ),
                )

            csv_uploaded = st.file_uploader(
                "…or upload a .csv file",
                type=["csv", "txt"],
                accept_multiple_files=False,
                key="csv_uploader",
            )

            csv_to_apply: str | None = None
            if apply_csv and csv_text.strip():
                csv_to_apply = csv_text
            elif rows is None and csv_uploaded is not None:
                csv_to_apply = csv_uploaded.getvalue().decode("utf-8", errors="replace")

            if rows is None and csv_to_apply:
                try:
                    txs = parse_transactions_csv(csv_to_apply)
                    if not txs:
                        st.error("CSV parsed but no transaction rows found.")
                    else:
                        h_rows, realized = aggregate_transactions(txs)
                        if not h_rows and not realized:
                            st.error("CSV had no usable transactions.")
                        else:
                            rows = h_rows
                            st.session_state["holdings_rows"] = rows
                            st.session_state["realized_pl"] = realized
                            st.session_state["transactions"] = txs
                            applied_csv_text = csv_to_apply
                            source = "CSV transactions"
                except ValueError as e:
                    st.error(f"Could not parse CSV: {e}")
                    return False
                except Exception as e:
                    st.error(f"Could not parse CSV: {e}")
                    return False

        # Fall back to this session's earlier upload, then this browser's
        # localStorage (a returning visitor's saved portfolio), then (dev only)
        # the local YAML. We deliberately do NOT read holdings from the shared
        # DB: on Streamlit Cloud every visitor shares one container, so a DB
        # fallback would show one user another user's portfolio.
        if rows is None and "holdings_rows" in st.session_state:
            rows = st.session_state["holdings_rows"]
            realized = st.session_state.get("realized_pl")
            source = "session (loaded earlier)"
        # Prefer the CSV restore (carries realized P&L) over the legacy
        # holdings-rows restore. Either is fine, but CSV is richer.
        if rows is None:
            saved_csv = load_transactions_from_browser(ls)
            if saved_csv:
                try:
                    txs = parse_transactions_csv(saved_csv)
                    h_rows, realized = aggregate_transactions(txs)
                    if h_rows or realized:
                        rows = h_rows
                        st.session_state["holdings_rows"] = rows
                        st.session_state["realized_pl"] = realized
                        st.session_state["transactions"] = txs
                        st.session_state["transactions_text_input"] = saved_csv
                        source = "saved CSV in this browser"
                except Exception:
                    # If the saved CSV no longer parses (schema drift), fall
                    # through to the next restore path silently.
                    pass
        if rows is None:
            restored = load_holdings_from_browser(ls)
            if restored:
                rows = restored
                st.session_state["holdings_rows"] = rows
                st.session_state.pop("transactions", None)
                source = "saved in this browser"
        if rows is None and LOCAL_HOLDINGS_PATH.exists():
            try:
                with open(LOCAL_HOLDINGS_PATH, "r", encoding="utf-8") as f:
                    rows = parse_holdings_yaml(f.read())
                st.session_state["holdings_rows"] = rows
                st.session_state.pop("transactions", None)
                source = "local config/holdings.yaml"
            except Exception as e:
                st.error(f"Could not read local holdings.yaml: {e}")
                return False

        if not rows:
            st.info(
                "👆 Paste YAML in the **Paste** tab, or a transaction log in "
                "the **CSV** tab, and click **Apply**."
            )
            return False

        # When holdings change (signature includes ticker and shares): trigger a
        # fresh price fetch for any new tickers, and persist to this browser so
        # the portfolio survives a reload / return visit.
        rows_sig = repr(sorted([(r.get("ticker"), r.get("shares")) for r in rows]))
        if st.session_state.get("holdings_sig") != rows_sig:
            st.session_state["holdings_sig"] = rows_sig
            st.session_state["holdings_changed"] = True
            save_holdings_to_browser(ls, rows)

        # Persist the raw CSV alongside the derived rows when the CSV tab was
        # the active source. `applied_csv_text == ""` means a YAML source ran;
        # clear the CSV slot so it doesn't get restored next time.
        if applied_csv_text:
            save_transactions_to_browser(ls, applied_csv_text)
        elif applied_csv_text == "" and ls.getItem(LS_TRANSACTIONS_KEY) is not None:
            ls.deleteItem(LS_TRANSACTIONS_KEY, key="ls_clear_transactions_apply")

        st.caption(f"Source: {source} · {len(rows)} tickers")
        return True


def _ensure_prices_loaded(tickers: list[str]) -> None:
    """Make sure the shared price cache covers this session's tickers.

    Prices and FX are public market data shared across all sessions, so we only
    fetch tickers that are missing from the `prices` table. Per-session daily
    totals are computed in-memory in main() from these prices × the session's
    holdings — nothing user-specific is written to the shared DB here.
    """
    # Clearing the flag keeps it from forcing repeat fetches once handled.
    st.session_state.pop("holdings_changed", False)

    have_tickers = tickers_with_prices(tickers)
    missing = [t for t in tickers if t not in have_tickers]

    if missing:
        fetch_msg = st.empty()
        with st.spinner(f"Fetching prices for {len(missing)} ticker(s) from Yahoo Finance..."):
            try:
                fetch_for_tickers(missing)
                fetch_fx_rates()
            except Exception as e:
                fetch_msg.error(f"Yahoo Finance fetch failed: {e}")

        # New rows landed in the shared DB; drop the cached reads so this run
        # (and other sessions) see them.
        get_prices.clear()
        get_fx_rates.clear()

        # Re-check what we actually got
        got_tickers = tickers_with_prices(tickers)
        still_missing = [t for t in tickers if t not in got_tickers]
        if still_missing:
            fetch_msg.error(
                f"Yahoo Finance returned no data for: {', '.join(still_missing)}. "
                f"Check the ticker symbols (US: plain, TW: append .TW or .TWO)."
            )


def _auto_refresh_stale(market_by_ticker: dict[str, str]) -> None:
    """Fetch tickers whose market has closed since they were last fetched, so
    the dashboard picks up each new close without a manual Refresh click.
    Staleness is per ticker (see fetch_prices.stale_tickers); a fetch marks a
    ticker fresh even if Yahoo fails, so this never retries in a loop."""
    keys = [LAST_FETCH_KEY_PREFIX + t for t in market_by_ticker]
    last = {
        k[len(LAST_FETCH_KEY_PREFIX):]: v for k, v in get_meta_many(keys).items()
    }
    stale = stale_tickers(market_by_ticker, last)
    if not stale:
        return
    with st.spinner(f"Updating prices after the latest market close ({len(stale)} ticker(s))..."):
        try:
            fetch_for_tickers(stale)
            if any(market_by_ticker[t] == "US" for t in stale):
                fetch_fx_rates()
        except Exception as e:
            st.warning(f"Automatic price update failed: {e}")
    get_prices.clear()
    get_fx_rates.clear()


def attach_twd_value(totals: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    """Add `value_twd` and `price_twd` columns. Uses USDTWD rate (forward-filled
    across the date range). TWD rows pass through; USD rows are multiplied by
    that day's rate.
    Drops rows with NaN/negative value. Zero-value rows are kept: zero-price
    rows were already filtered upstream, so value 0 means a sold-out position,
    which must stay 0 rather than be forward-filled from the pre-sale value.
    """
    if totals.empty:
        out = totals.copy()
        out["value_twd"] = []
        out["price_twd"] = []
        out["fx_rate"] = []
        return out

    out = totals.copy()
    out = out[out["value"].notna() & (out["value"] >= 0)]

    if fx.empty:
        out = out.copy()
        out["fx_rate"] = float("nan")
        is_twd = out["currency"] == "TWD"
        out["value_twd"] = out["value"].where(is_twd)
        out["price_twd"] = out["close_price"].where(is_twd)
        return out

    fx = fx[["date", "rate"]].drop_duplicates("date").sort_values("date")
    all_dates = pd.Index(sorted(set(out["date"].tolist()) | set(fx["date"].tolist())))
    fx_full = (
        fx.set_index("date")
        .reindex(all_dates)
        .ffill()
        .bfill()
        .reset_index()
        .rename(columns={"index": "date"})
    )

    out = out.merge(fx_full, on="date", how="left").rename(columns={"rate": "fx_rate"})
    to_twd = out["fx_rate"].where(out["currency"] != "TWD", 1.0)
    out["value_twd"] = out["value"] * to_twd
    out["price_twd"] = out["close_price"] * to_twd
    return out


PIVOT_COLS = ("value_twd", "value", "shares", "price_twd", "close_price")

# History loaded for the 1D…1Y performance figures: a year plus a margin so
# the 1Y start point exists even across weekends/holidays.
PERF_LOOKBACK_DAYS = 380


class Pivots:
    """date × ticker pivots of a totals frame, built with ONE pivot_table call
    and cached, instead of re-pivoting the same frame for every chart/metric.
    Returned frames are shared: callers must not modify them in place."""

    def __init__(self, totals: pd.DataFrame):
        self.empty = totals.empty
        cols = [c for c in PIVOT_COLS if c in totals.columns]
        self.columns = set(cols)
        self._wide = (
            None if self.empty or not cols
            else totals.pivot_table(
                index="date", columns="ticker", values=cols, aggfunc="last"
            ).sort_index()
        )
        self._cache: dict[tuple[str, str], pd.DataFrame] = {}

    def ffilled(self, col: str) -> pd.DataFrame:
        """Forward-filled across one-market holidays; NaN before first appearance."""
        key = ("ffill", col)
        if key not in self._cache:
            self._cache[key] = self._wide[col].ffill()
        return self._cache[key]

    def filled0(self, col: str) -> pd.DataFrame:
        """Forward-filled, and 0 before a ticker first appears."""
        key = ("zero", col)
        if key not in self._cache:
            self._cache[key] = self.ffilled(col).fillna(0.0)
        return self._cache[key]


def _as_pivots(src: pd.DataFrame | Pivots) -> Pivots:
    return src if isinstance(src, Pivots) else Pivots(src)


def _ffill_pivot(src: pd.DataFrame | Pivots) -> pd.DataFrame:
    """date × ticker pivot of value_twd, forward-filled across one-market holidays.
    Pre-IPO cells (before a ticker's first trade) are filled with 0 so they don't
    appear in the stack."""
    pv = _as_pivots(src)
    return pd.DataFrame() if pv.empty else pv.filled0("value_twd")


def combined_twd_series(
    totals_twd: pd.DataFrame | Pivots, start_at_first: bool = False
) -> pd.DataFrame:
    """Per-day combined portfolio value in TWD.
    Forward-fills each ticker's value so a one-market holiday (US closed but TW
    open, or vice versa) does not drop the combined line.

    `start_at_first=False` (constant holdings): start where *every* ticker has
    data, so a ticker with shorter price history doesn't create a misleading
    ramp. `start_at_first=True` (date-aware transactions): start at the *first*
    holding's buy date, so the line legitimately shows the portfolio being
    built up over time."""
    pivot = _ffill_pivot(totals_twd)
    if pivot.empty:
        return pd.DataFrame(columns=["date", "value_twd"])
    # Tickers that are 0 throughout (sold out before this window) have no
    # first value; drop them so they don't break the min/max of the dates.
    firsts = pivot.replace(0, pd.NA).apply(lambda s: s.first_valid_index()).dropna()
    anchor = None
    if not firsts.empty:
        anchor = firsts.min() if start_at_first else firsts.max()
    if anchor is not None:
        pivot = pivot.loc[anchor:]
    out = pivot.sum(axis=1).reset_index()
    out.columns = ["date", "value_twd"]
    return out


def _pivot0(src: pd.DataFrame | Pivots, col: str) -> pd.DataFrame:
    """date × ticker pivot of `col`, ffilled across holidays and 0-filled before
    a ticker first appears."""
    return _as_pivots(src).filled0(col)


def market_gain_by_ticker(
    totals_twd: pd.DataFrame | Pivots,
    value_col: str = "value_twd",
    price_col: str = "price_twd",
) -> pd.DataFrame:
    """date × ticker pivot of daily *market* gain (TWD by default; pass
    value_col="value", price_col="close_price" for native currency) — the
    day-over-day value change with the cash flow from that day's buys/sells
    removed.

    A buy/sell changes portfolio value but is not a market gain, so we subtract
    (Δshares × that day's price). For constant holdings Δshares is 0 every day,
    so this equals a plain value.diff() (and it also cleanly zeroes the spike on
    a ticker's first appearance). Feeds the daily-gain charts, the summary
    cards and the performance figures so purchases don't read as gains."""
    pv = _as_pivots(totals_twd)
    if pv.empty:
        return pd.DataFrame()
    value = pv.filled0(value_col)
    shares = pv.filled0("shares")
    if price_col in pv.columns:
        # Explicit price, so a full sell-out day (shares 0, value 0) still
        # prices the shares that left at that day's close.
        price_per_share = pv.filled0(price_col)
    else:
        price_per_share = value.div(shares).where(shares > 0, 0.0)
    dshares = shares.diff()
    if len(dshares) > 0:
        # First row has no prior day; treat the opening position as bought-in
        # (a contribution), so its value doesn't count as a gain.
        dshares.iloc[0] = shares.iloc[0]
    contributions = (dshares * price_per_share).fillna(0.0)
    return value.diff() - contributions


def time_weighted_return_pct(gain: pd.Series, prev_value: pd.Series) -> float:
    """Time-weighted return (%) over a window: chain each day's return
    gain_t / value_{t-1}. Unlike Σgain / starting value, money added mid-window
    (which earns nothing until it is in) doesn't inflate the percentage.
    Days with no prior value (nothing held yet) contribute a 0% return."""
    r = (gain / prev_value).where(prev_value > 0, 0.0).fillna(0.0)
    return float(((1.0 + r).prod() - 1.0) * 100.0)


def portfolio_tickers(holdings: pd.DataFrame, transactions: list[dict] | None) -> list[str]:
    """Current holdings plus any ticker that appears in the transaction log, so
    fully sold-out positions still count toward history while they were held."""
    tickers = list(holdings["ticker"])
    for t in transactions or []:
        if t["ticker"] not in tickers:
            tickers.append(t["ticker"])
    return tickers


def stacked_twd_long(totals_twd: pd.DataFrame | Pivots) -> pd.DataFrame:
    """Long-form table for the per-ticker stacked area chart.
    Forward-fills each ticker's value across holidays so the stack is continuous;
    pre-IPO contributions stay at 0."""
    pivot = _ffill_pivot(totals_twd)
    if pivot.empty:
        return pd.DataFrame(columns=["date", "ticker", "value_twd"])
    pivot = pivot[pivot.sum(axis=1) > 0]
    return pivot.reset_index().melt(
        id_vars="date", var_name="ticker", value_name="value_twd"
    )


def refresh_all() -> str:
    """Re-fetch the latest prices/FX for THIS session's holdings into the shared
    price cache, then drop the cached reads so the new data shows immediately.
    Totals are recomputed in-memory on the next render — no user data is written
    to the shared DB.
    """
    holdings = session_holdings()
    if holdings.empty:
        return "No holdings to fetch."
    tickers = portfolio_tickers(holdings, st.session_state.get("transactions"))
    fetch_for_tickers(tickers)
    fetch_fx_rates()
    get_prices.clear()
    get_fx_rates.clear()
    return f"Refreshed prices for {len(tickers)} holdings."


def _wipe_all_holdings_data() -> None:
    """Clear this session's holdings. Only session state is touched — the shared
    `prices`/`fx_rates` cache is public market data and is left intact, and no
    holdings/totals are stored in the shared DB anymore.
    """
    for key in (
        "holdings_rows",
        "holdings_sig",
        "holdings_text_input",
        "holdings_changed",
        "realized_pl",
        "transactions",
    ):
        st.session_state.pop(key, None)


def main() -> None:
    init_db()

    # Per-browser persistence. Instantiating LocalStorage mounts a hidden
    # component that loads all stored items (blocking briefly on first run),
    # so getItem/setItem work for the rest of this run.
    ls = LocalStorage()

    # A pending clear is handled here — before holdings are resolved — so the
    # localStorage delete renders in a normally-completing run (deleting inside
    # the button handler then st.rerun() would abort before the delete is sent).
    if st.session_state.pop("pending_clear", False):
        _wipe_all_holdings_data()
        clear_holdings_in_browser(ls)

    # Resolve the theme name BEFORE rendering anything that depends on
    # `theme` (title, columns). The selectbox itself is rendered below
    # inside the main top bar — CSS injected via st.markdown still applies
    # globally regardless of where the <style> tag sits in the DOM.
    # First visit in this session: hydrate the widget's session_state from
    # this browser's localStorage so the saved theme survives reloads.
    if "ui_theme" not in st.session_state:
        saved_theme = load_theme_from_browser(ls)
        if saved_theme:
            st.session_state["ui_theme"] = saved_theme

    theme_name = st.session_state.get("ui_theme", next(iter(THEMES)))
    if theme_name not in THEMES:
        theme_name = next(iter(THEMES))
    theme = THEMES[theme_name]

    st.markdown(theme["css"], unsafe_allow_html=True)
    if pio.templates.default != theme["plotly"]:
        pio.templates.default = theme["plotly"]

    title_col, theme_col, refresh_col, hide_col = st.columns(
        [4, 1.8, 1.4, 1.4], vertical_alignment="center"
    )
    with title_col:
        st.title(theme["title"])
        st.caption("US + TW daily prices · holdings × close → daily portfolio value (TWD combined)")
    with theme_col:
        def _persist_theme() -> None:
            save_theme_to_browser(ls, st.session_state["ui_theme"])

        st.selectbox(
            "🎨 Theme",
            list(THEMES),
            key="ui_theme",
            label_visibility="collapsed",
            on_change=_persist_theme,
        )
    with refresh_col:
        if st.button("🔄 Refresh prices", width="stretch"):
            with st.spinner("Fetching from Yahoo Finance..."):
                msg = refresh_all()
            st.success(msg)
    with hide_col:
        if "hide_summary" not in st.session_state:
            saved_hide = load_hide_summary_from_browser(ls)
            if saved_hide is not None:
                st.session_state["hide_summary"] = saved_hide

        def _persist_hide_summary() -> None:
            save_hide_summary_to_browser(ls, st.session_state["hide_summary"])

        hide_summary = st.toggle(
            "Hide totals",
            value=False,
            key="hide_summary",
            on_change=_persist_hide_summary,
        )

    # Reserve a slot at the very top of the sidebar for the Controls block.
    # We populate it AFTER _ensure_holdings_loaded() runs so we know whether
    # holdings exist (after a fresh Apply click, the session state is only
    # updated mid-run inside that helper).
    with st.sidebar:
        controls_slot = st.empty()

    # Holdings input renders below the reserved slot.
    if not _ensure_holdings_loaded(ls):
        return

    with st.sidebar:
        st.caption("Holdings are saved in your browser only (this device).")

    # Now fill the reserved slot at the top — holdings exist at this point.
    with controls_slot.container():
        st.header("Controls")
        if st.button("🗑️ Clear holdings", width="stretch", type="secondary"):
            # Defer to the top-of-run handler so the localStorage delete is sent
            # before this session re-resolves (and re-saves) holdings.
            st.session_state["pending_clear"] = True
            st.rerun()

        st.divider()

    holdings = session_holdings()
    if holdings.empty:
        st.warning("No holdings loaded. Upload your `holdings.yaml` from the sidebar.")
        return

    # When a dated transaction log is present, shares are date-aware (a holding
    # contributes only from its buy date), and "All" spans from the first buy.
    transactions = st.session_state.get("transactions")
    date_aware = bool(transactions)
    # Include sold-out tickers so history counts them while they were held.
    tickers = portfolio_tickers(holdings, transactions)
    market_map = dict(zip(holdings["ticker"], holdings["market"]))
    for t in transactions or []:
        market_map.setdefault(t["ticker"], t["market"])

    # Fetch any tickers missing from the shared price cache (e.g. first run on
    # Streamlit Cloud, or a newly added ticker), then any whose market has
    # closed since they were last fetched.
    _ensure_prices_loaded(tickers)
    _auto_refresh_stale({t: market_map[t] for t in tickers})

    # Date-range control (main page). "All" = first buy date → today for a
    # transaction log; otherwise the full available price history.
    today = date.today()
    first_buy_str = (
        min((t["date"] for t in transactions), default=None) if transactions else None
    )
    all_start = date.fromisoformat(first_buy_str) if first_buy_str else date(2000, 1, 1)

    st.caption("Date range")
    range_choice = st.radio(
        "Date range",
        ["1M", "3M", "6M", "1Y", "All", "Custom"],
        index=3,
        horizontal=True,
        label_visibility="collapsed",
        key="main_date_range",
    )
    _preset_days = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365}
    if range_choice == "Custom":
        picked = st.date_input(
            "Custom range",
            value=(today - timedelta(days=365), today),
            max_value=today,
            key="custom_date_range",
        )
        if isinstance(picked, tuple) and len(picked) == 2:
            start_d, end_d = picked
        else:
            start_d, end_d = today - timedelta(days=365), today
    elif range_choice == "All":
        start_d, end_d = all_start, today
    else:
        start_d, end_d = today - timedelta(days=_preset_days[range_choice]), today

    start_s = start_d.isoformat()
    end_s = end_d.isoformat()
    prices = get_prices(tuple(tickers), start_s, end_s)
    fx = get_fx_rates("USDTWD")

    # Compute this session's daily totals in-memory: shared prices × this
    # session's holdings. Never read/written from the shared DB, so each user
    # sees only their own portfolio.
    totals = compute_daily_totals(
        holdings=holdings, prices=prices, transactions=transactions
    )

    if totals.empty:
        st.info("No price data yet. Click **🔄 Refresh prices** beside the title to fetch.")
        return

    totals_twd = attach_twd_value(totals, fx)
    # Pivot once; every chart and metric below reads from these.
    pv = Pivots(totals_twd)

    # The 1D…1Y performance figures need about a year of history whatever
    # range is picked for the charts, so they get their own, longer window.
    perf_start = min(start_d, end_d - timedelta(days=PERF_LOOKBACK_DAYS)).isoformat()
    if perf_start < start_s:
        perf_prices = get_prices(tuple(tickers), perf_start, end_s)
        perf_totals = compute_daily_totals(
            holdings=holdings, prices=perf_prices, transactions=transactions
        )
        perf_pv = Pivots(attach_twd_value(perf_totals, fx))
    else:
        perf_pv = pv

    twd_pivot = pv.ffilled("value_twd")
    native_pivot = pv.ffilled("value")
    # Daily market gain (buy/sell cash flows removed), TWD and native currency.
    mkt_gain_tkr = market_gain_by_ticker(pv)
    mkt_gain_native = market_gain_by_ticker(pv, "value", "close_price")

    tw_tickers = [t for t, m in market_map.items() if m == "TW" and t in twd_pivot.columns]
    us_tickers = [t for t, m in market_map.items() if m == "US" and t in twd_pivot.columns]

    def _last_two_with_data(cols: list[str]) -> tuple[str | None, str | None]:
        if not cols:
            return None, None
        sub = totals_twd[totals_twd["ticker"].isin(cols)]
        dates = sorted(sub["date"].unique())
        return (
            dates[-1] if dates else None,
            dates[-2] if len(dates) >= 2 else None,
        )

    tw_today_date, tw_prev_date = _last_two_with_data(tw_tickers)
    us_today_date, us_prev_date = _last_two_with_data(us_tickers)

    def _sum_at(pivot: pd.DataFrame, cols: list[str], date_str: str | None) -> float:
        if not cols or not date_str or date_str not in pivot.index:
            return 0.0
        return float(pivot.loc[date_str, cols].fillna(0).sum())

    tw_today_twd = _sum_at(twd_pivot, tw_tickers, tw_today_date)
    tw_prev_twd = _sum_at(twd_pivot, tw_tickers, tw_prev_date)
    us_today_twd = _sum_at(twd_pivot, us_tickers, us_today_date)
    us_prev_twd = _sum_at(twd_pivot, us_tickers, us_prev_date)
    us_today_usd = _sum_at(native_pivot, us_tickers, us_today_date)
    us_prev_usd = _sum_at(native_pivot, us_tickers, us_prev_date)

    def _gain_between(
        gain: pd.DataFrame, cols: list[str], prev_d: str | None, today_d: str | None
    ) -> float:
        """Market gain of `cols` over (prev_d, today_d] — buys/sells excluded,
        so adding money on the latest day doesn't show up as a daily gain."""
        cols = [c for c in cols if c in gain.columns]
        if gain.empty or not cols or not prev_d or not today_d:
            return 0.0
        window = (gain.index > prev_d) & (gain.index <= today_d)
        return float(gain.loc[window, cols].fillna(0.0).to_numpy().sum())

    tw_gain_twd = _gain_between(mkt_gain_tkr, tw_tickers, tw_prev_date, tw_today_date)
    us_gain_twd = _gain_between(mkt_gain_tkr, us_tickers, us_prev_date, us_today_date)
    us_gain_usd = _gain_between(mkt_gain_native, us_tickers, us_prev_date, us_today_date)

    combined_today = tw_today_twd + us_today_twd
    combined_prev = tw_prev_twd + us_prev_twd if (tw_prev_date or us_prev_date) else None
    combined_delta = (tw_gain_twd + us_gain_twd) if combined_prev else None
    combined_delta_pct = (combined_delta / combined_prev * 100.0) if combined_prev else None

    fx_today = None
    fx_prev = None
    if us_today_date and not fx.empty:
        fx_on = fx[fx["date"] <= us_today_date]
        if not fx_on.empty:
            fx_today = float(fx_on.iloc[-1]["rate"])
            if len(fx_on) >= 2:
                fx_prev = float(fx_on.iloc[-2]["rate"])

    if not hide_summary:
        st.subheader("Summary")
        last_fetch = get_meta("last_price_fetch")
        if last_fetch:
            st.caption(f"Prices last updated: **{last_fetch}** (Taipei, 24hr)")
        if fx_today:
            if fx_prev:
                fx_delta = fx_today - fx_prev
                fx_pct = fx_delta / fx_prev * 100.0
                color = theme["up"] if fx_delta >= 0 else theme["down"]
                st.markdown(
                    f"<small>USD→TWD rate used: <b>{fx_today:,.4f}</b>  "
                    f"<span style='color:{color}'>"
                    f"({fx_delta:+.4f}, {fx_pct:+.2f}%)</span></small>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption(f"USD→TWD rate used: **{fx_today:,.4f}**")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(
                label="Combined Total (TWD)",
                value=f"NT$ {combined_today:,.0f}",
                delta=(
                    f"{combined_delta:+,.0f}  ({combined_delta_pct:+.2f}%)"
                    if combined_delta is not None and combined_prev
                    else None
                ),
            )
            as_of_combined = max(d for d in [tw_today_date, us_today_date] if d) if (tw_today_date or us_today_date) else "—"
            st.caption(f"as of {as_of_combined}")
        with c2:
            tw_gain_pct = (tw_gain_twd / tw_prev_twd * 100.0) if tw_prev_twd else None
            st.metric(
                label="TW stocks (TWD)",
                value=f"NT$ {tw_today_twd:,.0f}",
                delta=(
                    f"{tw_gain_twd:+,.0f}  ({tw_gain_pct:+.2f}%)"
                    if tw_gain_pct is not None
                    else None
                ),
            )
            st.caption(f"as of {tw_today_date or '—'}")
        with c3:
            us_gain_pct = (us_gain_usd / us_prev_usd * 100.0) if us_prev_usd else None
            us_gain_twd_pct = (us_gain_twd / us_prev_twd * 100.0) if us_prev_twd else None
            st.metric(
                label="US stocks (USD)",
                value=f"US$ {us_today_usd:,.2f}",
                delta=(
                    f"{us_gain_usd:+,.2f}  ({us_gain_pct:+.2f}%)"
                    if us_gain_pct is not None
                    else None
                ),
            )
            st.metric(
                label="US stocks (TWD equiv.)",
                value=f"NT$ {us_today_twd:,.0f}",
                delta=(
                    f"{us_gain_twd:+,.0f}  ({us_gain_twd_pct:+.2f}%)"
                    if us_gain_twd_pct is not None
                    else None
                ),
            )
            # The TWD change mixes the stock move with the USD→TWD rate move,
            # so it can have the opposite sign of the USD change. Split it.
            if us_gain_twd_pct is not None and fx_today:
                price_part = us_gain_usd * fx_today
                fx_part = us_gain_twd - price_part
                st.caption(
                    f"= price {price_part:+,.0f}  ·  FX rate {fx_part:+,.0f}"
                )
            st.caption(f"as of {us_today_date or '—'}")

    tab_holdings, tab_history, tab_portfolio = st.tabs(
        ["Holdings", "Price history", "Daily portfolio total"]
    )

    with tab_holdings:
        sorted_t = totals_twd.sort_values(["ticker", "date"]).copy()
        sorted_t["prev_close"] = sorted_t.groupby("ticker")["close_price"].shift(1)
        sorted_t["prev_fx"] = sorted_t.groupby("ticker")["fx_rate"].shift(1)
        last_prices = (
            sorted_t.groupby("ticker", as_index=False)
            .tail(1)[["ticker", "date", "close_price", "prev_close", "fx_rate", "prev_fx"]]
            .rename(columns={"date": "as_of", "close_price": "last_close"})
        )
        view = holdings.merge(last_prices, on="ticker", how="left")
        view["market_value"] = view["last_close"] * view["shares"]
        view["cost_value"] = view["cost_basis"] * view["shares"]
        view["unrealized_pl"] = view["market_value"] - view["cost_value"]
        view["unrealized_pl_pct"] = (
            (view["last_close"] / view["cost_basis"] - 1.0) * 100.0
        ).where(view["cost_basis"].notna() & (view["cost_basis"] != 0))
        view["daily_gain"] = (view["last_close"] - view["prev_close"]) * view["shares"]
        view["daily_gain_pct"] = (
            (view["last_close"] / view["prev_close"] - 1.0) * 100.0
        ).where(view["prev_close"].notna() & (view["prev_close"] != 0))
        # TWD rows pass through; USD rows × FX (NaN if no rate is available).
        to_twd = view["fx_rate"].where(view["currency"] != "TWD", 1.0)
        view["daily_gain_twd"] = view["daily_gain"] * to_twd
        view["market_value_twd"] = view["market_value"] * to_twd
        view["cost_value_twd"] = view["cost_value"] * to_twd
        view["unrealized_pl_twd"] = view["market_value_twd"] - view["cost_value_twd"]
        # daily_gain (TWD) above is the price move only, valued at today's
        # rate. The USD→TWD move on yesterday's value is the FX effect; price
        # + FX together equal the change in TWD value shown on the cards.
        is_usd = view["currency"] != "TWD"
        view["fx_effect_twd"] = (
            view["shares"] * view["prev_close"] * (view["fx_rate"] - view["prev_fx"])
        ).where(is_usd, 0.0)
        view["prev_value_twd"] = (
            view["shares"] * view["prev_close"] * view["prev_fx"].where(is_usd, 1.0)
        )
        # Build a Styler so gain/loss columns render green/red.
        # NumberColumn formats don't support per-cell color, but Styler
        # via st.dataframe does — at the cost of losing column_config
        # formats, so we apply formats inside the Styler instead.
        def _color_sign(v):
            if pd.isna(v):
                return ""
            return f"color:{theme['up']}" if v >= 0 else f"color:{theme['down']}"

        view_table = view[
            [
                "ticker", "market", "shares",
                "cost_basis", "last_close",
                "daily_gain_twd", "daily_gain_pct",
                "market_value_twd",
                "cost_value_twd", "unrealized_pl_twd", "unrealized_pl_pct",
            ]
        ].rename(
            columns={
                "daily_gain_twd": "daily_gain (TWD)",
                "daily_gain_pct": "daily_gain %",
                "market_value_twd": "market_value (TWD)",
                "cost_value_twd": "cost_value (TWD)",
                "unrealized_pl_twd": "unrealized_pl (TWD)",
            }
        )

        # Summary rows (hidden with "Hide totals"): the FX effect on US
        # holdings, then a Total whose daily gain includes it, so the table
        # adds up to the Combined Total card.
        summary_rows = []
        if not hide_summary and not view.empty:
            fx_effect = float(view["fx_effect_twd"].fillna(0.0).sum())
            if is_usd.any():
                summary_rows.append({
                    "ticker": "FX effect", "market": "US",
                    "daily_gain (TWD)": fx_effect,
                })
            total_gain = float(view["daily_gain_twd"].fillna(0.0).sum()) + fx_effect
            prev_total = float(view["prev_value_twd"].fillna(0.0).sum())
            total_mv = float(view["market_value_twd"].fillna(0.0).sum())
            total_cost = float(view["cost_value_twd"].fillna(0.0).sum())
            total_pl = float(view["unrealized_pl_twd"].fillna(0.0).sum())
            summary_rows.append({
                "ticker": "Total", "market": "",
                "daily_gain (TWD)": total_gain,
                "daily_gain %": total_gain / prev_total * 100.0 if prev_total else None,
                "market_value (TWD)": total_mv,
                "cost_value (TWD)": total_cost,
                "unrealized_pl (TWD)": total_pl,
                "unrealized_pl_pct": total_pl / total_cost * 100.0 if total_cost else None,
            })
        n_stock_rows = len(view_table)
        if summary_rows:
            view_table = pd.concat(
                [view_table.reset_index(drop=True), pd.DataFrame(summary_rows)],
                ignore_index=True,
            )
        else:
            view_table = view_table.reset_index(drop=True)
        summary_idx = list(range(n_stock_rows, len(view_table)))

        formats = {
            "shares": "{:,.2f}",
            "cost_basis": "{:,.2f}",
            "last_close": "{:,.2f}",
            "daily_gain (TWD)": "{:+,.0f}",
            "daily_gain %": "{:+.2f}%",
            "market_value (TWD)": "{:,.0f}",
            "cost_value (TWD)": "{:,.0f}",
            "unrealized_pl (TWD)": "{:+,.0f}",
            "unrealized_pl_pct": "{:+.2f}%",
        }
        styled = view_table.style.format(formats, na_rep="—").map(
            _color_sign,
            subset=[
                "daily_gain (TWD)", "daily_gain %",
                "unrealized_pl (TWD)", "unrealized_pl_pct",
            ],
        )
        if summary_idx:
            # Blank (not "—") for cells that don't apply to summary rows.
            styled = styled.format(
                formats, na_rep="", subset=pd.IndexSlice[summary_idx, list(formats)]
            ).apply(
                lambda row: ["font-weight:bold"] * len(row)
                if row.name in summary_idx else [""] * len(row),
                axis=1,
            )

        st.dataframe(
            styled,
            width="stretch",
            hide_index=True,
            column_config={
                "ticker": st.column_config.Column(pinned=True),
            },
        )

        # Realized P&L from CSV transactions (only present when the user
        # imported a transaction log with sell rows).
        realized = st.session_state.get("realized_pl") or []
        if realized:
            st.markdown("##### Realized P&L (closed positions)")
            realized_df = pd.DataFrame(realized)
            usd_pl = realized_df.loc[realized_df["currency"] == "USD", "realized_pl"].sum()
            twd_pl = realized_df.loc[realized_df["currency"] == "TWD", "realized_pl"].sum()
            # Convert USD realized to TWD using the latest available rate for
            # an at-a-glance combined number. Per-trade FX would need the
            # transaction's own date; we keep it simple here.
            latest_fx = fx_today or (
                fx["rate"].iloc[-1] if not fx.empty and "rate" in fx else None
            )
            combined_twd = twd_pl + (usd_pl * latest_fx if latest_fx else 0)

            mcol1, mcol2, mcol3 = st.columns(3)
            with mcol1:
                st.metric("Realized (USD)", f"$ {usd_pl:+,.2f}")
            with mcol2:
                st.metric("Realized (TWD)", f"NT$ {twd_pl:+,.0f}")
            with mcol3:
                if latest_fx:
                    st.metric(
                        "Combined (TWD)",
                        f"NT$ {combined_twd:+,.0f}",
                        help=f"USD realized × {latest_fx:.2f} + TWD realized",
                    )

            realized_view = realized_df.rename(columns={
                "shares_sold": "shares sold",
                "realized_pl": "realized P&L",
            })[["ticker", "currency", "shares sold", "cost", "proceeds", "realized P&L"]]
            realized_styled = realized_view.style.format({
                "shares sold": "{:,.2f}",
                "cost": "{:,.2f}",
                "proceeds": "{:,.2f}",
                "realized P&L": "{:+,.2f}",
            }).map(
                lambda v: (
                    f"color:{theme['up']}" if (isinstance(v, (int, float)) and v >= 0)
                    else f"color:{theme['down']}"
                ) if pd.notna(v) else "",
                subset=["realized P&L"],
            )
            st.dataframe(
                realized_styled,
                width="stretch",
                hide_index=True,
                column_config={"ticker": st.column_config.Column(pinned=True)},
            )

        pie_df = view[view["market_value_twd"].notna() & (view["market_value_twd"] > 0)].copy()
        if not pie_df.empty:
            pie_df = pie_df.sort_values("market_value_twd", ascending=False)
            total_twd = pie_df["market_value_twd"].sum()
            col_a, col_b = st.columns([1, 1])
            with col_a:
                fig_pie = px.pie(
                    pie_df,
                    names="ticker",
                    values="market_value_twd",
                    title=f"Holdings allocation by ticker (TWD)  ·  Total NT$ {total_twd:,.0f}",
                    hole=0.45,
                )
                fig_pie.update_traces(
                    textposition="outside",
                    textinfo="label+percent",
                    hovertemplate="<b>%{label}</b><br>NT$ %{value:,.0f}<br>%{percent}<extra></extra>",
                )
                fig_pie.update_layout(height=420, showlegend=True)
                st.plotly_chart(fig_pie, width="stretch")
            with col_b:
                market_pie = (
                    pie_df.groupby("market", as_index=False)["market_value_twd"].sum()
                )
                fig_pie_mkt = px.pie(
                    market_pie,
                    names="market",
                    values="market_value_twd",
                    title="Holdings allocation by market (TWD)",
                    hole=0.45,
                    color="market",
                    color_discrete_map={"TW": theme["accent"], "US": theme["down"]},
                )
                fig_pie_mkt.update_traces(
                    textposition="outside",
                    textinfo="label+percent",
                    hovertemplate="<b>%{label}</b><br>NT$ %{value:,.0f}<br>%{percent}<extra></extra>",
                )
                fig_pie_mkt.update_layout(height=420, showlegend=True)
                st.plotly_chart(fig_pie_mkt, width="stretch")

    with tab_history:
        if prices.empty:
            st.info("No price history in this date range.")
        else:
            chosen = st.multiselect(
                "Tickers",
                options=sorted(prices["ticker"].unique()),
                default=sorted(prices["ticker"].unique()),
            )
            sub = prices[prices["ticker"].isin(chosen)]
            sub = sub[sub["close"].notna() & (sub["close"] > 0)]
            if sub.empty:
                st.info("Pick at least one ticker.")
            else:
                fig = px.line(
                    sub,
                    x="date",
                    y="close",
                    color="ticker",
                    title="Daily close price (native currency)",
                )
                fig.update_layout(hovermode="x unified", height=500)
                fig.update_yaxes(rangemode="tozero")
                st.plotly_chart(fig, width="stretch")

    with tab_portfolio:
        ffill_twd = _ffill_pivot(pv)
        combined = combined_twd_series(pv, start_at_first=date_aware)
        # Total daily market gain (buy/sell cash flows removed) = row-sum of the
        # per-ticker gain; used for the gain charts and the performance figures
        # so that buying more never reads as a "gain".
        total_mkt_gain = (
            mkt_gain_tkr.sum(axis=1) if not mkt_gain_tkr.empty else pd.Series(dtype=float)
        )
        # Combined value per day (holiday-ffilled), for daily return denominators.
        val_series = pv.filled0("value_twd").sum(axis=1)

        # Performance figures use the longer perf window (see perf_pv above).
        if perf_pv is pv:
            perf_combined, perf_gain, perf_val = combined, total_mkt_gain, val_series
        else:
            perf_combined = combined_twd_series(perf_pv, start_at_first=date_aware)
            perf_gain_tkr = market_gain_by_ticker(perf_pv)
            perf_gain = (
                perf_gain_tkr.sum(axis=1) if not perf_gain_tkr.empty else pd.Series(dtype=float)
            )
            perf_val = perf_pv.filled0("value_twd").sum(axis=1)

        if not combined.empty:
            st.subheader("Portfolio performance")
            combined_sorted = perf_combined.sort_values("date").reset_index(drop=True)
            combined_sorted["date_dt"] = pd.to_datetime(combined_sorted["date"])
            latest_dt = combined_sorted["date_dt"].max()

            # Market gain and prior-day value indexed by datetime, for
            # cumulative-over-window sums and time-weighted returns.
            gain_by_dt = perf_gain.copy()
            gain_by_dt.index = pd.to_datetime(gain_by_dt.index)
            prev_val_by_dt = perf_val.shift()
            prev_val_by_dt.index = pd.to_datetime(prev_val_by_dt.index)

            periods = [
                ("1D", pd.DateOffset(days=1)),
                ("1W", pd.DateOffset(days=7)),
                ("1M", pd.DateOffset(months=1)),
                ("3M", pd.DateOffset(months=3)),
                ("6M", pd.DateOffset(months=6)),
                ("9M", pd.DateOffset(months=9)),
                ("1Y", pd.DateOffset(years=1)),
            ]

            # Performance = market gain over the window (excludes money added by
            # purchases), and its time-weighted return: daily returns chained,
            # so money added mid-window doesn't inflate the percentage.
            perf_cols = st.columns(len(periods))
            for col, (label, offset) in zip(perf_cols, periods):
                target = latest_dt - offset
                past = combined_sorted[combined_sorted["date_dt"] <= target]
                with col:
                    if past.empty:
                        st.metric(label=label, value="N/A")
                    else:
                        in_window = gain_by_dt.index > target
                        delta = float(gain_by_dt[in_window].sum())
                        delta_pct = time_weighted_return_pct(
                            gain_by_dt[in_window], prev_val_by_dt[in_window]
                        )
                        st.metric(
                            label=label,
                            value=f"{delta:+,.0f}",
                            delta=f"{delta_pct:+.2f}%",
                        )

            st.divider()

            fig0 = px.line(
                combined,
                x="date",
                y="value_twd",
                title="Daily combined portfolio value (TWD equivalent)",
            )
            fig0.update_layout(hovermode="x unified", height=380, yaxis_title="Value (TWD)")
            fig0.update_yaxes(rangemode="tozero")
            st.plotly_chart(fig0, width="stretch")

            # Shared controls row: range selector (left) + view toggle (right).
            # The same range filters both Total and By Stock views so the user
            # only chooses the window once.
            col_range, col_view = st.columns([2, 1])
            with col_range:
                st.caption("Range")
                range_choice = st.radio(
                    "Range",
                    options=["1W", "1M", "3M", "6M", "1Y", "All"],
                    index=1,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="gain_range",
                )
            with col_view:
                st.caption("View")
                gain_view = st.radio(
                    "Gain view",
                    ["Total", "By Stock"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="gain_view",
                )

            def _cutoff(max_date, choice):
                if choice == "1W":
                    return max_date - pd.DateOffset(days=7)
                if choice == "1M":
                    return max_date - pd.DateOffset(months=1)
                if choice == "3M":
                    return max_date - pd.DateOffset(months=3)
                if choice == "6M":
                    return max_date - pd.DateOffset(months=6)
                if choice == "1Y":
                    return max_date - pd.DateOffset(years=1)
                return None  # "All"

            if gain_view == "Total":
                # Market gain (buys/sells removed), as % of the prior day's
                # combined value.
                gain = pd.DataFrame({
                    "date": total_mkt_gain.index,
                    "gain_twd": total_mkt_gain.values,
                    "prev_val": val_series.shift().values,
                })
                gain = gain[gain["prev_val"] > 0].copy()
                gain["gain_pct"] = gain["gain_twd"] / gain["prev_val"] * 100.0
                if not gain.empty:
                    gain["date"] = pd.to_datetime(gain["date"])

                    cutoff = _cutoff(gain["date"].max(), range_choice)
                    gain_filtered = gain if cutoff is None else gain[gain["date"] >= cutoff]

                    colors = [theme["up"] if v >= 0 else theme["down"] for v in gain_filtered["gain_twd"]]
                    fig_gain = make_subplots(specs=[[{"secondary_y": True}]])
                    fig_gain.add_trace(
                        go.Bar(
                            x=gain_filtered["date"],
                            y=gain_filtered["gain_twd"],
                            marker_color=colors,
                            name="Gain (TWD)",
                            hovertemplate="%{x|%Y-%m-%d}<br>Gain: %{y:,.0f} TWD<extra></extra>",
                        ),
                        secondary_y=False,
                    )
                    fig_gain.add_trace(
                        go.Scatter(
                            x=gain_filtered["date"],
                            y=gain_filtered["gain_pct"],
                            mode="lines",
                            name="Gain %",
                            line=dict(color=theme["accent"], width=1.5),
                            hovertemplate="%{x|%Y-%m-%d}<br>Gain: %{y:+.2f}%<extra></extra>",
                        ),
                        secondary_y=True,
                    )
                    fig_gain.update_layout(
                        title=f"Daily portfolio gain — {range_choice} (TWD and %)",
                        hovermode="x unified",
                        height=380,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    # autorange=True ensures both y-axes auto-fit to the
                    # filtered data (no leftover range from previous window).
                    fig_gain.update_yaxes(title_text="Gain (TWD)", secondary_y=False, autorange=True)
                    fig_gain.update_yaxes(title_text="Gain (%)", secondary_y=True, autorange=True)
                    st.plotly_chart(fig_gain, width="stretch", config={"displaylogo": False})
            else:
                # Per-ticker market gain, restricted to days the ticker is
                # actually held (so pre-buy days don't show as 0 bars). A day
                # counts if shares were held at that day's or the prior close,
                # so a full sell-out day's move still shows.
                shares_pivot0 = _pivot0(pv, "shares")
                stock_gains = []
                for ticker in mkt_gain_tkr.columns:
                    s_held = shares_pivot0[ticker]
                    held = (s_held > 0) | (s_held.shift() > 0)
                    s = mkt_gain_tkr[ticker][held]
                    if s.empty:
                        continue
                    ticker_data = pd.DataFrame({
                        "date": s.index,
                        "ticker": ticker,
                        "gain_twd": s.values,
                    }).dropna(subset=["gain_twd"])
                    stock_gains.append(ticker_data)

                if stock_gains:
                    stock_gain_df = pd.concat(stock_gains, ignore_index=True)
                    stock_gain_df["date"] = pd.to_datetime(stock_gain_df["date"])

                    # Reuse the shared range_choice from above
                    cutoff = _cutoff(stock_gain_df["date"].max(), range_choice)
                    filtered = (
                        stock_gain_df
                        if cutoff is None
                        else stock_gain_df[stock_gain_df["date"] >= cutoff]
                    ).copy()

                    def _fmt_gain(v: float) -> str:
                        color = theme["up"] if v >= 0 else theme["down"]
                        return f"<span style='color:{color}'>{v:+,.0f}</span>"

                    palette = theme["colorway"]
                    tickers_sorted = sorted(filtered["ticker"].unique())
                    color_map = {t: palette[i % len(palette)] for i, t in enumerate(tickers_sorted)}

                    fig_stock_gain = go.Figure()
                    for ticker in tickers_sorted:
                        tdf = filtered[filtered["ticker"] == ticker].sort_values("date")
                        # Build customdata as a plain list of single-element
                        # lists. .values can be a PyArrow-backed pandas array
                        # on newer stacks (Streamlit Cloud / Python 3.14),
                        # which doesn't support .reshape(); .tolist() avoids
                        # the dtype-specific path entirely.
                        formatted = tdf["gain_twd"].apply(_fmt_gain).tolist()
                        fig_stock_gain.add_trace(
                            go.Bar(
                                x=tdf["date"],
                                y=tdf["gain_twd"],
                                name=ticker,
                                marker_color=color_map[ticker],
                                customdata=[[v] for v in formatted],
                                hovertemplate=f"{ticker}: %{{customdata[0]}}<extra></extra>",
                            )
                        )

                    daily_total = filtered.groupby("date")["gain_twd"].sum().reset_index()
                    daily_total["formatted"] = daily_total["gain_twd"].apply(_fmt_gain)
                    fig_stock_gain.add_trace(
                        go.Scatter(
                            x=daily_total["date"],
                            y=[0] * len(daily_total),
                            mode="markers",
                            marker=dict(opacity=0, size=0.1),
                            showlegend=False,
                            customdata=[[v] for v in daily_total["formatted"].tolist()],
                            hovertemplate="<b>Total: %{customdata[0]}</b><extra></extra>",
                            hoverinfo="text",
                        )
                    )

                    fig_stock_gain.update_layout(
                        title=f"Daily gain by stock — {range_choice} (TWD)",
                        hovermode="x unified",
                        height=760,
                        yaxis_title="Gain (TWD)",
                        barmode="group",
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    fig_stock_gain.update_yaxes(autorange=True)
                    st.plotly_chart(
                        fig_stock_gain,
                        width="stretch",
                        config={"displaylogo": False},
                    )

        # date × market totals: group the ticker columns by market and sum.
        per_day_market = pd.DataFrame()
        if not ffill_twd.empty:
            by_market = ffill_twd.T.groupby(
                ffill_twd.columns.map(lambda t: market_map.get(t))
            ).sum().T
            per_day_market = (
                by_market.rename_axis(index="date", columns="market")
                .stack()
                .rename("value_twd")
                .reset_index()
            )
            per_day_market = per_day_market[per_day_market["value_twd"] > 0].sort_values(
                ["date", "market"]
            )
        if not per_day_market.empty:
            fig1 = px.line(
                per_day_market,
                x="date",
                y="value_twd",
                color="market",
                title="Daily portfolio total — TW vs US (both in TWD)",
            )
            fig1.update_layout(hovermode="x unified", height=380, yaxis_title="Value (TWD)")
            fig1.update_yaxes(rangemode="tozero")
            st.plotly_chart(fig1, width="stretch")

        stacked = stacked_twd_long(pv)
        if not stacked.empty:
            fig2 = px.area(
                stacked,
                x="date",
                y="value_twd",
                color="ticker",
                line_group="ticker",
                title="Daily value contribution by ticker (stacked, TWD)",
            )
            fig2.update_layout(hovermode="x unified", height=500)
            fig2.update_yaxes(rangemode="tozero")
            st.plotly_chart(fig2, width="stretch")


if __name__ == "__main__":
    main()
