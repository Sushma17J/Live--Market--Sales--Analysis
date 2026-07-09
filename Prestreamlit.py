"""
Live Market Analysis Dashboard  ·  v2  (cry_sto.ipynb edition)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Changes from v1:
  • Full Market Summary — Chg % green/red, RSI(14) overbought/oversold coloured
  • NEW live 1-minute OHLCV table (Time | Ticker | O | H | L | C | V)
    placed right below the page title, updates every refresh
  • ML Predictions — removed the ℹ️ info box

Run:
  py -3.11 -m pip install streamlit yfinance plotly pandas numpy scikit-learn xgboost streamlit-autorefresh
  py -3.11 -m streamlit run live_market_v2.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
from datetime import datetime, date, timedelta
import streamlit.components.v1 as components
try:
    import pytz
    HAS_PYTZ = True
except ImportError:
    HAS_PYTZ = False

warnings.filterwarnings("ignore")

# ── Auto-refresh ───────────────────────────────────────────────────────────────
try:
    from streamlit_autorefresh import st_autorefresh
    HAS_AUTOREFRESH = True
except (ImportError, ModuleNotFoundError):
    HAS_AUTOREFRESH = False
    st_autorefresh = None

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Live Market Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ──────────────────────────────────────────────────────────────────
START_DATE = "2020-01-01"
END_DATE   = date.today()

TICKER_GROUPS = {
    "🇺🇸 US Stocks":       ["AAPL", "MSFT", "GOOGL", "TSLA"],
    "🇮🇳 Indian Stocks":   ["RELIANCE.NS", "TCS.NS", "INFY.NS"],
    "🇯🇵 Japanese Stocks": ["7203.T", "6758.T"],
    "🇬🇧 UK Stocks":       ["HSBA.L", "BP.L"],
    "🪙 Crypto":            ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD"],
}
ALL_TICKERS = [t for grp in TICKER_GROUPS.values() for t in grp]

TICKER_NAMES = {
    "AAPL":"Apple",        "MSFT":"Microsoft",   "GOOGL":"Alphabet",   "TSLA":"Tesla",
    "RELIANCE.NS":"Reliance","TCS.NS":"TCS",      "INFY.NS":"Infosys",
    "7203.T":"Toyota",     "6758.T":"Sony",
    "HSBA.L":"HSBC",       "BP.L":"BP",
    "BTC-USD":"Bitcoin",   "ETH-USD":"Ethereum", "SOL-USD":"Solana",
    "BNB-USD":"BNB",       "XRP-USD":"XRP",
}

BG    = "#0e1117"
CARD  = "#1a1d23"
GREEN = "#00d084"
RED   = "#ff4b4b"
BLUE  = "#7c83fd"
AMBER = "#f0a027"

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
  .stApp {{background-color:{BG}}}
  .metric-card {{
      background:{CARD};border-radius:12px;padding:16px 20px;
      margin:4px 0;border-left:4px solid {BLUE};
  }}
  .metric-ticker {{font-size:.75rem;color:#888;font-weight:600;letter-spacing:1px}}
  .metric-name   {{font-size:.85rem;color:#ccc;margin-bottom:4px}}
  .metric-price  {{font-size:1.6rem;font-weight:700;color:#fff}}
  .metric-change {{font-size:.9rem;font-weight:600}}
  .positive {{color:{GREEN}}} .negative {{color:{RED}}} .neutral {{color:#aaa}}
  .badge-up   {{display:inline-block;padding:3px 12px;border-radius:20px;font-size:.8rem;
                font-weight:700;background:rgba(0,208,132,.2);color:{GREEN};border:1px solid {GREEN}}}
  .badge-down {{display:inline-block;padding:3px 12px;border-radius:20px;font-size:.8rem;
                font-weight:700;background:rgba(255,75,75,.2);color:{RED};border:1px solid {RED}}}
  .section-hdr {{font-size:1.1rem;font-weight:700;color:#fff;
                 padding:8px 0;border-bottom:1px solid #2a2d35;margin-bottom:12px}}
  .stTabs [data-baseweb="tab"] {{color:#888}}
  .stTabs [aria-selected="true"] {{color:#fff!important}}
  div[data-testid="stSidebar"] {{background:{CARD}}}
  .refresh-badge {{background:rgba(124,131,253,.15);color:{BLUE};border:1px solid {BLUE};
                   border-radius:20px;padding:3px 12px;font-size:.75rem;display:inline-block}}
  .date-badge {{background:rgba(0,208,132,.1);color:{GREEN};border:1px solid {GREEN};
                border-radius:20px;padding:3px 12px;font-size:.75rem;display:inline-block}}

  /* ── Live OHLCV table ───────────────────────────────────────── */
  .ohlcv-wrap {{overflow-x:auto;margin-bottom:10px}}
  .ohlcv-table {{width:100%;border-collapse:collapse;font-size:12px;font-family:monospace}}
  .ohlcv-table th {{
      background:#1e2235;color:#8892b0;font-weight:600;
      padding:8px 12px;text-align:center;
      border-bottom:2px solid {BLUE};letter-spacing:.5px;
      position:sticky;top:0;
  }}
  .ohlcv-table td {{
      padding:6px 12px;text-align:right;
      border-bottom:1px solid #1e2235;color:#e8eaf0;
  }}
  .ohlcv-table td.time-col {{color:{BLUE};font-weight:600;text-align:center}}
  .ohlcv-table td.ticker-col {{color:#fff;font-weight:700;text-align:left}}
  .ohlcv-table td.seg-col {{color:#8892b0;font-size:11px;text-align:left}}
  .ohlcv-table tr:hover td {{background:rgba(79,110,247,.06)}}
  .ohlcv-table tr.crypto-row td {{border-left:3px solid {AMBER}}}
  .ohlcv-table tr.us-row td {{border-left:3px solid {BLUE}}}
  .ohlcv-table tr.india-row td {{border-left:3px solid {GREEN}}}
  .ohlcv-table tr.uk-row td {{border-left:3px solid #c47aff}}
  .ohlcv-table tr.japan-row td {{border-left:3px solid #f05252}}

  /* ── Coloured summary table ─────────────────────────────────── */
  .summary-table {{width:100%;border-collapse:collapse;font-size:12px}}
  .summary-table th {{
      background:#1e2235;color:#8892b0;font-weight:600;
      padding:9px 14px;text-align:left;
      border-bottom:2px solid #2d3252;letter-spacing:.4px;
  }}
  .summary-table td {{
      padding:9px 14px;border-bottom:1px solid #1e2235;
      color:#e8eaf0;font-family:monospace;font-size:12px;
  }}
  .summary-table tr:hover td {{background:rgba(79,110,247,.05)}}
  .chg-up   {{color:{GREEN}!important;font-weight:600}}
  .chg-down {{color:{RED}!important;font-weight:600}}
  .rsi-ob   {{color:{RED}!important;font-weight:700;background:rgba(255,75,75,.12);
              padding:2px 8px;border-radius:10px}}
  .rsi-os   {{color:{GREEN}!important;font-weight:700;background:rgba(0,208,132,.12);
              padding:2px 8px;border-radius:10px}}
  .rsi-neutral {{color:#aaa}}
  .seg-pill {{display:inline-block;padding:2px 8px;border-radius:10px;
              font-size:10px;font-weight:600;font-family:sans-serif}}
</style>
""", unsafe_allow_html=True)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HELPER FUNCTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def calc_rsi(series: pd.Series, n: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(n).mean()
    loss  = (-delta.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-9))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_index().copy()
    df["return"]       = df["Close"].pct_change()
    df["log_return"]   = np.log(df["Close"] / df["Close"].shift(1))
    df["ma_7"]         = df["Close"].rolling(7).mean()
    df["ma_20"]        = df["Close"].rolling(20).mean()
    df["ma_30"]        = df["Close"].rolling(30).mean()
    df["ma_50"]        = df["Close"].rolling(50).mean()
    df["ma_200"]       = df["Close"].rolling(200).mean()
    df["vol_30"]       = df["return"].rolling(30).std()
    df["rsi_14"]       = calc_rsi(df["Close"])
    df["bb_mid"]       = df["Close"].rolling(20).mean()
    df["bb_std"]       = df["Close"].rolling(20).std()
    df["bb_upper"]     = df["bb_mid"] + 2 * df["bb_std"]
    df["bb_lower"]     = df["bb_mid"] - 2 * df["bb_std"]
    df["atr_14"]       = (df["High"] - df["Low"]).rolling(14).mean()
    df["return_lag_1"] = df["return"].shift(1)
    df["return_lag_2"] = df["return"].shift(2)
    df["return_lag_3"] = df["return"].shift(3)
    df["return_lag_5"] = df["return"].shift(5)
    return df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DATA FETCHING
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@st.cache_data(ttl=60)
def fetch_full_history(ticker: str) -> pd.DataFrame:
    """Daily OHLCV from 2020-01-01 → today. TTL = 60 s."""
    try:
        t  = yf.Ticker(ticker)
        df = t.history(start=START_DATE, end=str(END_DATE), interval="1d")
        if df.empty:
            return pd.DataFrame()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[["Open","High","Low","Close","Volume"]].dropna()
        df = build_features(df)
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60)
def fetch_quote(ticker: str) -> dict:
    """Live price snapshot. TTL = 60 s."""
    try:
        info  = yf.Ticker(ticker).info
        price = info.get("currentPrice") or info.get("regularMarketPrice") or 0
        prev  = info.get("previousClose") or info.get("regularMarketPreviousClose") or price
        chg   = price - prev
        pct   = (chg / prev * 100) if prev else 0
        return {
            "price": price, "change": chg, "pct": pct,
            "high52":   info.get("fiftyTwoWeekHigh", 0),
            "low52":    info.get("fiftyTwoWeekLow",  0),
            "mktcap":   info.get("marketCap",        0),
            "volume":   info.get("volume",           0),
            "currency": info.get("currency",       "USD"),
        }
    except Exception:
        return {"price":0,"change":0,"pct":0,"high52":0,"low52":0,"mktcap":0,"volume":0,"currency":""}


@st.cache_data(ttl=60)
def fetch_1min_ohlcv(ticker: str, n_bars: int = 5, _minute_key: str = ""):
    """
    Returns (df, source_label, tz_label).
    Timestamps are converted to the exchange local timezone:
      - Indian stocks  → IST  (Asia/Kolkata)
      - US stocks      → ET   (America/New_York)
      - Japanese stocks→ JST  (Asia/Tokyo)
      - UK stocks      → BST/GMT (Europe/London)
      - Crypto         → UTC  (global market)
    """
    tz_name  = TICKER_TZ.get(ticker, "UTC")
    tz_short = TZ_LABEL.get(tz_name, "UTC")

    def _to_local(idx):
        """Convert a DatetimeIndex (any tz or naive UTC) → local tz string."""
        idx = pd.to_datetime(idx)
        if idx.tz is None:
            idx = idx.tz_localize("UTC")          # assume UTC if naive
        else:
            idx = idx.tz_convert("UTC")            # normalise to UTC first
        if HAS_PYTZ:
            import pytz as _pytz
            local_tz = _pytz.timezone(tz_name)
            idx = idx.tz_convert(local_tz)
        return idx.strftime("%H:%M:%S")

    def _to_local_date(idx):
        idx = pd.to_datetime(idx)
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        else:
            idx = idx.tz_convert("UTC")
        if HAS_PYTZ:
            import pytz as _pytz
            local_tz = _pytz.timezone(tz_name)
            idx = idx.tz_convert(local_tz)
        return idx.strftime("%Y-%m-%d")

    # ── Attempt 1-minute bars ─────────────────────────────────────────────────
    try:
        t  = yf.Ticker(ticker)
        df = t.history(period="1d", interval="1m")
        if df is not None and not df.empty:
            df = df[["Open","High","Low","Close","Volume"]].dropna().tail(n_bars).copy()
            if not df.empty:
                df.index = _to_local(df.index)
                return df, "1m-live", tz_short
    except Exception:
        pass

    # ── Fallback: last N daily bars ───────────────────────────────────────────
    try:
        t  = yf.Ticker(ticker)
        df = t.history(period="5d", interval="1d")
        if df is not None and not df.empty:
            df = df[["Open","High","Low","Close","Volume"]].dropna().tail(n_bars).copy()
            if not df.empty:
                df.index = _to_local_date(df.index)
                return df, "daily-fallback", tz_short
    except Exception:
        pass

    return pd.DataFrame(), "no-data", tz_short


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ML
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

FEATURE_COLS = [
    "return_lag_1","return_lag_2","return_lag_3","return_lag_5",
    "ma_7","ma_30","vol_30","rsi_14",
]

@st.cache_data(ttl=300)
def train_xgb(ticker: str):
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import roc_auc_score
        from xgboost import XGBClassifier

        df = fetch_full_history(ticker)
        if df is None or len(df) < 120:
            return None, None, 0.5
        df = df.copy()
        df["fwd_ret"] = df["Close"].pct_change(3).shift(-3)
        df["target"]  = (df["fwd_ret"] > 0).astype(int)
        clean = df.dropna(subset=FEATURE_COLS + ["target"])
        if len(clean) < 100:
            return None, None, 0.5

        split = int(len(clean) * 0.8)
        X_tr, X_te = clean[FEATURE_COLS].iloc[:split], clean[FEATURE_COLS].iloc[split:]
        y_tr, y_te = clean["target"].iloc[:split],     clean["target"].iloc[split:]

        sc = StandardScaler().fit(X_tr)
        model = XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, eval_metric="logloss", verbosity=0,
        )
        model.fit(sc.transform(X_tr), y_tr)
        auc = roc_auc_score(y_te, model.predict_proba(sc.transform(X_te))[:, 1]) \
              if len(y_te.unique()) > 1 else 0.5
        return model, sc, round(auc, 3)
    except Exception:
        return None, None, 0.5


def predict(ticker: str, df: pd.DataFrame):
    model, scaler, auc = train_xgb(ticker)
    if model is None or df.empty:
        return None, None, auc
    row = df.dropna(subset=FEATURE_COLS).tail(1)
    if row.empty:
        return None, None, auc
    try:
        p    = model.predict_proba(scaler.transform(row[FEATURE_COLS]))[0, 1]
        return ("UP" if p > 0.5 else "DOWN"), round(p, 3), auc
    except Exception:
        return None, None, auc


# ── Formatters ─────────────────────────────────────────────────────────────────
def fmt_cap(v):
    if not v: return "N/A"
    if v >= 1e12: return f"${v/1e12:.2f}T"
    if v >= 1e9:  return f"${v/1e9:.1f}B"
    if v >= 1e6:  return f"${v/1e6:.1f}M"
    return f"${v:,.0f}"

def fmt_vol(v):
    if not v: return "N/A"
    if v >= 1e9: return f"{v/1e9:.2f}B"
    if v >= 1e6: return f"{v/1e6:.1f}M"
    return f"{v/1e3:.0f}K"

def fmt_price(v):
    if not v: return "—"
    if v > 10000: return f"{v:,.0f}"
    if v > 100:   return f"{v:,.2f}"
    if v > 1:     return f"{v:.4f}"
    return f"{v:.6f}"


# ── Segment CSS row class ───────────────────────────────────────────────────────
SEG_ROW_CLASS = {
    "🇺🇸 US Stocks":       "us-row",
    "🇮🇳 Indian Stocks":   "india-row",
    "🇯🇵 Japanese Stocks": "japan-row",
    "🇬🇧 UK Stocks":       "uk-row",
    "🪙 Crypto":            "crypto-row",
}
SEG_PILL_STYLE = {
    "🇺🇸 US Stocks":       f"background:rgba(79,110,247,.2);color:{BLUE}",
    "🇮🇳 Indian Stocks":   f"background:rgba(0,208,132,.2);color:{GREEN}",
    "🇯🇵 Japanese Stocks": f"background:rgba(240,82,82,.2);color:#f05252",
    "🇬🇧 UK Stocks":       "background:rgba(196,122,255,.2);color:#c47aff",
    "🪙 Crypto":            f"background:rgba(240,160,39,.2);color:{AMBER}",
}
TICKER_SEG = {t: seg for seg, tickers in TICKER_GROUPS.items() for t in tickers}

# Exchange timezone for each ticker — used to display local time in live table
TICKER_TZ = {
    # US stocks — New York (EST/EDT)
    "AAPL":  "America/New_York",
    "MSFT":  "America/New_York",
    "GOOGL": "America/New_York",
    "TSLA":  "America/New_York",
    # Indian stocks — IST (UTC+5:30)
    "RELIANCE.NS": "Asia/Kolkata",
    "TCS.NS":      "Asia/Kolkata",
    "INFY.NS":     "Asia/Kolkata",
    # Japanese stocks — JST (UTC+9)
    "7203.T": "Asia/Tokyo",
    "6758.T": "Asia/Tokyo",
    # UK stocks — London (GMT/BST)
    "HSBA.L": "Europe/London",
    "BP.L":   "Europe/London",
    # Crypto — show UTC (trades globally 24/7)
    "BTC-USD": "UTC",
    "ETH-USD": "UTC",
    "SOL-USD": "UTC",
    "BNB-USD": "UTC",
    "XRP-USD": "UTC",
}

TZ_LABEL = {
    "America/New_York": "ET",
    "Asia/Kolkata":     "IST",
    "Asia/Tokyo":       "JST",
    "Europe/London":    "BST/GMT",
    "UTC":              "UTC",
}

# ── Market trading hours (local time, 24-h) ───────────────────────────────────
# (open_h, open_m, close_h, close_m)
MARKET_HOURS = {
    "America/New_York": (9, 30, 16, 0),    # NYSE/NASDAQ  09:30 – 16:00 ET
    "Asia/Kolkata":     (9, 15, 15, 30),   # NSE          09:15 – 15:30 IST
    "Asia/Tokyo":       (9,  0, 15, 30),   # TSE          09:00 – 15:30 JST
    "Europe/London":    (8,  0, 16, 30),   # LSE          08:00 – 16:30 BST/GMT
    "UTC":              None,               # Crypto — always open
}

# Known public holidays 2025-2026 per exchange timezone (YYYY-MM-DD strings)
HOLIDAYS = {
    "Asia/Tokyo": [
        "2026-01-01","2026-01-12","2026-02-11","2026-02-23",
        "2026-03-20","2026-04-29","2026-05-03","2026-05-04",
        "2026-05-05","2026-07-20","2026-09-21","2026-09-22",
        "2026-09-23","2026-10-12","2026-11-03","2026-11-23","2026-12-23",
    ],
    "Asia/Kolkata": [
        "2026-01-26","2026-03-19","2026-04-14","2026-04-17",
        "2026-05-01","2026-08-15","2026-10-02","2026-10-22",
        "2026-11-04","2026-11-14","2026-12-25",
    ],
    "America/New_York": [
        "2026-01-01","2026-01-19","2026-02-16","2026-04-03",
        "2026-05-25","2026-07-03","2026-09-07","2026-11-26","2026-12-25",
    ],
    "Europe/London": [
        "2026-01-01","2026-04-03","2026-04-06","2026-05-04",
        "2026-05-25","2026-08-31","2026-12-25","2026-12-28",
    ],
}


def get_market_status(ticker: str):
    """
    Returns a dict:
      status  : 'live' | 'pre-market' | 'closed' | 'holiday' | 'weekend' | 'crypto'
      label   : human-readable string
      color   : hex colour for the badge
      emoji   : leading emoji
      detail  : extra detail (opens-at / closed-at / holiday name)
      local_now: current local time string HH:MM TZ
    """
    tz_name = TICKER_TZ.get(ticker, "UTC")
    tz_lbl  = TZ_LABEL.get(tz_name, "UTC")

    # Crypto — always open
    if tz_name == "UTC":
        import pytz as _pz
        now_utc = datetime.utcnow().replace(tzinfo=_pz.utc)
        return {
            "status":    "crypto",
            "label":     "24/7 Open",
            "color":     "#f0a027",
            "emoji":     "🟡",
            "detail":    "Crypto trades globally 24/7",
            "local_now": now_utc.strftime("%H:%M UTC"),
        }

    try:
        import pytz as _pz
        tz_obj  = _pz.timezone(tz_name)
        now_loc = datetime.now(_pz.utc).astimezone(tz_obj)
    except Exception:
        return {
            "status":"unknown","label":"Unknown","color":"#8892b0",
            "emoji":"⚪","detail":"","local_now":"",
        }

    today_str = now_loc.strftime("%Y-%m-%d")
    weekday   = now_loc.weekday()   # 0=Mon … 6=Sun
    cur_min   = now_loc.hour * 60 + now_loc.minute

    # Weekend
    if weekday >= 5:
        day_name = "Saturday" if weekday == 5 else "Sunday"
        opens_monday = MARKET_HOURS.get(tz_name)
        opens_str = f"{opens_monday[0]:02d}:{opens_monday[1]:02d} {tz_lbl}" if opens_monday else ""
        return {
            "status":    "weekend",
            "label":     f"Weekend — {day_name}",
            "color":     "#8892b0",
            "emoji":     "📅",
            "detail":    f"Opens Monday {opens_str}",
            "local_now": now_loc.strftime("%H:%M " + tz_lbl),
        }

    # Public holiday
    h_list = HOLIDAYS.get(tz_name, [])
    if today_str in h_list:
        return {
            "status":    "holiday",
            "label":     "Public Holiday",
            "color":     "#c47aff",
            "emoji":     "🎌",
            "detail":    f"Exchange closed today ({today_str})",
            "local_now": now_loc.strftime("%H:%M " + tz_lbl),
        }

    # Check trading hours
    hours = MARKET_HOURS.get(tz_name)
    if hours is None:
        return {"status":"unknown","label":"Unknown","color":"#8892b0",
                "emoji":"⚪","detail":"","local_now":""}

    open_min  = hours[0] * 60 + hours[1]
    close_min = hours[2] * 60 + hours[3]

    if cur_min < open_min:
        mins_to_open = open_min - cur_min
        h, m = divmod(mins_to_open, 60)
        opens_at = f"{hours[0]:02d}:{hours[1]:02d} {tz_lbl}"
        return {
            "status":    "pre-market",
            "label":     "Pre-Market",
            "color":     "#f0a027",
            "emoji":     "⏳",
            "detail":    f"Opens at {opens_at}  ({h}h {m}m from now)",
            "local_now": now_loc.strftime("%H:%M " + tz_lbl),
        }
    elif cur_min >= close_min:
        closed_at = f"{hours[2]:02d}:{hours[3]:02d} {tz_lbl}"
        return {
            "status":    "closed",
            "label":     "Closed",
            "color":     "#ff4b4b",
            "emoji":     "🔴",
            "detail":    f"Closed at {closed_at} · Opens tomorrow {hours[0]:02d}:{hours[1]:02d} {tz_lbl}",
            "local_now": now_loc.strftime("%H:%M " + tz_lbl),
        }
    else:
        mins_left = close_min - cur_min
        h, m = divmod(mins_left, 60)
        closes_at = f"{hours[2]:02d}:{hours[3]:02d} {tz_lbl}"
        return {
            "status":    "live",
            "label":     "LIVE",
            "color":     "#00d084",
            "emoji":     "🟢",
            "detail":    f"Closes at {closes_at}  ({h}h {m}m remaining)",
            "local_now": now_loc.strftime("%H:%M " + tz_lbl),
        }



# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SIDEBAR
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")
    sel_group  = st.selectbox("Market Segment", list(TICKER_GROUPS.keys()))
    sel_ticker = st.selectbox(
        "Ticker", TICKER_GROUPS[sel_group],
        format_func=lambda t: f"{t}  —  {TICKER_NAMES.get(t,'')}",
    )
    period_map = {
        "3 Months":"3mo","6 Months":"6mo","1 Year":"1y",
        "2 Years":"2y","3 Years":"3y","All (2020→Today)":"max",
    }
    sel_period_label = st.selectbox("Chart View Period", list(period_map.keys()), index=2)
    sel_period       = period_map[sel_period_label]
    st.markdown("---")
    show_bb    = st.checkbox("Bollinger Bands",   value=True)
    show_ma50  = st.checkbox("MA 50",             value=True)
    show_ma200 = st.checkbox("MA 200",            value=False)
    show_vol   = st.checkbox("Volume Bars",       value=True)
    st.markdown("---")
    refresh_sec = st.slider("Auto-refresh (sec)", 30, 300, 60, 15)
    st.markdown("---")
    # Number of 1-min bars to show per ticker in live table
    live_bars = st.slider("Live table — bars per ticker", 1, 10, 3, 1)
    st.markdown(f"""
    <div style='font-size:.75rem;color:#666;margin-top:8px'>
    📅 <b>Data range</b><br>
    2020-01-01 → <b style='color:{GREEN}'>{date.today()}</b><br><br>
    ⚠️ Educational only · Not financial advice
    </div>""", unsafe_allow_html=True)


# ── Auto-refresh ───────────────────────────────────────────────────────────────
if HAS_AUTOREFRESH:
    st_autorefresh(interval=refresh_sec * 1000, key="autorefresh")
else:
    import time as _time
    if "last_rf" not in st.session_state:
        st.session_state.last_rf = _time.time()
    if _time.time() - st.session_state.last_rf > refresh_sec:
        st.session_state.last_rf = _time.time()
        st.rerun()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HEADER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
c1, c2 = st.columns([4, 1])
with c1:
    st.markdown("# 📈 Live Market Analysis Dashboard")
with c2:
    now = datetime.utcnow().strftime("%Y-%m-%d  %H:%M UTC")
    st.markdown(f"""
    <div style='text-align:right;padding-top:14px'>
      <span class='date-badge'>📅 2020-01-01 → {date.today()}</span><br>
      <span class='refresh-badge' style='margin-top:4px'>🔄 {now}</span>
    </div>""", unsafe_allow_html=True)

st.markdown("---")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  LIVE 1-MINUTE OHLCV — single ticker, last 5 bars, newest on top
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
st.markdown("<div class='section-hdr'>⚡ Live 1-Minute OHLCV</div>",
            unsafe_allow_html=True)

# ── Ticker selector (independent of the sidebar chart selector) ───────────────
live_col1, live_col2 = st.columns([2, 5])
with live_col1:
    live_ticker = st.selectbox(
        "Select Ticker for Live Table",
        ALL_TICKERS,
        format_func=lambda t: f"{t}  —  {TICKER_NAMES.get(t,'')}",
        key="live_ticker_select",
    )

# ── Get market status + fetch data ───────────────────────────────────────────
mkt_status = get_market_status(live_ticker)
_mk        = datetime.utcnow().strftime("%Y%m%d%H%M")
df_live, src_live, tz_label_live = fetch_1min_ohlcv(live_ticker, n_bars=5, _minute_key=_mk)

with live_col2:
    st_val  = mkt_status["status"]
    emoji   = mkt_status["emoji"]
    label   = mkt_status["label"]
    detail  = mkt_status["detail"]
    loc_now = mkt_status["local_now"]
    color   = mkt_status["color"]

    # Status banner HTML
    st.markdown(f"""
    <div style='background:#1a1d23;border:1px solid {color};border-radius:8px;
                padding:8px 16px;display:inline-flex;align-items:center;gap:12px;
                margin-bottom:4px'>
      <span style='font-size:1.1rem'>{emoji}</span>
      <div>
        <span style='color:{color};font-weight:700;font-size:.95rem'>{label}</span>
        &nbsp;<span style='color:#8892b0;font-size:.8rem'>·</span>&nbsp;
        <span style='color:#ccc;font-size:.82rem'>{live_ticker} — {TICKER_NAMES.get(live_ticker,"")}</span><br>
        <span style='color:#8892b0;font-size:.78rem'>{detail}</span>
        &nbsp;&nbsp;<span style='color:#555;font-size:.75rem'>Local time: {loc_now}</span>
      </div>
    </div>""", unsafe_allow_html=True)

    if src_live == "1m-live":
        st.caption(f"Times shown in **{tz_label_live}** · "
                   f"Auto-refreshes every {refresh_sec}s")
    elif src_live == "daily-fallback":
        st.caption(f"Showing last 5 daily closes · Dates in **{tz_label_live}**")

# ── Build rows — newest first ─────────────────────────────────────────────────
if df_live.empty:
    st_val2 = mkt_status["status"]
    emoji2  = mkt_status["emoji"]
    detail2 = mkt_status["detail"]
    color2  = mkt_status["color"]
    loc2    = mkt_status["local_now"]

    if st_val2 == "holiday":
        msg = f"🎌 **Public Holiday** — {TICKER_NAMES.get(live_ticker,live_ticker)} exchange is closed today.\n\n{detail2}"
    elif st_val2 == "weekend":
        msg = f"📅 **Weekend** — Market is closed. {detail2}"
    elif st_val2 == "pre-market":
        msg = f"⏳ **Pre-Market** — Trading has not started yet. {detail2}"
    elif st_val2 == "closed":
        msg = f"🔴 **Market Closed** — {detail2}"
    elif st_val2 == "crypto":
        msg = f"🟡 Crypto data temporarily unavailable. Retrying next refresh..."
    else:
        msg = f"⚫ No data available for **{live_ticker}** right now. (Local time: {loc2})"
    st.info(msg)
else:
    seg      = TICKER_SEG.get(live_ticker, "")
    pill_sty = SEG_PILL_STYLE.get(seg, "")
    seg_css  = {"🇺🇸 US Stocks":"us","🇮🇳 Indian Stocks":"india",
                "🇯🇵 Japanese Stocks":"japan","🇬🇧 UK Stocks":"uk",
                "🪙 Crypto":"crypto"}.get(seg, "")

    # Reverse so newest bar is at the top
    df_display = df_live.iloc[::-1]

    html_rows = ""
    for i, (ts, row) in enumerate(df_display.iterrows()):
        o = fmt_price(row["Open"])
        h = fmt_price(row["High"])
        l = fmt_price(row["Low"])
        c = fmt_price(row["Close"])
        v = fmt_vol(row["Volume"])

        # Highlight newest row
        is_newest  = (i == 0)
        row_style  = "background:#1a2a1a!important;" if is_newest else ""
        new_badge  = "<span class='badge badge-new'>NEW</span>" if is_newest else ""

        html_rows += f"""
    <tr class='{seg_css}' style='{row_style}'>
      <td class='time'>{ts} {new_badge}</td>
      <td class='num'>{o}</td>
      <td class='num'>{h}</td>
      <td class='num'>{l}</td>
      <td class='close'>{c}</td>
      <td class='num'>{v}</td>
    </tr>"""

    ohlcv_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
  * {{box-sizing:border-box;margin:0;padding:0}}
  body {{background:#0e1117;font-family:'Segoe UI',Arial,sans-serif;padding:4px}}
  .wrap {{border-radius:10px;border:1px solid #2a2d35;overflow:hidden}}
  table {{width:100%;border-collapse:collapse;font-size:13px}}
  thead th {{
    background:#1a1d23;color:#8892b0;font-weight:600;
    padding:10px 16px;text-align:right;
    border-bottom:2px solid #7c83fd;letter-spacing:.5px;white-space:nowrap;
  }}
  thead th:first-child {{text-align:center}}
  tbody td {{padding:9px 16px;border-bottom:1px solid #1e2235;color:#e8eaf0}}
  tbody tr:hover td {{background:#1e2235!important}}
  .time  {{color:#7c83fd;font-weight:600;text-align:center;font-family:monospace;
           white-space:nowrap;font-size:13px}}
  .num   {{text-align:right;font-family:monospace;color:#cdd6f4}}
  .close {{text-align:right;font-family:monospace;color:#00d084;font-weight:700;font-size:13px}}
  .us    {{border-left:4px solid #7c83fd}}
  .india {{border-left:4px solid #00d084}}
  .japan {{border-left:4px solid #f05252}}
  .uk    {{border-left:4px solid #c47aff}}
  .crypto{{border-left:4px solid #f0a027}}
  .badge {{font-size:9px;padding:2px 6px;border-radius:8px;margin-left:5px;
           vertical-align:middle;font-weight:600}}
  .badge-live  {{background:rgba(0,208,132,.2);color:#00d084;border:1px solid #00d084}}
  .badge-daily {{background:rgba(240,160,39,.2);color:#f0a027;border:1px solid #f0a027}}
  .badge-new   {{background:rgba(124,131,253,.25);color:#7c83fd;border:1px solid #7c83fd}}
</style>
</head>
<body>
<div class="wrap">
<table>
  <thead>
    <tr>
      <th>Time (" + tz_label_live + ")</th>\n      <th>Open</th><th>High</th><th>Low</th>\n      <th>Close</th><th>Volume</th>
    </tr>
  </thead>
  <tbody>
    {html_rows}
  </tbody>
</table>
</div>
</body></html>"""

    _n_rows = max(1, len(df_display))
    _height = 46 + _n_rows * 42 + 10
    components.html(ohlcv_html, height=_height, scrolling=False)

st.markdown("---")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TABS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Market Overview",
    "📊 Price Charts",
    "🔬 Technical Analysis",
    "🧠 ML Predictions",
    "📐 Correlation",
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — MARKET OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    # Price cards
    for grp_name, tickers in TICKER_GROUPS.items():
        st.markdown(f"<div class='section-hdr'>{grp_name}</div>", unsafe_allow_html=True)
        cols = st.columns(min(len(tickers), 5))
        for i, ticker in enumerate(tickers):
            q = fetch_quote(ticker)
            with cols[i % len(cols)]:
                cls   = "positive" if q["pct"] >= 0 else "negative"
                sym   = "▲"        if q["pct"] >= 0 else "▼"
                p_str = fmt_price(q["price"]) if q["price"] else "—"
                chg_str = ("+"+f'{q["change"]:.2f}' if q["change"] >= 0
                           else f'{q["change"]:.2f}')
                st.markdown(f"""
                <div class='metric-card'>
                  <div class='metric-ticker'>{ticker}</div>
                  <div class='metric-name'>{TICKER_NAMES.get(ticker,"")}</div>
                  <div class='metric-price'>{p_str}</div>
                  <div class='metric-change {cls}'>
                    {sym} {abs(q["pct"]):.2f}%&nbsp;({chg_str})
                  </div>
                </div>""", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

    # ── Full Market Summary — coloured table ──────────────────────────────────
    st.markdown("<div class='section-hdr'>📋 Full Market Summary (2020 → Today)</div>",
                unsafe_allow_html=True)

    summary_rows_data = []
    for ticker in ALL_TICKERS:
        q    = fetch_quote(ticker)
        df_t = fetch_full_history(ticker)
        rsi_val = (df_t["rsi_14"].dropna().iloc[-1]
                   if not df_t.empty and "rsi_14" in df_t.columns else None)
        seg = TICKER_SEG.get(ticker, "")
        summary_rows_data.append({
            "ticker": ticker,
            "name":   TICKER_NAMES.get(ticker, ""),
            "seg":    seg,
            "price":  fmt_price(q["price"]),
            "chg":    round(q["pct"], 2),
            "h52":    round(q["high52"], 2) if q["high52"] else "—",
            "l52":    round(q["low52"],  2) if q["low52"]  else "—",
            "mktcap": fmt_cap(q["mktcap"]),
            "volume": fmt_vol(q["volume"]),
            "rsi":    round(rsi_val, 1) if rsi_val else None,
        })

    # Build coloured HTML table
    sum_rows_html = ""
    for r in summary_rows_data:
        seg      = r["seg"]
        pill_sty = SEG_PILL_STYLE.get(seg, "")
        row_cls  = SEG_ROW_CLASS.get(seg, "")

        # Change % colour
        chg_val = r["chg"]
        if chg_val > 0:
            chg_html = f"<span class='chg-up'>▲ {chg_val:.2f}%</span>"
        elif chg_val < 0:
            chg_html = f"<span class='chg-down'>▼ {abs(chg_val):.2f}%</span>"
        else:
            chg_html = f"<span style='color:#aaa'>— 0.00%</span>"

        # RSI colour
        rsi_v = r["rsi"]
        if rsi_v is None:
            rsi_html = "<span class='rsi-neutral'>N/A</span>"
        elif rsi_v > 70:
            rsi_html = f"<span class='rsi-ob'>🔴 {rsi_v}</span>"
        elif rsi_v < 30:
            rsi_html = f"<span class='rsi-os'>🟢 {rsi_v}</span>"
        else:
            rsi_html = f"<span class='rsi-neutral'>{rsi_v}</span>"

        sum_rows_html += f"""
        <tr class='{row_cls}'>
          <td style='color:#fff;font-weight:700'>{r["ticker"]}</td>
          <td style='color:#ccc;font-family:sans-serif'>{r["name"]}</td>
          <td><span class='seg-pill' style='{pill_sty}'>{seg}</span></td>
          <td style='color:#fff'>{r["price"]}</td>
          <td>{chg_html}</td>
          <td>{r["h52"]}</td>
          <td>{r["l52"]}</td>
          <td style='font-family:sans-serif'>{r["mktcap"]}</td>
          <td style='font-family:sans-serif'>{r["volume"]}</td>
          <td>{rsi_html}</td>
        </tr>"""

    summary_html = f"""
    <div style='overflow-x:auto'>
    <table class='summary-table'>
      <thead>
        <tr>
          <th>Ticker</th><th>Name</th><th>Segment</th>
          <th>Price</th><th>Chg %</th>
          <th>52W High</th><th>52W Low</th>
          <th>Mkt Cap</th><th>Volume</th><th>RSI(14)</th>
        </tr>
      </thead>
      <tbody>{sum_rows_html}</tbody>
    </table>
    </div>"""

    st.markdown(summary_html, unsafe_allow_html=True)

    # RSI legend
    st.markdown(f"""
    <div style='font-size:11px;color:#666;margin-top:8px;display:flex;gap:20px'>
      <span><span class='rsi-ob' style='font-size:10px'>🔴 &gt;70</span> &nbsp;Overbought — may pull back</span>
      <span><span class='rsi-os' style='font-size:10px'>🟢 &lt;30</span> &nbsp;Oversold — may bounce</span>
      <span style='color:#555'>Neutral = 30–70</span>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — PRICE CHARTS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    df = fetch_full_history(sel_ticker)
    if sel_period != "max" and not df.empty:
        days_map = {"3mo":90,"6mo":180,"1y":365,"2y":730,"3y":1095}
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=days_map.get(sel_period,365))
        df = df[df.index >= cutoff]

    if df.empty:
        st.warning(f"No data available for **{sel_ticker}**.")
    else:
        n_rows = 3 if show_vol else 2
        row_h  = [0.6,0.2,0.2] if show_vol else [0.65,0.35]
        fig = make_subplots(
            rows=n_rows, cols=1, shared_xaxes=True,
            vertical_spacing=0.04, row_heights=row_h,
            specs=[[{}]]*n_rows,
        )
        fig.add_trace(go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"], name="OHLC",
            increasing_line_color=GREEN, decreasing_line_color=RED,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["ma_20"], name="MA 20",
            line=dict(color="#ffa500", width=1.2)), row=1, col=1)
        if show_ma50:
            fig.add_trace(go.Scatter(x=df.index, y=df["ma_50"], name="MA 50",
                line=dict(color=BLUE, width=1.2)), row=1, col=1)
        if show_ma200:
            fig.add_trace(go.Scatter(x=df.index, y=df["ma_200"], name="MA 200",
                line=dict(color="#ff69b4", width=1.2)), row=1, col=1)
        if show_bb:
            fig.add_trace(go.Scatter(
                x=pd.concat([df.index.to_series(), df.index.to_series()[::-1]]),
                y=pd.concat([df["bb_upper"], df["bb_lower"][::-1]]),
                fill="toself", fillcolor="rgba(124,131,253,.07)",
                line=dict(color="rgba(0,0,0,0)"), name="BB Band",
            ), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["bb_upper"], name="BB Upper",
                line=dict(color=BLUE, width=.8, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df["bb_lower"], name="BB Lower",
                line=dict(color=BLUE, width=.8, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["rsi_14"], name="RSI(14)",
            line=dict(color="#a78bfa", width=1.5)), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color=RED,   opacity=.5, row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color=GREEN, opacity=.5, row=2, col=1)
        fig.add_hrect(y0=70, y1=100, fillcolor=RED,   opacity=.05, row=2, col=1)
        fig.add_hrect(y0=0,  y1=30,  fillcolor=GREEN, opacity=.05, row=2, col=1)
        if show_vol:
            bar_cols = [GREEN if df["Close"].iloc[i] >= df["Open"].iloc[i] else RED
                        for i in range(len(df))]
            fig.add_trace(go.Bar(x=df.index, y=df["Volume"],
                name="Volume", marker_color=bar_cols, opacity=.7), row=3, col=1)
        fig.update_layout(
            template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
            title=dict(
                text=f"{sel_ticker} — {TICKER_NAMES.get(sel_ticker,'')} "
                     f"({sel_period_label})  ·  2020-01-01 → {date.today()}",
                font=dict(size=16),
            ),
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=700, margin=dict(l=40,r=20,t=60,b=20),
        )
        for r in range(1, n_rows+1):
            fig.update_xaxes(gridcolor="#1e2130", row=r, col=1)
        fig.update_yaxes(title_text="Price",  gridcolor="#1e2130", row=1, col=1)
        fig.update_yaxes(title_text="RSI",    gridcolor="#1e2130", range=[0,100], row=2, col=1)
        if show_vol:
            fig.update_yaxes(title_text="Volume", gridcolor="#1e2130", row=3, col=1)
        st.plotly_chart(fig, use_container_width=True)

        c1,c2,c3,c4,c5,c6 = st.columns(6)
        c1.metric("Latest Close",  fmt_price(df["Close"].iloc[-1]))
        c2.metric("Data Start",    str(df.index.min().date()))
        c3.metric("Data End",      str(df.index.max().date()))
        c4.metric("Total Bars",    f"{len(df):,}")
        c5.metric("Avg Daily Vol", fmt_vol(df["Volume"].mean()))
        rsi_now = df["rsi_14"].dropna().iloc[-1]
        c6.metric("RSI(14)", f"{rsi_now:.1f}",
                  delta="Overbought" if rsi_now>70 else ("Oversold" if rsi_now<30 else "Neutral"))


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — TECHNICAL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    df = fetch_full_history(sel_ticker)
    if df.empty:
        st.warning(f"No data for **{sel_ticker}**.")
    else:
        st.markdown(f"<div class='section-hdr'>🔬 Technical Analysis — {sel_ticker} "
                    f"(2020-01-01 → {date.today()})</div>", unsafe_allow_html=True)

        col_l, col_r = st.columns(2)
        with col_l:
            fig_d = px.histogram(
                df.dropna(subset=["return"]), x="return", nbins=100,
                title="Daily Return Distribution (Step 3.5.2)",
                color_discrete_sequence=[BLUE], template="plotly_dark",
            )
            fig_d.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, height=320,
                                margin=dict(l=20,r=10,t=40,b=20))
            fig_d.update_xaxes(gridcolor="#1e2130", title="Daily Return", range=[-0.15,0.15])
            fig_d.update_yaxes(gridcolor="#1e2130")
            st.plotly_chart(fig_d, use_container_width=True)

        with col_r:
            df["ann_vol"] = df["return"].rolling(30).std() * np.sqrt(252) * 100
            fig_v = go.Figure(go.Scatter(
                x=df.index, y=df["ann_vol"], fill="tozeroy",
                fillcolor="rgba(124,131,253,.15)",
                line=dict(color=BLUE, width=1.5), name="30d Ann. Vol %",
            ))
            fig_v.update_layout(
                title="30-Day Rolling Volatility — Annualised %",
                template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
                height=320, margin=dict(l=20,r=10,t=40,b=20),
                xaxis=dict(gridcolor="#1e2130"), yaxis=dict(gridcolor="#1e2130"),
            )
            st.plotly_chart(fig_v, use_container_width=True)

        col_l2, col_r2 = st.columns(2)
        with col_l2:
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatter(x=df.index, y=df["rsi_14"], name="RSI(14)",
                line=dict(color="#a78bfa", width=2)))
            fig_r.add_hline(y=70, line_dash="dash", line_color=RED,   opacity=.7)
            fig_r.add_hline(y=30, line_dash="dash", line_color=GREEN, opacity=.7)
            fig_r.add_hline(y=50, line_dash="dot",  line_color="#888", opacity=.5)
            fig_r.add_hrect(y0=70, y1=100, fillcolor=RED,   opacity=.06)
            fig_r.add_hrect(y0=0,  y1=30,  fillcolor=GREEN, opacity=.06)
            fig_r.update_layout(
                title="RSI(14) — Overbought / Oversold (Step 3.5.6)",
                template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
                height=320, margin=dict(l=20,r=10,t=40,b=20),
                yaxis=dict(range=[0,100], gridcolor="#1e2130"),
                xaxis=dict(gridcolor="#1e2130"),
            )
            st.plotly_chart(fig_r, use_container_width=True)

        with col_r2:
            fig_a = go.Figure(go.Scatter(
                x=df.index, y=df["atr_14"], fill="tozeroy",
                fillcolor="rgba(255,165,0,.12)",
                line=dict(color="#ffa500", width=1.5), name="ATR(14)",
            ))
            fig_a.update_layout(
                title="Average True Range — ATR(14)",
                template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
                height=320, margin=dict(l=20,r=10,t=40,b=20),
                xaxis=dict(gridcolor="#1e2130"), yaxis=dict(gridcolor="#1e2130"),
            )
            st.plotly_chart(fig_a, use_container_width=True)

        st.markdown("<div class='section-hdr'>📌 Moving Average Summary</div>",
                    unsafe_allow_html=True)
        last   = df.iloc[-1]
        close  = last["Close"]
        ma_map = {"MA 7":"ma_7","MA 20":"ma_20","MA 30":"ma_30",
                  "MA 50":"ma_50","MA 200":"ma_200"}
        ma_cols = st.columns(5)
        for idx, (lbl, col_key) in enumerate(ma_map.items()):
            val = last.get(col_key)
            with ma_cols[idx]:
                if pd.notna(val) and val > 0:
                    diff = (close - val) / val * 100
                    st.metric(lbl, fmt_price(val), delta=f"{diff:+.1f}%")
                    st.caption("📗 Above" if close > val else "📕 Below")
                else:
                    st.metric(lbl, "N/A")


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — ML PREDICTIONS   (ℹ️ info box REMOVED)
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-hdr'>🧠 XGBoost Direction Forecast — 3-Day Forward "
                f"(trained on 2020-01-01 → {date.today()})</div>",
                unsafe_allow_html=True)
    # ← info box intentionally removed

    prog = st.progress(0, text="Running XGBoost inference on all tickers…")
    pred_rows = []
    for i, ticker in enumerate(ALL_TICKERS):
        df_t = fetch_full_history(ticker)
        pred, proba, auc = predict(ticker, df_t)
        last_close = df_t["Close"].iloc[-1]         if not df_t.empty else None
        last_rsi   = df_t["rsi_14"].dropna().iloc[-1] if not df_t.empty else None
        last_date  = df_t.index.max().date()         if not df_t.empty else None
        pred_rows.append({
            "Ticker":    ticker,
            "Name":      TICKER_NAMES.get(ticker, ""),
            "Close":     round(last_close, 4) if last_close else None,
            "Data Up To":str(last_date) if last_date else "—",
            "RSI(14)":   round(last_rsi, 1)   if last_rsi   else None,
            "Prediction":pred or "—",
            "Prob UP":   proba,
            "Model AUC": auc,
        })
        prog.progress((i+1)/len(ALL_TICKERS), text=f"Processing {ticker}…")
    prog.empty()

    for row in pred_rows:
        badge_cls = "badge-up" if row["Prediction"] == "UP" else "badge-down"
        rsi_color = (RED   if (row["RSI(14)"] or 50) > 70
                     else GREEN if (row["RSI(14)"] or 50) < 30 else "#ccc")
        prob_str  = f"{row['Prob UP']:.1%}" if row["Prob UP"] else "—"
        st.markdown(f"""
        <div class='metric-card' style='display:flex;justify-content:space-between;
             align-items:center;flex-wrap:wrap;gap:8px'>
          <div>
            <span style='font-weight:700;color:#fff;font-size:1rem'>{row["Ticker"]}</span>
            <span style='color:#888;font-size:.8rem'>&nbsp;{row["Name"]}</span>
          </div>
          <div style='color:#ccc;font-size:.85rem'>Close: <b>{row["Close"] or "—"}</b></div>
          <div style='color:#888;font-size:.8rem'>Latest bar: <b style='color:#ccc'>{row["Data Up To"]}</b></div>
          <div style='color:{rsi_color};font-size:.85rem'>RSI: <b>{row["RSI(14)"] or "—"}</b></div>
          <div style='color:#888;font-size:.85rem'>Prob UP: <b style='color:#fff'>{prob_str}</b></div>
          <div style='color:#888;font-size:.85rem'>AUC: <b>{row["Model AUC"]}</b></div>
          <span class='{badge_cls}'>{row["Prediction"]}</span>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br><div class='section-hdr'>📊 Feature Importance — "
                f"{sel_ticker}</div>", unsafe_allow_html=True)
    model_fi, _, _ = train_xgb(sel_ticker)
    if model_fi:
        imp = pd.Series(model_fi.feature_importances_,
                        index=FEATURE_COLS).sort_values(ascending=True)
        fig_fi = go.Figure(go.Bar(
            x=imp.values, y=imp.index, orientation="h", marker_color=BLUE,
        ))
        fig_fi.update_layout(
            title=f"XGBoost Feature Importance — {sel_ticker}",
            template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
            height=360, margin=dict(l=120,r=20,t=40,b=20),
            xaxis=dict(gridcolor="#1e2130"),
            yaxis=dict(gridcolor="#1e2130"),
        )
        st.plotly_chart(fig_fi, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — CORRELATION
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("<div class='section-hdr'>📐 Return Correlation Matrix</div>",
                unsafe_allow_html=True)
    corr_period = st.select_slider(
        "Correlation window",
        options=["3mo","6mo","1y","2y","3y","All (2020→Today)"],
        value="1y",
    )
    with st.spinner("Computing correlations…"):
        price_dict = {}
        for ticker in ALL_TICKERS:
            df_t = fetch_full_history(ticker)
            if not df_t.empty:
                if corr_period == "All (2020→Today)":
                    price_dict[ticker] = df_t["Close"]
                else:
                    days_map = {"3mo":90,"6mo":180,"1y":365,"2y":730,"3y":1095}
                    cut = pd.Timestamp.now() - pd.Timedelta(days=days_map.get(corr_period,365))
                    price_dict[ticker] = df_t[df_t.index >= cut]["Close"]

    if len(price_dict) < 2:
        st.warning("Need data for at least 2 tickers.")
    else:
        df_prices  = pd.DataFrame(price_dict).dropna(how="all")
        df_returns = df_prices.pct_change().dropna()
        df_corr    = df_returns.corr()

        fig_hm = go.Figure(go.Heatmap(
            z=df_corr.values, x=df_corr.columns, y=df_corr.index,
            colorscale="RdBu_r", zmin=-1, zmax=1,
            text=np.round(df_corr.values, 2), texttemplate="%{text}",
            textfont=dict(size=9), colorbar=dict(title="Corr"),
        ))
        fig_hm.update_layout(
            title=f"Daily Return Correlation — window: {corr_period}",
            template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
            height=560, margin=dict(l=80,r=20,t=60,b=80),
            xaxis=dict(tickfont=dict(size=9)),
            yaxis=dict(tickfont=dict(size=9)),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

cs, cw = st.columns(2)

# Create correlation pairs
pairs = [
    (float(df_corr.iloc[i, j]), df_corr.index[i], df_corr.columns[j])
    for i in range(len(df_corr))
    for j in range(i + 1, len(df_corr.columns))
]

# Sort strongest positive correlations
pairs.sort(key=lambda x: float(x[0]), reverse=True)

with cs:
    st.markdown("**🔗 Strongest Positive Correlations**")

    for v, t1, t2 in pairs[:5]:
        st.markdown(
            f"- `{t1}` ↔ `{t2}`: **{float(v):.3f}**"
        )

with cw:
    st.markdown("**❄️ Weakest / Negative Correlations**")

    # Sort weakest / negative correlations
    sorted_pairs = sorted(
        pairs,
        key=lambda x: float(x[0])
    )

    for v, t1, t2 in sorted_pairs[:5]:
        st.markdown(
            f"- `{t1}` ↔ `{t2}`: **{float(v):.3f}**"
        )

        st.markdown(f"<br><div class='section-hdr'>📈 Normalised Performance "
                    f"(Base=100, 2020-01-01 → {date.today()})</div>",
                    unsafe_allow_html=True)
        df_norm = df_prices / df_prices.iloc[0] * 100
        fig_n   = go.Figure()
        for col in df_norm.columns:
            fig_n.add_trace(go.Scatter(
                x=df_norm.index, y=df_norm[col], name=col,
                mode="lines", line=dict(width=1.5),
            ))
        fig_n.update_layout(
            title="Normalised Performance — all 16 tickers (log scale)",
            template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG,
            height=450, margin=dict(l=40,r=20,t=40,b=20), yaxis_type="log",
            xaxis=dict(gridcolor="#1e2130"),
            yaxis=dict(gridcolor="#1e2130", title="Index (log)"),
            legend=dict(orientation="v", x=1.01, y=1),
        )
        st.plotly_chart(fig_n, use_container_width=True)


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(f"""
<div style='text-align:center;color:#444;font-size:.75rem;padding:8px 0'>
  Live Market Analysis Dashboard &nbsp;|&nbsp;
  Data: Yahoo Finance · 2020-01-01 → <b style='color:{GREEN}'>{date.today()}</b>
  &nbsp;|&nbsp; Auto-refreshes every {refresh_sec}s &nbsp;|&nbsp;
  ⚠️ Educational purpose only — not financial advice
</div>""", unsafe_allow_html=True)
