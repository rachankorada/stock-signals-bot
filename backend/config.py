"""Central settings. Everything tunable lives here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

ALPACA_API_KEY = os.environ.get("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
BARS_DIR = DATA_DIR / "bars"            # full-market (SIP) bars: trade outcomes in backtests
BARS_IEX_DIR = DATA_DIR / "bars_iex"    # IEX bars: what the live engine sees, so the models learn from them
MODEL_DIR = DATA_DIR / "models"
REPORT_DIR = DATA_DIR / "reports"
DB_PATH = Path(os.environ.get("DB_PATH", DATA_DIR / "app.db"))
for _d in (BARS_DIR, BARS_IEX_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# 30 liquid tickers across sectors, price levels and volatility profiles.
# Used for training and backtesting; the trained model is pooled and uses
# scale-free features, so it also scores tickers outside this list.
TRAIN_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMD", "TSLA", "AMZN", "META", "GOOGL", "NFLX",  # tech / growth
    "JPM", "BAC", "GS",                                                        # financials
    "XOM",                                                                     # energy
    "UNH", "LLY", "PFE",                                                       # health care
    "WMT", "COST",                                                             # consumer staples
    "BA", "CAT",                                                               # industrials
    "DIS",                                                                     # media
    "PLTR", "COIN", "SOFI",                                                    # high beta
    "F",                                                                       # low priced
    "AVGO", "V", "CVX", "HD", "KO",                                            # added 2026-11-18 (30 in all)
]
CONTEXT_TICKERS = ["SPY", "QQQ"]
# Added 2026-11-25 for more signals across sectors (backend/research/more_tickers.py): liquid names whose
# daily returns correlate at most 0.6 with any ticker already in, and whose IEX feed (what the live engine
# reads) covers at least 85% of minutes. Not used in training: on them the 15-minute model backtests at
# about 0R after costs over two years, in line with its honest walk-forward result on the original 30.
EXTRA_BOT_TICKERS = ["SLB", "KMI", "FCX", "CMG", "KR", "MO", "ABT", "NEE", "CMCSA", "O"]
BOT_TICKERS = list(TRAIN_TICKERS) + EXTRA_BOT_TICKERS
# Timeframes the paper bot follows. Every timeframe loses in the backtest (IEX-trained, 30 tickers, after
# costs: 3m -0.14R, 5m -0.11R, 15m -0.05R), so the bot keeps only the least negative, as a live test of the
# site's signals at small cost; its edge is meant to come from stocks in play.
BOT_TIMEFRAMES = [15]
HISTORY_YEARS = 5   # two years to learn from, then a three-year out-of-sample backtest
BACKTEST_YEARS = 3

TIMEFRAMES = [1, 3, 5, 15]  # minutes
# Bars the models learn from. The live engine reads IEX bars (the free real-time feed), so training uses
# IEX bars for the inputs; backtest outcomes are always judged on full-market prices, where fills happen.
TRAIN_FEED = os.environ.get("TRAIN_FEED", "iex")

# Trade construction
STOP_MIN_ATR = float(os.environ.get("STOP_MIN_ATR", "1.0"))
STOP_MAX_ATR = float(os.environ.get("STOP_MAX_ATR", "2.5"))
TP1_R = float(os.environ.get("TP1_R", "1.0"))
TP2_R = float(os.environ.get("TP2_R", "2.0"))
# Bars a signal may stay open before it expires, per timeframe
MAX_HOLD_BARS = {1: 45, 3: 30, 5: 24, 15: 16}
NO_ENTRY_FIRST_MIN = 2      # no signals in the first minutes after the open
NO_ENTRY_LAST_MIN = 20      # no new signals this close to the bell
FLATTEN_BEFORE_CLOSE_MIN = 5  # day trading: everything is closed by then

# Cost per share, per side: half-spread + slippage
COST_FIXED = 0.005
COST_BPS = 0.5

# Bars are polled over REST each minute, so the 30-symbol stream limit does not apply
MAX_LIVE_SYMBOLS = 100
MAX_WATCHLIST_PER_USER = 25

# Only signals at or above this confidence are posted to the site or sent as alerts.
# Confidence is rounded to a whole percent before this check (44.6% counts as 45%).
# Lowered from 45% to 20% on 2026-12-08 (user): more signals a day, each labelled by strength.
MIN_POST_CONFIDENCE = float(os.environ.get("MIN_POST_CONFIDENCE", "0.20"))

# The app shows strength, not a confidence percentage (user, 2026-12-08):
# Weak 20-40%, Moderate 40-55%, Strong 55% and up.
STRENGTH_MODERATE = 0.40
STRENGTH_STRONG = 0.55


def strength(confidence: float) -> str:
    c = round(float(confidence), 2)
    return "strong" if c >= STRENGTH_STRONG else "moderate" if c >= STRENGTH_MODERATE else "weak"

JWT_SECRET = os.environ.get("JWT_SECRET", "")
PAPER_TRADE = os.environ.get("PAPER_TRADE", "false").lower() == "true"
PAPER_RISK_DOLLARS = float(os.environ.get("PAPER_RISK_DOLLARS", "50"))
# Send signals from setups that failed validation, flagged as unvalidated
ALLOW_UNVALIDATED = os.environ.get("ALLOW_UNVALIDATED", "false").lower() == "true"
# Allow up to this many open signals per ticker and timeframe (same direction only). The site uses 1;
# the paper bot sets more so it trades more often.
MAX_STACKED_SIGNALS = int(os.environ.get("MAX_STACKED_SIGNALS", "1"))
