"""Swing trades: multi-day BUY signals with an estimated timeline (user, 2026-12-03).

Once a day, a few minutes after the open, each watched ticker's daily bars up to yesterday's close are
checked for a breakout: the close at a 55-day high while the 50-day average is above the 200-day. A
signal enters at today's open, with the stop 2x the 20-day average daily range below and the target
3x that distance above. It runs until the stop, the target or MAX_DAYS sessions.

Backtest (backend/research/swing.py, the bot's 40 tickers since 2016, rules chosen on 2016-2022 and
checked on 2023 onward): 1,472 trades, 24% reached the target, +0.31R a trade after costs. Winners
took a median of about 4 weeks (3-6 for the middle half). NOT VALIDATED: buying on any day in an
uptrend did about as well (+0.24 to +0.29R), so the edge is mostly the trend of stocks picked today.
Short breakouts lost money and are not posted. These signals are labeled "Swing" and "Unvalidated".
"""
import pandas as pd

from backend import config
from backend.data.bars import SESSION_LEN, SESSION_OPEN_MIN

SWING_TF = 1440           # the timeframe code that marks a swing signal (one day, in minutes)
STRATEGY = "swing_breakout"
LABEL = "Swing breakout (55-day high)"
SCAN_AT_MIN = 5           # minutes after the open: today's opening price is known by then
STOP_ATR = 2.0
TARGET_R = 3.0
MAX_DAYS = 40             # sessions; the signal ends then if neither stop nor target was hit
ESTIMATE = "about 4 weeks (3-6)"
HISTORY = {"trades": 1472, "win_rate": 0.236, "expectancy_r": 0.311}
COST_BPS = 2.0


def setup(daily: pd.DataFrame):
    """The breakout on the last daily bar, or None: (close, 20-day ATR)."""
    if len(daily) < 200:
        return None
    c, h, l = daily["close"], daily["high"], daily["low"]
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).rolling(20).mean()
    breakout = c.iloc[-1] >= c.iloc[-55:].max()
    uptrend = c.iloc[-50:].mean() > c.iloc[-200:].mean()
    if breakout and uptrend and pd.notna(atr.iloc[-1]) and atr.iloc[-1] > 0:
        return float(c.iloc[-1]), float(atr.iloc[-1])
    return None


def build(sym: str, daily: pd.DataFrame, open_price: float, now: pd.Timestamp):
    """A swing BUY signal entering at today's open, or None."""
    found = setup(daily)
    if not found:
        return None
    close, atr = found
    risk = STOP_ATR * atr
    end = now.normalize() + pd.offsets.BDay(MAX_DAYS - 1) + pd.Timedelta(
        minutes=SESSION_OPEN_MIN + SESSION_LEN - config.FLATTEN_BEFORE_CLOSE_MIN)
    iso = lambda t: t.isoformat(timespec="seconds")
    return {
        "symbol": sym, "timeframe": SWING_TF, "direction": 1, "strategy": STRATEGY, "agreeing": [],
        "entry": round(open_price, 4), "entry_max": round(open_price + 0.25 * risk, 4),
        "stop": round(open_price - risk, 4), "tp1": round(open_price + TARGET_R * risk, 4),
        "tp2": round(open_price + TARGET_R * risk, 4), "risk": round(risk, 4),
        "cost_r": round(2 * COST_BPS / 1e4 * open_price / risk, 4),
        # No model scores swing trades: the confidence shown is the backtest's share reaching the target
        "confidence": HISTORY["win_rate"],
        "reasons": [
            f"Closed at a 55-day high yesterday ({close:.2f})",
            "Uptrend: the 50-day average is above the 200-day",
            f"Swing trade: aims for {TARGET_R:.0f}x the risk. In a backtest since 2016 on 40 large stocks about 1 in 4 "
            f"reached the target, typically in {ESTIMATE}",
            "Unvalidated: in that backtest, buying on any day in an uptrend did about as well",
        ],
        "history": HISTORY, "validated": 0, "status": "active",
        "created_at": iso(now), "expires_at": iso(end), "checked_until": iso(now),
    }
