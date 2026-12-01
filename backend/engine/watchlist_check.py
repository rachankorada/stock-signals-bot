"""Automatic check of a subscriber's ticker list, run whenever they change it (backend/api/main.py).

From about two years of daily bars (Alpaca, free) it works out, for that user's list:
  per ticker   history (sessions of data), beta to the market (SPY), how much of its daily movement is
               the market's (R squared), volatility (annualised), average dollar volume over 60 sessions
               and whether there is enough history for the signal models (MIN_HISTORY sessions)
  peers        pairs whose daily moves beyond the market correlate at news_bot.PEER_AT or more
  groups       tickers linked through peers (stocks that are close to one bet)
  overlap      variance inflation of each ticker's moves beyond the market given the rest of the list
               (multicollinearity: 1 = independent, 2.5+ = largely explained by the others)
The result is stored per user and used by the app; signals are still judged ticker by ticker, and peer
news moves a signal's confidence without being named in its reasons (user, 2026-12-01).

Run:  python -m backend.engine.watchlist_check AAPL MSFT XOM CVX
"""
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from backend.data.alpaca_data import ET

DAYS = 500            # sessions used
MIN_HISTORY = 250     # sessions needed for a ticker to be judged
OVERLAP_AT = 2.5      # variance inflation from which a ticker is mostly explained by the rest of the list
MARKET = "SPY"


def daily_bars(symbols: list, days: int = DAYS, end: pd.Timestamp = None) -> pd.DataFrame:
    """Daily bars up to the last close (long format: timestamp, symbol, close, volume)."""
    from alpaca.data.enums import Adjustment
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from backend.data.alpaca_data import client
    end = (end or pd.Timestamp.now(tz=ET)).normalize()
    start = end - pd.Timedelta(days=int(days * 1.5))
    req = StockBarsRequest(symbol_or_symbols=sorted(set(symbols) | {MARKET}), timeframe=TimeFrame.Day,
                           start=start.to_pydatetime(), end=end.to_pydatetime(), adjustment=Adjustment.ALL)
    return client().get_stock_bars(req).df.reset_index()


def abnormal_returns(closes: pd.DataFrame, market: str = MARKET):
    """Daily returns beyond beta x the market's (beta from the previous 60 sessions), and the betas."""
    r = closes.sort_index().pct_change()
    m = r.pop(market)
    beta = (r.rolling(60).cov(m) / m.rolling(60).var().to_numpy()[:, None]).shift(1).clip(0.3, 3).fillna(1.0)
    return (r - beta.mul(m, axis=0)).iloc[61:], r, m


def groups_of(peers: dict) -> list:
    """Connected groups of the peer graph, largest first."""
    seen, out = set(), []
    for s in peers:
        if s in seen or not peers[s]:
            continue
        stack, g = [s], set()
        while stack:
            x = stack.pop()
            if x in g:
                continue
            g.add(x)
            stack += [p for p in peers.get(x, {}) if p not in g]
        seen |= g
        out.append(sorted(g))
    return sorted(out, key=len, reverse=True)


def overlap(ab: pd.DataFrame) -> dict:
    """Variance inflation factor of each ticker given the others: the diagonal of the inverse correlation."""
    c = ab.dropna(axis=1, thresh=MIN_HISTORY // 2).corr(min_periods=MIN_HISTORY // 2).dropna(how="all").dropna(axis=1, how="all")
    if c.shape[0] < 2:
        return {s: 1.0 for s in c.columns}
    inv = np.linalg.pinv(c.fillna(0).to_numpy())
    return {s: round(float(v), 2) for s, v in zip(c.columns, np.diag(inv))}


def check_list(symbols: list, bars: pd.DataFrame = None) -> dict:
    from backend.bot.news_bot import PEER_AT, peers_from_closes
    symbols = sorted(set(symbols) - {MARKET})
    bars = daily_bars(symbols) if bars is None else bars
    closes = bars.pivot(index="timestamp", columns="symbol", values="close").sort_index().tail(DAYS)
    dollars = (bars["close"] * bars["volume"]).groupby([bars["timestamp"], bars["symbol"]]).sum().unstack()
    ab, r, m = abnormal_returns(closes)
    tickers = {}
    for s in symbols:
        if s not in closes.columns:
            tickers[s] = {"history": 0, "enough_history": False}
            continue
        x = pd.concat([r[s], m], axis=1).dropna().tail(250)
        n = int(closes[s].notna().sum())
        cov = np.cov(x.iloc[:, 0], x.iloc[:, 1]) if len(x) > 20 else None
        beta = float(cov[0, 1] / cov[1, 1]) if cov is not None else None
        r2 = float(np.corrcoef(x.iloc[:, 0], x.iloc[:, 1])[0, 1] ** 2) if cov is not None else None
        tickers[s] = {
            "history": n, "enough_history": n >= MIN_HISTORY,
            "beta": None if beta is None else round(beta, 2),
            "market_share": None if r2 is None else round(r2, 2),
            "volatility": round(float(r[s].tail(250).std() * np.sqrt(252)), 3),
            "dollar_volume": round(float(dollars[s].tail(60).mean())) if s in dollars else None,
        }
    peers = {s: p for s, p in peers_from_closes(closes[[c for c in closes.columns if c in symbols or c == MARKET]]).items()
             if s in symbols}
    vif = overlap(ab[[s for s in symbols if s in ab.columns]])
    for s, v in vif.items():
        tickers[s]["overlap"] = v
        tickers[s]["mostly_overlaps"] = v >= OVERLAP_AT
    for s in symbols:
        tickers[s]["peers"] = peers.get(s, {})
    return {"computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "peer_at": PEER_AT,
            "tickers": tickers, "groups": groups_of(peers),
            "average_market_share": round(float(np.nanmean([t.get("market_share") or np.nan for t in tickers.values()])), 2)
            if tickers else None}


if __name__ == "__main__":
    import json
    print(json.dumps(check_list([s.upper() for s in sys.argv[1:]]), indent=1))
