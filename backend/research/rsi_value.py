"""Overbought / oversold (RSI) combined with fundamentals (valuation vs the stock's own history).

Question: does buying oversold stocks that are fundamentally cheap (and shorting overbought ones that
are expensive) make money after costs, over a few days or within the day? And do fundamentals add
anything over RSI alone?

Fundamentals come from SEC EDGAR, point in time (backend/data/fundamentals.py). "Cheapness" is the
average z-score of earnings yield and log sales yield against the same stock's trailing 3 years, so a
bank is never compared with a chip maker. Every return is also shown net of SPY over the same window,
because buying dips in 2017-2026 large caps profits from the market rising, not from the signal.

Development period: up to 2026-05-13. The final six months are reported separately and must not be
used to pick rules.

    python -m backend.research.rsi_value swing
    python -m backend.research.rsi_value intraday
"""
import sys

import numpy as np
import pandas as pd

from backend import config
from backend.data import fundamentals as fd
from backend.data.alpaca_data import load_bars
from backend.data.bars import resample
from backend.features.build import rsi

FINAL_START = pd.Timestamp("2026-05-14")
COST_BPS = 10.0  # round trip, large caps (live signal entries slipped ~5 bps each way)
TICKERS = [t for t in config.BOT_TICKERS if t != "V"]  # V: no usable share count in EDGAR


def zscore_own_history(s: pd.Series, window: int = 756, min_periods: int = 250) -> pd.Series:
    m = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std()
    return (s - m) / sd


def daily_table() -> pd.DataFrame:
    spy = fd.daily_prices("SPY", fd.datetime(2015, 1, 1, tzinfo=fd.timezone.utc))
    rows = []
    for t in TICKERS:
        v = fd.daily_valuation(t)
        if v.empty:
            continue
        v = v.copy()
        v["ticker"] = t
        sy = np.log(v["sales_yield"].where(v["sales_yield"] > 0))
        v["cheap"] = pd.concat([zscore_own_history(v["earn_yield"]), zscore_own_history(sy)], axis=1).mean(axis=1)
        v["rsi14"] = rsi(v["close"], 14)
        v["rsi2"] = rsi(v["close"], 2)
        v["spy_open"] = spy["open"].reindex(v.index)
        v["spy_close"] = spy["adj"].reindex(v.index)
        rows.append(v)
    return pd.concat(rows)


def _summ(r: pd.DataFrame, col: str) -> str:
    if len(r) < 20:
        return f"n={len(r):5d}  (too few)"
    by_day = r.groupby("date")[col].mean()  # same-day trades are not independent
    t = by_day.mean() / by_day.std() * np.sqrt(len(by_day)) if by_day.std() > 0 else np.nan
    return f"n={len(r):5d}  {r[col].mean():+7.1f} bps  t={t:+5.1f}  win={(r[col] > 0).mean():.0%}"


def swing():
    d = daily_table()
    out = []
    for t, g in d.groupby("ticker"):
        g = g.sort_index()
        o, c, so, sc = g["open"].values, g["close"].values, g["spy_open"].values, g["spy_close"].values
        for i in np.where(g["rsi14"].notna().values & g["cheap"].notna().values)[0]:
            r14, r2 = g["rsi14"].iat[i], g["rsi2"].iat[i]
            sig = []
            if r14 < 30: sig.append(("rsi14<30", 1))
            if r14 > 70: sig.append(("rsi14>70", -1))
            if r2 < 10: sig.append(("rsi2<10", 1))
            if r2 > 90: sig.append(("rsi2>90", -1))
            for name, side in sig:
                for hold in (1, 3, 5, 10):
                    j = i + hold
                    if j >= len(g):
                        continue
                    gross = side * (c[j] / o[i + 1] - 1) * 1e4  # enter next open, exit at close after `hold` days
                    mkt = side * (sc[j] / so[i + 1] - 1) * 1e4
                    out.append((t, g.index[i + 1], name, side, hold, g["cheap"].iat[i], gross, mkt))
    r = pd.DataFrame(out, columns=["ticker", "date", "signal", "side", "hold", "cheap", "gross", "mkt"])
    r["net"] = r["gross"] - COST_BPS
    r["net_vs_spy"] = r["gross"] - r["mkt"] - COST_BPS
    # fundamentals agree: long when cheap, short when expensive; disagree: the opposite
    r["fund"] = np.select([r["cheap"] * r["side"] > 0.5, r["cheap"] * r["side"] < -0.5], ["agree", "disagree"], "neutral")
    report(r, "SWING (enter next open, hold N days to the close)", ["signal", "hold"])
    r.to_parquet(fd.FUND_DIR / "_swing_trades.parquet")


def intraday():
    d = daily_table()
    prev = d.groupby("ticker")[["cheap", "rsi14"]].shift(1)  # only what was known before today's open
    d = d.assign(cheap_prev=prev["cheap"], drsi_prev=prev["rsi14"])
    out = []
    for t in TICKERS:
        if t not in set(d["ticker"]):
            continue
        b = resample(load_bars(t), 15)
        b["rsi"] = rsi(b["close"], 14)
        b["day"] = b.index.tz_localize(None).normalize()
        info = d[d["ticker"] == t][["cheap_prev", "drsi_prev"]]
        for day, g in b.groupby("day"):
            if day not in info.index or len(g) < 20:
                continue
            cheap, drsi = info.at[day, "cheap_prev"], info.at[day, "drsi_prev"]
            if pd.isna(cheap):
                continue
            mins = g.index.hour * 60 + g.index.minute
            last_close = g["close"].iat[-1]
            taken = set()
            for k in range(1, len(g) - 2):
                if mins[k] < 600 or mins[k] > 900:  # signals 10:00-15:00 ET only
                    continue
                r_now, r_before = g["rsi"].iat[k], g["rsi"].iat[k - 1]
                for name, side, hit in (("rsi15m<30", 1, r_before >= 30 > r_now), ("rsi15m>70", -1, r_before <= 70 < r_now)):
                    if hit and name not in taken:  # first cross of the day only
                        taken.add(name)
                        entry = g["open"].iat[k + 1]
                        out.append((t, day, name, side, cheap, drsi, side * (last_close / entry - 1) * 1e4))
    r = pd.DataFrame(out, columns=["ticker", "date", "signal", "side", "cheap", "drsi", "gross"])
    r["hold"] = 0
    r["net"] = r["gross"] - COST_BPS
    r["net_vs_spy"] = np.nan
    r["fund"] = np.select([r["cheap"] * r["side"] > 0.5, r["cheap"] * r["side"] < -0.5], ["agree", "disagree"], "neutral")
    # daily trend agrees: intraday dip while the daily RSI is not overbought, or the reverse
    report(r, "INTRADAY (15m RSI cross, enter next bar, exit at the close)", ["signal"])
    r.to_parquet(fd.FUND_DIR / "_intraday_trades.parquet")


def report(r: pd.DataFrame, title: str, keys: list):
    print(f"\n=== {title}; cost {COST_BPS:.0f} bps round trip ===")
    for period, part in (("DEV (to 2026-05-13)", r[r["date"] < FINAL_START]), ("FINAL SIX MONTHS", r[r["date"] >= FINAL_START])):
        print(f"\n--- {period} ---")
        for key, g in part.groupby(keys):
            print(f"{str(key):22s} all       {_summ(g, 'net')}" + (f"   vs SPY {_summ(g, 'net_vs_spy')[8:]}" if g['net_vs_spy'].notna().any() else ""))
            for f_ in ("agree", "neutral", "disagree"):
                h = g[g["fund"] == f_]
                print(f"{'':22s} {f_:9s} {_summ(h, 'net')}" + (f"   vs SPY {_summ(h, 'net_vs_spy')[8:]}" if h['net_vs_spy'].notna().any() else ""))


if __name__ == "__main__":
    {"swing": swing, "intraday": intraday}[sys.argv[1] if len(sys.argv) > 1 else "swing"]()
