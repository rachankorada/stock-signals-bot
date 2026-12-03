"""Swing trades on daily bars: do simple multi-day setups pay off, and how long do winners take?

Setups (on the bot's tickers, Alpaca daily bars, split-adjusted, from 2016):
  breakout   close at a 55-day high, 50-day average above the 200-day   (long; mirror for shorts)
  pullback   close above the 200-day average, 2-day RSI below 10        (long; mirror for shorts)
  any_trend_day   every day with the 50-day above the 200-day: a baseline for what the trend alone gives
Each trade enters at the next open, with the stop STOP_ATR x the 20-day ATR away and a target of
TARGET_R x that distance, held until the stop, the target or MAX_DAYS sessions (then the close).
If one day touches both, the stop counts first. Costs: 2 bps a side.
Rules were chosen on 2016-2022 and checked on 2023 onward (out of sample).

Run:  python -m backend.research.swing
"""
import numpy as np
import pandas as pd

from backend import config
from backend.engine.watchlist_check import daily_bars

START = pd.Timestamp("2016-01-01", tz="America/New_York")
SPLIT = pd.Timestamp("2023-01-01", tz="America/New_York")
STOP_ATR = 2.0
MAX_DAYS = 40
TARGETS = [2.0, 3.0, 4.0]
COST_BPS = 2.0


def load() -> pd.DataFrame:
    days = int((pd.Timestamp.now(tz="America/New_York") - START).days / 1.45)
    return daily_bars(config.BOT_TICKERS, days)


def rsi2(c: pd.Series) -> pd.Series:
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=0.5).mean(), (-d.clip(upper=0)).ewm(alpha=0.5).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def setups(g: pd.DataFrame) -> pd.DataFrame:
    c, h, l = g["close"], g["high"], g["low"]
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    atr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1).rolling(20).mean()
    r2 = rsi2(c)
    out = []
    for name, long_, short_ in (
        ("breakout", (c >= c.rolling(55).max()) & (sma50 > sma200), (c <= c.rolling(55).min()) & (sma50 < sma200)),
        ("pullback", (c > sma200) & (r2 < 10), (c < sma200) & (r2 > 90)),
        # baseline: any day in an uptrend (downtrend), to see what the setups add beyond the trend itself
        ("any_trend_day", sma50 > sma200, sma50 < sma200),
    ):
        for d, mask in ((1, long_), (-1, short_)):
            idx = np.flatnonzero(mask.to_numpy() & atr.notna().to_numpy())
            out += [{"setup": name, "direction": d, "i": i, "atr": float(atr.iloc[i])} for i in idx]
    return pd.DataFrame(out)


def simulate(g: pd.DataFrame, s: pd.DataFrame, target_r: float) -> pd.DataFrame:
    o, h, l, c = (g[k].to_numpy() for k in ("open", "high", "low", "close"))
    n, rows = len(g), []
    busy = {}   # one open trade per setup and direction per ticker
    for r in s.itertuples():
        e = r.i + 1
        if e >= n or e <= busy.get((r.setup, r.direction), -1):
            continue
        d, entry = r.direction, o[e]
        risk = STOP_ATR * r.atr
        stop, tgt = entry - d * risk, entry + d * target_r * risk
        exit_px, k, how = None, None, "time"
        for k in range(e, min(e + MAX_DAYS, n)):
            if (l[k] <= stop) if d > 0 else (h[k] >= stop):
                exit_px, how = (min(stop, o[k]) if d > 0 else max(stop, o[k])), "stop"
                break
            if (h[k] >= tgt) if d > 0 else (l[k] <= tgt):
                exit_px, how = (max(tgt, o[k]) if d > 0 else min(tgt, o[k])), "target"
                break
        if exit_px is None:
            if k == n - 1 and k - e + 1 < MAX_DAYS:
                continue   # still open at the end of the data
            exit_px = c[k]
        busy[(r.setup, d)] = k
        cost = 2 * COST_BPS / 1e4 * entry
        rows.append({"time": g.index[r.i], "setup": r.setup, "direction": d, "how": how, "days": k - e + 1,
                     "r": (d * (exit_px - entry) - cost) / risk})
    return pd.DataFrame(rows)


def summary(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"trades": 0}
    r = t["r"]
    win = t[t["how"] == "target"]
    return {"trades": len(t), "hit_target": round((t["how"] == "target").mean(), 3),
            "avg_R": round(r.mean(), 3), "profit_factor": round(r[r > 0].sum() / -r[r < 0].sum(), 2),
            "days_to_target_median": float(win["days"].median()) if len(win) else None,
            "days_to_target_p75": float(win["days"].quantile(0.75)) if len(win) else None,
            "days_held_median": float(t["days"].median())}


def main():
    bars = load()
    bars["timestamp"] = pd.to_datetime(bars["timestamp"]).dt.tz_convert("America/New_York")
    per = {sym: g.set_index("timestamp").sort_index() for sym, g in bars.groupby("symbol") if sym != "SPY"}
    rows = []
    for tr in TARGETS:
        allt = []
        for sym, g in per.items():
            s = setups(g)
            if len(s):
                t = simulate(g, s, tr)
                t["symbol"] = sym
                allt.append(t)
        t = pd.concat(allt)
        t = t[t["time"] >= START + pd.Timedelta(days=300)]
        for (name, d), grp in t.groupby(["setup", "direction"]):
            for period, p in (("2016-2022", grp[grp["time"] < SPLIT]), ("2023-now", grp[grp["time"] >= SPLIT])):
                rows.append({"setup": name, "side": "long" if d > 0 else "short", "target_R": tr, "period": period,
                             **summary(p)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    main()
