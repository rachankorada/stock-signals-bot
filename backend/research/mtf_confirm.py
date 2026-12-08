"""Signal volume and cross-timeframe confirmation (user, 2026-12-08).

1. Volume: how many signals a day a watchlist gets per timeframe at each confidence floor, and how they
   did (the walk-forward backtest, out-of-sample confidence, one open signal per ticker and timeframe).
2. Confirmation: a setup "is confirmed" on another timeframe when the same ticker had a setup in the
   same direction on that timeframe during the setup's own bar (no later information). Does the number
   of confirming timeframes change the hit rate or the result? Checked before and in the final six months.

Run:  python -m backend.research.mtf_confirm
"""
import numpy as np
import pandas as pd

from backend import config
from backend.backtest.simulator import no_overlap

TFS = [3, 5, 15]
FLOORS = [0.30, 0.35, 0.40, 0.45, 0.50]


def load(tf):
    cols = ["time", "symbol", "strategy", "direction", "conf", "r", "win", "exit_time"]
    d = pd.read_parquet(config.DATA_DIR / "datasets" / f"oos_tf{tf}_iex.parquet", columns=cols)
    d["time"] = d["time"].dt.tz_convert("America/New_York")
    d["tf"] = tf
    return d


def one_min():
    """1-minute setups (existence only: no out-of-sample confidence was kept for the 1-minute model)."""
    d = pd.read_parquet(config.DATA_DIR / "datasets" / "tf1.parquet", columns=["time", "symbol", "direction"])
    d["time"] = d["time"].dt.tz_convert("America/New_York")
    return d


def main():
    data = {tf: load(tf) for tf in TFS}
    start = max(d["time"].min() for d in data.values())
    end = min(d["time"].max() for d in data.values())
    cut = end - pd.DateOffset(months=6)
    for tf in TFS:
        data[tf] = data[tf][(data[tf]["time"] >= start) & (data[tf]["time"] <= end)]
    days = data[15]["time"].dt.date.nunique()
    tickers = data[15]["symbol"].nunique()

    print(f"== 1. signals a day for a {tickers}-ticker watchlist ({days} days), and how they did")
    rows = []
    for tf in TFS:
        for f in FLOORS:
            t = no_overlap(data[tf][data[tf]["conf"] >= f])
            e, l = t[t["time"] < cut], t[t["time"] >= cut]
            rows.append({"tf": f"{tf}m", "floor": f"{f:.0%}", "per_day": round(len(t) / days, 1),
                         "per_ticker_day": round(len(t) / days / tickers, 2), "hit": round(t["win"].mean(), 3),
                         "avg_R earlier": round(e["r"].mean(), 3), "avg_R last6": round(l["r"].mean(), 3)})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n== 2. confirmation by the same pattern direction on other timeframes during the setup's bar")
    m1 = one_min()
    m1 = m1[(m1["time"] >= start) & (m1["time"] <= end)]
    other = {tf: data[tf][["time", "symbol", "direction"]] for tf in TFS}
    other[1] = m1
    for tf in TFS:
        t = no_overlap(data[tf][data[tf]["conf"] >= 0.35]).copy()
        t["bar_start"] = t["time"] - pd.Timedelta(minutes=tf)
        t["n_confirm"] = 0
        for otf, o in other.items():
            if otf == tf:
                continue
            # same ticker and direction, a setup whose bar ended inside this setup's bar
            m = t[["symbol", "direction", "bar_start", "time"]].reset_index().merge(o, on=["symbol", "direction"],
                                                                                   suffixes=("", "_o"))
            m = m[(m["time_o"] > m["bar_start"]) & (m["time_o"] <= m["time"])]
            hit = set(m["index"])
            t[f"on_{otf}m"] = t.index.isin(hit)
            t["n_confirm"] += t[f"on_{otf}m"].astype(int)
        t["period"] = np.where(t["time"] >= cut, "last6", "earlier")
        g = t.groupby(["n_confirm", "period"])["r"].agg(trades="size", avg_R="mean").unstack("period")
        h = t.groupby(["n_confirm", "period"])["win"].mean().unstack("period").add_prefix("hit ")
        print(f"\n-- {tf}m setups (confidence >= 35%), by how many other timeframes confirm")
        print(pd.concat([g, h], axis=1).round(3).to_string())
        # does confirmation add anything once confidence is known?
        t["conf_band"] = pd.cut(t["conf"], [0, 0.40, 0.45, 0.50, 1], labels=["35-39", "40-44", "45-49", "50+"])
        t["confirmed"] = np.where(t["n_confirm"] >= 1, "confirmed", "alone")
        k = t.groupby(["conf_band", "confirmed"], observed=True)["r"].agg(["size", "mean"]).unstack("confirmed")
        print("   by confidence band and confirmation (all periods):\n" + k.round(3).to_string())


if __name__ == "__main__":
    main()
