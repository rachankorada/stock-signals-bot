"""Big news as a risk filter: do the 15-minute signals do worse right after a big headline?

Big headline: gemma3:12b's "how far from neutral" reading (news_major.score_all, the direction prompt of
news_llm) in the top 10% of development-period headlines. In the big-deal test those headlines were
followed by about 40% bigger moves in both periods, but no reader could call their direction.
If bigger, less predictable moves hurt the signals, skipping or shrinking trades after big news helps.

For every 15-minute setup, counted from headlines on the same ticker published before the entry:
    big_60m       a big headline in the last 60 minutes
    big_today     a big headline since the previous session's close (overnight news included)
    against       the big headlines' net direction is against the trade (the bot's current news rule)
Groups are compared on net R (after costs), development (before 2026-05-14) vs the final six months.

    python -m backend.research.news_risk
"""
import numpy as np
import pandas as pd

from backend import config
from backend.research.news_major import all_path

D = config.DATA_DIR
FINAL = pd.Timestamp("2026-05-14", tz="America/New_York")
SHARE = 0.10


def headlines(tag: str = "gemma12b") -> pd.DataFrame:
    a = pd.read_parquet(D / "newsml" / "articles_text.parquet", columns=["symbol", "time", "session"])
    a["row"] = np.arange(len(a))
    a = a.merge(pd.read_parquet(all_path(tag)), on="row")
    cut = a.loc[a["session"] < FINAL, "llm_imp"].quantile(1 - SHARE)
    a["big"] = (a["llm_imp"] >= cut).astype(float)
    a["big_dir"] = a["big"] * np.sign(a["llm_dir"])
    print(f"{len(a)} scored headlines; 'big' = not-neutral probability >= {cut:.2f} "
          f"({a['big'].mean():.0%} of all)")
    return a.sort_values("time")


def mark(s: pd.DataFrame, a: pd.DataFrame) -> pd.DataFrame:
    """Window counts of big headlines before each setup's entry, per ticker (cumulative sums)."""
    days = np.sort(s["time"].dt.normalize().unique())
    prev = pd.Series(days[:-1], index=days[1:])
    out = []
    for sym, g in s.groupby("symbol"):
        h = a[a["symbol"] == sym]
        t = h["time"].to_numpy()
        cb, cd = np.r_[0, np.cumsum(h["big"].to_numpy())], np.r_[0, np.cumsum(h["big_dir"].to_numpy())]
        g = g.copy()
        T = g["time"]
        start_day = T.dt.normalize().map(prev).fillna(T.dt.normalize() - pd.Timedelta(days=1)) + pd.Timedelta(hours=16)
        end = np.searchsorted(t, T.to_numpy(), side="left")
        i60 = np.searchsorted(t, (T - pd.Timedelta(minutes=60)).to_numpy(), side="left")
        iday = np.searchsorted(t, pd.DatetimeIndex(start_day).to_numpy(), side="left")
        g["big_60m"] = cb[end] - cb[i60]
        g["big_today"] = cb[end] - cb[iday]
        g["dir_today"] = cd[end] - cd[iday]
        out.append(g)
    x = pd.concat(out, ignore_index=True)
    x["against"] = (x["big_today"] > 0) & (np.sign(x["dir_today"]) == -x["direction"])
    x["with"] = (x["big_today"] > 0) & (np.sign(x["dir_today"]) == x["direction"])
    return x


def line(name: str, r: pd.Series) -> str:
    if len(r) < 5:
        return f"  {name:36s} n={len(r):6d}"
    t = r.mean() / r.std() * np.sqrt(len(r))
    return f"  {name:36s} n={len(r):6d}  net {r.mean():+.3f}R  win {np.mean(r > 0):.0%}  t={t:+5.1f}"


def table(x: pd.DataFrame, title: str):
    print(f"\n##### {title}")
    for per, g in (("DEV (before 2026-05-14)", x[x["time"] < FINAL]), ("FINAL SIX MONTHS", x[x["time"] >= FINAL])):
        print(f"=== {per}")
        print(line("all", g["r"]))
        print(line("big headline in the last 60 min", g.loc[g["big_60m"] > 0, "r"]))
        print(line("no big headline in the last 60 min", g.loc[g["big_60m"] == 0, "r"]))
        print(line("big headline since the last close", g.loc[g["big_today"] > 0, "r"]))
        print(line("no big headline since the last close", g.loc[g["big_today"] == 0, "r"]))
        print(line("  big news against the trade", g.loc[g["against"], "r"]))
        print(line("  big news with the trade", g.loc[g["with"], "r"]))
        print(line("  big news, mixed direction", g.loc[(g["big_today"] > 0) & ~g["against"] & ~g["with"], "r"]))
        print(line("  |R| (size of outcome), big today", g.loc[g["big_today"] > 0, "r"].abs()))
        print(line("  |R| (size of outcome), none today", g.loc[g["big_today"] == 0, "r"].abs()))


if __name__ == "__main__":
    a = headlines()
    s = pd.read_parquet(D / "datasets" / "tf15_iex.parquet", columns=["symbol", "time", "direction", "strategy", "r"])
    table(mark(s, a), "every 15m setup (tf15_iex), 30 tickers")
    o = pd.read_parquet(D / "datasets" / "oos_tf15_iex.parquet", columns=["symbol", "time", "direction", "strategy", "r", "conf"])
    o = mark(o, a)
    table(o[o["conf"] >= 0.45], "walk-forward model, conf >= 45% (the bot's threshold from 2026-12-01)")
    table(o[o["conf"] >= 0.50], "walk-forward model, conf >= 50%")
