"""Does big news on one stock move the stocks that trade with it?

1. Peers: daily abnormal returns (stock minus beta x SPY) of the bot's tickers in the development period
   (before FINAL); two tickers are peers when that correlation is at least PEER_AT.
2. Events: headlines gemma3:12b read as not neutral, top 10% (the 'big' headlines of news_risk.py).
3. For each big headline on A and each peer B, B's abnormal move over the same minutes as A's label
   (intraday: from the first minute a minute after the headline to 60 minutes later; overnight: 09:31 to
   the close), compared with
     - B's move at the same time of day on days without big news on A or B (how much bigger),
     - the headline's direction (does the LLM's up/down on A predict B?),
     - A's own move (do they go the same way? not tradeable on its own, shows the link is real).
Each result is shown for the development period and the final six months separately.

Run:  python -m backend.research.news_peers
"""
import numpy as np
import pandas as pd

from backend import config
from backend.data.alpaca_data import load_bars
from backend.research.news_risk import FINAL, headlines

PEER_AT = 0.35


def session_bars(sym):
    b = load_bars(sym)
    t = b.index.hour * 60 + b.index.minute
    return b[(t >= 570) & (t < 960)]


def daily_abnormal(syms, spy):
    sd = spy["close"].groupby(spy.index.normalize()).last().pct_change()
    out = {}
    for s in syms:
        b = session_bars(s)
        d = b["close"].groupby(b.index.normalize()).last().pct_change()
        sdx = sd.reindex(d.index)
        beta = (d.rolling(60).cov(sdx) / sdx.rolling(60).var()).shift(1).clip(0.3, 3).fillna(1.0)
        out[s] = d - beta * sdx
    return pd.DataFrame(out)


def peers_from(ab: pd.DataFrame) -> dict:
    dev = ab[ab.index < FINAL]
    c = dev.corr(min_periods=250)
    p = {}
    for s in c.columns:
        r = c[s].drop(s).dropna().sort_values(ascending=False)
        p[s] = r[r >= PEER_AT].round(2).to_dict()
    return p, c


class Moves:
    """Abnormal move of a ticker between two minutes of one session (bps)."""

    def __init__(self, sym, spy, betas):
        b = session_bars(sym)
        s = spy.reindex(b.index).ffill()
        self.idx = b.index.as_unit("ns").asi8
        self.day = b.index.normalize()
        self.o, self.c = b["open"].to_numpy(), b["close"].to_numpy()
        self.so, self.sc = s["open"].to_numpy(), s["close"].to_numpy()
        self.beta = betas

    def move(self, start: pd.Timestamp, minutes: int | None):
        """From the bar at/after start to `minutes` later (None: to the session's last bar)."""
        i = int(np.searchsorted(self.idx, start.value, side="left"))
        if i >= len(self.idx) or self.day[i] != start.normalize():
            return np.nan
        d = self.day[i]
        end = int(np.searchsorted(self.idx, (d + pd.Timedelta(hours=16)).value, side="left")) - 1
        j = end if minutes is None else min(i + minutes, end)
        if j <= i:
            return np.nan
        bt = float(self.beta.get(d, 1.0))
        return ((self.c[j] / self.o[i] - 1) - bt * (self.sc[j] / self.so[i] - 1)) * 1e4


def entry(t: pd.Timestamp, kind: str, session: pd.Timestamp):
    if kind == "intraday":
        return (t + pd.Timedelta(seconds=60)).ceil("min"), 60
    return session + pd.Timedelta(hours=9, minutes=31), None


def main():
    syms = list(config.BOT_TICKERS)
    spy = session_bars("SPY")
    ab = daily_abnormal(syms, spy)
    peers, corr = peers_from(ab)
    n = sum(len(v) for v in peers.values()) // 2
    print(f"Peers: abnormal daily return correlation >= {PEER_AT} before {FINAL.date()} ({n} pairs)")
    for s in syms:
        if peers[s]:
            print(f"  {s:6s}", ", ".join(f"{k} {v:.2f}" for k, v in peers[s].items()))
    vals = corr.where(~np.eye(len(corr), dtype=bool)).stack()
    print(f"  (all pairs: median {vals.median():.2f}, 90th percentile {vals.quantile(.9):.2f})")
    # final-period check that the pairs still hold
    fin = ab[ab.index >= FINAL].corr(min_periods=60)
    held = [fin.at[a, b] for a in peers for b in peers[a]]
    print(f"  the same pairs in the final six months: median correlation {np.nanmedian(held):.2f}")

    sd = spy["close"].groupby(spy.index.normalize()).last().pct_change()
    betas = {}
    for s in syms:
        b = session_bars(s)
        d = b["close"].groupby(b.index.normalize()).last().pct_change()
        sdx = sd.reindex(d.index)
        betas[s] = (d.rolling(60).cov(sdx) / sdx.rolling(60).var()).shift(1).clip(0.3, 3).fillna(1.0)
    mv = {s: Moves(s, spy, betas[s]) for s in syms}

    a = headlines()
    a = a.merge(pd.read_parquet(config.DATA_DIR / "newsml" / "articles_text.parquet", columns=["kind", "y60", "yclose"])
                .assign(row=lambda x: np.arange(len(x))), on="row")
    a = a[a["symbol"].isin(syms)]
    a["y"] = np.where(a["kind"] == "intraday", a["y60"], a["yclose"])
    big = a[a["big"] > 0]
    big_days = big.groupby("symbol")["session"].apply(lambda s: set(s.dt.normalize()))

    rows = []
    rng = np.random.default_rng(0)
    sessions = sorted(a["session"].dt.normalize().unique())
    for _, e in big.iterrows():
        A = e["symbol"]
        start, minutes = entry(e["time"], e["kind"], e["session"].normalize())
        for B, rho in peers[A].items():
            yb = mv[B].move(start, minutes)
            if yb != yb:
                continue
            # baseline: B over the same minutes on a random session with no big news on A or B
            base = np.nan
            for _ in range(5):
                d = sessions[rng.integers(len(sessions))]
                if d in big_days.get(A, set()) or d in big_days.get(B, set()):
                    continue
                base = mv[B].move(d + (start - start.normalize()), minutes)
                if base == base:
                    break
            rows.append({"A": A, "B": B, "rho": rho, "time": e["time"], "kind": e["kind"], "final": e["session"] >= FINAL,
                         "dir": np.sign(e["llm_dir"]), "ya": e["y"], "yb": yb, "base": base})
    x = pd.DataFrame(rows)
    x.to_parquet(config.DATA_DIR / "newsml" / "peers_events.parquet")
    print(f"\n{len(big)} big headlines on the bot's tickers -> {len(x)} (headline, peer) pairs")
    for fin_, g in x.groupby("final"):
        name = "final six months" if fin_ else "development"
        up = g["yb"].abs().mean() / g["base"].abs().mean() - 1
        same = (np.sign(g["ya"]) == np.sign(g["yb"])).mean()
        llm = g[g["dir"] != 0]
        hit = (np.sign(llm["yb"]) == llm["dir"]).mean()
        edge = (llm["dir"] * llm["yb"]).mean()
        own_hit = (np.sign(llm["ya"]) == llm["dir"]).mean()
        print(f"\n  {name}: {len(g)} pairs")
        print(f"    peer's move size vs a normal day:            {up:+.0%}  (|move| {g['yb'].abs().mean():.0f} vs "
              f"{g['base'].abs().mean():.0f} bps)")
        print(f"    peer moves the same way as the news stock:   {same:.0%}   (corr {g[['ya', 'yb']].corr().iloc[0, 1]:.2f})")
        print(f"    LLM direction on the news stock -> peer:     {hit:.1%} right, {edge:+.1f} bps per trade before costs")
        print(f"    LLM direction on the news stock -> itself:   {own_hit:.1%} right")
        strong = g[g["rho"] >= 0.5]
        if len(strong):
            print(f"    peers with correlation >= 0.5 ({len(strong)} pairs): size {strong['yb'].abs().mean() / strong['base'].abs().mean() - 1:+.0%}, "
                  f"same way {(np.sign(strong['ya']) == np.sign(strong['yb'])).mean():.0%}")


if __name__ == "__main__":
    main()
