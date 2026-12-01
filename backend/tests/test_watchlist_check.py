"""The automatic list check on made-up prices: linked tickers are found as peers and as one group."""
import numpy as np
import pandas as pd

from backend.bot import news_bot
from backend.engine.watchlist_check import check_list


def fake_bars(n=400, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-01", periods=n, tz="America/New_York")
    mkt = rng.normal(0, 0.01, n)
    oil = rng.normal(0, 0.012, n)
    rets = {"SPY": mkt,
            "AAA": 1.0 * mkt + oil + rng.normal(0, 0.006, n),     # AAA and BBB share a sector move
            "BBB": 1.2 * mkt + oil + rng.normal(0, 0.006, n),
            "CCC": 0.8 * mkt + rng.normal(0, 0.015, n)}           # CCC is on its own
    rows = []
    for s, r in rets.items():
        px = 100 * np.cumprod(1 + r)
        rows += [{"timestamp": d, "symbol": s, "close": p, "volume": 1e6} for d, p in zip(days, px)]
    return pd.DataFrame(rows)


def test_list_check_finds_linked_tickers():
    d = check_list(["AAA", "BBB", "CCC"], bars=fake_bars())
    t = d["tickers"]
    assert "BBB" in t["AAA"]["peers"] and "AAA" in t["BBB"]["peers"]
    assert t["CCC"]["peers"] == {}
    assert d["groups"] == [["AAA", "BBB"]]
    assert t["AAA"]["overlap"] > t["CCC"]["overlap"]
    assert all(t[s]["enough_history"] for s in t)
    assert 0.8 < t["BBB"]["beta"] < 1.8


def test_peer_news_is_weaker_than_direct_news():
    news_bot._live_peers = {"AAA": {"BBB": 0.8}, "BBB": {"AAA": 0.8}}
    try:
        current = {"AAA": 0.9}
        assert news_bot.site_value(current, "AAA") == 0.9
        assert 0 < news_bot.site_value(current, "BBB") < news_bot.site_value(current, "AAA") * news_bot.MINOR_WEIGHT * 1.01
    finally:
        news_bot._live_peers = None
