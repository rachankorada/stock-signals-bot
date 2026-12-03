"""Swing signals (backend/engine/swing.py): the breakout check, the levels, the daily scan and who sees them."""
import numpy as np
import pandas as pd
import pytest

from backend import db
from backend.data.alpaca_data import ET
from backend.engine import swing
from backend.engine.core import Engine


def _daily(n=260, breakout=True):
    """Daily bars in a steady uptrend; the last close is a 55-day high unless `breakout` is False."""
    idx = pd.bdate_range(end="2025-03-07", periods=n, tz=ET)
    close = np.linspace(50, 100, n) + np.sin(np.arange(n)) * 0.5
    if not breakout:
        close[-1] = close[-30]
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close,
                         "volume": 1e6}, index=idx)


def test_breakout_levels_and_timeline():
    now = pd.Timestamp("2025-03-10 09:35", tz=ET)
    sig = swing.build("TEST", _daily(), 101.0, now)
    risk = sig["risk"]
    assert sig["timeframe"] == swing.SWING_TF and sig["direction"] == 1 and sig["validated"] == 0
    assert sig["stop"] == pytest.approx(101.0 - risk) and sig["tp1"] == pytest.approx(101.0 + 3 * risk)
    end = pd.Timestamp(sig["expires_at"])
    assert 50 <= (end - now).days <= 60   # 40 sessions, about eight weeks
    assert any("Unvalidated" in r for r in sig["reasons"])
    assert swing.build("TEST", _daily(breakout=False), 101.0, now) is None
    assert swing.build("TEST", _daily(n=150), 101.0, now) is None   # too little history for the 200-day


@pytest.fixture
def engine(tmp_path):
    db.connect(tmp_path / "test.db")
    eng = Engine()
    eng.models = {}
    return eng


def test_daily_scan_enters_at_the_open_once(engine):
    now = pd.Timestamp("2025-03-10 09:35", tz=ET)
    minutes = pd.date_range("2025-03-10 09:30", periods=5, freq="1min", tz=ET)
    engine.bars["TEST"] = pd.DataFrame({"open": 101.0, "high": 101.5, "low": 100.5, "close": 101.2, "volume": 1e4},
                                       index=minutes)
    long = _daily().rename_axis("timestamp").reset_index().assign(symbol="TEST")
    engine.daily_bars = lambda symbols: long.copy()
    events = engine.on_minute(now, ["TEST"])
    swings = [e for e in events if e["signal"]["timeframe"] == swing.SWING_TF]
    assert len(swings) == 1 and swings[0]["signal"]["entry"] == 101.0
    assert not [e for e in engine.swing_scan(now, ["TEST"])]   # one open swing trade per ticker


def test_who_sees_swing_signals():
    from backend.api.main import wants
    sig = {"timeframe": swing.SWING_TF, "direction": 1, "confidence": 0.24}
    base = {"timeframes": [15], "long_only": False, "min_confidence": 80}
    assert wants({**base, "swing": True}, sig)          # not filtered by the intraday confidence minimum
    assert not wants({**base, "swing": False}, sig)
    assert wants(base, sig)                             # on by default
