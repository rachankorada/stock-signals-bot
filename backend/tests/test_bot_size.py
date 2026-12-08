"""The paper bot sizes each trade by the strength the app shows (user, 2026-12-08)."""
import pytest

from backend.bot import signal_bot


class FakeBroker:
    def __init__(self):
        self.sent = []

    def get_orders(self, *a, **k):
        return []

    def get_all_positions(self):
        return []

    def submit_order(self, req):
        self.sent.append(req)


@pytest.mark.parametrize("confidence, share", [(0.25, 0.5), (0.45, 0.75), (0.60, 1.0)])
def test_size_by_strength(monkeypatch, confidence, share):
    monkeypatch.setattr(signal_bot, "last_stop_out", lambda *a: None)
    monkeypatch.setattr(signal_bot.news_bot, "adjust", lambda sig, news: {
        "skip": False, "size": 1.0, "agreement": 0.0, "major": False, "peer": False, "confidence": sig["confidence"],
        "strength": 0.0, "score": 0.0, "major_headline": ""})
    monkeypatch.setattr(signal_bot.news_bot, "code", lambda *a: "p00")
    sig = {"id": 1, "symbol": "TEST", "direction": 1, "timeframe": 15, "entry": 100.0, "risk": 0.10,
           "stop": 99.9, "tp1": 100.1, "confidence": confidence, "created_at": "2026-12-08T10:00:00-05:00"}
    broker = FakeBroker()
    signal_bot.place(broker, sig, 100_000.0)
    full = signal_bot.shares(0.10, 100.0, 100_000.0, signal_bot.MAX_POSITION_FRAC, 0.25)   # the 15% cap: 150 shares
    assert broker.sent[0].qty == int(full * share)
