"""One process for the whole trading day: both paper-trading bots, minute by minute.

  signal follower   runs the site's live signal engine on the 30 tickers and trades every signal
                    it posts as it appears and ends (see signal_bot.py)
  stocks in play    09:35 scan and breakout orders, 09:50 cancel untriggered, trailing stops,
                    15:55 close out (see inplay_bot.py)

Stocks in play is OFF unless the environment sets INPLAY=on (since 2026-11-20 the bot follows the
site's signals only); leftover stocks-in-play shares are still closed either way.

From 2026-12-01 signal trades are held, overnight if need be, until their stop or target fills (both
are good-till-cancelled orders at the broker); the site's 4-hour expiry and the bell no longer close
them. No new signal trades in the last 90 minutes (45 on half days). Stocks-in-play trades are still
closed five minutes before the bell, and any it left from an earlier day at the next open. The run can be cut in two
(`--until 12:30`, then a second run for the afternoon); open signals are kept
in a small database file that the second run picks up.

Run:  python -m backend.bot.run_day
      python -m backend.bot.run_day --until 12:30
      python -m backend.bot.run_day report
"""
import ctypes
import json
import logging
import os
import sys
import threading
import time
from datetime import timedelta

import pandas as pd
from alpaca.trading.requests import GetCalendarRequest

from backend import config, db
from backend.bot import inplay_bot, news_bot, signal_bot
from backend.data.alpaca_data import ET
from backend.engine.core import Engine, make_pool
from backend.engine.live import LiveRunner

DIR = inplay_bot.DIR
log = logging.getLogger("day")
INPLAY_ON = os.environ.get("INPLAY", "off").lower() == "on"
DAILY_LOSS_LIMIT = 0.03   # no new signal trades once equity is this far below the previous close
LAST_ENTRY_MIN = 90       # no new signal trades this close to the bell (a 15-minute target needs time)
LAST_ENTRY_MIN_SHORT = 45 # the same on half days (13:00 close)


class Problems(logging.Handler):
    """Counts errors (and the warnings listed in ALERT_ON) so the run can end with a failure code, which
    makes the workflow open an alert issue."""
    ALERT_ON = ("held without a stop", "close-out failed")

    def __init__(self):
        super().__init__(logging.WARNING)
        self.seen = []

    def emit(self, record):
        msg = record.getMessage()
        if record.levelno >= logging.ERROR or any(k in msg for k in self.ALERT_ON):
            self.seen.append(f"{record.name}: {msg[:200]}")


PROBLEMS = Problems()


def now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=ET)


def guarded(label: str, fn, *args):
    """One part failing must not stop the rest of the day."""
    try:
        return fn(*args)
    except Exception:
        log.exception("%s failed", label)


def run(until: str = None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(DIR / f"day_{now():%Y-%m-%d}.log"), PROBLEMS])
    for noisy in ("httpx", "urllib3", "alpaca"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if hasattr(ctypes, "windll"):   # keep a Windows PC from idling to sleep while this process runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    trading = signal_bot.trading_client()
    today = now().tz_localize(None).normalize()
    cal = trading.get_calendar(GetCalendarRequest(start=today.date(), end=today.date()))
    if not cal or pd.Timestamp(cal[0].date) != today:
        log.info("market is closed today; nothing to do")
        return
    opens, closes = pd.Timestamp(cal[0].open, tz=ET), pd.Timestamp(cal[0].close, tz=ET)
    stop_at = today.tz_localize(ET) + pd.Timedelta(until + ":00") if until else None
    if now() >= closes:
        log.info("market already closed")
        return
    account = trading.get_account()
    equity = float(account.equity)
    floor = float(account.last_equity) * (1 - DAILY_LOSS_LIMIT)   # last_equity: equity at the previous close
    halted = False
    log.info("paper account equity $%.2f; session %s to %s ET", equity, f"{opens:%H:%M}", f"{closes:%H:%M}")

    # Stocks in play never holds overnight: exit anything it left behind (fills at the open). Signal
    # trades from earlier days stay open with their stops and targets.
    guarded("stocks-in-play leftovers", inplay_bot.close_leftovers, trading, today)
    guarded("overnight signal trades", signal_bot.check_protected, trading)
    # No new signal trades in the last stretch of the session: too little time to reach the target
    last_entry = closes - timedelta(minutes=LAST_ENTRY_MIN if closes - opens >= timedelta(hours=6) else LAST_ENTRY_MIN_SHORT)
    log.info("new signal trades until %s ET; signal trades run until their stop or target", f"{last_entry:%H:%M}")

    # Stocks in play: the baseline must be ready before 09:35
    scan_at = opens + timedelta(minutes=5)
    prep = None
    log.info("stocks in play is %s", "ON" if INPLAY_ON else "off; following the site's signals only")
    if INPLAY_ON and now() < scan_at - timedelta(minutes=1) and not inplay_bot.plan_from_orders(trading, today):
        prep = guarded("stocks-in-play baseline", inplay_bot.prepare, trading, today)

    # Signal follower: the site's own engine, with its open signals kept in a file
    db.connect(DIR / f"signals_{today:%Y-%m-%d}.db")
    engine = Engine(make_pool())
    # From 2026-12-04 (user): only momentum breakouts, and only where trading costs are at most 0.05R. In the
    # 3-year backtest every other setup lost about 0.05R a trade (no better than taking every setup with no
    # model); momentum breakouts at 45%+ confidence made +0.10R (2023-mid 2026) and +0.06R (last six months),
    # +0.12R / +0.08R with the cost limit, about 0.7 trades a day. Picked from 8 setups, so it may be luck:
    # this is a forward test. Settings: BOT_STRATEGIES (comma-separated, "all" for every setup), BOT_MAX_COST_R.
    picked = os.environ.get("BOT_STRATEGIES", "momentum_breakout")
    engine.strategies = None if picked == "all" else {s.strip() for s in picked.split(",") if s.strip()}
    engine.max_cost_r = float(os.environ.get("BOT_MAX_COST_R", "0.05")) or None
    # The bot trades at the app's levels (from 20%) and sizes by strength (signal_bot.STRENGTH_SIZE)
    # (user, 2026-12-08). BOT_MIN_CONFIDENCE can set a floor of its own.
    conf_floor = os.environ.get("BOT_MIN_CONFIDENCE")
    engine.min_confidence = float(conf_floor) if conf_floor else None
    log.info("signal follower: %s, trading cost at most %s R, confidence at least %.0f%%",
             "every setup" if engine.strategies is None else ", ".join(sorted(engine.strategies)), engine.max_cost_r,
             (engine.min_confidence if engine.min_confidence is not None else config.MIN_POST_CONFIDENCE) * 100)
    live = LiveRunner(engine, None)
    symbols = config.BOT_TICKERS
    log.info("signal engine ready: %d tickers, models for %s", len(symbols), sorted(engine.models))

    # News since the last close, read before the open and again every 15 minutes. It is recorded with each
    # trade and moves confidence both ways (news_bot.STEER; size stays 1x). The local language model can
    # take seconds per headline, so news is read in a background thread: before the open the bot waits for
    # it until two minutes before the bell, after that the minute loop never waits for it. The day's
    # readings are kept in a file for the afternoon job.
    news_since = guarded("news window", news_bot.window_start, trading, today) or opens - pd.Timedelta(hours=17, minutes=30)
    reads = DIR / f"news_reads_{today:%Y-%m-%d}.json"
    guarded("earlier news readings", news_bot.load_reads, reads)
    guarded("company names", news_bot.load_names, trading, symbols)
    guarded("peers", news_bot.compute_peers, symbols)   # on failure the research list (news_bot.PEERS) is used
    current = {"table": None, "thread": None}

    def read_news(title):
        table = guarded("news scores", news_bot.scores, symbols, news_since)
        if table is not None:
            news_bot.show(table, title)
            table.to_csv(DIR / f"news_{today:%Y-%m-%d}.csv")
            current["table"] = table
            guarded("saving news readings", news_bot.save_reads, reads)
        return table

    def read_news_later(title):
        if current["thread"] is not None and current["thread"].is_alive():
            log.info("news: still reading the previous batch, %s skipped", title)
            return
        current["thread"] = threading.Thread(target=read_news, args=(title,), daemon=True)
        current["thread"].start()

    read_news_later("news since the last close")
    ready_by = opens - timedelta(minutes=2)
    if now() < ready_by:
        current["thread"].join(timeout=(ready_by - now()).total_seconds())
        if current["thread"].is_alive():
            log.warning("news: overnight headlines not all read by %s ET; trading starts, reading continues",
                        f"{ready_by:%H:%M}")
    engine.news_score = lambda sym: news_bot.steer_value(current["table"], sym)
    engine.news_own = lambda sym: news_bot.own_value(current["table"], sym)

    done = {"scan": prep is None or not INPLAY_ON, "window": False, "cancel": False, "flatten": False}
    while True:
        boundary = now().floor("min") + pd.Timedelta(minutes=1)
        time.sleep(max((boundary - now()).total_seconds() + 2, 0))
        if boundary <= opens:
            continue

        # 09:35: stocks in play goes first, its orders are the time-critical ones
        if not done["scan"] and boundary >= scan_at:
            done["scan"] = True
            if boundary <= scan_at + timedelta(minutes=inplay_bot.LATEST_START_MIN):
                picks = guarded("stocks-in-play scan", inplay_bot.pick, prep, today)
                if picks is not None:
                    plan = guarded("stocks-in-play orders", inplay_bot.place_orders, trading, picks, today)
                    if plan:
                        (DIR / f"plan_{today:%Y-%m-%d}.json").write_text(json.dumps(plan, indent=2))
            else:
                log.info("too late for today's stocks-in-play entries")

        if boundary.minute % 15 == 14:   # fresh news one minute before each 15-minute signal check
            read_news_later(f"news at {boundary:%H:%M}")

        # Every minute: update the signal engine and act on what it says
        try:
            live.refresh(config.CONTEXT_TICKERS + symbols, boundary)
            if not halted:
                now_equity = guarded("equity check", lambda: float(trading.get_account().equity))
                if now_equity is not None and now_equity <= floor:
                    halted = True
                    log.warning("equity $%.2f is %.0f%% below the previous close: no new signal trades today "
                                "(open ones keep their stops and targets)", now_equity, DAILY_LOSS_LIMIT * 100)
            for event in engine.on_minute(boundary, symbols):
                if event["type"] == "signal" and (halted or boundary > last_entry):
                    if not halted:
                        log.info("signal %s %s posted after %s ET: not traded (too close to the bell)",
                                 event["signal"]["id"], event["signal"]["symbol"], f"{last_entry:%H:%M}")
                    continue
                guarded("signal order", signal_bot.handle, trading, event, equity, current["table"])
        except Exception:
            log.exception("signal engine error at %s", f"{boundary:%H:%M}")

        if INPLAY_ON and not done["window"] and boundary >= scan_at + timedelta(minutes=inplay_bot.ENTRY_WINDOW_MIN):
            done["window"] = True
            guarded("stocks-in-play entry window", inplay_bot.cancel_untriggered, trading, today)
        if done["scan"] and not done["flatten"]:
            guarded("stocks-in-play stop update", inplay_bot.move_stops, trading, today)
        guarded("stale signal entries", signal_bot.cancel_stale_entries, trading, today)

        if INPLAY_ON and not done["cancel"] and boundary >= closes - timedelta(minutes=30):
            done["cancel"] = True
            guarded("stocks-in-play cancel", inplay_bot.cancel_untriggered, trading, today)
        if not done["flatten"] and boundary >= closes - timedelta(minutes=5):
            done["flatten"] = True
            guarded("stocks-in-play close-out", inplay_bot.flatten, trading, inplay_bot.plan_from_orders(trading, today), today)
            n = guarded("signal entries still waiting", signal_bot.cancel_waiting_entries, trading, today)
            log.info("end of day: %s waiting signal entries cancelled; filled signal trades stay open until "
                     "their stop or target", n or 0)
        if boundary >= closes:
            break
        if stop_at is not None and boundary >= stop_at:
            log.info("handing over to the afternoon run; open trades keep their stops and targets")
            return

    time.sleep(45)
    guarded("overnight signal trades", signal_bot.check_protected, trading)
    if INPLAY_ON:
        guarded("stocks-in-play results", inplay_bot.record, trading, inplay_bot.plan_from_orders(trading, today), today)
    posted = db.query("SELECT COUNT(*) AS n, AVG(result_r) AS r FROM signals WHERE result_r IS NOT NULL")[0]
    log.info("site's own scoring of today's signals: %s finished, average %sR", posted["n"],
             None if posted["r"] is None else round(posted["r"], 3))
    report()


def slippage(trading) -> pd.DataFrame:
    """How far real fills landed from the planned prices, every day since the bots started, in R
    (stop distances) and basis points. Positive = worse than planned."""
    first = pd.Timestamp(signal_bot.FIRST_DAY)
    today = now().tz_localize(None).normalize()
    days = [pd.Timestamp(d.date) for d in trading.get_calendar(GetCalendarRequest(start=first.date(), end=today.date()))]
    rows = []
    for day in days:
        for o in signal_bot.day_orders(trading, day):
            cid = o.client_order_id or ""
            bot = "signals" if cid.startswith("sig-") else "stocks in play" if cid.startswith("inplay-") else None
            if bot is None or not o.filled_avg_price:
                continue
            d = 1 if o.side.value == "buy" else -1
            risk = int(cid.split("-")[-1].rstrip("m")) / 10000
            fill = float(o.filled_avg_price)
            stop_leg = next((l for l in o.legs or [] if l.type.value == "stop"), None)
            if bot == "signals" and stop_leg is not None:
                planned = float(stop_leg.stop_price) + d * risk     # the signal's own entry price
            elif bot == "stocks in play":
                planned = float(o.stop_price) if o.stop_price else None   # market entries have no planned price
            else:
                planned = None
            if planned:
                rows.append({"bot": bot, "what": "entry", "R": d * (fill - planned) / risk, "bps": d * (fill - planned) / planned * 1e4})
            for leg in o.legs or []:
                if leg.type.value == "stop" and leg.filled_avg_price:
                    sp, fp = float(leg.stop_price), float(leg.filled_avg_price)
                    rows.append({"bot": bot, "what": "stop exit", "R": d * (sp - fp) / risk, "bps": d * (sp - fp) / sp * 1e4})
    return pd.DataFrame(rows)


def report():
    print("=" * 30, "STOCKS IN PLAY", "=" * 30)
    guarded("stocks-in-play report", inplay_bot.report)
    print()
    print("=" * 30, "SIGNAL FOLLOWER", "=" * 30)
    guarded("signal report", signal_bot.report, None, False)
    trading = signal_bot.trading_client()
    positions = trading.get_all_positions()
    print("\nOpen right now:" if positions else "\nOpen right now: nothing")
    for p in positions:
        print(f"  {p.symbol:6s} {'LONG ' if float(p.qty) > 0 else 'SHORT'} {abs(float(p.qty)):>6.0f} shares  "
              f"entry {float(p.avg_entry_price):.2f}  now {float(p.current_price):.2f}  P&L ${float(p.unrealized_pl):+,.2f}")
    print(f"Account equity: ${float(trading.get_account().equity):,.2f}")
    s = guarded("slippage", slippage, trading)
    if s is not None and len(s):
        print("\nSlippage, real fill vs planned price (positive = worse), every day so far:")
        t = s.groupby(["bot", "what"]).agg(fills=("R", "size"), median_R=("R", "median"), median_bps=("bps", "median"),
                                           mean_bps=("bps", "mean"))
        print(t.round(2).to_string())


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["report"]:
        logging.basicConfig(level=logging.WARNING)
        report()
    else:
        run(args[args.index("--until") + 1] if "--until" in args else None)
        if PROBLEMS.seen:
            (DIR / "problems.txt").write_text("\n".join(PROBLEMS.seen[:50]))
            print(f"\n{len(PROBLEMS.seen)} problems this run (see above); failing the job so an alert goes out")
            sys.exit(1)
