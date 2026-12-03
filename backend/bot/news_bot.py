"""News scores for the signal follower: which tickers have news, which way it leans and how strongly.

From 2026-12-01 every headline is read by a free local language model (Qwen 2.5 7B through Ollama,
NEWS_LLM / OLLAMA_URL) with two questions: is it MAJOR or minor news for this company, and will it make
the stock rise, fall or neither against the market. The answer probabilities give each headline a
score (p(up) - p(down), scaled by how far from neutral) and a major probability. In tests it read
headlines far better than FinBERT or our MiniLM model (backend/research/news_llm.py, news_major.py),
though no reader predicted direction after costs. When Ollama is not running, the older readers below
are used instead.

Older readers (fallback) -- every headline tagged with a ticker since the previous session's close is
read twice and the two readings are averaged:
  FinBERT      a free model trained on financial text (tone); a keyword reading if it cannot load
  news model   our own: a small local language model turns the headline into a meaning vector, and a
               model trained on 3 years of price reactions maps it (with event flags) to an expected
               move (backend/research/news_ml_*; models/news_text.joblib). Its strongest 5% of readings
               count as "strong". On held-out data it did not predict direction (2026-11-23). Articles
tagged with one ticker count fully, two tickers half, more than two not at all. The ticker's score
runs from -1 (clearly bad news) to +1 (clearly good) and is pulled toward zero when there are only one
or two articles:

    score = sum(weight * article score) / (sum(weight) + 1)

Routine filings (insider sales, fund holdings) score 0, and only moderate or strong scores (|score| >= 0.35)
steer a signal (from 2026-11-30). How a score steers a signal (a = direction x score, from -1 against to +1 with the trade). News can
only take risk away (from 2026-11-27):
    signal strength   confidence + 0.15 * min(a, 0)
    trade size        1 + min(a, 0), at least 0.25x; never above 1x
    caution           news against the trade (a <= -0.4): 0.25x, almost sitting it out

From 2026-12-01 news steers trades both ways, at the user's request ("news should drive bigger and
better trades"). A ticker's news counts when its score is at least moderate (|score| >= 0.35); major news
counts fully, other news a third (w = 1 or 1/3, MINOR_WEIGHT). With a = trade direction x score x w, from -1 (against) to +1 (with):
    confidence        + 0.05 * a      (with the trade up, against it down; this can decide which setup,
                                       long or short, is posted, and whether it reaches the 45% bar)
    trade size        not changed by news (always 1x, SIZE_STEP = 0)
    skip              major news strongly against the trade (a <= -0.6): not traded
Backtests did NOT support this (2026-11-23 news tests; 2026-12-01 news_risk.py: on big news, signals with
the news against them did better than those with it), so every trade records its news reading and the
report shows the P&L with and without the news changes.

The backtest found news did not improve the signals (2026-11-23). Every trade carries its news
reading in its order id; the report shows results with and without the news adjustments.

Run:  python -m backend.bot.news_bot        (today's scores, as the bot sees them now)
"""
import json
import logging
import math
import os
import re

import numpy as np
import pandas as pd
from alpaca.trading.requests import GetCalendarRequest

from backend import config
from backend.data.alpaca_data import ET
from backend.data.news import fetch_news
from backend.features.news import NEGATIVE, POSITIVE

log = logging.getLogger("news")

# 2026-11-27..30 news was protective only (it could lower confidence and size). From 2026-12-01, at the
# user's request, it moves confidence both ways; size is not touched (see the docstring).
STEER = True            # from 2026-12-01 (user's choice): news moves confidence both ways
STEER_BOTH_FROM = "2026-12-01"
CONF_STEP = 0.05        # confidence change at full agreement / disagreement (major news; minor a third). 0.10 on 12-01's first draft, 0.05 from the user on 12-01
SIZE_STEP = 0.0         # news does not change size (user, 12-01): every trade 1x
SIZE_MIN, SIZE_MAX = 0.5, 2.0
MINOR_WEIGHT = 1 / 3    # from 2026-12-01 (user): news that is not major counts a third (to be tuned)
SKIP_AT = -0.6          # major news this strongly against the trade: skipped
# The protective rule of 2026-11-27..30 (kept to value those days' trades in the report)
OLD_SIZE_MIN, OLD_SIZE_MAX, CAUTION_AT, CAUTION_SIZE = 0.25, 1.0, -0.4, 0.25

# ---- peers: tickers that trade together -------------------------------------------------------------
# From 2026-12-02 major news on a ticker is also flagged on its peers: tickers whose daily moves beyond the
# market's correlate at 0.35 or more (backend/research/news_peers.py, before 2026-05-14; the same pairs
# still correlate at a median 0.55 in the final six months). On big news a peer moves about 18% more than
# usual (about 30% for correlations of 0.5 and up) and the same way as the news stock two times in three,
# but at the same time: neither the LLM's direction nor the news stock's first 15 minutes said which way
# the peer would go. At the user's request (2026-12-01) a peer's news still moves a signal's confidence,
# but less than news naming the stock itself: PEER_WEIGHT x correlation x the peer's score (at most about
# 0.29 at a correlation of 0.87, below even direct minor news at 1/3). It is not named in the signal's
# reasons (user), only in the bot's log, order id ("x") and report.
PEERS = {
    "NVDA": {"AMD": 0.41}, "AMD": {"NVDA": 0.41},
    "JPM": {"BAC": 0.67, "GS": 0.58}, "BAC": {"JPM": 0.67, "GS": 0.56}, "GS": {"JPM": 0.58, "BAC": 0.56},
    "XOM": {"CVX": 0.82, "SLB": 0.61}, "CVX": {"XOM": 0.82, "SLB": 0.60}, "SLB": {"XOM": 0.61, "CVX": 0.60},
    "WMT": {"COST": 0.49}, "COST": {"WMT": 0.49},
    "COIN": {"SOFI": 0.37}, "SOFI": {"COIN": 0.37},
    "KO": {"O": 0.45, "MO": 0.45, "NEE": 0.37}, "MO": {"KO": 0.45, "O": 0.36},
    "NEE": {"O": 0.43, "KO": 0.37}, "O": {"KO": 0.45, "NEE": 0.43, "MO": 0.36},
}
PEER_WEIGHT = 1 / 3     # from 2026-12-02 (user): a peer's major news steers at a third x correlation (the site)
# The paper bot: off from 2026-12-04 (user). Live, trades steered by a peer's news went 3 for 13 (-0.67R a
# trade), and the research found a peer's news no better than a coin flip at calling its direction. The
# ticker's own news still steers the bot's confidence and size; peer news is still flagged ("x", log, report).
BOT_PEER_WEIGHT = 0.0
PEER_AT = 0.35          # correlation from which two tickers are peers
PEER_DAYS = 500         # sessions of daily bars the live correlation uses
PEER_MAX = 3            # peers kept per ticker
# The list above is from the research data. Subscribers add their own tickers, so the bot (and later the
# site) works the peers out each day for whatever tickers it follows (compute_peers); PEERS is the fallback.
_live_peers = None


def peers_of(sym: str) -> dict:
    return (_live_peers if _live_peers is not None else PEERS).get(sym, {})


def peers_from_closes(closes: pd.DataFrame, market: str = "SPY") -> dict:
    """{ticker: {peer: correlation}} from daily closes (one column per ticker, plus the market): the
    correlation of daily returns beyond beta x the market's, as in backend/research/news_peers.py."""
    from backend.engine.watchlist_check import abnormal_returns
    ab = abnormal_returns(closes, market)[0]
    c = ab.corr(min_periods=150)
    out = {}
    for s in c.columns:
        x = c[s].drop(s).dropna().sort_values(ascending=False)
        out[s] = {k: round(float(v), 2) for k, v in x[x >= PEER_AT].head(PEER_MAX).items()}
    return out


def compute_peers(symbols: list, end: pd.Timestamp = None) -> dict:
    """Peers among `symbols` from about two years of daily bars (Alpaca, free). Sets the live peer list."""
    global _live_peers
    from backend.engine.watchlist_check import daily_bars
    df = daily_bars(symbols, PEER_DAYS, end)
    closes = df.pivot(index="timestamp", columns="symbol", values="close").sort_index().tail(PEER_DAYS)
    _live_peers = peers_from_closes(closes)
    pairs = sum(len(v) for v in _live_peers.values()) // 2
    log.info("peers: %d pairs among %d tickers (correlation beyond the market >= %.2f)", pairs, len(symbols), PEER_AT)
    for s, p in _live_peers.items():
        if p:
            log.info("  %-5s %s", s, ", ".join(f"{k} {v:.2f}" for k, v in p.items()))
    return _live_peers


LEVELS = ((0.6, "strong"), (0.35, "moderate"), (0.15, "weak"))
# From 2026-11-30: only moderate or strong news steers a signal; weak readings are noise (on 2026-11-27 a
# Ford product launch read -0.29 and a Home Depot insider sale -0.16). They are still shown.
ACT_AT = 0.35
# Routine filings and holdings notices say nothing about the next few hours: they score 0 whatever the
# model reads into them ("Palantir Technologies Executives Report Insider Stock Sales" read +0.26).
ROUTINE = re.compile(
    r"\b(insiders?\b.*\b(sales?|sells?|sold|buys?|bought|purchases?|transactions?)\b|"
    r"(executes?|reports?) .*\b(sales?|purchases?) of .*shares|form 4\b|13[fdg]\b|schedule 13|"
    r"threshold crossing|files? (a )?disclosure|"
    r"(director|officer|ceo|cfo|evp|svp|chairman) (sells?|buys?|sold|bought) [\d,.$]+[km]? (worth of )?shares|"
    r"(acquires?|buys?|takes?|opens?) (a )?new (stake|position)|"
    r"(boosts?|raises?|increases?|lifts?|trims?|lowers?|reduces?) (its )?(stake|position|holdings?) in|"
    r"shares? (sold|bought) by)", re.I)

_finbert = None          # False once it has failed to load
_ml = None               # our news model; False once it has failed to load
ML_WEIGHT = 1.0          # share of the news model in each headline's score (the rest is FinBERT).
                         # 1.0 from 2026-11-25: our model only, FinBERT just a fallback (user's trial)
_seen = {}               # (article id, ticker) -> score, so each headline is read once per run
_major = {}              # (article id, ticker) -> probability the headline is major news

# ---- the local language model reader ----------------------------------------------------------------
LLM_MODEL = os.environ.get("NEWS_LLM", "qwen2.5:7b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_THREADS = int(os.environ.get("NEWS_LLM_THREADS", "0"))   # 0 = Ollama's choice; the runner leaves CPU for signals
MAJOR_AT = 0.5           # major probability from which a headline counts as major news
_llm = None              # True once the model answered, False when it is not available
SYSTEM = "You are a careful equity analyst."
DIRECTION_PROMPT = ("Stock: {sym}\nHeadline: {headline}\n\n"
                    "Will this news make {sym} stock rise or fall compared with the overall market over the next "
                    "few hours? Answer with exactly one word: up, down, or neutral.")
MAJOR_PROMPT = (
    "Stock: {sym}\nHeadline: {headline}\n\n"
    "Is this headline MAJOR news for {sym} itself, the kind that can move the stock a lot (for example a CEO "
    "change, a merger or acquisition, buying or building something big like a data center, launching an "
    "important new product, a big contract, an earnings or guidance surprise, a regulatory decision), or is it "
    "MINOR (routine filings, analyst notes, small updates, market commentary, news mainly about other "
    "companies)? Answer with exactly one word: major or minor.")


# ---- does the headline name the company? ------------------------------------------------------------
# The news feed sometimes tags a ticker to a headline about another company (on 2026-12-01 "Costain
# Selected for Thames Water's GBP 4 Billion Infrastructure Framework" was tagged COST). A headline that
# names neither the company nor one of its well-known brands or leaders can not be major news for it.
COMPANY_NAMES = {
    "AAPL": ["apple", "iphone", "ipad", "mac", "macbook", "app store", "tim cook", "vision pro"],
    "MSFT": ["microsoft", "azure", "windows", "xbox", "copilot", "satya nadella", "nadella", "linkedin"],
    "NVDA": ["nvidia", "jensen huang", "geforce", "blackwell", "rubin", "cuda"],
    "AMD": ["amd", "advanced micro devices", "lisa su", "ryzen", "radeon", "epyc", "instinct"],
    "TSLA": ["tesla", "elon musk", "musk", "cybertruck", "model y", "model 3", "robotaxi", "optimus", "autopilot"],
    "AMZN": ["amazon", "aws", "andy jassy", "jassy", "prime video", "whole foods", "alexa", "kuiper", "zoox"],
    "META": ["meta", "facebook", "instagram", "whatsapp", "zuckerberg", "threads", "oculus", "llama"],
    "GOOGL": ["alphabet", "google", "youtube", "waymo", "gemini", "sundar pichai", "pichai", "android", "deepmind"],
    "NFLX": ["netflix"],
    "JPM": ["jpmorgan", "jp morgan", "j.p. morgan", "chase", "jamie dimon", "dimon"],
    "BAC": ["bank of america", "bofa", "merrill", "moynihan"],
    "GS": ["goldman", "goldman sachs", "solomon"],
    "XOM": ["exxon", "exxonmobil", "exxon mobil", "darren woods"],
    "UNH": ["unitedhealth", "united health", "optum", "unitedhealthcare"],
    "LLY": ["lilly", "eli lilly", "mounjaro", "zepbound", "orforglipron", "donanemab", "kisunla"],
    "PFE": ["pfizer", "bourla"],
    "WMT": ["walmart", "wal-mart", "sam's club", "doug mcmillon"],
    "COST": ["costco"],
    "BA": ["boeing", "737", "787", "777", "starliner", "ortberg"],
    "CAT": ["caterpillar"],
    "DIS": ["disney", "disneyland", "disney+", "espn", "pixar", "marvel", "hulu", "iger", "abc"],
    "PLTR": ["palantir", "alex karp", "karp"],
    "COIN": ["coinbase", "brian armstrong"],
    "SOFI": ["sofi", "noto"],
    "F": ["ford", "jim farley", "farley", "f-150", "mustang", "bronco", "lincoln"],
    "AVGO": ["broadcom", "hock tan", "vmware"],
    "V": ["visa"],
    "CVX": ["chevron", "hess", "mike wirth"],
    "HD": ["home depot"],
    "KO": ["coca-cola", "coca cola", "coke", "quincey"],
    "SLB": ["slb", "schlumberger"],
    "KMI": ["kinder morgan"],
    "FCX": ["freeport", "freeport-mcmoran", "grasberg"],
    "CMG": ["chipotle"],
    "KR": ["kroger"],
    "MO": ["altria", "marlboro", "philip morris usa", "njoy", "on!"],
    "ABT": ["abbott", "freestyle libre", "libre"],
    "NEE": ["nextera", "florida power & light", "fpl"],
    "CMCSA": ["comcast", "nbcuniversal", "nbc", "peacock", "xfinity", "universal", "sky"],
    "O": ["realty income"],
}
_name_rx = {}
# Subscribers add their own tickers, so any ticker must work: its company name comes from Alpaca's asset
# list (load_names), with legal words dropped ("Costco Wholesale Corporation Common Stock" -> "costco
# wholesale", "costco"). The hand lists above add brands and leaders for the bot's own tickers.
_auto_names = {}
_LEGAL = re.compile(r"\b(?:common stock|(?:subordinate |multiple )?voting shares?|ordinary shares?|class [a-c]|series [a-c]|american depositary shares?|"
                    r"depositary shares?|ads|adr|incorporated|inc|corporation|corp|company|co|ltd|limited|plc|"
                    r"holdings?|group|n\.?v|s\.?a|ag|se|lp|l\.p|the|\(the\)|new)\b\.?", re.I)
_GENERIC = {"american", "united", "first", "general", "international", "national", "global", "advanced", "bank",
            "energy", "financial", "capital", "technologies", "technology", "systems", "industries", "realty",
            "pharmaceuticals", "therapeutics", "entertainment", "communications", "resources", "services",
            "brands", "health", "income", "market", "data", "digital", "royal", "western", "southern", "northern",
            "eastern", "pacific", "atlantic", "home", "public", "applied", "integrated", "medical", "life"}


def name_words(asset_name: str) -> list:
    """Words a headline about this company would use: the cleaned name and, if distinctive, its first word."""
    n = _LEGAL.sub(" ", re.sub(r"[,()]", " ", asset_name or "")).lower()
    n = re.sub(r"\s+", " ", n).strip(" .&-")
    if not n:
        return []
    words = [n]
    first = n.split()[0]
    if first != n and len(first) >= 4 and first not in _GENERIC:
        words.append(first)
    return words


def load_names(trading, symbols):
    """Company names of tickers without a hand list, from Alpaca's asset list (one call per new ticker)."""
    for sym in symbols:
        if sym in _auto_names:
            continue
        try:
            _auto_names[sym] = name_words(trading.get_asset(sym).name)
        except Exception as exc:
            log.warning("%s: company name not found (%s); its headlines are not checked", sym, str(exc)[:80])
            _auto_names[sym] = []
        _name_rx.pop(sym, None)


def names_company(sym: str, headline: str) -> bool:
    """Does the headline name this ticker's company (or its ticker, a brand or a leader)? Tickers
    whose names are not known are given the benefit of the doubt."""
    words = list(dict.fromkeys(COMPANY_NAMES.get(sym, []) + _auto_names.get(sym, [])))
    if not words:
        return True
    if sym not in _name_rx:
        alts = [re.escape(w) for w in words]
        if len(sym) > 1:   # one-letter tickers (F, V, O) are ordinary words or letters in a headline
            alts.append(re.escape(sym))
        _name_rx[sym] = re.compile(r"(?<![\w])(?:" + "|".join(alts) + r")(?![\w])", re.I)
    return bool(_name_rx[sym].search(headline or ""))


def _ask(prompt: str, words: tuple) -> dict:
    """Probability of each one-word answer, read from the model's first output token."""
    import requests
    body = {"model": LLM_MODEL, "stream": False, "logprobs": True, "top_logprobs": 20, "keep_alive": "60m",
            "options": {"num_predict": 1, "temperature": 0, **({"num_thread": LLM_THREADS} if LLM_THREADS else {})},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    r = requests.post(OLLAMA_URL + "/api/chat", json=body, timeout=300)
    r.raise_for_status()
    p = dict.fromkeys(words, 0.0)
    for t in r.json()["logprobs"][0]["top_logprobs"]:
        w = t["token"].strip().lower()
        if w in p:
            p[w] += math.exp(t["logprob"])
    return p


def llm_read(sym: str, headline: str) -> tuple:
    """(score in [-1, 1], major probability) for one headline about one ticker."""
    h = (headline or "").strip()
    d = _ask(DIRECTION_PROMPT.format(sym=sym, headline=h), ("up", "down", "neutral"))
    tot = sum(d.values())
    score = (d["up"] - d["down"]) / tot if tot else 0.0       # direction, scaled by how far from neutral
    m = _ask(MAJOR_PROMPT.format(sym=sym, headline=h), ("major", "minor"))
    major = m["major"] / (m["major"] + m["minor"]) if m["major"] + m["minor"] else 0.0
    return float(score), float(major)


def llm_ready() -> bool:
    """Is the local model there? Checked once per run (the first answer also loads it)."""
    global _llm
    if _llm is None:
        try:
            import time
            t0 = time.time()
            llm_read("AAPL", "Apple Unveils New iPhone")
            _llm = True
            log.info("news reader: %s via Ollama (first answer in %.1f s)", LLM_MODEL, time.time() - t0)
        except Exception as exc:
            _llm = False
            log.warning("news LLM unavailable (%s); using the older news model", str(exc)[:150])
    return _llm


def save_reads(path):
    """Keep the day's readings so the afternoon job does not read the same headlines again."""
    path.write_text(json.dumps({f"{k[0]}|{k[1]}": [_seen[k], _major.get(k, 0.0)] for k in list(_seen)}))


def load_reads(path):
    if path.exists():
        for k, (s, m) in json.loads(path.read_text()).items():
            i, sym = k.rsplit("|", 1)
            key = (int(i) if i.lstrip("-").isdigit() else i, sym)
            _seen[key], _major[key] = float(s), float(m)
        log.info("news readings carried over: %d headlines", len(_seen))


def strength(score: float) -> str:
    return next((name for cut, name in LEVELS if abs(score) >= cut), "none")


def method() -> str:
    """Which readers score headlines (after the first call)."""
    if _llm:
        return f"llm:{LLM_MODEL}"
    if _ml and ML_WEIGHT >= 1:
        return "news-model"
    return ("finbert" if _finbert else "keywords") + ("+news-model" if _ml else "")


def _load_ml():
    global _ml
    if _ml is None:
        try:
            import joblib
            from backend.research.news_ml_text import embed, event_flags
            _ml = (joblib.load(config.ROOT / "backend" / "bot" / "models" / "news_text.joblib"), embed, event_flags)
            embed(["warm up"])
            log.info("news model loaded")
        except Exception as exc:
            _ml = False
            log.warning("news model unavailable (%s); FinBERT only", str(exc)[:120])
    return _ml


def model_scores(texts: list, times: list) -> np.ndarray:
    """Our news model's reading of each headline in [-1, 1] (0 if it is unavailable). Headlines from
    the session use the intraday model, the rest the overnight one."""
    ml = _load_ml()
    if not ml or not texts:
        return np.zeros(len(texts))
    models, embed, event_flags = ml
    X = np.hstack([embed(texts), event_flags(pd.Series(texts)).to_numpy(np.float32)])
    out = np.zeros(len(texts))
    for i, t in enumerate(times):
        t = pd.Timestamp(t).tz_convert(ET)
        kind = "intraday" if t.weekday() < 5 and 570 <= t.hour * 60 + t.minute < 930 else "overnight"
        m = models[kind]
        out[i] = np.clip(m["text"].predict(X[i:i + 1])[0] / m["scale_bps"] * 0.6, -1, 1)
    return out


def read_articles(texts: list, times: list) -> np.ndarray:
    """Each headline's score: our news model and FinBERT, mixed by ML_WEIGHT. FinBERT is only loaded
    when it has a share, or when the news model cannot load."""
    ml = model_scores(texts, times)
    if _ml and ML_WEIGHT >= 1:
        out = ml
    else:
        fb = _score_texts(texts)
        out = fb if not _ml else (1 - ML_WEIGHT) * fb + ML_WEIGHT * ml
    return np.where([is_routine(t) for t in texts], 0.0, out)


def is_routine(headline: str) -> bool:
    return bool(ROUTINE.search(headline or ""))


def acting(score: float) -> float:
    """The part of a ticker's news score that steers signals: 0 unless it is at least moderate."""
    return float(score) if abs(score) >= ACT_AT else 0.0


def read_headlines(texts: list) -> np.ndarray:
    """A score in [-1, 1] per headline: FinBERT, or a keyword reading if FinBERT cannot load."""
    return _score_texts(texts)


def combine(article_scores, n_symbols) -> float:
    """A ticker's score from its articles: one-ticker articles count fully, two-ticker articles half,
    others not at all; pulled toward zero when there are few articles."""
    a = np.asarray(article_scores, dtype=float); n = np.asarray(n_symbols)
    w = np.where(n == 1, 1.0, np.where(n == 2, 0.5, 0.0))
    return float((w * a).sum() / (w.sum() + 1)) if len(a) else 0.0


def _score_texts(texts: list) -> np.ndarray:
    global _finbert
    if _finbert is None:
        try:
            from backend.data.news_sentiment import score_texts
            score_texts(["warm up"])
            _finbert = score_texts
            log.info("FinBERT loaded")
        except Exception as exc:
            _finbert = False
            log.warning("FinBERT unavailable (%s); using keyword reading", str(exc)[:120])
    if _finbert:
        return _finbert(texts)
    return np.array([float(np.sign(len(POSITIVE.findall(t)) - len(NEGATIVE.findall(t)))) for t in texts])


def window_start(trading, today: pd.Timestamp) -> pd.Timestamp:
    """The previous session's close."""
    cal = trading.get_calendar(GetCalendarRequest(start=(today - pd.Timedelta(days=10)).date(),
                                                  end=(today - pd.Timedelta(days=1)).date()))
    last = cal[-1]
    return pd.Timestamp(last.close, tz=ET)


def scores(symbols: list, since: pd.Timestamp, until: pd.Timestamp = None) -> pd.DataFrame:
    """One row per ticker: articles counted, score, strength and the latest headline."""
    until = until or pd.Timestamp.now(tz=ET)
    rows = []
    for sym in symbols:
        try:
            news = fetch_news(sym, since.tz_convert("UTC").to_pydatetime(), until.tz_convert("UTC").to_pydatetime())
        except Exception as exc:
            log.warning("%s: news fetch failed: %s", sym, str(exc)[:120])
            news = pd.DataFrame()
        news = news[(news["n_symbols"] <= 2) & news["headline"].notna()] if len(news) else news
        major, major_headline = 0.0, ""
        if len(news):
            new = [i for i in news.index if (i, sym) not in _seen]
            if new and llm_ready():
                for i in new:
                    h = news.at[i, "headline"]
                    try:
                        s, m = (0.0, 0.0) if is_routine(h) else llm_read(sym, h)
                    except Exception as exc:
                        log.warning("%s: news LLM failed on one headline: %s", sym, str(exc)[:120])
                        continue   # tried again at the next refresh
                    if m >= MAJOR_AT and not names_company(sym, h):
                        log.info("%s: headline does not name the company, not counted as major: %s", sym, h[:100])
                        m = 0.0
                    _seen[(i, sym)], _major[(i, sym)] = s, m
            elif new:
                for i, s in zip(new, read_articles(news.loc[new, "headline"].tolist(), news.loc[new, "created_at"].tolist())):
                    _seen[(i, sym)] = float(s)
            news = news[[(i, sym) in _seen for i in news.index]]
        if len(news):
            fb = np.array([_seen[(i, sym)] for i in news.index])
            mj = np.array([_major.get((i, sym), 0.0) for i in news.index])
            score = combine(fb, news["n_symbols"])
            top = news.iloc[int(np.argmax(np.abs(fb)))]["headline"]
            major = float(mj.max())
            major_headline = news.iloc[int(np.argmax(mj))]["headline"] if major >= MAJOR_AT else ""
        else:
            score, top = 0.0, ""
        rows.append({"symbol": sym, "articles": len(news), "score": round(score, 3), "strength": strength(score),
                     "headline": str(top)[:110], "major": round(major, 2), "major_headline": str(major_headline)[:110]})
    return add_peers(pd.DataFrame(rows).set_index("symbol"))


def add_peers(table: pd.DataFrame) -> pd.DataFrame:
    """Columns peer / peer_headline: the most correlated peer with major news today, if any."""
    table["peer"], table["peer_headline"] = "", ""
    if "major" not in table.columns:
        return table
    for sym in table.index:
        near = peers_of(sym)
        for p in sorted(near, key=near.get, reverse=True):
            if p in table.index and float(table.at[p, "major"]) >= MAJOR_AT:
                table.at[sym, "peer"], table.at[sym, "peer_headline"] = p, table.at[p, "major_headline"]
                break
    return table


def peer_of(table: pd.DataFrame, sym: str) -> tuple:
    """(peer, its major headline) or ("", "")."""
    if table is None or not len(table) or sym not in table.index or "peer" not in table.columns:
        return "", ""
    return str(table.at[sym, "peer"]), str(table.at[sym, "peer_headline"])


def adjust(sig: dict, table: pd.DataFrame) -> dict:
    """How the news steers one signal."""
    have = table is not None and len(table) > 0 and sig["symbol"] in table.index
    score = float(table.at[sig["symbol"], "score"]) if have else 0.0
    major = bool(have and "major" in table.columns and float(table.at[sig["symbol"], "major"]) >= MAJOR_AT)
    a = sig["direction"] * steer_value(table, sig["symbol"])
    # the engine has already moved the signal's confidence by the news (Engine.news_score = steer_value)
    peer, peer_headline = peer_of(table, sig["symbol"])
    return {"score": score, "agreement": a, "strength": strength(score), "size": size_for(a) if STEER else 1.0,
            "skip": bool(STEER and major and a <= SKIP_AT),
            "confidence": float(sig.get("confidence", 0)), "major": major,
            "major_headline": str(table.at[sig["symbol"], "major_headline"]) if major else "",
            "peer": peer, "peer_headline": peer_headline}


def own_value(table: pd.DataFrame, sym: str) -> float:
    """How strongly the ticker's own news pushes, signed (+ good news, - bad): its score if at least
    moderate, a third (MINOR_WEIGHT) unless the ticker has major news. This is what its reasons describe."""
    if table is None or not len(table) or sym not in table.index:
        return 0.0
    major = "major" in table.columns and float(table.at[sym, "major"]) >= MAJOR_AT
    return acting(float(table.at[sym, "score"])) * (1.0 if major else MINOR_WEIGHT)


def steer_value(table: pd.DataFrame, sym: str) -> float:
    """The paper bot's news push: own news plus a peer's major news (BOT_PEER_WEIGHT x correlation, off
    since 2026-12-04). The engine multiplies it by a setup's direction."""
    if table is None or not len(table) or sym not in table.index:
        return 0.0
    v = own_value(table, sym)
    peer, _ = peer_of(table, sym)
    if BOT_PEER_WEIGHT and peer:
        v += BOT_PEER_WEIGHT * peers_of(sym).get(peer, 0.0) * acting(float(table.at[peer, "score"]))
    return float(np.clip(v, -1.0, 1.0))


def site_value(current: dict, sym: str) -> float:
    """The site's version (backend/api/main.py, news_feed scores without a major reading): the ticker's own
    news plus its strongest-pushing peer's at PEER_WEIGHT x correlation."""
    own = acting(float(current.get(sym, 0.0)))
    push = max((PEER_WEIGHT * rho * acting(float(current.get(p, 0.0))) for p, rho in peers_of(sym).items()),
               key=abs, default=0.0)
    return float(np.clip(own + push, -1.0, 1.0))


def code(a: float, major: bool = False, peer: bool = False) -> str:
    """Agreement for an order id ('-' separates the id's parts): p42 = +0.42, m30 = -0.30; capital P/M
    when the ticker has major news (from 2026-12-01); a trailing x when a peer has (from 2026-12-02)."""
    v = int(round(abs(a) * 100))
    c = "p" if a >= 0 else "m"
    return f"{c.upper() if major else c}{min(v, 99):02d}" + ("x" if peer else "")


def decode(c: str) -> float:
    return (1 if c[0].lower() == "p" else -1) * int(c[1:3]) / 100


def is_major_code(c: str) -> bool:
    return c[:1].isupper()


def is_peer_code(c: str) -> bool:
    return c.endswith("x")


def size_for(a: float) -> float:
    """Trade size from news agreement (current rule)."""
    return float(np.clip(1 + SIZE_STEP * a, SIZE_MIN, SIZE_MAX))


def size_on(a: float, day: pd.Timestamp) -> float:
    """The size the news rule of that day gave (for valuing past trades in the report)."""
    if a is None or day < pd.Timestamp("2026-11-24"):
        return 1.0
    if day < pd.Timestamp("2026-11-27"):    # both ways, up to 2x
        return CAUTION_SIZE if a <= CAUTION_AT else float(np.clip(1 + a, OLD_SIZE_MIN, 2.0))
    if day < pd.Timestamp(STEER_BOTH_FROM):  # protective only
        return CAUTION_SIZE if a <= CAUTION_AT else float(np.clip(1 + a, OLD_SIZE_MIN, OLD_SIZE_MAX))
    return size_for(a)


def show(table: pd.DataFrame, title: str):
    hot = table[table["strength"] != "none"].sort_values("score", key=abs, ascending=False)
    log.info("%s: %d of %d tickers have news worth noting", title, len(hot), len(table))
    for sym, r in hot.iterrows():
        log.info("  %-5s %-8s %-8s %+.2f  (%d articles)  %s", sym, r["strength"],
                 "positive" if r["score"] > 0 else "negative", r["score"], r["articles"], r["headline"])
    if "major" in table.columns:
        big = table[table["major"] >= MAJOR_AT]
        log.info("%s: major news on %d tickers (reader %s)", title, len(big), method())
        for sym, r in big.iterrows():
            log.info("  MAJOR %-5s %.2f  %s", sym, r["major"], r["major_headline"])
    if "peer" in table.columns:
        for sym, r in table[table["peer"] != ""].iterrows():
            log.info("  PEER  %-5s major news on %s (correlation %.2f): %s", sym, r["peer"],
                     peers_of(sym).get(r["peer"], 0.0), r["peer_headline"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "urllib3", "alpaca", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    from backend.bot.signal_bot import trading_client
    t = trading_client()
    today = pd.Timestamp.now(tz=ET).tz_localize(None).normalize()
    load_names(t, config.BOT_TICKERS)
    compute_peers(config.BOT_TICKERS)
    show(scores(config.BOT_TICKERS, window_start(t, today)), "news since the last close")
