"""Big-deal news only: do the news scorers work when we trade only major headlines?

The user's rule (2026-11-30): news should count, on the site and in trading, only when the headline is a
big deal for the company (a CEO change, buying a data center, a new product, ...); small things
should not matter. Two steps, each tested on the same headline sample as news_llm.py:

1. Which headlines are big deals? Detectors, each giving a 0..1 "major" score:
     kw        keyword rules for major company events
     llm_*     a free local LLM asked "major or minor news for this company?" (answer probability)
     imp_*     the earlier direction prompt's "not neutral" probability (news_llm.py)
     |finbert| how strong FinBERT's reading is
   A good detector picks headlines followed by bigger abnormal moves (|y|), in both periods.
2. On the big-deal headlines, which direction reader works after costs? keyword sentiment, FinBERT,
   our MiniLM text model (walk-forward, never scored on data it was trained on) and the four LLMs.

Development before 2026-05-14; final six months reported separately and not used to choose.

    python -m backend.research.news_major llm qwen1.5b      # major/minor scores, Qwen on CPU (resumable)
    python -m backend.research.news_major llm gemma12b      # the same through Ollama (GPU)
    python -m backend.research.news_major report
"""
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from backend import config
from backend.research import news_llm as L

D = config.DATA_DIR / "newsml"
FINAL = L.FINAL_START
COST = 10.0

MAJOR_PROMPT = (
    "Stock: {sym}\nHeadline: {headline}\n\n"
    "Is this headline MAJOR news for {sym} itself, the kind that can move the stock a lot (for example a CEO "
    "change, a merger or acquisition, buying or building something big like a data center, launching an "
    "important new product, a big contract, an earnings or guidance surprise, a regulatory decision), or is it "
    "MINOR (routine filings, analyst notes, small updates, market commentary, news mainly about other "
    "companies)? Answer with exactly one word: major or minor.")

# Keyword rules for major company events (headline text, case-insensitive)
MAJOR_KW = re.compile(r"\b(?:" + "|".join([
    r"ceo|chief executive|steps? down|resign\w*|ousted|appoints? .{0,30}(?:ceo|cfo|president)",
    r"acquir\w+|acquisition|merger|merge|to buy|takeover|buyout|spin[- ]?off|divest\w*",
    r"data cent(?:er|re)s?|gigawatt|factory|plant|fab\b",
    r"launch\w*|unveil\w*|introduc\w+|debut\w*|new (?:product|model|chip|phone|drug|platform)|release[sd]? (?:new|its)",
    r"guidance|outlook|forecast|raises? .{0,20}(?:view|outlook|forecast)|cuts? .{0,20}(?:view|outlook|forecast)",
    r"beats?|misses|missed|tops? (?:estimates|expectations)|record (?:revenue|quarter|sales)",
    r"fda|approv\w+|clearance|recall\w*|phase (?:2|3|ii|iii)",
    r"\$\d+(?:\.\d+)? ?(?:billion|bn|b)\b|billion",
    r"bankrupt\w*|default\w*|halt\w*|investigation|probe|lawsuit|antitrust|ban\w*",
    r"layoffs?|job cuts|restructur\w+|buyback|repurchase|stock split|offering",
]) + r")", re.I)
ROUTINE = re.compile(r"\b(?:price target|maintains|reiterates|initiates coverage|form 4|13f|13g|stake|"
                     r"options activity|unusual options|whale|short interest|how is the market feeling|"
                     r"movers|stocks moving|biggest (?:macro )?catalysts|earnings preview|what to expect|"
                     r"to report|scheduled|conference call|webcast|to present|to participate)\b", re.I)


def keyword_major(h: pd.Series) -> np.ndarray:
    h = h.fillna("")
    return (h.str.contains(MAJOR_KW) & ~h.str.contains(ROUTINE)).astype(float).to_numpy()


def keyword_sentiment(h: pd.Series) -> np.ndarray:
    """The site's original keyword reader (backend/features/news.py): +1, 0 or -1."""
    from backend.features.news import NEGATIVE, POSITIVE
    h = h.fillna("")
    return np.sign(h.str.count(POSITIVE) - h.str.count(NEGATIVE)).to_numpy(dtype=float)


# ---- LLM major/minor scores ------------------------------------------------------------------------

def major_path(tag: str):
    return D / f"major_{tag}.parquet"


def rows_to_score(tag: str) -> pd.DataFrame:
    """Every headline the direction test scored with this model (so all readers share rows)."""
    ids = pd.read_parquet(L.out_path(tag), columns=["id"])["id"]
    return L.sample(6000)[lambda s: s["id"].isin(ids)][["id", "symbol", "headline"]]


def score_local(tag: str = "qwen1.5b"):
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count() or 8)))
    tok, model, _ = L.load_model()
    ids = {w: tok.encode(w, add_special_tokens=False)[0] for w in ("major", "minor", "Major", "Minor")}
    s, path = rows_to_score(tag), major_path(tag)
    done = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["id"])
    todo = s[~s["id"].isin(done["id"])]
    print(f"{tag} major: {len(todo)} to go", flush=True)
    parts, t0 = [done], time.time()
    for i in range(0, len(todo), L.BATCH):
        b = todo.iloc[i:i + L.BATCH]
        msgs = [[{"role": "system", "content": "You are a careful equity analyst."},
                 {"role": "user", "content": MAJOR_PROMPT.format(sym=sym, headline=h.strip())}]
                for sym, h in zip(b["symbol"], b["headline"])]
        enc = tok([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs],
                  return_tensors="pt", padding=True)
        with torch.inference_mode():
            p = torch.softmax(model(**enc).logits[:, -1, :].float(), dim=-1)
        ma = p[:, ids["major"]] + p[:, ids["Major"]]
        mi = p[:, ids["minor"]] + p[:, ids["Minor"]]
        parts.append(b[["id"]].assign(major=(ma / (ma + mi)).numpy()))
        if (i // L.BATCH) % 20 == 19 or i + L.BATCH >= len(todo):
            pd.concat(parts, ignore_index=True).to_parquet(path)
            n = i + len(b)
            print(f"{tag} major {n}/{len(todo)}  {n / (time.time() - t0):.1f}/s", flush=True)


def _ollama_major(model: str, sym: str, headline: str) -> float:
    import requests
    body = {"model": model, "stream": False, "logprobs": True, "top_logprobs": 20, "keep_alive": "30m",
            "options": {"num_predict": 1, "temperature": 0},
            "messages": [{"role": "system", "content": "You are a careful equity analyst."},
                         {"role": "user", "content": MAJOR_PROMPT.format(sym=sym, headline=headline.strip())}]}
    for attempt in range(3):
        try:
            r = requests.post(L.OLLAMA, json=body, timeout=120).json()
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    p = {"major": 0.0, "minor": 0.0}
    for t in r["logprobs"][0]["top_logprobs"]:
        w = t["token"].strip().lower()
        if w in p:
            p[w] += math.exp(t["logprob"])
    return p["major"] / (p["major"] + p["minor"]) if p["major"] + p["minor"] > 0 else np.nan


def score_ollama(tag: str, workers: int = int(os.environ.get("WORKERS", "32"))):
    from concurrent.futures import ThreadPoolExecutor
    model, path = L.OLLAMA_MODELS[tag], major_path(tag)
    s = rows_to_score(tag)
    done = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["id"])
    todo = s[~s["id"].isin(done["id"])]
    print(f"{tag} major: {len(todo)} to go", flush=True)
    parts, t0 = [done], time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(todo), 200):
            b = todo.iloc[i:i + 200]
            res = list(ex.map(lambda r: _ollama_major(model, r[0], r[1]), zip(b["symbol"], b["headline"])))
            parts.append(b[["id"]].assign(major=res))
            pd.concat(parts, ignore_index=True).to_parquet(path)
            n = i + len(b)
            print(f"{tag} major {n}/{len(todo)}  {n / (time.time() - t0):.2f}/s", flush=True)


# ---- our MiniLM text model, walk-forward -----------------------------------------------------------

def minilm_walk_forward(d: pd.DataFrame) -> pd.Series:
    """Ridge on MiniLM vectors + event flags, refit every 6 months on everything earlier (the label is the
    same abnormal return the test uses), so no headline is scored by a model that saw it."""
    from sklearn.linear_model import Ridge
    allx = pd.read_parquet(D / "articles_text.parquet", columns=["session", "kind", "y60", "yclose"])
    vec = np.load(D / "vectors.npy", mmap_mode="r")   # one row per row of articles_text
    allx["y"] = np.where(allx["kind"] == "intraday", allx["y60"], allx["yclose"])
    allx["row"] = np.arange(len(allx))
    out = pd.Series(np.nan, index=d["row"].to_numpy())
    edges = pd.date_range("2023-05-01", "2027-01-01", freq="6MS", tz="America/New_York")
    for lo, hi in zip(edges[:-1], edges[1:]):
        test = d[(d["session"] >= lo) & (d["session"] < hi)]
        if test.empty:
            continue
        train = allx[(allx["session"] < lo) & allx["y"].notna()]
        for kind in ("intraday", "overnight"):
            tr, te = train[train["kind"] == kind], test[test["kind"] == kind]
            if len(tr) < 500 or te.empty:
                continue
            y = tr["y"].clip(*tr["y"].quantile([0.01, 0.99]))
            m = Ridge(alpha=30.0).fit(np.asarray(vec[tr["row"].to_numpy()]), y)
            out[te["row"].to_numpy()] = m.predict(np.asarray(vec[te["row"].to_numpy()]))
    return out


# ---- report ----------------------------------------------------------------------------------------

def _trade(x: pd.DataFrame, col: str) -> str:
    t = x[x[col].notna() & (x[col] != 0)]
    if len(t) < 10:
        return f"{col:9s} n={len(t):4d}"
    net = np.sign(t[col]) * t["y"] - COST
    tstat = net.mean() / net.std() * np.sqrt(len(net))
    rho = spearmanr(t[col], t["y"]).statistic
    return f"{col:9s} n={len(t):4d} rank {rho:+.3f}  net {net.mean():+6.1f} bps  t={tstat:+5.1f}  win {np.mean(net > 0):.0%}"


def report(major_share: float = 0.10):
    d = pd.read_parquet(D / "articles_text.parquet", columns=["id", "symbol", "time", "session", "kind", "headline",
                                                               "finbert", "y60", "yclose"])
    d["row"] = np.arange(len(d))
    tags = [t for t in ["qwen1.5b", *L.OLLAMA_MODELS] if L.out_path(t).exists()]
    # exactly the (headline, ticker) rows the models were asked about (a few headlines carry two tickers)
    x = d.merge(L.sample(6000)[["id", "symbol"]], on=["id", "symbol"])
    for t in tags:
        sc = pd.read_parquet(L.out_path(t)).drop_duplicates("id")
        x = x.merge(sc[["id", "llm_dir", "llm_imp"]].rename(columns={"llm_dir": f"dir_{t}", "llm_imp": f"imp_{t}"}),
                    on="id", how="left")
        if major_path(t).exists():
            x = x.merge(pd.read_parquet(major_path(t)).drop_duplicates("id").rename(columns={"major": f"llm_{t}"}), on="id", how="left")
    x["y"] = np.where(x["kind"] == "intraday", x["y60"], x["yclose"])
    x = x[x["y"].notna()].copy()
    x["kw"] = keyword_major(x["headline"])
    x["kw_sent"] = keyword_sentiment(x["headline"])
    x["minilm"] = minilm_walk_forward(x).reindex(x["row"]).to_numpy()
    x["abs_finbert"] = x["finbert"].abs()
    x["absy"] = x["y"].abs()
    dev, fin = x["session"] < FINAL, x["session"] >= FINAL

    detectors = ["kw", "abs_finbert"] + [c for c in x.columns if c.startswith(("llm_", "imp_"))]
    print(f"{len(x)} headlines ({dev.sum()} dev, {fin.sum()} final six months). "
          f"'Major' = a detector's top {major_share:.0%} (kw: its yes/no flag).")
    print("\n=== 1. Do the detectors find big deals? Median |abnormal move| (bps), flagged vs the rest; "
          "rank corr of score with |move| ===")
    for kind in ("intraday", "overnight"):
        print(f"-- {kind}")
        for det in detectors:
            line = f"   {det:15s}"
            for name, m in (("dev", dev), ("final", fin)):
                g = x[m & (x["kind"] == kind) & x[det].notna()]
                flag = g[det] > 0.5 if det == "kw" else g[det] >= g[det].quantile(1 - major_share)
                rho = spearmanr(g[det], g["absy"]).statistic
                line += (f" | {name}: major {g.loc[flag, 'absy'].median():5.1f} vs rest {g.loc[~flag, 'absy'].median():5.1f}"
                         f" (n {flag.sum():4d}) rho {rho:+.3f}")
            print(line)

    readers = ["kw_sent", "finbert", "minilm"] + [f"dir_{t}" for t in tags]
    for det in detectors:
        print(f"\n=== 2. Direction on headlines flagged major by {det} ===")
        for name, m in (("DEV", dev), ("FINAL SIX MONTHS", fin)):
            for kind in ("intraday", "overnight"):
                g = x[m & (x["kind"] == kind) & x[det].notna()]
                flag = g[det] > 0.5 if det == "kw" else g[det] >= g[det].quantile(1 - major_share)
                g = g[flag]
                print(f"-- {name}, {kind}: {len(g)} major headlines")
                for r in readers:
                    print("   " + _trade(g, r))
    x.to_parquet(D / "major_table.parquet")


# ---- every headline on the signal tickers (for the risk-filter test) ------------------------------

def all_path(tag: str):
    return D / f"all_{tag}.parquet"


def score_all(tag: str = "gemma12b", workers: int = int(os.environ.get("WORKERS", "32"))):
    """The direction prompt (news_llm) on every headline of the 30 tickers the signal model trades,
    keyed by row of articles_text. Starts from the sample already scored. Resumable."""
    from concurrent.futures import ThreadPoolExecutor
    d = pd.read_parquet(D / "articles_text.parquet", columns=["id", "symbol", "headline"])
    d["row"] = np.arange(len(d))
    d = d[d["symbol"].isin(config.TRAIN_TICKERS)]
    path = all_path(tag)
    if path.exists():
        done = pd.read_parquet(path)
    else:
        seed = L.sample(6000)[["id", "symbol"]].merge(pd.read_parquet(L.out_path(tag)).drop_duplicates("id"), on="id")
        done = d.merge(seed, on=["id", "symbol"])[["row", "llm_dir", "llm_imp"]]
    todo = d[~d["row"].isin(done["row"])]
    print(f"{tag} all: {len(done)} already scored, {len(todo)} to go", flush=True)
    parts, t0, model = [done], time.time(), L.OLLAMA_MODELS[tag]
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(todo), 500):
            b = todo.iloc[i:i + 500]
            res = list(ex.map(lambda r: L._ollama_one(model, r[0], r[1]), zip(b["symbol"], b["headline"])))
            parts.append(pd.DataFrame({"row": b["row"].to_numpy(), "llm_dir": [x[0] for x in res],
                                       "llm_imp": [x[1] for x in res]}))
            pd.concat(parts, ignore_index=True).to_parquet(path)
            n = i + len(b)
            print(f"{tag} all {n}/{len(todo)}  {n / (time.time() - t0):.1f}/s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "all":
        score_all(sys.argv[2] if len(sys.argv) > 2 else "gemma12b")
    elif cmd == "llm":
        tag = sys.argv[2]
        score_local(tag) if tag == "qwen1.5b" else score_ollama(tag)
    else:
        report(float(sys.argv[2]) if len(sys.argv) > 2 else 0.10)
