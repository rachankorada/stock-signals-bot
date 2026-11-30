"""Can a small free open-source LLM read headlines well enough to trade them?

Model: Qwen2.5-1.5B-Instruct, run locally on CPU (no paid API). For each headline the model is asked
whether it will push the stock up, down or neither relative to the market, and we read the
probabilities of its one-word answer straight from the output (one forward pass, no text generation):

    llm_dir   = p(up) - p(down)        direction, -1..+1
    llm_imp   = 1 - p(neutral)          how much the model thinks the headline matters

Data: the news model's table (backend/research/news_ml_data.py): headlines on one or two tickers,
labels are abnormal returns (stock minus beta x SPY) after the bot could first act:
intraday headlines -> next 60 minutes (y60), overnight headlines -> 09:31 to the close (yclose).
Same test as the earlier FinBERT and news-model checks: development before 2026-05-14, final six months
reported separately and not used to pick anything. Costs 10 bps round trip (large caps).

    python -m backend.research.news_llm score [N_PER_PERIOD]   # score a random sample (resumable)
    python -m backend.research.news_llm ollama TAG [N]         # same sample through a local Ollama model
                                                              # (gemma4b, qwen7b, gemma12b; uses the GPU)
    python -m backend.research.news_llm report
"""
import os
import sys
import time

os.environ.setdefault("HF_HOME", str(__import__("backend.config", fromlist=["DATA_DIR"]).DATA_DIR / "hf"))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from backend import config

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
D = config.DATA_DIR / "newsml"
OUT = D / "llm_scores.parquet"
FINAL_START = pd.Timestamp("2026-05-14", tz="America/New_York")
LABEL = {"intraday": "y60", "overnight": "yclose"}
COST = 10.0
BATCH = 16

PROMPT = ("Stock: {sym}\nHeadline: {headline}\n\n"
          "Will this news make {sym} stock rise or fall compared with the overall market over the next "
          "few hours? Answer with exactly one word: up, down, or neutral.")


def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
    ids = {w: tok.encode(w, add_special_tokens=False)[0] for w in ("up", "down", "neutral", "Up", "Down", "Neutral")}
    return tok, model, ids


def prompts(tok, rows):
    out = []
    for sym, h in rows:
        msgs = [{"role": "system", "content": "You are a careful equity analyst."},
                {"role": "user", "content": PROMPT.format(sym=sym, headline=h.strip())}]
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


@torch.inference_mode()
def score_batch(tok, model, ids, rows):
    enc = tok(prompts(tok, rows), return_tensors="pt", padding=True)
    logits = model(**enc).logits[:, -1, :].float()
    p = torch.softmax(logits, dim=-1)
    up = p[:, ids["up"]] + p[:, ids["Up"]]
    down = p[:, ids["down"]] + p[:, ids["Down"]]
    neu = p[:, ids["neutral"]] + p[:, ids["Neutral"]]
    tot = up + down + neu
    return ((up - down) / tot).numpy(), (1 - neu / tot).numpy(), tot.numpy()


def sample(n_per_period: int, seed: int = 7) -> pd.DataFrame:
    d = pd.read_parquet(D / "articles_text.parquet", columns=["id", "symbol", "time", "session", "kind", "headline",
                                                               "finbert", "y15", "y60", "yclose"])
    d = d[d["headline"].str.len() > 15]
    dev, fin = d[d["session"] < FINAL_START], d[d["session"] >= FINAL_START]
    # a fixed draw of 6,000 per period; smaller samples are its first rows, so every model shares headlines
    base = max(n_per_period, 6000)
    return pd.concat([dev.sample(min(base, len(dev)), random_state=seed).head(n_per_period),
                      fin.sample(min(base, len(fin)), random_state=seed).head(n_per_period)])


def score(n_per_period: int):
    torch.set_num_threads(os.cpu_count() or 8)
    s = sample(n_per_period)
    done = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=["id"])
    todo = s[~s["id"].isin(done["id"])]
    print(f"{len(s)} sampled, {len(done)} already scored, {len(todo)} to go", flush=True)
    tok, model, ids = load_model()
    parts, t0 = [done], time.time()
    for i in range(0, len(todo), BATCH):
        b = todo.iloc[i:i + BATCH]
        dr, imp, tot = score_batch(tok, model, ids, list(zip(b["symbol"], b["headline"])))
        parts.append(b[["id"]].assign(llm_dir=dr, llm_imp=imp, llm_mass=tot))
        if (i // BATCH) % 20 == 19 or i + BATCH >= len(todo):
            pd.concat(parts, ignore_index=True).to_parquet(OUT)
            n = i + len(b)
            print(f"{n}/{len(todo)}  {n / (time.time() - t0):.1f} headlines/s", flush=True)


OLLAMA = "http://localhost:11434/api/chat"
OLLAMA_MODELS = {"gemma4b": "gemma3:4b", "qwen7b": "qwen2.5vl:7b", "gemma12b": "gemma3:12b"}


def out_path(tag: str):
    return OUT if tag == "qwen1.5b" else D / f"llm_scores_{tag}.parquet"


def _ollama_one(model: str, sym: str, headline: str):
    import math
    import requests
    body = {"model": model, "stream": False, "logprobs": True, "top_logprobs": 20, "keep_alive": "30m",
            "options": {"num_predict": 1, "temperature": 0},
            "messages": [{"role": "system", "content": "You are a careful equity analyst."},
                         {"role": "user", "content": PROMPT.format(sym=sym, headline=headline.strip())}]}
    for attempt in range(3):
        try:
            r = requests.post(OLLAMA, json=body, timeout=120).json()
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    p = {"up": 0.0, "down": 0.0, "neutral": 0.0}
    for t in r["logprobs"][0]["top_logprobs"]:
        w = t["token"].strip().lower()
        if w in p:
            p[w] += math.exp(t["logprob"])
    tot = sum(p.values())
    if tot == 0:
        return 0.0, 0.0, 0.0
    return (p["up"] - p["down"]) / tot, 1 - p["neutral"] / tot, tot


def score_ollama(tag: str, n_per_period: int, workers: int = 4):
    from concurrent.futures import ThreadPoolExecutor
    model, path = OLLAMA_MODELS[tag], out_path(tag)
    s = sample(n_per_period)
    done = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["id"])
    todo = s[~s["id"].isin(done["id"])]
    print(f"{tag}: {len(todo)} to go", flush=True)
    parts, t0, chunk = [done], time.time(), 200
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(todo), chunk):
            b = todo.iloc[i:i + chunk]
            res = list(ex.map(lambda r: _ollama_one(model, r[0], r[1]), zip(b["symbol"], b["headline"])))
            parts.append(b[["id"]].assign(llm_dir=[x[0] for x in res], llm_imp=[x[1] for x in res],
                                          llm_mass=[x[2] for x in res]))
            pd.concat(parts, ignore_index=True).to_parquet(path)
            n = i + len(b)
            print(f"{tag} {n}/{len(todo)}  {n / (time.time() - t0):.2f} headlines/s", flush=True)


def _trade_stats(x: pd.DataFrame, col: str, keep: float) -> str:
    cut = np.quantile(np.abs(x[col]), 1 - keep)
    t = x[np.abs(x[col]) >= cut]
    net = np.sign(t[col]) * t["y"] - COST
    tstat = net.mean() / net.std() * np.sqrt(len(net)) if len(net) > 2 else np.nan
    return f"top {keep:4.0%}: n={len(t):5d} gross {(net + COST).mean():+6.1f} net {net.mean():+6.1f} bps t={tstat:+5.1f}"


def report():
    """Every scored model on the headlines all of them have scored, side by side with FinBERT."""
    d = pd.read_parquet(D / "articles_text.parquet", columns=["id", "symbol", "time", "session", "kind", "headline",
                                                               "finbert", "y60", "yclose"])
    tags = [t for t in ["qwen1.5b", *OLLAMA_MODELS] if out_path(t).exists()]
    x = d
    for t in tags:
        sc = pd.read_parquet(out_path(t))
        x = x.merge(sc.rename(columns={c: f"{t}_{c[4:]}" for c in sc.columns if c != "id"}), on="id")
        x[t] = x[f"{t}_dir"] * x[f"{t}_imp"]
    x["y"] = np.where(x["kind"] == "intraday", x["y60"], x["yclose"])
    x = x[x["y"].notna()]
    cols = tags + ["finbert"]
    print(f"{len(x)} headlines scored by every model: {', '.join(tags)}")
    print("agreement with each other (rank corr): ")
    print(x[cols].corr("spearman").round(2).to_string())
    for period, part in (("DEV (before 2026-05-14)", x[x["session"] < FINAL_START]),
                         ("FINAL SIX MONTHS", x[x["session"] >= FINAL_START])):
        print(f"\n=== {period} ===")
        for kind, g in part.groupby("kind"):
            print(f"-- {kind} (label {LABEL[kind]}), n={len(g)}")
            for col in cols:
                rho = spearmanr(g[col], g["y"]).statistic
                print(f"   {col:9s} rank corr {rho:+.3f}   " + "   ".join(_trade_stats(g, col, k) for k in (1.0, 0.2, 0.05)))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "score":
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
    elif cmd == "ollama":   # python -m backend.research.news_llm ollama gemma4b 6000
        score_ollama(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3000)
    else:
        report()
