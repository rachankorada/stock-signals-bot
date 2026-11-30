"""Free company fundamentals from SEC EDGAR (no API key), kept point-in-time.

Every number in EDGAR's "company facts" carries the date it was filed, so a backtest can use only
what was public on each day. We keep the first-filed value for each period (later restatements are
ignored) and build trailing-twelve-month (TTM) totals per quarter:

    revenue_ttm, net_income_ttm, op_cash_ttm   (Q4 = fiscal year minus Q1-Q3)
    shares                                      (cover-page shares outstanding, all classes summed)

Valuation needs a market value. Bars are split-adjusted while EDGAR is as reported, so market value
on day t is anchored at each filing (raw close x cover shares) and then moved with the adjusted
price: mcap_t = mcap_at_filing x adj_close_t / adj_close_at_filing. Splits therefore cannot distort it.

    python -m backend.data.fundamentals            # download facts for config.BOT_TICKERS
"""
import json
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from backend import config
from backend.data.alpaca_data import client

# SEC asks automated clients to identify themselves; a generic name is used (no personal details).
HEADERS = {"User-Agent": "StockAnalyzer research admin@example.com"}
FUND_DIR = config.DATA_DIR / "fundamentals"
FUND_DIR.mkdir(parents=True, exist_ok=True)

REVENUE_TAGS = [
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense",
]
INCOME_TAGS = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
CASH_TAGS = ["NetCashProvidedByUsedInOperatingActivities",
             "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]


def _get(url: str) -> dict:
    for attempt in range(5):
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()


def cik_map() -> dict:
    path = FUND_DIR / "_tickers.json"
    if not path.exists():
        path.write_text(json.dumps(_get("https://www.sec.gov/files/company_tickers.json")))
    rows = json.loads(path.read_text()).values()
    return {r["ticker"].replace("-", "."): int(r["cik_str"]) for r in rows}


# Companies that moved to a new SEC registrant keep their older history under the old CIK.
OLD_CIKS = {"XOM": [34088]}


def _company(cik: int, path, refresh: bool) -> dict:
    if refresh or not path.exists():
        path.write_text(json.dumps(_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")))
        time.sleep(0.15)  # SEC limit is 10 requests a second
    return json.loads(path.read_text())


def facts(symbol: str, refresh: bool = False) -> dict:
    """Company facts, with any older registrant's facts merged in (taxonomy -> tag -> unit -> rows)."""
    f = _company(cik_map()[symbol], FUND_DIR / f"{symbol}.json", refresh)
    for old in OLD_CIKS.get(symbol, []):
        g = _company(old, FUND_DIR / f"{symbol}_cik{old}.json", refresh)
        for tax, tags in g["facts"].items():
            for tag, body in tags.items():
                for unit, rows in body["units"].items():
                    f["facts"].setdefault(tax, {}).setdefault(tag, {"units": {}})["units"].setdefault(unit, [])
                    f["facts"][tax][tag]["units"][unit] = rows + f["facts"][tax][tag]["units"][unit]
    return f


QUARTER_DAYS = (80, 120)  # 13-week quarters, and 16-week ones (Kroger's first quarter)


def _entries(f: dict, tag: str, taxonomy: str = "us-gaap", unit: str = "USD") -> pd.DataFrame:
    try:
        rows = f["facts"][taxonomy][tag]["units"][unit]
    except KeyError:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if df.empty or "start" not in df:
        return pd.DataFrame()
    df = df[df["form"].str.startswith(("10-Q", "10-K", "20-F", "40-F"))].copy()
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    df["days"] = (df["end"] - df["start"]).dt.days
    # point in time: first filing of each period wins, restatements are ignored
    return df.sort_values("filed").drop_duplicates(["start", "end"], keep="first")


def _quarters(f: dict, tags: list, unit: str = "USD", flow: bool = True) -> pd.DataFrame:
    """Quarterly values (start, end, val, filed), tags merged in priority order. For flows (revenue,
    income) Q4 = year minus Q1-Q3; for averages (share counts) the fiscal-year figure stands in for Q4."""
    parts = []
    for rank, tag in enumerate(tags):
        df = _entries(f, tag, unit=unit)
        if df.empty:
            continue
        q = df[df["days"].between(*QUARTER_DAYS)][["start", "end", "val", "filed"]]
        yr = df[df["days"].between(350, 380)][["start", "end", "val", "filed"]]
        derived = []  # Q4 = fiscal year minus the three quarters inside it (10-Ks rarely report Q4 alone)
        for _, y in yr.iterrows():
            if not flow:
                if not ((q["end"] - y["end"]).abs() < pd.Timedelta(days=5)).any():
                    derived.append({"start": y["end"] - pd.Timedelta(days=90), "end": y["end"],
                                    "val": y["val"], "filed": y["filed"]})
                continue
            inside = q[(q["start"] >= y["start"] - pd.Timedelta(days=5)) & (q["end"] < y["end"] - pd.Timedelta(days=20))]
            if len(inside) == 3 and not ((q["end"] - y["end"]).abs() < pd.Timedelta(days=5)).any():
                derived.append({"start": inside["end"].max() + pd.Timedelta(days=1), "end": y["end"],
                                "val": y["val"] - inside["val"].sum(), "filed": y["filed"]})
        allq = pd.concat([q, pd.DataFrame(derived)], ignore_index=True) if derived else q
        parts.append(allq.assign(rank=rank))
    if not parts:
        return pd.DataFrame(columns=["start", "end", "val", "filed"])
    allq = pd.concat(parts, ignore_index=True)
    allq["key"] = allq["end"].dt.to_period("M")  # same quarter even if the end day differs by a few days
    return (allq.sort_values(["key", "rank", "filed"]).drop_duplicates("key", keep="first")
            .sort_values("end").reset_index(drop=True))


def _ttm(f: dict, tags: list) -> pd.Series:
    """TTM total per quarter end, indexed by the date it became public."""
    allq = _quarters(f, tags)
    out = {}
    for i in range(3, len(allq)):
        last4 = allq.iloc[i - 3:i + 1]
        span = (last4["end"].iloc[-1] - last4["start"].iloc[0]).days
        if 340 <= span <= 380:  # four consecutive quarters
            out[last4["filed"].max()] = last4["val"].sum()
    s = pd.Series(out, dtype=float).sort_index()
    return s[~s.index.duplicated(keep="last")]


def _shares(f: dict) -> pd.Series:
    """Shares behind the market value, indexed by filing date: diluted weighted-average shares for the
    quarter (as-converted for multi-class firms such as GOOGL, META), else net income / diluted EPS
    (Visa reports no plain share count), else cover-page shares."""
    q = _quarters(f, ["WeightedAverageNumberOfDilutedSharesOutstanding"], unit="shares", flow=False)
    if len(q) >= 8:
        s = q.set_index("filed")["val"]
        return s[~s.index.duplicated(keep="last")].sort_index()
    ni = _quarters(f, ["NetIncomeLoss"])
    eps = _quarters(f, ["EarningsPerShareDiluted"], unit="USD/shares")
    if len(ni) >= 8 and len(eps) >= 8:
        m = ni.merge(eps, on="key", suffixes=("_ni", "_eps"))
        m = m[m["val_eps"].abs() > 0.05]
        s = pd.Series((m["val_ni"] / m["val_eps"]).values, index=m[["filed_ni", "filed_eps"]].max(axis=1))
        return s[~s.index.duplicated(keep="last")].sort_index()
    try:
        rows = f["facts"]["dei"]["EntityCommonStockSharesOutstanding"]["units"]["shares"]
    except KeyError:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows)
    df = df[df["form"].str.startswith(("10-Q", "10-K", "20-F", "40-F"))]
    df["filed"] = pd.to_datetime(df["filed"])
    # one filing lists one line per share class for the same date
    s = df.groupby(["filed", "accn"])["val"].sum().groupby(level=0).last()
    return s.sort_index()


def daily_prices(symbol: str, start: datetime) -> pd.DataFrame:
    """Daily close, split-adjusted ("adj") and as traded ("raw"), cached."""
    path = FUND_DIR / f"{symbol}_daily.parquet"
    if path.exists():
        return pd.read_parquet(path)
    end = datetime.now(timezone.utc) - timedelta(minutes=20)
    out = {}
    for name, adj in (("adj", Adjustment.ALL), ("raw", Adjustment.RAW)):
        req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day, start=start, end=end,
                               feed=DataFeed.SIP, adjustment=adj)
        df = client().get_stock_bars(req).df.xs(symbol, level="symbol")
        df.index = df.index.tz_convert("America/New_York").normalize().tz_localize(None)
        out[name] = df["close"]
        if name == "adj":
            for c in ("open", "high", "low"):
                out[c] = df[c]
    df = pd.DataFrame(out)
    df.to_parquet(path)
    return df


def daily_valuation(symbol: str) -> pd.DataFrame:
    """One row per trading day: adjusted OHLC plus point-in-time yields (TTM total / market value)."""
    f = facts(symbol)
    px = daily_prices(symbol, datetime(2015, 1, 1, tzinfo=timezone.utc))
    shares = _shares(f)
    if shares.empty or shares.index[-1] < pd.Timestamp.now() - pd.Timedelta(days=730):
        return pd.DataFrame()  # no usable share count (Visa files EPS only per share class)
    # anchor market value at each filing: raw close x cover shares, using the first close on or after filing
    anchors = []
    for filed, n in shares.items():
        after = px.index[px.index >= filed]
        if len(after):
            d = after[0]
            anchors.append((d, px.at[d, "raw"] * n / px.at[d, "adj"]))  # = mcap per unit of adjusted price
    if not anchors:
        return pd.DataFrame()
    a = pd.Series(dict(anchors)).sort_index()
    a = a[~a.index.duplicated(keep="last")]
    out = px.rename(columns={"adj": "close"}).drop(columns="raw")
    out["mcap"] = a.reindex(out.index, method="ffill") * out["close"]
    for name, tags in (("revenue", REVENUE_TAGS), ("income", INCOME_TAGS), ("opcash", CASH_TAGS)):
        ttm = _ttm(f, tags)
        if ttm.empty:
            out[f"{name}_ttm"] = out[f"{name}_ttm_prev"] = float("nan")
            continue
        # public after the filing day closes: usable from the next session
        ttm.index = ttm.index + pd.Timedelta(days=1)
        out[f"{name}_ttm"] = ttm.reindex(out.index.union(ttm.index)).ffill().reindex(out.index)
        out[f"{name}_ttm_prev"] = ttm.shift(4).reindex(out.index.union(ttm.index)).ffill().reindex(out.index)
    out["earn_yield"] = out["income_ttm"] / out["mcap"]
    out["sales_yield"] = out["revenue_ttm"] / out["mcap"]
    out["cash_yield"] = out["opcash_ttm"] / out["mcap"]
    out["income_growth"] = (out["income_ttm"] - out["income_ttm_prev"]) / out["income_ttm_prev"].abs()
    out["sales_growth"] = out["revenue_ttm"] / out["revenue_ttm_prev"] - 1
    return out


if __name__ == "__main__":
    syms = sys.argv[1:] or config.BOT_TICKERS
    for s in syms:
        try:
            v = daily_valuation(s)
            last = v.dropna(subset=["earn_yield"]).iloc[-1] if len(v) else None
            print(f"{s:6s} days={len(v):5d} first_yield={v['earn_yield'].first_valid_index()} "
                  f"E/P={last['earn_yield']:.3f} S/P={last['sales_yield']:.3f}" if last is not None else f"{s} no data")
        except Exception as e:
            print(f"{s:6s} FAILED {type(e).__name__}: {e}")
