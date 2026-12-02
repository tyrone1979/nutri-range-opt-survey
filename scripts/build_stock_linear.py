#!/usr/bin/env python3
"""Build a linear coefficient matrix from public monthly stock returns.

Rows are stocks. Columns are the mean monthly return, the standard deviation
of the monthly return, OLS exposures to the Fama-French market, size, and
value factors, and one 0/1 column per sector. Every constraint used later is
an interval on a sum of these columns. Portfolio variance is not a column.

The window is fixed at January 2021 through December 2025. Listings and
sectors come from the Nasdaq screener when it answers, otherwise from the
Wikipedia S&P 500 / 400 / 600 tables. The pool is current listings, so it
has survivorship. At most 3,000 stocks are kept, preferring larger market cap.
"""
from __future__ import annotations

import io
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/candidates/stocks"
CACHE = OUT / "prices"
WINDOW = {year * 100 + month for year in range(2021, 2026) for month in range(1, 13)}
PRICE_START = 1606780800  # 2020-12-01 UTC
PRICE_END = 1767225600  # 2026-01-01 UTC
UA = "Mozilla/5.0 (research; nutri-range-opt-survey)"
SEC_UA = "nutri-range-opt-survey research research@example.com"
MAX_STOCKS = 3000


def fetch(url: str, timeout: int = 30, user_agent: str = UA) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_cap(text: str) -> float:
    raw = str(text or "").strip().replace(",", "").replace("$", "")
    if not raw or raw in {"-", "n/a", "N/A"}:
        return 0.0
    mult = 1.0
    if raw[-1] in "BMKTbmkt":
        mult = {"B": 1e9, "M": 1e6, "K": 1e3, "T": 1e12}[raw[-1].upper()]
        raw = raw[:-1]
    try:
        return float(raw) * mult
    except ValueError:
        return 0.0


def nasdaq_universe() -> pd.DataFrame:
    rows = []
    offset = 0
    total = None
    while total is None or offset < total:
        url = (
            "https://api.nasdaq.com/api/screener/stocks?tableonly=true"
            f"&limit=1000&offset={offset}"
        )
        payload = json.loads(fetch(url, timeout=40).decode("utf-8", "replace"))
        data = payload.get("data") or {}
        table = data.get("table") or {}
        batch = table.get("rows") or data.get("rows") or []
        if total is None:
            total = int(data.get("totalrecords") or len(batch))
            print(f"nasdaq records={total} keys={list(batch[0]) if batch else []}", flush=True)
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if offset > 20000:
            break
    frame = pd.DataFrame(rows)
    if frame.empty or "symbol" not in frame.columns:
        raise RuntimeError("nasdaq screener returned no symbols")
    out = pd.DataFrame({
        "symbol": frame["symbol"].astype(str).str.strip(),
        "market_cap": frame["marketCap"].map(parse_cap) if "marketCap" in frame.columns else 0.0,
    })
    out = out[(out["symbol"] != "") & ~out["symbol"].str.contains(r"[\^/]", regex=True)]
    out = out.drop_duplicates("symbol")
    print(f"nasdaq usable={len(out)}", flush=True)
    return out


def norm_symbol(symbol: str) -> str:
    return str(symbol).upper().replace("-", "").replace(".", "")


def load_cik_map() -> dict[str, int]:
    payload = json.loads(fetch("https://www.sec.gov/files/company_tickers.json", timeout=40, user_agent=SEC_UA).decode("utf-8", "replace"))
    out = {}
    for row in payload.values():
        out[norm_symbol(row["ticker"])] = int(row["cik_str"])
    return out


def fetch_sic(cik: int) -> tuple[int, str] | None:
    dest = OUT / "sic" / f"{cik}.json"
    if dest.is_file():
        try:
            saved = json.loads(dest.read_text())
            return int(saved["sic"]), str(saved["description"])
        except (json.JSONDecodeError, KeyError, ValueError):
            dest.unlink(missing_ok=True)
    url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    try:
        payload = json.loads(fetch(url, timeout=25, user_agent=SEC_UA).decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        return None
    sic = payload.get("sic")
    if not sic:
        return None
    saved = {"sic": int(sic), "description": str(payload.get("sicDescription") or "")}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(saved))
    return saved["sic"], saved["description"]


def wiki_table(title: str) -> pd.DataFrame:
    url = f"https://en.wikipedia.org/api/rest_v1/page/html/{title}"
    html = fetch(url, timeout=40).decode("utf-8", "replace")
    tables = pd.read_html(io.StringIO(html))
    for table in tables:
        cols = {str(c).lower(): c for c in table.columns}
        sym = next((cols[k] for k in cols if "symbol" in k or "ticker" in k), None)
        sec = next((cols[k] for k in cols if "sector" in k or "gics" in k), None)
        if sym is None or sec is None:
            continue
        out = pd.DataFrame({
            "symbol": table[sym].astype(str).str.strip(),
            "sector": table[sec].astype(str).str.strip(),
            "market_cap": 0.0,
        })
        out = out[(out["symbol"] != "") & (out["sector"] != "")]
        if len(out) > 100:
            return out
    raise RuntimeError(f"no symbol/sector table on {title}")


def load_universe() -> pd.DataFrame:
    try:
        frame = nasdaq_universe()
        if len(frame) >= 500:
            frame["source"] = "nasdaq_screener"
            return frame
    except Exception as exc:  # noqa: BLE001
        print(f"nasdaq failed: {exc}", flush=True)
    parts = []
    for title in (
        "List_of_S%26P_500_companies",
        "List_of_S%26P_400_companies",
        "List_of_S%26P_600_companies",
    ):
        try:
            part = wiki_table(title)
            part["source"] = title
            parts.append(part)
            print(f"wiki {title} {len(part)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"wiki {title} failed: {exc}", flush=True)
    if not parts:
        raise RuntimeError("no stock universe")
    frame = pd.concat(parts, ignore_index=True).drop_duplicates("symbol")
    print(f"wiki usable={len(frame)}", flush=True)
    return frame


def yahoo_symbol(symbol: str) -> str:
    return symbol.replace(".", "-")


def month_key(ts: int) -> int:
    t = time.gmtime(int(ts))
    return t.tm_year * 100 + t.tm_mon


def download_one(symbol: str) -> tuple[str, dict[int, float] | None]:
    dest = CACHE / f"{symbol}.json"
    if dest.is_file():
        try:
            return symbol, {int(k): float(v) for k, v in json.loads(dest.read_text()).items()}
        except (json.JSONDecodeError, ValueError):
            dest.unlink(missing_ok=True)
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{yahoo_symbol(symbol)}?interval=1mo&period1={PRICE_START}&period2={PRICE_END}"
        "&includeAdjustedClose=true"
    )
    try:
        payload = json.loads(fetch(url, timeout=25).decode("utf-8", "replace"))
        result = payload["chart"]["result"][0]
        stamps = result.get("timestamp") or []
        adj = (result.get("indicators") or {}).get("adjclose") or []
        values = adj[0]["adjclose"] if adj else None
        if values is None:
            closes = result["indicators"]["quote"][0]["close"]
            values = closes
        series = {}
        for ts, price in zip(stamps, values):
            if price is None or ts is None:
                continue
            series[month_key(ts)] = float(price)
        dest.write_text(json.dumps(series))
        return symbol, series
    except Exception:  # noqa: BLE001
        return symbol, None


def french_factors() -> pd.DataFrame:
    dest = OUT / "ff_factors.csv"
    if not dest.is_file():
        raw = fetch(
            "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip",
            timeout=60,
        )
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            name = zf.namelist()[0]
            text = zf.read(name).decode("latin1")
        dest.write_text(text)
    rows = []
    text = dest.read_text().replace("\r\n", "\n").replace("\r", "\n")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5 or not parts[0].isdigit() or len(parts[0]) != 6:
            if rows:
                break
            continue
        rows.append({
            "month": int(parts[0]),
            "mkt": float(parts[1]) / 100.0,
            "smb": float(parts[2]) / 100.0,
            "hml": float(parts[3]) / 100.0,
            "rf": float(parts[4]) / 100.0,
        })
    return pd.DataFrame(rows).drop_duplicates("month").set_index("month")


def returns_of(series: dict[int, float]) -> pd.Series:
    months = sorted(series)
    out = {}
    for prev, cur in zip(months, months[1:]):
        if cur not in WINDOW or series[prev] <= 0 or series[cur] <= 0:
            continue
        out[cur] = series[cur] / series[prev] - 1.0
    return pd.Series(out, dtype=float)


def attach_industry(universe: pd.DataFrame) -> pd.DataFrame:
    if "sector" in universe.columns and universe["sector"].astype(str).str.strip().ne("").mean() > 0.5:
        return universe
    cik_map = load_cik_map()
    frame = universe.copy()
    frame["cik"] = frame["symbol"].map(lambda s: cik_map.get(norm_symbol(s)))
    frame = frame.dropna(subset=["cik"])
    frame["cik"] = frame["cik"].astype(int)
    head = frame.head(MAX_STOCKS + 800)
    print(f"sic lookup for {len(head)}", flush=True)
    found: dict[str, tuple[int, str]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(fetch_sic, int(cik)): symbol for symbol, cik in zip(head["symbol"], head["cik"])}
        for fut in as_completed(futs):
            done += 1
            got = fut.result()
            if got:
                found[futs[fut]] = got
            if done % 200 == 0 or done == len(futs):
                print(f"  sic {done}/{len(futs)} ok={len(found)}", flush=True)
    head = head[head["symbol"].isin(found)].copy()
    head["sector"] = [f"{found[s][0] // 100:02d}" for s in head["symbol"]]
    head["sic_description"] = [found[s][1] for s in head["symbol"]]
    print(f"sic groups={head['sector'].nunique()} rows={len(head)}", flush=True)
    return head


def collapse_sectors(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame["sector"].value_counts()
    keep = list(counts.head(10).index) if len(counts) > 11 else list(counts.index)
    if len(counts) > 11:
        frame = frame.copy()
        frame["sector"] = np.where(frame["sector"].isin(keep), frame["sector"], "Other")
    return frame


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    universe = load_universe().sort_values(["market_cap", "symbol"], ascending=[False, True])
    universe = attach_industry(universe)
    wanted = universe.head(MAX_STOCKS + 800)
    print(f"downloading prices for {len(wanted)}", flush=True)
    series: dict[str, dict[int, float]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(download_one, s) for s in wanted["symbol"]]
        for fut in as_completed(futs):
            symbol, got = fut.result()
            done += 1
            if got:
                series[symbol] = got
            if done % 200 == 0 or done == len(wanted):
                print(f"  prices {done}/{len(wanted)} ok={len(series)}", flush=True)
    factors = french_factors()
    records = []
    meta_rows = []
    for row in wanted.itertuples(index=False):
        if row.symbol not in series:
            continue
        ret = returns_of(series[row.symbol])
        joined = pd.concat([ret.rename("ret"), factors], axis=1, join="inner").dropna()
        if len(joined) < 48:
            continue
        y = joined["ret"] - joined["rf"]
        x = np.column_stack([
            np.ones(len(joined)),
            joined["mkt"].to_numpy(),
            joined["smb"].to_numpy(),
            joined["hml"].to_numpy(),
        ])
        coef, _, _, _ = np.linalg.lstsq(x, y.to_numpy(), rcond=None)
        records.append({
            "symbol": row.symbol,
            "sector": row.sector,
            "market_cap": float(row.market_cap),
            "mean_return": float(ret.mean()),
            "vol": float(ret.std(ddof=1)),
            "beta_mkt": float(coef[1]),
            "beta_smb": float(coef[2]),
            "beta_hml": float(coef[3]),
            "n_months": int(len(joined)),
        })
        meta_rows.append(row.symbol)
    built = pd.DataFrame(records)
    if built.empty:
        raise RuntimeError("no stock passed the 48-month filter")
    built = collapse_sectors(built)
    built = built.sort_values(["market_cap", "symbol"], ascending=[False, True]).head(MAX_STOCKS)
    sectors = sorted(built["sector"].unique())
    for sector in sectors:
        built[f"sector_{sector}"] = (built["sector"] == sector).astype(float)
    value_cols = ["mean_return", "vol", "beta_mkt", "beta_smb", "beta_hml"] + [f"sector_{s}" for s in sectors]
    matrix = built[value_cols]
    matrix_path = OUT / "stock_linear.csv"
    id_path = OUT / "stock_ids.csv"
    meta_path = OUT / "stock_meta.json"
    matrix.to_csv(matrix_path, index=False)
    built[["symbol", "sector", "market_cap", "n_months"]].to_csv(id_path, index=False)
    meta = {
        "window": "2021-01..2025-12",
        "n_rows": int(len(built)),
        "columns": value_cols,
        "n_sectors": len(sectors),
        "sectors": sectors,
        "min_months": 48,
        "source": sorted(universe["source"].unique().tolist()) if "source" in universe.columns else ["unknown"],
        "note": "Current listings. Survivorship is present. Industry columns are SEC SIC major groups collapsed to eleven. Constraints are linear sums only.",
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"wrote {matrix_path} rows={len(built)} cols={len(value_cols)}", flush=True)
    print("columns:", ", ".join(value_cols), flush=True)


if __name__ == "__main__":
    build()
