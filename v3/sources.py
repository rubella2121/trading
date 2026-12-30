"""Cached public data for paper simulations in INR. No broker endpoints."""

import concurrent.futures
import csv
import datetime as dt
import gzip
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"
REPORT = ROOT / "research"
PAPER = ROOT / "paper"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
START = "2026-01-01"
END = "2026-12-29"
for p in [DATA, OUT, REPORT, PAPER]:
    p.mkdir(parents=True, exist_ok=True)


def download(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=22) as f:
                return f.read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404, 429) or attempt == 2:
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt == 2:
                raise
        time.sleep(2 + attempt)


def local(url, name):
    path = DATA / name
    if not path.exists():
        raw = download(url)
        path.write_bytes(raw)
    return path.read_bytes()


def cash(day):
    file = DATA / (day + ".csv.gz")
    if file.exists():
        return
    stamp = dt.date.fromisoformat(day).strftime("%d%m%Y")
    time.sleep(0.45)
    b = download(
        "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_"
        + stamp
        + ".csv"
    )
    table = pd.read_csv(
        io.BytesIO(b), skipinitialspace=True, encoding="latin1", keep_default_na=False
    )
    eq = table[table.SERIES == "EQ"].copy()
    if set(pd.to_datetime(eq.DATE1, format="%d-%b-%Y").dt.strftime("%Y-%m-%d")) != {
        day
    }:
        raise ValueError("Date mismatch " + day)
    cols = ["SYMBOL", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "TURNOVER_LACS"]
    eq[cols].to_csv(file, index=False)


def pool(work, fn, workers=3):
    errors = []

    def attempt(item):
        try:
            fn(item)
        except Exception as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (429, 403):
                raise
            errors.append((item, str(e)))

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(attempt, work), 1):
            if n % 50 == 0:
                print("processed", n, "errors", len(errors), flush=True)
    print("requests with errors", len(errors), errors[:10], flush=True)
    return errors


def calendar():
    raw = local(
        "https://groww.in/v1/api/charting_service/v2/chart/exchange/NSE/segment/CASH/NIFTYBEES?endTimeInMillis=1798655399000&intervalInMinutes=1440&startTimeInMillis=1764547200000",
        "calendar.json",
    )
    dates = [
        dt.datetime.fromtimestamp(r[0], IST).date() for r in json.loads(raw)["candles"]
    ]
    return [str(d) for d in dates if d.weekday() < 5 and "2025-12-18" <= str(d) <= END]


def get_reports():
    days = calendar()
    print(len(days), days[:10], days[-3:], flush=True)
    errors = pool(days, cash)
    if errors:
        raise SystemExit("Incomplete reference calendar")


def membership():
    eq = pd.read_csv(
        io.BytesIO(
            local(
                "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20251231_F_0000.csv.zip",
                "NSE-20251231.zip",
            )
        ),
        compression="zip",
    )
    raw = local(
        "https://nsearchives.nseindia.com/content/fo/NSE_FO_contract_31122025.csv.gz",
        "fo-dec.gz",
    )
    deriv = set(
        r["TckrSymb"]
        for r in csv.DictReader(io.StringIO(gzip.decompress(raw).decode()))
        if r["FinInstrmNm"] == "FUTSTK"
    )
    pool = set(
        eq.loc[
            (eq.SctySrs == "EQ") & eq.ISIN.str.startswith("INE", na=False), "TckrSymb"
        ]
    )
    return sorted(pool), deriv & pool


def daily(dates):
    frames = []
    for date in dates:
        df = pd.read_csv(DATA / (date + ".csv.gz"), keep_default_na=False)
        if not df.SYMBOL.is_unique:
            raise ValueError("Duplicate symbols " + date)
        frames.append(df.assign(date=date))
    return pd.concat(frames, ignore_index=True)


def members(d):
    pool, short = membership()
    pre = d[(d.date < START) & d.SYMBOL.isin(pool)]
    v = pre.groupby("SYMBOL").TURNOVER_LACS.agg(["median", "count"])
    syms = v[v["count"] >= 8]["median"].nlargest(500).index.to_list()
    if len(syms) != 500:
        raise ValueError("Incomplete starting universe")
    return syms, short


def shortlist(d, syms, short):
    # Computed after each session, assigned to the next date by the caller.
    dates = sorted(d.date.unique())

    def matrix(field):
        return d.pivot(index="date", columns="SYMBOL", values=field).reindex(
            index=dates, columns=syms
        )

    p = matrix("CLOSE_PRICE")
    v = matrix("TURNOVER_LACS").rolling(5).median()
    move = (matrix("HIGH_PRICE") / matrix("LOW_PRICE") - 1).rolling(5).median()
    good = (p >= 50) & (p <= 2450) & (v >= 3000) & (move >= 0.006) & (move <= 0.12)
    rating = 0.55 * v.rank(pct=True, axis=1) + 0.45 * move.rank(pct=True, axis=1)
    rank = rating.where(good).rank(axis=1, ascending=False, method="first")
    i, j = np.where(rank.to_numpy() <= 12)
    return pd.DataFrame(
        dict(
            signal_date=np.array(dates)[i],
            symbol=np.array(syms)[j],
            prev=p.to_numpy()[i, j],
            turnover=v.to_numpy()[i, j],
            typical=move.to_numpy()[i, j],
            rank=rank.to_numpy()[i, j],
            shortable=[syms[k] in short for k in j],
        )
    )


def prepare(dates):
    d = daily(dates)
    universe, short = members(d)
    picks = shortlist(d, universe, short)
    picks["date"] = picks.signal_date.map(dict(zip(dates, dates[1:])))
    picks = picks[picks.date.between(START, END)].copy()
    picks.to_csv(DATA / "picks.csv", index=False)
    pd.DataFrame(
        {"symbol": universe, "shortable": [s in short for s in universe]}
    ).to_csv(DATA / "universe.csv", index=False)
    return picks


def stamp(day):
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=IST).timestamp() * 1000)


def chunk(symbol, start, end):
    path = DATA / f"bars-{symbol}-{start}-{end}.json.gz"
    if not path.exists():
        sym = urllib.parse.quote(symbol, safe="")
        time.sleep(0.35)
        uri = f"https://groww.in/v1/api/charting_service/v2/chart/exchange/NSE/segment/CASH/{sym}?endTimeInMillis={stamp(end) + 86399000}&intervalInMinutes=5&startTimeInMillis={stamp(start)}"
        raw = download(uri)
        if "candles" not in json.loads(raw):
            raise ValueError("Missing bars")
        path.write_bytes(gzip.compress(raw))
    return json.loads(gzip.decompress(path.read_bytes()))["candles"]


def tasks(picks, days):
    parts = []
    for sym, g in picks.groupby("symbol"):
        selected = sorted(g.date.unique())
        while selected:
            start = selected[0]
            ix = days.index(start)
            limit = days[min(ix + 35, len(days) - 1)]
            end = max(t for t in selected if t <= limit)
            parts.append((sym, start, end))
            selected = [t for t in selected if t > end]
    return parts


def acquire():
    days = calendar()
    picks = prepare(days)
    jobs = tasks(picks, days)
    print(
        "picks",
        len(picks),
        "sessions",
        picks.date.nunique(),
        "symbols",
        picks.symbol.nunique(),
        "short eligible",
        picks.shortable.mean(),
        "batches",
        len(jobs),
        flush=True,
    )
    errors = pool(jobs, lambda args: chunk(*args))
    if errors:
        raise SystemExit("Review data coverage before training")


if __name__ == "__main__":
    get_reports()
    acquire()
