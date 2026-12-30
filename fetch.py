"""Optional refresh of research inputs from public daily candles. Never fetches orders."""

import concurrent.futures
import csv
import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "data"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
CUTOFF = "2026-12-30"
ETF = [
    "NIFTYBEES",
    "JUNIORBEES",
    "BANKBEES",
    "PSUBNKBEES",
    "INFRABEES",
    "CPSEETF",
    "MID150BEES",
    "ITBEES",
    "PHARMABEES",
    "AUTOBEES",
    "MON100",
    "HNGSNGBEES",
    "GOLDBEES",
    "SILVERBEES",
]
STOCKS = "RELIANCE TCS HDFCBANK ICICIBANK INFY ITC LT SBIN HINDUNILVR BHARTIARTL SUNPHARMA DRREDDY TATASTEEL HINDALCO M&M MARUTI NTPC POWERGRID COALINDIA ONGC BAJFINANCE AXISBANK TITAN WIPRO ASIANPAINT ULTRACEMCO HCLTECH KOTAKBANK BPCL CIPLA".split()
INDEX = ["NIFTY", "INDIAVIX"]
ALL = ETF + STOCKS + INDEX


def bars(sym, start, end):
    def millis(d):
        return int(dt.datetime.fromisoformat(d).replace(tzinfo=IST).timestamp() * 1000)

    url = f"https://groww.in/v1/api/charting_service/v2/chart/exchange/NSE/segment/CASH/{urllib.parse.quote(sym, safe='')}?endTimeInMillis={millis(end)}&intervalInMinutes=1440&startTimeInMillis={millis(start)}"
    with urllib.request.urlopen(url, timeout=25) as resp:
        data = json.load(resp)["candles"]
    return [
        (dt.datetime.fromtimestamp(t, IST).date().isoformat(), sym, o, h, low, c, v)
        for t, o, h, low, c, v in data
    ]


def fetch(sym):
    path = BASE / (sym + ".csv")
    if path.exists():
        return
    time.sleep(0.35)
    try:
        data = bars(sym, "2007-01-01", CUTOFF)
        if not data:
            raise ValueError("no records")
        print(sym, len(data), data[0][0], data[-1][0], flush=True)
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "symbol", "open", "high", "low", "close", "volume"])
            w.writerows(data)
    except Exception as e:
        print("ERROR", sym, e, flush=True)


FRED = ["DEXINUS", "DFF", "DCOILBRENTEU", "NASDAQ100"]
AUDIT = [
    "2020-01-01",
    "2022-01-03",
    "2023-01-02",
    "2024-01-01",
    "2025-01-01",
    "2026-01-01",
    "2026-12-29",
    CUTOFF,
]


def fred():
    import pandas as pd

    series = []
    for name in FRED:
        url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + name
        with urllib.request.urlopen(url, timeout=30) as f:
            ser = pd.read_csv(f, index_col=0, na_values=["."])[name]
        assert ser.index.is_unique and ser.index.is_monotonic_increasing
        series.append(ser)
    return pd.concat(series, axis=1).sort_index().loc["2006":]


class StaleReport(ValueError):
    pass


def exchange(day, indices=True):
    """NSE end-of-day reports. Empty on exchange holidays only after caller checks."""
    import io

    import pandas as pd

    stamp = dt.date.fromisoformat(day).strftime("%d%m%Y")

    def report(part):
        url = "https://nsearchives.nseindia.com/" + part + stamp + ".csv"
        with urllib.request.urlopen(url, timeout=25) as f:
            return pd.read_csv(
                io.BytesIO(f.read()), skipinitialspace=True, encoding="latin1"
            )

    eq = report("products/content/sec_bhavdata_full_")
    eq = eq[(eq.SERIES == "EQ") & eq.SYMBOL.isin(ETF + STOCKS)].copy()
    if set(pd.to_datetime(eq.DATE1, format="%d-%b-%Y").dt.strftime("%Y-%m-%d")) != {
        day
    }:
        raise StaleReport(day)
    eq = eq.set_index("SYMBOL")[
        ["OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "TTL_TRD_QNTY"]
    ].astype(float)
    eq.columns = ["open", "high", "low", "close", "volume"]
    if indices:
        ix = report("content/indices/ind_close_all_")
        ix = ix.set_index("Index Name")
        for n, s in zip(["Nifty 50", "India VIX"], INDEX):
            r = ix.loc[n]
            assert (
                dt.datetime.strptime(r["Index Date"], "%d-%m-%Y").date().isoformat()
                == day
            )
            eq.loc[s] = [
                float(r[k])
                for k in (
                    "Open Index Value",
                    "High Index Value",
                    "Low Index Value",
                    "Closing Index Value",
                )
            ] + [None]
    eq.index.name = "symbol"
    return eq.assign(date=day).reset_index()


def snapshot():
    import pandas as pd

    if not (BASE / "macro.csv").exists():
        fred().loc[:CUTOFF].to_csv(BASE / "macro.csv", index_label="date")
    if not (BASE / "checks.csv").exists():
        checked = [exchange(day, day == CUTOFF) for day in AUDIT]
        pd.concat(checked, ignore_index=True).to_csv(BASE / "checks.csv", index=False)
    for sym in ALL:
        assert (BASE / (sym + ".csv")).exists(), sym


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, ALL))
    snapshot()
