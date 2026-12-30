"""All intraday timestamps are candle starts in India. Features see completed bars only."""

import datetime as dt

import numpy as np
import pandas as pd

from sources import DATA, IST, calendar, chunk, tasks

SLOTS = (6, 15, 24, 33, 42, 51, 60)


def clock(i):
    m = 555 + i * 5
    return f"{m // 60:02d}:{m % 60:02d}"


def parse(candles, needed):
    data = {d: np.full((75, 5), np.nan) for d in needed}
    for ts, o, h, low, c, v in candles:
        t = dt.datetime.fromtimestamp(ts, IST)
        day = t.date().isoformat()
        minutes = t.hour * 60 + t.minute - 555
        if day not in data or not 0 <= minutes < 375 or minutes % 5:
            continue
        i = minutes // 5
        if np.isfinite(data[day][i, 0]):
            raise ValueError("duplicate slot")
        if v and v > 0 and 0 < low <= o <= h and low <= c <= h:
            data[day][i] = [o, h, low, c, v]
    return data


def collect():
    picks = pd.read_csv(DATA / "picks.csv")
    days = calendar()
    by_id = {}
    for sym, a, b in tasks(picks, days):
        need = picks.loc[
            (picks.symbol == sym) & picks.date.between(a, b), "date"
        ].tolist()
        for day, arr in parse(chunk(sym, a, b), need).items():
            by_id[day, sym] = arr
    bars = np.stack([by_id[r.date, r.symbol] for r in picks.itertuples()])
    np.savez_compressed(
        DATA / "tape.npz",
        bars=bars,
        keys=np.array((picks.date + " " + picks.symbol).tolist()),
    )
    print(bars.shape, "empty series", np.isnan(bars[:, :, 0]).all(axis=1).sum())


def read_tape():
    p = pd.read_csv(DATA / "picks.csv")
    with np.load(DATA / "tape.npz") as file:
        if list(file["keys"]) != (p.date + " " + p.symbol).tolist():
            raise ValueError("tape/picks alignment")
        return p, file["bars"]


def snapshot(r, tape, i):
    if i not in SLOTS:
        raise ValueError("Invalid decision slot")
    hist = tape[:i]
    if len(hist) != i or not np.isfinite(hist).all():
        return None
    o, h, low, c, v = hist.T
    price = c[-1]
    gap = o[0] / r.prev - 1
    # Large discontinuities can reflect vendor adjustments or corporate actions.
    if abs(gap) > 0.12 or price < 40 or price > 2500 or h[-1] == low[-1]:
        return None
    avg = (v * (h + low + c) / 3).sum() / v.sum()
    run = price / o[0] - 1
    first = c[2] / o[0] - 1
    last = price / o[-1] - 1
    prior = price / o[-3] - 1
    spread = (h - low) / o
    scale = max(float(np.median(spread[-6:])), 0.0005)
    vol = v[-3:].mean() / v.mean()
    span = h.max() - low.min()
    if span <= 0 or (v[-3:] * c[-3:]).sum() < 1e6:
        return None
    return dict(
        date=r.date,
        symbol=r.symbol,
        slot=i,
        price=price,
        shortable=bool(r.shortable),
        gap=gap,
        run=run,
        first=first,
        r5=last,
        r15=prior,
        r30=price / o[-6] - 1,
        vwapgap=price / avg - 1,
        location=(price - low.min()) / span,
        breakout=price / h[:6].max() - 1,
        breakdown=price / low[:6].min() - 1,
        scale=scale,
        volratio=vol,
        normalized=prior / scale,
        range_so_far=span / o[0],
        typical=r.typical,
        activity=np.log1p((c * v).sum() / 1e5 / r.turnover * 75 / i),
        logturnover=np.log(r.turnover),
        body=abs(run) / (span / o[0]),
        stop=float(np.clip(1.5 * scale, 0.004, 0.012)),
    )


FEATURES = [
    "slot",
    "gap",
    "run",
    "first",
    "r5",
    "r15",
    "r30",
    "vwapgap",
    "location",
    "breakout",
    "breakdown",
    "scale",
    "volratio",
    "normalized",
    "range_so_far",
    "typical",
    "activity",
    "logturnover",
    "body",
    "rel15",
    "relrun",
    "breadth",
]


def signals(picks, tape, slots=SLOTS):
    out = []
    for r, arr in zip(picks.itertuples(), tape, strict=True):
        for i in slots:
            d = snapshot(r, arr, i)
            if d is not None:
                out.append(dict(d, tape_idx=r.Index))
    if not out:
        return pd.DataFrame(columns=["date", "symbol", "tape_idx", *FEATURES])
    df = pd.DataFrame(out)
    g = df.groupby(["date", "slot"])
    df["rel15"] = df.r15 - g.r15.transform("median")
    df["relrun"] = df.run - g.run.transform("median")
    df["breadth"] = (df.run > 0).groupby([df.date, df.slot]).transform("mean")
    return df[g.symbol.transform("size") >= 5].copy()


if __name__ == "__main__":
    collect()
