"""Paper Lab V3. Intraday model selection and later-date historical simulation."""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from execution import BASE, CAP, DAY, STRESS, MissingPrice, order, path, settle
from market import FEATURES, clock, read_tape, signals
from sources import DATA, OUT, PAPER, REPORT

TRAIN_END = "2026-07-01"
TEST = "2026-09-01"
ALGORITHMS = ["Ridge", "LightGBM", "Average"]
EDGE = 3.0
FROZEN = OUT / "forward"


def label(x, bars):
    y = x.copy()
    for side, name in [(1, "long_bp"), (-1, "short_bp")]:
        values = []
        for r in x.itertuples():
            try:
                result = path(r, bars[r.tape_idx], side)
            except MissingPrice:
                result = None  # Unscoreable labels only. Executions still fail closed.
            if result is None:
                values.append(np.nan)
            else:
                values.append(1e4 * side * (result[1] / result[0] - 1))
        y[name] = values
    return y


def fit(train):
    # Model the 30-minute gross move after stop exits, in basis points.
    out = {}
    for s, target in [("long", "long_bp"), ("short", "short_bp")]:
        a = train[train[target].notna()]
        if s == "short":
            a = a[a.shortable]
        w = 1 / a.groupby("date").symbol.transform("size")
        y = a[target].clip(-175, 250).to_numpy()
        x = a[FEATURES].to_numpy(float)
        mean = x.mean(axis=0)
        sd = np.maximum(x.std(axis=0), 1e-7)
        z = np.clip((x - mean) / sd, -5, 5)
        reg = Ridge(alpha=2000).fit(z, y, sample_weight=w / w.mean())
        tree = lgb.LGBMRegressor(
            n_estimators=85,
            num_leaves=7,
            max_depth=3,
            min_child_samples=125,
            learning_rate=0.04,
            reg_lambda=10,
            objective="regression",
            verbosity=-1,
            random_state=52,
            n_jobs=2,
            deterministic=True,
            force_col_wise=True,
        )
        tree.fit(a[FEATURES], y, sample_weight=w / w.mean())
        out[s] = dict(
            mean=mean.tolist(),
            sd=sd.tolist(),
            intercept=float(reg.intercept_),
            coef=reg.coef_.tolist(),
            tree=tree.booster_,
            samples=len(a),
        )
    return out


def predict(data, models):
    a = data.copy()
    if not len(a):
        return a
    for side, w in models.items():
        x = np.clip((a[FEATURES].to_numpy(float) - w["mean"]) / w["sd"], -5, 5)
        a["Ridge_" + side] = x @ w["coef"] + w["intercept"]
        a["LightGBM_" + side] = w["tree"].predict(a[FEATURES], num_threads=2)
        a["Average_" + side] = 0.5 * (a["Ridge_" + side] + a["LightGBM_" + side])
    return a


def dump(models, choice):
    FROZEN.mkdir(exist_ok=True)
    meta = dict(choice=choice, features=FEATURES, edge_bp=EDGE, through="2026-12-29")
    for s, w in models.items():
        w["tree"].save_model(str(FROZEN / (s + ".txt")))
        meta[s] = {k: v for k, v in w.items() if k != "tree"}
    (FROZEN / "meta.json").write_text(json.dumps(meta, indent=2))


def load():
    meta = json.loads((FROZEN / "meta.json").read_text())
    if meta["features"] != FEATURES or meta["edge_bp"] != EDGE:
        raise ValueError("Frozen model mismatch")
    models = {
        s: {**meta[s], "tree": lgb.Booster(model_file=str(FROZEN / (s + ".txt")))}
        for s in ("long", "short")
    }
    return models, meta["choice"]


def choose(g, name, cash, loss, slip, long_only=False):
    best = None
    for r in g.itertuples():
        for side, label in [(1, "long"), (-1, "short")]:
            if (long_only or not r.shortable) and side < 0:
                continue
            if name in ("Momentum", "Reversal"):
                sign = 1 if name == "Momentum" else -1
                if r.r15 * side * sign <= 0:
                    continue
                forecast = abs(r.r15) * 10000
            else:
                forecast = getattr(r, name.removesuffix(" gross") + "_" + label)
            if not np.isfinite(forecast):
                continue
            req = order(r, side, cash, loss, slip)
            if req is None:
                continue
            edge = forecast - req["cost_bp"]
            if name.endswith(" gross"):
                if forecast <= 0:
                    continue
            elif edge < EDGE:
                continue
            if best is None or edge > best[0]:
                best = (edge, r, req)
    return best


def simulate(pred, tape, dates, name, slip=BASE, long_only=False, initial=CAP):
    cash = peak = initial
    daily = []
    trades = []
    log = []
    by_date = {dt: g for dt, g in pred.groupby("date")}
    for dt in dates:
        start = cash
        n = 0
        if dt in by_date and name != "Cash":
            for slot, g in by_date[dt].groupby("slot", sort=True):
                if n >= 2 or start - cash >= DAY:
                    break
                selected = choose(g, name, cash, max(0, start - cash), slip, long_only)
                if selected is None:
                    log.append(dict(date=dt, signal=clock(slot), decision="skip"))
                    continue
                edge, r, req = selected
                fill = settle(r, tape[r.tape_idx], req, slip)
                log.append(
                    dict(
                        date=dt,
                        signal=clock(slot),
                        symbol=r.symbol,
                        side=req["side"],
                        qty=req["qty"],
                        decision="filled" if fill else "entry cancelled",
                        edge_bp=edge,
                    )
                )
                if fill:
                    assert (
                        fill["exposure"] <= min(CAP, cash) and fill["risk"] <= 25.000001
                    )
                    cash += fill["pnl"]
                    n += 1
                    trades.append(dict(**fill, balance=cash))
        peak = max(peak, cash)
        daily.append(
            dict(
                date=dt,
                net=cash - start,
                balance=cash,
                trades=n,
                dd_pct=100 * (1 - cash / peak),
            )
        )
    days = pd.DataFrame(daily)
    gross = sum(t["gross"] for t in trades)
    cost = sum(t["cost"] for t in trades)
    assert abs(initial + gross - cost - cash) < 1e-6
    summary = dict(
        model=name,
        slip_bp=slip * 1e4,
        long_only=long_only,
        sessions=len(days),
        trades=len(trades),
        longs=sum(t["side"] == "long" for t in trades),
        shorts=sum(t["side"] == "short" for t in trades),
        skipped_days=int((days.trades == 0).sum()),
        gross=gross,
        cost=cost,
        net=cash - initial,
        end=cash,
        max_drawdown_pct=days.dd_pct.max(),
        worst_day=days.net.min(),
        best_day=days.net.max(),
        up100=int((days.net >= 100).sum()),
        down100=int((days.net <= -100).sum()),
        wins=sum(t["pnl"] > 0 for t in trades),
        breaches=sum(t["pnl"] < -25 for t in trades),
    )
    return summary, days, pd.DataFrame(trades), pd.DataFrame(log)


def select_model(x, tape, dates):
    tr = x[x.date < TRAIN_END]
    val = x[x.date.between(TRAIN_END, "2026-08-31")]
    assert tr.date.max() < val.date.min() and val.date.max() < TEST
    z = predict(val, fit(tr))
    metrics = []
    for name in ALGORITHMS:
        r = simulate(z, tape, [d for d in dates if TRAIN_END <= d < TEST], name)[0]
        # Pick by validation profit less half the peak percentage loss on starting capital.
        r["score"] = r["net"] - 0.5 * CAP * r["max_drawdown_pct"] / 100
        metrics.append(r)
    v = pd.DataFrame(metrics)
    v.to_csv(REPORT / "validation.csv", index=False)
    choice = v.loc[v.score.idxmax(), "model"]
    print(
        "Validation",
        v[["model", "net", "cost", "trades", "score"]].round(2).to_string(index=False),
        choice,
        flush=True,
    )
    return choice


def run():
    if (PAPER / "v3.json").exists():
        raise ValueError(
            "Training would overwrite the frozen trial. Reproduce in a separate directory without a journal."
        )
    p, tape = read_tape()
    dates = sorted(p.date.unique())
    x = label(signals(p, tape), tape)
    choice = select_model(x, tape, dates)
    development = x[x.date < TEST]
    holdout = x[x.date >= TEST]
    assert development.date.max() < holdout.date.min()
    evaluation = predict(holdout, fit(development))
    test_days = [s for s in dates if s >= TEST]
    records = []
    for slip in [BASE, STRESS]:
        for name, only in [
            (choice, False),
            (choice, True),
            (choice + " gross", False),
            (choice + " gross", True),
            ("LightGBM", False),
            ("Average", False),
            ("Momentum", False),
            ("Reversal", False),
            ("Cash", False),
        ]:
            r, daily, trades, log = simulate(
                evaluation, tape, test_days, name, slip, only
            )
            records.append(r)
            if name == choice + " gross" and not only:
                if slip == STRESS:
                    daily.to_csv(
                        REPORT / "stress_daily.csv", index=False, float_format="%.6f"
                    )
                    continue
                daily.to_csv(
                    REPORT / "gross_daily.csv", index=False, float_format="%.6f"
                )
                trades.to_csv(OUT / "gross_trades.csv", index=False)
            if name == choice and not only and slip == BASE:
                daily.to_csv(REPORT / "daily.csv", index=False, float_format="%.6f")
                trades.reindex(
                    columns=[
                        "date",
                        "symbol",
                        "side",
                        "entry_time",
                        "exit_bar",
                        "qty",
                        "risk",
                        "pnl",
                        "balance",
                    ]
                ).to_csv(OUT / "trades.csv", index=False)
                log.to_csv(OUT / "decisions.csv", index=False)
    results = pd.DataFrame(records)
    results.to_csv(REPORT / "test.csv", index=False, float_format="%.6f")
    print(results.round(2).to_string(index=False))
    stats = dict(
        stocks=p.symbol.nunique(),
        sessions=len(dates),
        opportunities=len(x),
        train=int((x.date < TRAIN_END).sum()),
        validation=int(x.date.between(TRAIN_END, "2026-08-31").sum()),
        test=len(holdout),
        choice=choice,
        first=test_days[0],
        last=test_days[-1],
        screened=len(pd.read_csv(DATA / "universe.csv")),
        short_proxy=int(p[p.shortable].symbol.nunique()),
    )
    for side in ["long", "short"]:
        e = evaluation[evaluation[side + "_bp"].notna()]
        if side == "short":
            e = e[e.shortable]
        stats[side + "_auc"] = float(
            roc_auc_score(e[side + "_bp"] > 0, e[choice + "_" + side])
        )
    stats["max_forecast_bp"] = max(
        float(evaluation[choice + "_long"].max()),
        float(evaluation.loc[evaluation.shortable, choice + "_short"].max()),
    )
    stats["test_slots"] = evaluation.groupby(["date", "slot"]).ngroups
    stats["five_min_bars"] = int(np.isfinite(tape[:, :, 0]).sum())
    stats["regular_days_screened"] = len(dates)
    (REPORT / "coverage.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    m = fit(x)
    dump(m, choice)
    reload, sel = load()
    for side in ["long", "short"]:
        col = choice + "_" + side
        np.testing.assert_allclose(
            predict(x.tail(100), m)[col], predict(x.tail(100), reload)[col]
        )
    assert sel == choice


if __name__ == "__main__":
    run()
