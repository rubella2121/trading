"""Build a self-contained historical scorecard. No scripts or external resources."""

import pandas as pd

from allocation import CONTROL, POLICY, RISK
from challenger import PRIVATE, PUBLIC, ROOT
from report import rs


def make():
    (PUBLIC).mkdir(exist_ok=True)

    def read(name):
        return pd.read_csv(PUBLIC / (name + ".csv"))

    comp = read("comparison")
    b = comp[comp.bp == 5].set_index("model")
    s = comp[comp.bp == 25].set_index("model")
    risk = b.loc[RISK]
    v1 = b.loc["V1 selector"]
    starts = read("starts")
    gains = starts.pivot(index="start", columns="plan", values="gain")
    losses = starts.pivot(index="start", columns="plan", values="fall")
    win = int((gains[RISK] > gains[CONTROL]).sum())
    smaller = int((losses[RISK] < losses[CONTROL]).sum())
    stats = read("quality").query("year>=2022").mean()
    diag = read("diagnostics").query('sample=="Reviews"').set_index("method")
    names = {
        RISK: "V2 risk weighting",
        POLICY: "V2 risk + direction",
        CONTROL: "Equal split",
    }

    def table(df):
        rows = ""
        for n in [
            RISK,
            CONTROL,
            POLICY,
            "V1 selector",
            "V1 ensemble",
            "Nifty 50",
            "Nasdaq 100",
            "Gold",
            "Cash",
        ]:
            r = df.loc[n]
            rows += f'<tr class="{"selected" if n == RISK else ""}"><td>{names.get(n, n)}</td><td>{rs(r.end)}</td><td>{rs(r.cost)}</td><td>{r.peak_loss_pct:.2f}%</td><td>{rs(r.worst_day)}</td><td>{int(r.up100)} / {int(r.down100)}</td></tr>'
        return (
            '<div class="scroll"><table><tr><th>Portfolio</th><th>Final value</th><th>Cost</th><th>Peak loss</th><th>Worst day</th><th>±₹100 days ↑ / ↓</th></tr>'
            + rows
            + "</table></div>"
        )

    def chart():
        ledger = pd.read_csv(PRIVATE / "ledger_5.csv.gz")
        old = pd.read_csv(ROOT / "out" / "ledger_5.csv.gz")
        plot = [
            '<svg viewBox="0 0 880 255" role="img" aria-label="Historical drawdown from each account’s highest close, in percent">'
        ]
        for n in range(0, 31, 5):
            y = 18 + 6.5 * n
            plot.append(
                f'<text x="43" text-anchor="end" y="{y + 5}">{n}%</text><path d="M54 {y}H860" stroke="#ced9da" stroke-dasharray="4 3"/>'
            )
        for n, color, source in [
            ("V1 selector", "#b8600a", old),
            (CONTROL, "#4267ba", ledger),
            (RISK, "#007363", ledger),
        ]:
            g = source[
                source.model == ("Selector" if n == "V1 selector" else n)
            ].reset_index(drop=True)

            def x(i):
                return 54 + 806 * i / (len(g) - 1)

            pts = " ".join(
                f"{x(i):.1f},{18 + 6.5 * v:.1f}" for i, v in enumerate(g.drawdown)
            )
            plot.append(
                f'<polyline points="{pts}" stroke="{color}" stroke-width="1.9" fill="none" stroke-linejoin="round"/>'
            )
        for yr in range(2022, 2027):
            i = g[g.date.str.startswith(str(yr))].index[0]
            plot.append(f'<text x="{x(i)}" y="240">{yr}</text>')
        return "".join(plot) + "</svg>"

    css = (
        (ROOT / "research" / "report.html")
        .read_text()
        .split("<style>")[1]
        .split("</style>")[0]
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Paper Lab · V2 results</title><style>{css}</style><main>
<header><div class="k">Paper Lab &nbsp; / &nbsp; Version 2 &nbsp; / &nbsp; 3 Jan 2022 – 30 Dec 2026</div>
<h1>Smaller losses from the peak. A narrow lead over an equal split.</h1>
<p>With ₹5,000 of virtual capital, V2 finished {rs(risk.end - v1.end)} ahead of the old selector but only {rs(risk.end - b.loc[CONTROL, "end"])} ahead of buying three funds in equal amounts. The evidence for better risk estimates is stronger than the evidence for higher earnings.</p>
<div class="stats"><div><small>V2 final value</small><b>{rs(risk.end)}</b></div><div><small>Largest fall</small><b>{risk.peak_loss_pct:.2f}%</b></div><div><small>Mean per session</small><b>₹{risk.net / risk.sessions:.2f}</b></div><div><small>Days up ₹100+</small><b>{int(risk.up100)} / 1,238</b></div></div></header>
<section><div class="k">01 &nbsp; · &nbsp; Downside</div><h2>How far did each account fall from its highest close?</h2>
<p>The risk model spreads capital across the Nifty 50, Nasdaq-100 and gold ETFs, favouring less volatile funds. The bot checks for substantial drift every 13 weekly reviews. V2 traded on only four dates, including entry and the simulated exit.</p>
<div class="key"><span style="color:#007363">V2 risk · {risk.peak_loss_pct:.1f}%</span><span style="color:#4267ba">Equal split · {b.loc[CONTROL, "peak_loss_pct"]:.1f}%</span><span style="color:#ad530b">V1 selector · {v1.peak_loss_pct:.1f}%</span></div>
<div class="plot scroll">{chart()}</div><small>A lower line means a deeper loss. Daily closing prices can miss large swings within a session.</small></section>
<section><div class="k">02 &nbsp; · &nbsp; Cost comparison</div><h2>Change the execution penalty</h2><p>Each independent portfolio starts with ₹5,000. The penalty is applied on each side of a trade, on top of the estimated fees. Results exclude income tax.</p>
<input type="radio" id="base" name="cost" checked><label for="base">0.05% per order</label><input type="radio" id="higher" name="cost"><label for="higher">0.25% per order</label><div class="base">{table(b)}</div><div class="higher">{table(s)}</div>
<p><small>Daily changes include unrealized gains and losses. Gold and Nasdaq had higher ending values but larger peak losses. The equal split uses whole units, leaving some cash. V1 and V2 use different portfolio rules.</small></p></section>
<section><div class="k">03 &nbsp; · &nbsp; Robustness</div><h2>Does the starting date matter?</h2>
<p>We restarted each account on {len(gains)} weekly starting dates and ran for 252 sessions. V2 had smaller peak losses than an equal split in <b>{smaller} windows</b> but earned more in only <b>{win}</b>.</p>
<p>Median net gain was {rs(gains[RISK].median())} for V2 versus {rs(gains[CONTROL].median())} for equal holdings. These windows overlap and do not represent independent trials. In {int(starts[starts.plan == RISK].marked.sum())} windows, at least one final price was an estimate on a single-price day.</p>
<p>The V2 basket excludes silver. Retraining without any silver data gave the same final balance to the nearest rupee.</p></section>
<section><div class="k">04 &nbsp; · &nbsp; Predictions</div><h2>Where the model improved</h2>
<p>Mean annual error in estimates of daily volatility fell from {stats.sd21_mae_bp:.2f} to {stats.risk_mae_bp:.2f} basis points. One basis point equals 0.01 percentage point. The comparison uses the original trailing 21-session standard deviation.</p>
<p>For predicting a five-session rise above 0.5%, mean annual ranking accuracy (ROC AUC) moved from {stats.v1_auc:.3f} to {stats.v2_auc:.3f}. On weekly review dates alone it fell from {diag.loc["Ensemble", "auc"]:.3f} to {diag.loc["V2", "auc"]:.3f} across all years combined. Chance ranking is 0.500. The main V2 portfolio therefore uses the risk forecast alone.</p>
<details><summary>Method and limitations</summary><p>Four regularized logistic models were compared using 2017–21. The best ranked funds relative to peers. A separate ridge regression estimated future volatility. Each walk-forward fit excludes all outcomes that cross its training cutoff. Annual evaluation covers 16,446 eligible fund-date examples across 14 ETFs.</p><p>These dates were examined during earlier research. The fund universe is selected from surviving ETFs. The simulator uses estimated closing-price fills and transaction costs. Historical results cannot establish a reliable source of income. The scheduled paper comparison records future decisions separately.</p></details></section>
<footer>Historical paper test only &nbsp; / &nbsp; No live orders &nbsp; / &nbsp; Prices from Groww and NSE, macro data from FRED</footer></main></html>"""
    (PUBLIC / "report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    make()
