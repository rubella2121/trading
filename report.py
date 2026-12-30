"""Build a stand-alone, script-free comparison report from the two cost runs."""

import pandas as pd

from engine import AUTO
from fetch import ROOT

OUT = ROOT / "out"
PUB = ROOT / "research"


def rs(x):
    return ("−" if x < 0 else "") + f"₹{abs(x):,.0f}"


def chart(line, other):
    x0, x1 = 66, 865

    def y(v):
        return 292 - (v - 3000) * 0.030

    def x(i):
        return x0 + i * (x1 - x0) / (len(line) - 1)

    plot = [
        '<svg viewBox="0 0 890 332" role="img" aria-label="Simulated rupee balances across five years">'
    ]
    for n in [3000, 5000, 7000, 9000, 11000]:
        plot.append(
            f'<text x="55" y="{y(n) + 5}" text-anchor="end">{n:,}</text><path d="M66 {y(n)}H865" stroke="#ccd8d9" stroke-dasharray="4 4"/>'
        )
    for yr in range(2022, 2027):
        i = next(j for j, t in enumerate(line.index) if t.startswith(str(yr)))
        plot.append(f'<text x="{x(i)}" y="319">{yr}</text>')
    plot.append('<text x="865" y="319" text-anchor="end">Dec 26</text>')
    for vals, colour, w in [
        (line["Nifty 50"], "#4267ba", 1.8),
        (other, "#bc6216", 2),
        (line[AUTO], "#007363", 2.6),
    ]:
        assert min(vals) > 3000 and max(vals) < 12000
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        plot.append(
            f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="{w}" stroke-linejoin="round"/>'
        )
    return "".join(plot) + "</svg>"


def comparison(df):
    rows = ""
    for r in df.sort_values("end", ascending=False).itertuples():
        cls = "selected" if r.model == AUTO else ""
        rows += f'<tr class="{cls}"><td>{r.model}</td><td>{rs(r.end)}</td><td>{rs(r.net)}</td><td>{rs(r.cost)}</td><td>{r.peak_loss_pct:.1f}%</td><td>{rs(r.worst_day)}</td><td>{r.up100}</td><td>{r.down100}</td><td>{r.buys}</td></tr>'
    return (
        '<div class="scroll"><table><thead><tr><th>Strategy</th><th>End</th><th>Profit</th><th>Costs</th><th>Peak loss</th><th>Worst day</th><th>Up ≥ ₹100</th><th>Down ≥ ₹100</th><th>Buys</th></tr></thead><tbody>'
        + rows
        + "</tbody></table></div>"
    )


def build():
    PUB.mkdir(exist_ok=True)
    full = pd.read_csv(OUT / "results.csv")
    base = full[full.bp == 5]
    stress = full[full.bp == 25]
    s = base.set_index("model").loc[AUTO]
    t = stress.set_index("model").loc[AUTO]
    daily = pd.read_csv(OUT / "ledger_5.csv.gz")
    line = daily.pivot(index="date", columns="model", values="equity")
    other = pd.read_csv(OUT / "without_silver.csv").set_index("date").equity
    assert other.index.equals(line.index)
    trades = pd.read_csv(OUT / "roundtrips.csv")
    best = trades.loc[trades.net.idxmax()]
    years = daily.groupby([daily.date.str[:4], "model"]).change.sum().unstack()
    years.to_csv(PUB / "annual_net.csv", float_format="%.2f")
    yr = "".join(
        f"<div><small>{a}</small><strong>{rs(v)}</strong></div>"
        for a, v in years[AUTO].items()
    )
    dates = f"{pd.Timestamp(line.index[0]):%d %b %Y} – {pd.Timestamp(line.index[-1]):%d %b %Y}"
    for fn in ["results.csv", "folds.csv", "quality.csv"]:
        (PUB / fn).write_bytes((OUT / fn).read_bytes())
    auc = pd.read_csv(OUT / "quality.csv").groupby("model").auc.mean()["Ensemble"]
    report = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Paper Lab | Five years, one ₹5,000 account</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f1f4f4;color:#122f38;font:16px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}}main{{width:min(1100px,100%);margin:auto;padding:clamp(12px,4vw,42px)}}section,header{{padding:clamp(16px,3vw,36px);border-radius:18px;margin:0 0 18px;background:white;border:1px solid #dae4e4}}header{{background:#102f38;color:#fff}}header p{{color:#d9eaeb;max-width:740px}}h1{{font:500 clamp(30px,4.4vw,49px)/1.1 Georgia,serif;max-width:805px;margin:.55em 0}}h2{{font-size:clamp(21px,2.6vw,27px);letter-spacing:-.03em;line-height:1.2;margin:.4em 0}}p{{margin:12px 0}}.k{{font-size:12px;letter-spacing:1.8px;font-weight:720;text-transform:uppercase;color:#007363}}header .k{{color:#93dfc1}}.stats,.years,.key{{display:flex;gap:16px;flex-wrap:wrap}}.stats{{margin-top:20px;border-top:1px solid #416068;padding-top:22px}}.stats div,.years div{{flex:1;min-width:120px}}.stats b, .years strong{{display:block;font-weight:620;font-size:clamp(19px,2.6vw,28px)}}.stats small{{color:#bed3d8}}.years{{padding:16px 0;border-top:1px solid #d7e3e3}}.key{{font-size:14px;font-weight:650;margin-top:20px}}.key span{{border-bottom:3px solid}}svg{{width:100%;height:auto}}svg text{{font:15px system-ui,sans-serif;fill:#486069}}small,footer{{color:#49636b;font-size:14px}}.scroll{{overflow:auto}}table{{width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap}}td,th{{text-align:right;padding:9px 8px;border-bottom:1px solid #e1ebeb}}th{{font-size:12px}}td:first-child,th:first-child{{text-align:left}}.selected{{background:#d9f6eb;font-weight:700}}input{{accent-color:#007363}}label{{display:inline-block;font-size:14px;font-weight:630;margin:10px 14px 14px 0;cursor:pointer}}#higher:checked~.base,#base:checked~.higher{{display:none}}summary{{cursor:pointer;font-weight:700}}a{{color:#006a61}}@media(max-width:640px){{.plot svg{{min-width:580px}}}}@media print{{section,header{{break-inside:avoid}}header,header p,.stats small{{color:#132d32}}main{{padding:0}}td,th{{padding:6px 3px;font-size:10px}}}}
</style><main><header><div class="k">Paper Lab &nbsp; / &nbsp; Historical test &nbsp; / &nbsp; {dates}</div>
<h1>One silver trade explains most of the profit.</h1><p>The automatic selector grew a virtual ₹5,000 to {rs(s.end)}. Its largest trade contributed {rs(best.net)} of the {rs(s.net)} net gain. The results give little support for relying on a daily payout.</p>
<div class="stats"><div><small>Mean per session</small><b>₹{s.net / s.sessions:.2f}</b></div><div><small>Days up ₹100+</small><b>{int(s.up100)} / {int(s.sessions):,}</b></div><div><small>Days down ₹100+</small><b>{int(s.down100)}</b></div><div><small>Worst day</small><b>{rs(s.worst_day)}</b></div></div></header>
<section><div class="k">01 &nbsp; · &nbsp; Concentration</div><h2>What changed when silver was excluded?</h2>
<p>The selector held the silver ETF from {pd.Timestamp(best.bought):%d %b %Y} to {pd.Timestamp(best.sold):%d %b %Y}. When the bot could choose any other eligible ETF but silver, the same test finished at {rs(other.iloc[-1])}. Removing a fund changes later decisions too.</p>
<div class="key"><span style="color:#007363">Selector · {rs(s.end)}</span><span style="color:#4267ba">Nifty 50 · {rs(line["Nifty 50"].iloc[-1])}</span><span style="color:#ad530b">Selector without silver · {rs(other.iloc[-1])}</span></div>
<div class="plot scroll">{chart(line, other)}</div><p><small>Account values in rupees after estimated costs. Annual changes below follow the same selector account through the test.</small></p><div class="years">{yr}</div></section>
<section><div class="k">02 &nbsp; · &nbsp; Trading costs</div><h2>Compare all 13 simulations</h2>
<p>Higher execution costs cut the selector’s gain from {rs(s.net)} to {rs(t.net)}. Changing the cost also changes which strategies the bot chooses.</p>
<input type="radio" id="base" name="cost" checked><label for="base">0.05% per order</label><input type="radio" id="higher" name="cost"><label for="higher">0.25% per order</label>
<div class="base">{comparison(base)}</div><div class="higher">{comparison(stress)}</div>
<p><small>Peak loss is the largest fall from a prior end-of-day high. Costs include both the price penalty and transaction charges. Profit is before income tax. Daily changes include unsold holdings. The risk-sized version buys fewer units to limit estimated exposure.</small></p></section>
<section><div class="k">03 &nbsp; · &nbsp; Evidence</div><h2>How much did the models learn?</h2>
<p>Across ten rolling annual tests, the four-model average achieved an average ranking score (ROC AUC) of {auc:.3f}. A score of 0.500 means chance ranking. Many training samples overlap and the economic data can be revised.</p>
<details open><summary>How the selector works</summary><p>Each week the bot compares four classifiers, their average, momentum, a pullback rule and cash. It scores the trailing 60 sessions by return less half the largest percentage fall. A model may choose cash. Orders use a later session’s closing price as an estimate. The simulator allows one ETF at a time and caps new purchases at ₹5,000. There is no leverage.</p></details>
<details><summary>Costs, data and limits</summary><p>The schedule assumes zero delivery brokerage, ₹14.75 per sale and estimated exchange charges, GST, stamp duty and applicable STT. The study excludes income taxes, subscription costs and cash distributions. ETFs may trade at a premium or discount. Closing prices may be impossible to obtain.</p><p>Daily bars span 2007–2026 with staggered listings. The universe uses surviving funds. This historical period overlaps previous experiments. No fully independent live results exist in this report. Three months of paper checks are a test of operation and early performance, not proof of durable profitability.</p></details>
<p><a href="https://groww.in/">Groww</a> · <a href="https://www.nseindia.com/all-reports">NSE</a> · <a href="https://fred.stlouisfed.org/">FRED</a> · <a href="https://dhan.co/pricing/">Dhan</a></p></section><footer>Historical paper research only &nbsp; / &nbsp; No real orders &nbsp; / &nbsp; Results rounded</footer></main></html>"""
    (PUB / "report.html").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    build()
