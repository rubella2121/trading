"""Build a standalone scorecard from the historical aggregate CSV files."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent / "research"
stats = json.loads((ROOT / "coverage.json").read_text())
results = pd.read_csv(ROOT / "test.csv")
choice = stats["choice"]


def money(value):
    return f"{'−' if value < 0 else ''}₹{abs(value):,.2f}"


def chart(daily):
    balances = [5000, *daily.balance]

    def x(i):
        return 71 + 649 * i / (len(balances) - 1)

    def y(val):
        return 26 + (5000 - val) * 0.202

    points = " ".join(f"{x(i):.2f},{y(b):.2f}" for i, b in enumerate(balances))
    grid = "".join(
        f'<line x1="71" x2="720" y1="{y(b)}" y2="{y(b)}" stroke="#dce5e4"/><text x="58" y="{y(b) + 5}" text-anchor="end">₹{b:,}</text>'
        for b in (5000, 4750, 4500, 4250, 4000)
    )
    marks = "".join(
        f'<text x="{x(i + 1)}" y="258">{d.strftime("%b")}</text>'
        for i, d in enumerate(pd.to_datetime(daily.date))
        if not i or d.month != pd.Timestamp(daily.date.iloc[i - 1]).month
    )
    return f"""<svg viewBox="0 0 740 270" role="img" aria-label="Filtered balance stays at ₹5,000. The active balance falls to {money(daily.balance.iloc[-1])}.">
    {grid}{marks}<polygon points="71,26 {points} 720,26" fill="#faeee6"/>
    <polyline points="{points}" fill="none" stroke="#b34521" stroke-linejoin="round" stroke-width="3.5"/>
    <path d="M71 26H720" stroke="#14796d" stroke-width="3.5"/>
    <circle cx="720" cy="{y(balances[-1])}" r="5" fill="#b34521"/></svg>"""


def scenario(bp, file, identifier):
    test = results[results.slip_bp == bp]
    gross = choice + " gross"
    a = test[(test.model == gross) & ~test.long_only].iloc[0]
    b = test[(test.model == choice) & ~test.long_only].iloc[0]
    rows = []
    for r in test.itertuples():
        if r.long_only and r.model != gross:
            continue
        name = {
            choice: "Cost filter",
            gross: "Active AI",
            "Average": "Model average",
            "Cash": "Hold cash",
            "Momentum": "Follow recent moves",
            "Reversal": "Bet on reversals",
        }.get(r.model, r.model)
        if r.long_only:
            name += " · buy only"
        cls = ' class="neg"' if r.net < 0 else ""
        rows.append(
            f'<tr><th scope="row">{name}</th><td>{r.trades}</td><td>{money(r.cost)}</td><td{cls}>{money(r.net)}</td><td>{money(r.end)}</td><td>{r.up100}</td></tr>'
        )
    daily = pd.read_csv(ROOT / file)
    assert abs(daily.balance.iloc[-1] - a.end) < 0.01 and len(daily) == a.sessions
    return f"""<section id="{identifier}">
    <div class="pair"><article><span class="eyebrow">01 &nbsp; With the cost filter</span>
    <strong>{money(b.end)}</strong><span class="green">{b.trades} trades · {b.up100} days up ₹100 or more</span>
    <p>The model skipped all {b.sessions} sessions. No forecast covered estimated costs plus the safety margin.</p></article>
    <article><span class="eyebrow">02 &nbsp; Active comparison</span>
    <strong>{money(a.end)}</strong><span class="neg">{money(a.net)} net · {a.trades} trades</span>
    <p>The active version gained {money(a.gross)} before costs. Estimated fees and worse execution prices took {money(a.cost)}.</p></article></div>
    <article class="graph"><h2>Where the ₹5,000 went</h2>
    <div class="keys"><span class="green">● &nbsp;With the filter</span><span class="neg">● &nbsp;Active AI</span></div>
    {chart(daily)}
    <p>Closing balance after each trading day. The active model had {a.wins} profitable trades, {a.longs} buys and {a.shorts} short sales in total. Its best day earned {money(a.best_day)} and its worst lost {money(-a.worst_day)}.</p></article>
    <article><h2>Same period, different rules</h2><div class="table" tabindex="0" aria-label="Scroll sideways to compare all figures">
    <table><thead><tr><th>Simulation</th><th>Trades</th><th>Costs</th><th>Net change</th><th>Balance</th><th>Days +₹100</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div><p>Each row starts independently with ₹5,000. Costs include fees and a {bp / 100:.2f}% price penalty on each side of a trade. The simulation recalculates size and selection for each scenario.</p></article>
    </section>"""


style = """
*{box-sizing:border-box}body{background:#f1f5f3;color:#132e32;font:16px/1.5 system-ui,sans-serif;margin:0;font-variant-numeric:tabular-nums}
main{width:min(94%,940px);margin:28px auto 48px}header{background:#103639;color:white;padding:clamp(22px,5vw,46px);border-radius:20px}
nav,.keys,.controls{display:flex;justify-content:space-between;gap:14px;align-items:center;flex-wrap:wrap}
nav,.eyebrow{font-size:.76rem;letter-spacing:.11em;text-transform:uppercase;font-weight:750}nav{color:#b3e6d9}
h1{font-size:clamp(2rem,5vw,3.2rem);line-height:1.08;letter-spacing:-.04em;margin:30px 0 12px;max-width:760px}h2{font-size:1.26rem;line-height:1.2;margin:0 0 16px;letter-spacing:-.02em}p{margin:12px 0 0;color:#455c60;font-size:.95rem}
header p{color:#d8e9e5;font-size:1.04rem;max-width:690px}article,details{padding:clamp(18px,3vw,30px);background:white;border:1px solid #dae4e0;border-radius:15px;min-width:0;margin:0 0 16px}
.pair{display:grid;gap:16px;grid-template-columns:1fr 1fr}.eyebrow{color:#526869}strong{display:block;font-size:clamp(2rem,4.5vw,2.75rem);font-weight:680;letter-spacing:-.04em}
.green,.neg{font-weight:650;color:#116f60}.neg{color:#ac3e1e}.keys{justify-content:flex-start;gap:24px;font-size:.92rem}svg{display:block;width:100%;margin-top:12px}svg text{font-size:16px;fill:#526669}
.controls{margin:22px 0 16px;justify-content:flex-start;gap:8px;font-size:.9rem}.controls b{margin-right:8px}
input{position:absolute;left:-9999px}label{padding:8px 14px;cursor:pointer;border:1px solid #c1d4ce;border-radius:9px;background:#fff}
#base:checked~.controls [for=base],#high:checked~.controls [for=high]{background:#144d49;color:white;border-color:#144d49}
#base:focus-visible~.controls [for=base],#high:focus-visible~.controls [for=high]{outline:3px solid #e18b33}
#base:checked~#stress,#high:checked~#normal{display:none}
.table{overflow:auto}table{border-collapse:collapse;width:100%;text-align:right;font-size:.92rem;white-space:nowrap}th,td{padding:11px 8px;border-bottom:1px solid #e0e7e4}th:first-child{text-align:left}thead{color:#536c6e;font-size:.8rem}tbody tr:first-child{background:#eef8f6}summary{font-weight:700;cursor:pointer}footer{color:#566869;font-size:.83rem;padding:4px}
@media(max-width:620px){.pair{display:block}.controls b{width:100%}nav{font-size:.7rem;gap:5px}main{margin:10px auto}.keys{gap:13px;font-size:.83rem}svg text{font-size:20px}.graph{padding-inline:14px}}
@media print{article{break-inside:avoid}body{background:white}header{background:white;color:#132e32}nav,header p{color:#455c60}}
"""


def write():
    html = f"""<!doctype html><html lang="en-IN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>₹5,000 intraday test · Paper Lab India</title><style>{style}</style><main>
    <header><nav><span>Paper Lab &nbsp; / &nbsp; India &nbsp; / &nbsp; V3</span><span>01 Sep – 29 Dec 2026</span></nav>
    <h1>Can ₹5,000 earn ₹100 a day?</h1>
    <p>Neither AI version reached that goal on any of the 80 test days. The cost filter kept the account in cash. Trading more often lost money.</p>
    <p><b>Keep this experiment on paper.</b> A ₹100 gain requires 2% of the starting balance in one day, after costs.</p></header>
    <input id="base" name="scenario" type="radio" checked><input id="high" name="scenario" type="radio">
    <div class="controls"><b>Estimated price penalty per side</b><label for="base">0.05% · base</label><label for="high">0.15% · higher</label></div>
    {scenario(5, "gross_daily.csv", "normal")}{scenario(15, "stress_daily.csv", "stress")}
    <details open><summary>How the experiment worked</summary>
    <p>A screen ranked 500 NSE shares using the previous five sessions. Each day the bot watched up to 12 companies, checking completed five-minute candles seven times. It could take two trades per day, with no borrowed money. Each position lasted up to 30 minutes. Planned risk was ₹25 per trade and ₹50 per day. A price gap could cause a larger loss.</p>
    <p>The study used {stats["five_min_bars"]:,} five-minute bars across {stats["sessions"]} weekday sessions. The models trained on January through June 2026. All three skipped every trade in July and August, so Ridge won the tie by list order. After refitting through August, the test covered {stats["test"]:,} stock observations at {stats["test_slots"]} decision times. Observations overlap and are correlated.</p>
    <p>Ridge's strongest forecast was {stats["max_forecast_bp"] / 100:.3f}% before costs. The main rule required estimated costs plus 0.03%. The active comparison accepted a positive forecast before costs. It was added after the main result was seen. Treat that comparison as exploratory.</p></details>
    <details><summary>Where the simulation can be wrong</summary><p>Groww supplied historical candles. NSE files supplied turnover, reference ranges and an initial list of stocks. Prices can be revised or missing. Checking the range on the exchange cannot establish a fill. Historical futures membership only approximates eligibility for intraday short sales. No broker confirmed availability. Only equity trades were simulated.</p>
    <p>The model estimates Indian intraday charges and price slippage. Taxes on personal income, subscriptions, failed exits and actual bid–ask quotes are outside this calculation. A short historical test cannot predict future profits.</p></details>
    <footer>Historical simulation · INR · NSE cash equities · No orders or deposits</footer></main></html>"""
    (ROOT / "report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    write()
