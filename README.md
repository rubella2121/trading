# Paper Lab · India

**Version 3** · [NSE intraday simulator](v3/README.md) · [Interactive scorecard](v3/research/report.html) · [Test results](v3/research/test.csv)

## India-listed ETF research

**Version 2** · [Risk model and comparisons](V2.md) · [Updated scorecard](research/v2/report.html) · [All cost scenarios](research/v2/comparison.csv)

The original experiment below remains available as the baseline. For a fresh reproduction, run the V1 steps through report generation, then the V2 steps before running all tests.

A weekly, long-only simulator for a ₹5,000 virtual account. It compares 14 ETFs across Indian equities, Nasdaq-100, Hang Seng, gold and silver. All transactions are simulated in INR. There are no brokerage credentials, order APIs or live trading modes.

**Conclusion** — the strategy did not produce dependable income. The automatic selector gained ₹4,675 across 1,238 sessions. One silver position earned ₹4,526. Excluding silver and rerunning the entire selector reduced the net gain to ₹792. Results depend heavily on execution costs, the chosen universe and a short period of extreme returns.

[Downloadable report](research/report.html) · [All 13 comparisons](research/results.csv) · [Annual net changes](research/annual_net.csv) · [Model diagnostics](research/quality.csv) · [Training dates](research/folds.csv)

### 3 January 2022 to 30 December 2026

Simulated account | Ending value | Worst peak-to-trough loss | Sessions up ₹100 or more | Sessions down ₹100 or more
---|---:|---:|---:|---:
Automatic selector | ₹9,675 | 25.3% | 73 | 51
Risk-sized selector | ₹4,715 | 7.3% | 0 | 0
Four-model average | ₹5,957 | 18.0% | 16 | 14
Nifty 50 ETF | ₹7,455 | 15.6% | 34 | 31
Nasdaq-100 ETF | ₹11,465 | 27.6% | 142 | 128
Gold ETF | ₹12,034 | 31.6% | 140 | 118
Cash without interest | ₹5,000 | 0% | 0 | 0

Changes are marked to the daily close and include unrealized gains and losses. Each row starts from its own ₹5,000. The ₹100 threshold is a diagnostic. There are no assumed withdrawals or reinjections. The worst day for the selector lost ₹1,032. Moving the assumed execution penalty from 5 to 25 basis points per order cut its total net profit to ₹1,227.

## Reproduce the research

Use Python 3.12 on 64-bit Linux with OpenMP support. The public repository omits licensed market inputs, local model files and personal records. Downloads require network access and are subject to provider terms, availability and revisions. If using the original workspace archive with data and precomputed results, skip the download step. To rerun the study, work in a separate copy so the forward trial stays frozen.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python fetch.py
python models.py
python replay.py
python audit.py
python report.py
python -m unittest -v test_lab
```

Open `research/report.html` locally to switch between the two cost cases. The audit fetches NSE reports to verify the largest moves unless cached. `out/ledger_5.csv.gz` and `out/ledger_25.csv.gz` contain daily simulation entries. `out/roundtrips.csv` reconciles the selector's completed trades. All model files use JSON or native tree text. Use trusted local inputs only.

## Data and evaluation

- The original snapshot contains 199,406 observations across 14 ETFs, 30 large stocks and two Indian indices. The stock panel measures breadth and dispersion. Individual stocks are never traded. The ETF panel has 46,634 bars. Histories start at different times, as early as 2007. Each eligible training row represents a fund and date. Rows are correlated.
- [Groww](https://groww.in/) daily candles supply prices and volume. The reference calendar follows NIFTYBEES. [NSE reports](https://www.nseindia.com/all-reports) replace the final vendor bars, which showed last-traded prices on the initial fetch. The 87 ETF closes checked on seven earlier dates matched NSE. A further 98 matched during the large-move audit. These are spot checks.
- [FRED](https://fred.stlouisfed.org/) supplies DEXINUS, DFF, DCOILBRENTEU and NASDAQ100. The pipeline shifts observations by 14 calendar days to reduce publication risk. Historical data can be revised. No historical vintage archive is used.
- The 31 features cover ETF price changes, trend, volatility, liquidity activity, fund type, domestic market conditions and lagged macro changes. Technical inputs use completed sessions. Eligibility requires positive trading range, at least 18 non-flat trading days in 21, median daily turnover of at least ₹10 lakh in 21 sessions, complete inputs and daily volatility between 0.1% and 3.5%.
- At signal date t, the binary label asks whether the closing price rises more than 0.5% from t+1 to t+6. This hurdle approximates costs and is not the ledger's profit calculation. The last six sessions cannot be labelled. Each annual fit uses only outcomes completed before that year. The ten forecast years run from 2017 through 2026. The last fit uses 28,061 labelled examples through 30 December 2026 for future paper checks.
- Logistic regression, random forest, XGBoost and LightGBM use fixed settings. The equal-weight ensemble had mean annual ROC AUC 0.513, close to chance. Its mean Brier score was 0.254 versus 0.250 for the training base rate. Lower Brier scores are better. The low predictive strength matters even if a simulated portfolio performed well.
- At each week's final observed session, each classifier and their average can select the highest eligible score at or above 0.56. These scores are uncalibrated. Momentum chooses the best positive 63-session return above the 63-session average. Pullback picks the largest five-session fall exceeding or equalling 2% with normalized RSI at most 0.45.
- The selector ranks seven candidate accounts and idle cash over up to 60 prior session changes, subtracting half the maximum percentage drawdown from each return. The late-2021 candidate histories warm up the 2022 test. Accounts restart at ₹5,000. Selection is weekly and the earliest simulated fill is the following session. A change of ETF requires selling first and waiting at least another session to buy.
- The smaller-position variant targets estimated one-day volatility plus round-trip friction of at most ₹25 at entry. A ₹50 daily or ₹150 weekly loss triggers an exit request and a five-session pause. The exit may be delayed, losses can be larger, and trading costs can dominate smaller positions. The unrestricted selector only caps a new purchase at ₹5,000, including fees. Holdings can appreciate above that amount.
- Whole units only. No leverage or shorts. A flat session blocks entry or defers an exit. Test-end positions are liquidated. The model uses an illustrative [Dhan](https://dhan.co/pricing/) and [NSE](https://www.nseindia.com/static/invest/first-time-investor-sebi-turnover-fees-stt-other-levies) cost schedule with zero delivery brokerage, ₹14.75 per delivery sale, exchange fees, GST, stamp duty and applicable STT. No personal taxes, distributions outside quoted prices, hosting or subscriptions. Prices at the close may be unachievable. Order sizing assumes the simulated fill price is known. Historical calendar availability, missing dates, corporate actions, changes in fund premiums, fund survivorship and present-day stock selection can bias results. Previous experiments covered some of these dates. This is exploratory historical evidence.

## Forward trial

`bash weekly.sh` advances a private, time-bounded local journal for the original January–March 2027 experiment. It does not schedule itself. The original run starts in cash, with delayed passive benchmark entries. The script checks source, data and model fingerprints, rejects stale inputs and records a dated decision only after the weekly close. It uses exchange reports for actual session prices. Daily mechanical rules are replayed when the weekly check runs. Weekly choices are never backdated. An interrupted data feed may leave gaps. Do not reset the journal to improve results.

Only the public source, documentation and aggregate backtest results belong on GitHub. Keep data, model output and the forward journal local. These experiments provide no assurance of profitability.
