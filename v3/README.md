# Paper Lab V3 · NSE intraday test

[Interactive scorecard](research/report.html) · [All scenarios](research/test.csv) · [Validation](research/validation.csv) · [Data coverage](research/coverage.json)

**Keep the ₹5,000 in cash.** No AI version earned ₹100 on any of the 80 test days. The main rule found no trade worth its estimated costs. The active comparison made ₹238.26 before costs, paid an estimated ₹886.13 and lost ₹647.87. These are historical simulations. No broker is connected.

| Strategy | Trades | Final balance | Best day | Days gaining ₹100 or more |
|---|---:|---:|---:|---:|
| Cost filter | 0 | ₹5,000.00 | ₹0 | 0 |
| Active AI | 160 | ₹4,352.13 | ₹46.99 | 0 |
| Active AI, buys only | 159 | ₹3,789.46 | ₹60.18 | 0 |
| Follow recent moves | 160 | ₹4,327.87 | ₹111.37 | 1 |
| Bet on reversals | 160 | ₹4,107.11 | ₹62.39 | 0 |

Each row starts with an independent virtual ₹5,000. The base case assumes a price penalty of 0.05% on each side plus charges. At 0.15% per side the active AI finished at ₹4,060.92. The two active AI checks were added after seeing that the main rule took no trades. They show the effects of trading more often and of preventing short sales. They provide exploratory evidence only.

## Reproduce in a fresh directory

Use 64-bit Python 3.12 with OpenMP support. From the directory containing this file, run the following in a fresh virtual environment. The private research archive includes the data snapshot for offline reproduction once dependencies are installed. GitHub contains the source and aggregate results. Public history may change or become unavailable. Use data you are permitted to access and respect rate limits.

```sh
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python sources.py
python market.py
python train.py
python report.py
python -m unittest -v
```

Open `research/report.html` to switch price assumptions. For a quick check of the archive, skip the downloads and training and run the tests. The data-dependent tests require a matching snapshot. One checks a separate 30 December dry run with cached prices and skips if that cache is absent. A changed vendor history can fail the reference comparisons. The dry run is excluded from training, reported test results and the subsequent trial.

## What the bot does

1. **Before trading.** Use ordinary NSE equities in the 31 December 2025 file, ranked by median daily turnover over the available 18–31 December weekdays with at least eight observations. Freeze the leading 500 before the study begins. Each day use the last five completed sessions to shortlist up to 12 shares. Rank by median turnover (55%) and median percentage range (45%). Require ₹50–₹2,450 previous close, ₹30 crore median turnover and 0.6%–12% median range.
2. **During the session.** Look at completed five-minute candles at 09:45, 10:30, 11:15, 12:00, 12:45, 13:30 and 14:15 IST. Require a complete history so far, five peers, active prices and volume. Ignore opening gaps beyond 12%. The 22 inputs cover five-, 15- and 30-minute moves, volatility, activity, relative strength, time of day and price versus an approximate volume-weighted average.
3. **Choose or skip.** Fit separate forecasts for buying and short selling. The main rule requires the estimated 30-minute return after a possible stop to exceed estimated costs by at least 0.03 percentage points. Pick the largest remaining margin. The active variant accepts positive forecasts before costs and still ranks by the estimated margin after costs. Baselines use the last 15-minute move in the same or opposite direction. Short sales use only a historical proxy for eligibility. No options or futures are traded.
4. **Simulate an order.** Wait a full five-minute candle after deciding, then use the following opening price. Cancel on a missing opening price or a move beyond 0.4% from the signal. Size in whole shares, with exposure capped at the smaller of current cash and ₹5,000. Use no borrowed funds. Place the simulated stop 1.5 times the median five-minute range over the last half hour away, bounded to 0.4%–1.2%. Exit at the stop, at a worse opening price after a gap, or after 30 minutes. The latest scheduled exit is 14:50. Break off if the exit path cannot be priced.
5. **Limit risk.** Allow one open position at a time and at most two fills per day. Budget up to ₹25 per trade including estimated charges, subject to a ₹50 daily loss budget. Gaps, illiquidity and other execution problems can cause larger losses. Real stop prices and same-day exits are never guaranteed.

## Evidence and limits

- [NSE daily files](https://www.nseindia.com/all-reports) supply the initial list, daily prices and turnover. A historical NSE futures contract list flags possible cash-equity short sales. A broker would have to confirm actual current availability and restrictions. The active case relied on 142 simulated short sales. The buy-only result is reported separately.
- [Groww](https://groww.in/) supplies the reference ETF calendar and five-minute candles. The study covers 243 Monday–Friday sessions from 1 January to 29 December 2026, 231 shortlisted stocks and 217,526 five-minute bars. Weekend special sessions are excluded. One stock-day was entirely missing. Partial series, adjustments, symbol changes and stale or incorrect quotes can distort outcomes. All 160 base active trades had reference entry and exit prices inside NSE daily ranges allowing ₹0.02 rounding. This check cannot confirm timing, spread, liquidity or actual fills.
- Train on January–June 2026 and compare Ridge, LightGBM and their average in July–August. Each trading date receives equal total model weight. Targets are gross returns after simulated stops, clipped for fitting. Missing labels are excluded. Rank by validation net profit less half the maximum drawdown expressed on ₹5,000. All three tied at zero across 44 sessions, so Ridge was first by list order. There was no evidence it beat the others.
- Refit through August, then simulate 1 September–29 December 2026. There were 6,693 overlapping stock observations at 560 decision times. Ridge's ranking accuracy measured by ROC AUC was about 0.514 in each direction, close to chance. Its largest expected gain was about 0.103% before costs. Previous work also examined this period. The practical test is how the frozen rules perform on new data.
- Illustrative [brokerage](https://dhan.co/pricing/) is 0.03% capped at ₹20 per side. The model adds exchange and regulatory charges of 0.00317%, 18% GST on these charges and brokerage, 0.003% stamp duty on buys and 0.025% STT on sales with simplified rounding. Actual bills vary. The two price penalties approximate spread and slippage. No personal income tax, data subscription, hosting or account fees are included. Tick sizes, queues, short delivery, circuits and market impact are imperfectly represented or absent.

## Paper monitoring

The dedicated weekly check runs `bash weekly.sh` from this directory. It reads the parent ETF experiment's calendar and replays each new completed weekday session using fixed weights fitted through 29 December. It records the actual replay time. It keeps separate virtual accounts for the cost filter and active comparison. These are simulations run after the market closes. The private trial starts after 30 December 2026 and ends on 26 March 2027. Its journal and scheduled task are outside this public project. A download by itself does not start a schedule. Training inside the original trial directory is blocked to protect the frozen model.

`python observe.py` is an optional one-session paper monitor. Start it on an NSE trading morning before 09:45 IST with a trained model. It logs decisions locally before the simulated entry and reconstructs outcomes from completed candles. Each observed session is separate from the weekly experiment. This path was tested with a simulated clock and outside trading hours. Market-hours quote freshness remains unverified. No service runs continuously. There are no broker credentials, order APIs or real-money modes.

Keep `data/`, `out/` and `paper/` private. They contain cached inputs, fitted models, trade details or local records. Public results aggregate historical simulations.
