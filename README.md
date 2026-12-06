# BTC 15-minute predictor — Kalshi

A local, research-first, **read-only** project for Kalshi's **KXBTC15M** ("BTC price up in next 15 mins?") markets. It records Binance and Coinbase spot flow and Kalshi's order book, fits a probability model on resolved windows, evaluates value and fade setups on chronological holdouts after Kalshi's taker fee and slippage, and shows a live signal dashboard.

It uses only Kalshi's public market-data endpoints. **No Kalshi API key is needed or read**, and the project contains no order, portfolio or signing code, so it cannot place orders. (Kalshi's WebSocket feed would need a key; this project polls REST instead.)

This does not promise profitable or reliable predictions. The model is not "accurate" until it beats the market's own price out of sample after costs; see **Status**.

> The earlier Polymarket version of this project is archived in `legacy_polymarket/` (code, data and its backfill report). It is not used by anything here.

## Status (read this first)

**No evidence of a tradable edge, so use this for research only.** On 4,221 resolved KXBTC15M windows (2026-10-22 to 2026-12-06) with real historical Yes bid/ask, a chronological split (fit on the earliest ~70%, test on the latest ~30%, about two weeks, one-window embargo), the Kalshi market's own mid-price is a better probability than either model at every decision horizon from 60 s to 600 s before close. The spot-only model is significantly *worse* than the market (paired bootstrap CI above zero), and the spot-plus-market model is no better than the market alone. After Kalshi's taker fee and slippage, no value or fade strategy has net PnL per trade distinguishable from zero (every 95% interval contains zero), and net value-strategy PnL is positive in at most one walk-forward fold out of four at every horizon. The conservative verdict in `models/kalshi_backfill_report.json` is **not passed** at all four horizons.

What is *not* yet tested: the live collector's richer features (Coinbase trade flow and book depth, Kalshi book imbalance) have no public history, so they need weeks of live-collected data before `btc15m-backtest` can speak to them (it needs 100+ training and 100+ held-out windows, about 335 labeled windows at its default 70/30 split; at 96 windows a day that is roughly 3.5 days of continuous collection just to clear the minimum, and more for a trustworthy result). Until a verdict passes on live data, the dashboard stays at **DATA CAPTURE ONLY / MODEL NOT VALIDATED**. Nothing here is a promise of profit.

## The contract (verified 2026-12-06 against the live API)

KXBTC15M resolves **Yes ("Up") if the simple average of the sixty seconds of CF Benchmarks' BRTI before the close is at least the simple average of the sixty seconds of BRTI before the open**; a tie resolves Yes. Kalshi publishes `floor_strike` (the opening average), and after settlement `expiration_value` and `result`. Winning contracts pay $1, losing contracts $0. Other facts the code relies on:

- Settlement is BRTI, a multi-exchange index that is not freely streamable. Binance and Coinbase prices are **proxies**. Measured against Kalshi's own published values over 2026-12-03..05: Coinbase BTC-USD sits within about 1 bp of BRTI, while Binance BTCUSDT reads roughly **17 bps higher** (larger than a typical 15-minute move), though its window-to-window moves track BRTI to ~1.7 bps. So the live collector prefers Coinbase, and the Binance fallback subtracts a running Binance-minus-Coinbase offset; the backfill anchors Binance to its own 60-second average at the open.
- Taker fee: `ceil_to_cent(0.07 × contracts × P × (1 − P))`, so $1.75 per 100 contracts at 50¢ and $0.63 at 10¢/90¢ (KXBTC15M reports `fee_type: quadratic`, `fee_multiplier: 1`). Resting maker orders and size effects are not modeled. Kalshi says its live fee schedule is authoritative: https://kalshi.com/fee-schedule
- Prices are in dollars; the book returns **bids only** for Yes and No. Yes ask = 1 − best No bid, No ask = 1 − best Yes bid (`kalshi.quotes_from_orderbook`).
- Public endpoints used: `/markets`, `/markets/{ticker}`, `/markets/{ticker}/orderbook`, `/series/KXBTC15M/markets/{ticker}/candlesticks` (1-minute Yes bid/ask history). API base: `https://api.elections.kalshi.com/trade-api/v2` (override with `KALSHI_API_BASE`). Responses can be cached a few seconds server-side.
- The collector refuses to record a market whose rules text is not this BRTI 60-second-average contract.

## Setup

Python 3.10+ is required.

```bash
cd "/Users/masonclark/Documents/Codex/2026-12-04/k/outputs/btc15m-predictor"
source .venv/bin/activate        # already created; or: python3.12 -m venv .venv && pip install -e '.[test]'
```

## Record live windows

```bash
btc15m-collect --continuous >> logs/collector.log 2>&1      # rotate through windows, label each once Kalshi settles it
btc15m-collect --market-ticker KXBTC15M-26DEC051915-15       # or one specific window
```

Samples are written every five seconds to `data/btc15m_kalshi.sqlite3` (override with `BTC15M_DB`). Each sample combines Binance `aggTrade`/`bookTicker` (via `data-stream.binance.vision`; `stream.binance.com` returns HTTP 451 from restricted regions), Coinbase `matches`, `level2_batch` (plain `level2` now requires auth) and `heartbeat`, and Kalshi's order book. Features: 5–60 s returns, 10 s RSI, taker imbalance on both venues, Coinbase top-10 depth imbalance, cross-venue return difference, trend efficiency, realized volatility, distance to the strike, time remaining, Kalshi Yes mid/spread/5-level book imbalance/15 s mid change, and a quote-validity flag. A detected Coinbase trade-ID gap or stale feed is recorded and makes the sample ineligible for candidates.

## Label, backtest, evidence

```bash
btc15m-label --pending                                   # or --market-ticker <ticker>; --continuous also labels automatically
btc15m-backtest --strategy value --decision-seconds 60   # live-collected data (real executable bid/ask, both venues' flow)
btc15m-backfill --days 45                                # public history: 1-minute Kalshi bid/ask + Binance 1s klines
python -m pytest -q tests
```

Labels come from Kalshi's `result`, cross-checked against `expiration_value >= floor_strike`; a window is refused if they disagree or if the strike captured live differs from the published one.

**`btc15m-backtest`** is the authoritative test. It needs live-collected, labeled windows (feature version 3). It uses a window-grouped chronological split with a one-window embargo, so no window or adjacent snapshot straddles train and test. Each training window carries total weight 1 so 5-second snapshots of one window are not treated as independent samples. One decision snapshot per held-out window is used, within 7.5 s of the horizon, otherwise the window is excluded. It reports Brier, log loss, accuracy and calibration bins for the model, the Kalshi mid, a distance-z baseline and climatology; a paired bootstrap of model-minus-market Brier; net PnL per share after the Kalshi taker fee and slippage with a bootstrap interval, drawdown, trade and skip counts and a skip-reason breakdown; chronological thirds; other horizons; and expanding-window walk-forward folds. `verdict.passed` requires 100+ training and 100+ held-out windows, 30+ trades, a better Brier than the market mid, mean PnL > 0 at 95% bootstrap confidence, and positive PnL in at least two-thirds of walk-forward folds. The dashboard only enables candidates when that verdict passed under exactly its current settings. Passing is necessary, not sufficient: it would still be one venue and one regime.

**`btc15m-backfill`** is a larger and faster test on ~45 days of public history using real historical Yes bid/ask (end of each 1-minute candle) at the same instant as the spot features, so there is no stale-price artifact. It fits two models per horizon: **spot-only**, and **spot + market** (adds the Kalshi mid and spread). The second is the real test of whether spot information adds anything beyond what the market already prices in. It reports value and fade strategies at 0 and 1¢ slippage, thirds of the holdout and walk-forward folds, and the Binance-versus-BRTI proxy error. Its limits: spot-only features (no Coinbase flow history), quotes at minute boundaries only, one-share sizing.

### Evidence so far (`btc15m-backfill --days 45`, run 2026-12-06; 4,221 windows; up-rate 47.1%)

Brier score on the held-out windows (lower is better; always-50% scores 0.25). "Spot" is Binance-only features; "spot + mkt" adds the Kalshi mid and spread. Difference columns are model minus market with a paired-bootstrap 95% interval (negative would mean the model beats the market).

| Decision time | Test windows | Market mid | Spot model | Spot + mkt | Spot − market (95% CI) | Spot+mkt − market (95% CI) |
|---|---|---|---|---|---|---|
| T−60 s | 704 | 0.0586 | 0.0630 | 0.0604 | +0.0043 (+0.0003, +0.0085) | +0.0018 (−0.0003, +0.0040) |
| T−120 s | 1,143 | 0.0738 | 0.0772 | 0.0748 | +0.0033 (+0.0003, +0.0066) | +0.0010 (−0.0009, +0.0030) |
| T−300 s | 1,266 | 0.1295 | 0.1328 | 0.1317 | +0.0033 (+0.0001, +0.0066) | +0.0021 (−0.0003, +0.0047) |
| T−600 s | 1,266 | 0.1990 | 0.2043 | 0.2034 | +0.0053 (+0.0016, +0.0092) | +0.0044 (+0.0012, +0.0074) |

Net PnL per trade (one contract held to settlement, buying at the displayed ask, Kalshi taker fee, 1¢ slippage, minimum edge 3¢, skip within 5 points of 50%, max spread 5¢):

| Decision time | Strategy (spot + mkt model) | Trades / windows | PnL per trade (95% CI) |
|---|---|---|---|
| T−60 s | value | 66 / 704 | −0.084 (−0.184, +0.019) |
| T−120 s | value | 86 / 1,143 | −0.042 (−0.132, +0.052) |
| T−300 s | value | 230 / 1,266 | −0.030 (−0.087, +0.029) |
| T−600 s | value | 192 / 1,266 | −0.001 (−0.070, +0.061) |
| T−300 s | fade stretched odds | 62 / 1,266 | +0.047 (−0.066, +0.159) |

The fade rows are small samples with intervals spanning zero; the best-looking cell out of many tested is expected to look good by chance. The full table (spot-only model, both slippage levels, drawdowns, skip reasons, thirds and walk-forward folds) is in `models/kalshi_backfill_report.json`. Calibration is decent (ECE about 0.02–0.04 at all horizons) but the market's is as good. Skips are mostly "edge below minimum" (72–89% of windows depending on horizon), then coinflip.

**Settlement proxy.** Over the same history, Binance BTCUSDT's 60-second mean is on average 13.4 bps above Kalshi's published BRTI average at the close (std 3.5 bps; the level moves with the USDT premium), but its move from the open average to the close average matches BRTI's with only ~0.9 bps standard deviation. That is why the backfill measures distance to the strike relative to Binance's own opening average. In the live collector, Coinbase sat +0.8 bps from BRTI on the first full live window and is the preferred proxy.

**Other caveats.** At T−60 s only about 56% of windows have a valid two-sided quote below $1.00, which is a selection effect. Quotes are the end-of-minute bid/ask from Kalshi's candlesticks, not guaranteed fills. The test set is two weeks of one market regime. These 4,221 windows are not independent of everything else the market did (vol regimes cluster), so intervals are somewhat optimistic.

### Search for an edge with richer features (`python -m btc15m.explore`, run 2026-12-06)

A pre-registered attempt to find anything that beats the Kalshi mid: 6 candidate models (regularized logistic regression with spot + market features, extended features, a market-momentum-only model, and two gradient-boosted trees), 3 horizons (T−120/300/600 s), 3 minimum-edge thresholds. Windows are split train 55% | validation 15% | holdout 30% in time order with embargoes; every choice (model, threshold) is made on validation only, and the holdout is scored once per horizon. Extended features: 120/300 s returns, 300 s volatility and range, maximum excursion above/below the opening average, time of day, and the Kalshi mid's 1- and 3-minute change.

- **Validation:** all six models were *worse* than the market mid at all three horizons (Brier +0.0002 to +0.0080 vs the market). Gradient boosting was the worst (overfits).
- **Holdout (single look):** the selected model was again no better than the market (T−120 s: +0.0022, 98.3% CI −0.0005 to +0.0050; T−300 s: +0.0014; T−600 s: 0.0000). The only strategy with enough trades to judge lost money (T−120 s value: −0.079 per trade, 95% CI −0.153 to −0.002, 129 trades).
- **Reading:** with these public inputs, the Kalshi 15-minute BTC price already incorporates the information in spot momentum, volatility, order-flow imbalance (Binance), and its own recent price changes. No evidence of an exploitable edge, and the lack of one is the base case to assume for this contract.
- **Not tested:** Coinbase flow/book depth and Kalshi order-book imbalance (no history; collecting live), maker-side (resting) orders that avoid the taker fee (needs queue-position data), and sub-minute decision times.

## Live dashboard

```bash
./start.sh --open      # starts the collector (under caffeinate) and the dashboard if they are not already running, then opens it
./stop.sh              # stops both; collected data is kept
```

Or run just the page with `streamlit run app.py`, then open <http://localhost:8501>. It refreshes every five seconds, follows Kalshi's open window by itself (or replays any captured window from the sidebar), and opens the database read-only, so it cannot change your data. It has three tabs:

- **Live window.** Kalshi's Yes price (with its bid-ask band) next to the model probability, and the BTC settlement proxy against the strike, with hover tooltips and a table view of the data. A headline says what the page is doing. Before a validated model exists it shows only a zero-drift baseline and marks the page **DATA CAPTURE ONLY**; a saved model that has not passed the held-out verdict under the dashboard's exact strategy, fee, slippage and filter settings is marked **MODEL NOT VALIDATED**. Below that sits the abstention checklist (every gate with its current value and threshold, so all blockers show at once), how often each gate blocked samples in this window, and the Yes/No quotes.
- **Collector & data.** Whether the collector is writing (newest-sample age), samples and windows stored, labels pending, sampling coverage and the longest gap in the current window, Coinbase freshness and feed gaps, a progress bar toward the roughly 335 labeled windows a live-data verdict needs, and a table of recent windows with their results.
- **Evidence.** The saved 45-day history and pre-registered search: Brier scores against the Kalshi mid, intervals for the model-minus-market difference and for net PnL per trade, and the verdict by horizon. It says plainly that no edge has been found.

A candidate (UP or DOWN) can appear only when all of these hold: the saved backtest verdict passed under the current settings, the sample and Kalshi quote are under 10 s old, the Coinbase feed was fresh when the sample was taken and has no trade-ID gap, the market rules text is the expected BRTI 60-second contract, every skip gate clears, and the time to close is within 10 s of the tested horizon. Otherwise it abstains and says why. The optional sizing figure is quarter Kelly capped by a small bankroll fraction. It never submits orders and uses no Kalshi credentials.

## Limitations

- Spot is a proxy for BRTI (see the contract section); live and historical results include proxy noise of a few bps.
- A few weeks of one market regime do not establish skill. Re-run the backtest as live windows accumulate, and do not tune thresholds on a holdout and then quote that same holdout as fresh evidence.
- Fees use Kalshi's published standard formula; actual fees can differ if Kalshi changes the schedule or applies a different multiplier.
- Slippage defaults to $0.01 per share; top-of-book depth is usually in the thousands of contracts, but large orders walk the book (`kalshi.average_fill_price`).
- The interface is intentionally read-only. A probability estimate can be wrong and a binary contract can lose its entire cost.
