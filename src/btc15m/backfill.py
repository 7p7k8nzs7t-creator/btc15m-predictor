"""Historical research backfill on Kalshi KXBTC15M (public data only, read-only).

For each settled window this joins:
  * Kalshi market record: floor_strike (opening BRTI 60s average), expiration_value, result.
  * Kalshi 1-minute candlesticks: the Yes bid and ask at the end of each minute (executable quotes).
  * Binance 1-second klines (data-api.binance.vision): spot features before the decision time.

Decisions are taken at minute boundaries (close - 60s, 120s, 300s, 600s), so the quotes and the
spot features describe the same instant (no stale-price artifact). Remaining limits:
  * Binance BTCUSDT is a proxy for BRTI (a multi-exchange index that is not freely streamable);
    the report measures that proxy error against Kalshi's own published settlement values.
  * Candle quotes are the bid/ask at the minute's end, not a guaranteed fill; fills use the ask
    plus the Kalshi taker fee plus an assumed slippage, and size is ignored (top-of-book depth is
    normally thousands of contracts, but a live fill can still be worse).
  * No Coinbase flow/book features exist historically, so this is the spot-only feature set.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import kalshi
from .common import distance_z, normal_cdf
from .research import (
    StrategyConfig,
    chronological_market_split,
    decide,
    paired_brier_difference,
    probability_report,
    trading_report,
    walk_forward_folds,
)

BINANCE_REST = "https://data-api.binance.vision"

SPOT_FEATURES = [
    "ret_5s", "ret_15s", "ret_30s", "ret_60s", "rsi_10s_14", "trend_eff_60s",
    "taker_imb_15s", "taker_imb_60s", "vol_60s_bps", "distance_to_beat_bps", "distance_z", "seconds_to_close",
]
MARKET_FEATURES = ["logit_mid", "mkt_spread"]


def _binance_get(url: str, retries: int = 4) -> Any:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "btc15m-research/0.2"})
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (418, 429):
                time.sleep(3.0 * (attempt + 1))
            elif attempt == retries - 1:
                return None
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(0.5 * (attempt + 1))
    return None


def _quote_candle(candle: dict[str, Any]) -> list[float | None] | None:
    try:
        end = int(candle["end_period_ts"])
    except (KeyError, TypeError, ValueError):
        return None
    bid = kalshi.dollars(((candle.get("yes_bid") or {}).get("close_dollars")))
    ask = kalshi.dollars(((candle.get("yes_ask") or {}).get("close_dollars")))
    return [end, bid, ask]


def fetch_bundle(market: dict[str, Any]) -> dict[str, Any] | None:
    ticker = market["ticker"]
    open_ts, close_ts = kalshi.parse_iso(market.get("open_time")), kalshi.parse_iso(market.get("close_time"))
    strike, final = kalshi.strike(market), kalshi.dollars(market.get("expiration_value"))
    label, derived = kalshi.result_label(market), kalshi.rule_label(market)
    if None in (open_ts, close_ts, strike, final, label) or (derived is not None and derived != label):
        return None
    try:
        candles = kalshi.candlesticks(ticker, int(open_ts), int(close_ts))
    except Exception:
        return None
    quotes = [q for q in (_quote_candle(c) for c in candles) if q is not None]
    klines_raw = _binance_get(f"{BINANCE_REST}/api/v3/klines?symbol=BTCUSDT&interval=1s&startTime={int(open_ts - 70) * 1000}&limit=1000")
    if not klines_raw or not quotes:
        return None
    return {
        "ticker": ticker, "open": open_ts, "close": close_ts, "strike": strike, "final": final, "label": label,
        "quotes": quotes,
        "klines": [[int(k[0]) // 1000, float(k[4]), float(k[5]), float(k[9])] for k in klines_raw],  # t, close, volume, taker_buy_base
    }


def open_anchor(bundle: dict[str, Any]) -> float | None:
    window = [k[1] for k in bundle["klines"] if bundle["open"] - 60 <= k[0] < bundle["open"]]
    return float(np.mean(window)) if len(window) >= 55 else None


def features_at(bundle: dict[str, Any], decision_t: float) -> dict[str, float] | None:
    """Spot features using only data strictly before `decision_t`."""
    ks = [k for k in bundle["klines"] if k[0] < decision_t]
    if len(ks) < 65:
        return None
    t = np.array([k[0] for k in ks]); close = np.array([k[1] for k in ks]); vol = np.array([k[2] for k in ks]); buy = np.array([k[3] for k in ks])
    if decision_t - t[-1] > 3:
        return None

    def ret(sec: int) -> float:
        idx = np.searchsorted(t, t[-1] - sec)
        return math.log(close[-1] / close[idx]) * 1e4

    def imbalance(sec: int) -> float:
        m = t > t[-1] - sec
        total = vol[m].sum()
        return float((2 * buy[m].sum() - total) / total) if total > 0 else 0.0

    r = np.diff(np.log(close[t > t[-1] - 60]))
    vol60 = float(np.sqrt(np.sum(r * r)) * 1e4) if len(r) > 2 else 1.0
    path = np.abs(r).sum()
    eff = float(min(abs(r.sum()) / path, 1.0)) if path > 0 else 0.0
    bins: dict[int, float] = {}
    for ti, ci in zip(t, close):
        bins[int(ti // 10)] = ci
    last_bin = int(decision_t // 10) - 1
    seq = [bins.get(b) for b in range(last_bin - 14, last_bin + 1)]
    if any(v is None for v in seq):
        rsi = 50.0
    else:
        d = np.diff(seq); g, l = np.maximum(d, 0).sum() / 14, np.maximum(-d, 0).sum() / 14
        rsi = 100.0 if l == 0 and g > 0 else 50.0 if l == 0 else 100 - 100 / (1 + g / l)
    seconds_to_close = bundle["close"] - decision_t
    # Binance BTCUSDT trades ~17 bps above Kalshi's BRTI (USDT premium plus index construction), so
    # distance to the published strike would be biased by that offset. Anchor instead to Binance's own
    # 60-second mean before the open, which is the same quantity the strike measures on BRTI.
    anchor = open_anchor(bundle)
    if anchor is None:
        return None
    dist = math.log(close[-1] / anchor) * 1e4
    return {
        "ret_5s": ret(5), "ret_15s": ret(15), "ret_30s": ret(30), "ret_60s": ret(60), "rsi_10s_14": rsi,
        "trend_eff_60s": eff, "taker_imb_15s": imbalance(15), "taker_imb_60s": imbalance(60), "vol_60s_bps": vol60,
        "distance_to_beat_bps": dist, "distance_z": distance_z(dist, vol60, seconds_to_close), "seconds_to_close": seconds_to_close,
    }


def valid_quote(bid: float | None, ask: float | None) -> bool:
    return bid is not None and ask is not None and 0.0 < bid <= ask < 1.0 and (ask - bid) <= 0.5


def build_table(bundles: list[dict[str, Any]], horizon: float) -> pd.DataFrame:
    rows = []
    for b in bundles:
        decision_t = b["close"] - horizon
        quote = next((q for q in b["quotes"] if q[0] == int(decision_t)), None)
        if quote is None or not valid_quote(quote[1], quote[2]):
            continue
        features = features_at(b, decision_t)
        if features is None:
            continue
        bid, ask = quote[1], quote[2]
        mid = (bid + ask) / 2.0
        rows.append({
            "ticker": b["ticker"], "open": b["open"], "label": b["label"],
            "up_bid": bid, "up_ask": ask, "down_bid": 1.0 - ask, "down_ask": 1.0 - bid,
            "mkt_up_mid": mid, "mkt_spread": ask - bid, "logit_mid": math.log(min(max(mid, 0.005), 0.995) / (1 - min(max(mid, 0.005), 0.995))),
            "realized_vol_60s_bps": features["vol_60s_bps"], "trend_efficiency_60s": features["trend_eff_60s"], "mkt_quote_valid": 1.0,
            **features,
        })
    return pd.DataFrame(rows).sort_values("open").reset_index(drop=True)


def proxy_error_report(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    """How well do Binance 1s closes reproduce Kalshi's published BRTI 60s averages?"""
    levels, changes = [], []
    for b in bundles:
        close_win = [k[1] for k in b["klines"] if b["close"] - 60 <= k[0] < b["close"]]
        anchor = open_anchor(b)
        if anchor is not None and len(close_win) >= 55:
            now_avg = float(np.mean(close_win))
            levels.append(math.log(now_avg / b["final"]) * 1e4)
            # change over the window: Binance's move minus BRTI's move (what the model actually relies on)
            changes.append(math.log(now_avg / anchor) * 1e4 - math.log(b["final"] / b["strike"]) * 1e4)
    if not levels:
        return {"n": 0}
    lv, ch = np.array(levels), np.array(changes)
    return {
        "n": int(len(lv)),
        "level_offset_mean_bps": float(lv.mean()), "level_offset_std_bps": float(lv.std()),
        "level_offset_abs_p90_bps": float(np.percentile(np.abs(lv), 90)),
        "window_move_error_mean_bps": float(ch.mean()), "window_move_error_std_bps": float(ch.std()),
        "window_move_error_abs_p50_bps": float(np.percentile(np.abs(ch), 50)),
        "window_move_error_abs_p90_bps": float(np.percentile(np.abs(ch), 90)),
        "note": ("level_offset = Binance BTCUSDT 60s mean minus Kalshi's published BRTI 60s average at the close. "
                 "window_move_error = (Binance 60s-mean move from open to close) minus (BRTI's published move); this is the noise "
                 "left after anchoring to Binance's own open average."),
    }


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str], C: float) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    model.fit(train[features], train["label"])
    return np.clip(model.predict_proba(test[features])[:, 1], 0.001, 0.999)


def strategy_results(prob: np.ndarray, test: pd.DataFrame, args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    y = test["label"].to_numpy()
    for strategy in ("value", "fade"):
        for slippage in args.slippages:
            config = StrategyConfig(strategy=strategy, min_edge=args.min_edge, slippage_per_share=slippage,
                                    coinflip_band=args.coinflip_band, max_spread=args.max_spread,
                                    fade_stretch=args.fade_stretch, require_live_flags=False)
            decisions = [decide(float(p), row, config) for p, (_, row) in zip(prob, test.iterrows())]
            report = trading_report(decisions, y)
            out[f"{strategy}_slip{slippage:g}"] = {k: report[k] for k in (
                "opportunities", "trades", "skips", "skip_reasons", "win_rate", "mean_expected_edge", "mean_pnl_per_trade",
                "total_pnl_per_share", "max_drawdown_shares", "mean_pnl_ci95", "p_mean_pnl_le_0")}
    return out


def evaluate_horizon(bundles: list[dict[str, Any]], horizon: float, args: argparse.Namespace) -> dict[str, Any]:
    table = build_table(bundles, horizon)
    if len(table) < 200:
        return {"error": f"only {len(table)} usable windows"}
    order = table["ticker"].tolist()
    train_ids, test_ids = chronological_market_split(order, args.test_fraction, embargo_markets=1)
    train = table[table["ticker"].isin(set(train_ids))]
    test = table[table["ticker"].isin(set(test_ids))].reset_index(drop=True)
    spot_cols = SPOT_FEATURES
    both_cols = SPOT_FEATURES + MARKET_FEATURES
    p_spot = fit_predict(train, test, spot_cols, args.regularization)
    p_both = fit_predict(train, test, both_cols, args.regularization)
    y = test["label"].to_numpy()
    mid = np.clip(test["mkt_up_mid"].to_numpy(), 0.001, 0.999)
    z_base = np.clip(np.array([normal_cdf(z) for z in test["distance_z"]]), 0.001, 0.999)
    result: dict[str, Any] = {
        "usable_windows": len(table), "train_windows": len(train), "test_windows": len(test),
        "test_period_utc": [pd.to_datetime(test["open"].min(), unit="s", utc=True).isoformat(),
                            pd.to_datetime(test["open"].max() + 900, unit="s", utc=True).isoformat()],
        "up_rate_train": float(train["label"].mean()), "up_rate_test": float(y.mean()),
        "median_spread": float(test["mkt_spread"].median()),
        "market_mid": probability_report(y, mid),
        "spot_model": probability_report(y, p_spot),
        "spot_plus_market_model": probability_report(y, p_both),
        "distance_z_baseline": probability_report(y, z_base),
        "climatology": probability_report(y, np.full(len(y), float(train["label"].mean()))),
        "spot_minus_market_brier": paired_brier_difference(y, p_spot, mid),
        "spot_plus_market_minus_market_brier": paired_brier_difference(y, p_both, mid),
        "trading_spot_model": strategy_results(p_spot, test, args),
        "trading_spot_plus_market_model": strategy_results(p_both, test, args),
    }
    # Chronological thirds of the holdout (same fitted models, no refit)
    thirds = []
    for idx in np.array_split(np.arange(len(test)), 3):
        if len(idx) < 20:
            continue
        sub = test.iloc[idx]
        yy, mm = y[idx], mid[idx]
        thirds.append({
            "period": [pd.to_datetime(sub["open"].min(), unit="s", utc=True).isoformat(), pd.to_datetime(sub["open"].max(), unit="s", utc=True).isoformat()],
            "windows": len(idx), "market_brier": float(np.mean((mm - yy) ** 2)),
            "spot_brier": float(np.mean((p_spot[idx] - yy) ** 2)), "spot_plus_market_brier": float(np.mean((p_both[idx] - yy) ** 2)),
        })
    result["holdout_thirds"] = thirds
    # Expanding-window walk-forward
    folds = []
    for ftr, fte in walk_forward_folds(order, args.walk_forward_folds, max(300, len(order) // 3), 1):
        a, b = table[table["ticker"].isin(set(ftr))], table[table["ticker"].isin(set(fte))].reset_index(drop=True)
        if len(b) < 50:
            continue
        pb = fit_predict(a, b, both_cols, args.regularization)
        ps = fit_predict(a, b, spot_cols, args.regularization)
        yb, mb = b["label"].to_numpy(), np.clip(b["mkt_up_mid"].to_numpy(), 0.001, 0.999)
        trade = strategy_results(pb, b, args)[f"value_slip{args.slippages[-1]:g}"]
        folds.append({
            "period": [pd.to_datetime(b["open"].min(), unit="s", utc=True).isoformat(), pd.to_datetime(b["open"].max(), unit="s", utc=True).isoformat()],
            "windows": len(b), "market_brier": float(np.mean((mb - yb) ** 2)),
            "spot_brier": float(np.mean((ps - yb) ** 2)), "spot_plus_market_brier": float(np.mean((pb - yb) ** 2)),
            "value_trades": trade["trades"], "value_mean_pnl_per_trade": trade["mean_pnl_per_trade"],
        })
    result["walk_forward"] = folds
    return result


def edge_verdict(horizon_report: dict[str, Any], slippage: float) -> dict[str, Any]:
    """Conservative: any 'edge' must beat the market's own probability and clear costs with confidence."""
    if "error" in horizon_report:
        return {"passed": False, "reasons": [horizon_report["error"]]}
    reasons = []
    for name, key in (("spot", "spot_minus_market_brier"), ("spot+market", "spot_plus_market_minus_market_brier")):
        ci = horizon_report[key].get("ci95")
        if ci is None or ci[1] >= 0:
            reasons.append(f"{name} model Brier is not significantly better than the market mid")
    best = None
    for model_key in ("trading_spot_model", "trading_spot_plus_market_model"):
        for strat in ("value", "fade"):
            r = horizon_report[model_key][f"{strat}_slip{slippage:g}"]
            if r["mean_pnl_ci95"] and r["mean_pnl_ci95"][0] > 0 and (r["trades"] or 0) >= 100:
                best = (model_key, strat, r)
    if best is None:
        reasons.append("no strategy has net PnL/trade with a 95% interval above zero on at least 100 trades")
    folds = horizon_report.get("walk_forward", [])
    positive = [f for f in folds if (f.get("value_mean_pnl_per_trade") or 0) > 0]
    if len(folds) < 3 or len(positive) < math.ceil(0.67 * len(folds)):
        reasons.append("net value-strategy PnL is not positive in at least two-thirds of walk-forward folds")
    return {"passed": not reasons, "reasons": reasons}


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical Kalshi KXBTC15M research backfill and out-of-sample check.")
    parser.add_argument("--days", type=float, default=45.0)
    parser.add_argument("--horizons", type=float, nargs="*", default=[60.0, 120.0, 300.0, 600.0])
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--regularization", type=float, default=0.25)
    parser.add_argument("--min-edge", type=float, default=0.03)
    parser.add_argument("--slippages", type=float, nargs="*", default=[0.0, 0.01])
    parser.add_argument("--coinflip-band", type=float, default=0.05)
    parser.add_argument("--max-spread", type=float, default=0.05)
    parser.add_argument("--fade-stretch", type=float, default=0.15)
    parser.add_argument("--walk-forward-folds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cache", default="data/kalshi_backfill_cache.jsonl")
    parser.add_argument("--out", default="models/kalshi_backfill_report.json")
    args = parser.parse_args()

    min_open = time.time() - args.days * 86400.0
    print("Listing settled markets ...")
    markets = [m for m in kalshi.list_settled(min_open_ts=min_open) if kalshi.result_label(m) is not None]
    cache_path = Path(args.cache); cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            b = json.loads(line); cached[b["ticker"]] = b
    todo = [m for m in markets if m["ticker"] not in cached]
    print(f"{len(markets)} settled windows in range, {len(cached)} cached, fetching {len(todo)} ...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool, cache_path.open("a") as fh:
        for i, bundle in enumerate(pool.map(fetch_bundle, todo)):
            if bundle:
                cached[bundle["ticker"]] = bundle
                fh.write(json.dumps(bundle) + "\n")
            if (i + 1) % 250 == 0:
                print(f"  {i + 1}/{len(todo)}")
    bundles = sorted((cached[m["ticker"]] for m in markets if m["ticker"] in cached), key=lambda b: b["open"])
    report: dict[str, Any] = {
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "windows_in_range": len(markets), "windows_with_data": len(bundles),
        "period_utc": [pd.to_datetime(bundles[0]["open"], unit="s", utc=True).isoformat(), pd.to_datetime(bundles[-1]["close"], unit="s", utc=True).isoformat()] if bundles else None,
        "up_rate_all": float(np.mean([b["label"] for b in bundles])) if bundles else None,
        "settlement_proxy_error": proxy_error_report(bundles),
        "caveats": [
            "Binance BTCUSDT is a proxy for Kalshi's settlement index (CF Benchmarks BRTI); see settlement_proxy_error.",
            "Quotes are the Yes bid/ask at the end of each 1-minute candle; fills assume the ask + Kalshi taker fee + slippage, one-share sizing.",
            "Spot-only features; the live collector adds Coinbase flow/book features that have no public history.",
        ],
        "horizons": {},
        "verdicts": {},
    }
    for h in args.horizons:
        report["horizons"][str(int(h))] = evaluate_horizon(bundles, h, args)
        report["verdicts"][str(int(h))] = edge_verdict(report["horizons"][str(int(h))], args.slippages[-1])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))

    print(f"\n{len(bundles)} windows, {report['period_utc']}, up-rate {report['up_rate_all']:.3f}")
    print("settlement proxy error (bps):", {k: round(v, 2) for k, v in report["settlement_proxy_error"].items() if isinstance(v, float)})
    for h, r in report["horizons"].items():
        if "error" in r:
            print(h, r["error"]); continue
        d1, d2 = r["spot_minus_market_brier"], r["spot_plus_market_minus_market_brier"]
        v = r["trading_spot_plus_market_model"][f"value_slip{args.slippages[-1]:g}"]
        print(f"T-{h:>4}s test={r['test_windows']} brier mkt/spot/spot+mkt={r['market_mid']['brier']:.4f}/{r['spot_model']['brier']:.4f}/{r['spot_plus_market_model']['brier']:.4f} "
              f"spot-mkt={d1['mean']:+.4f}{[round(x, 4) for x in d1['ci95']]} both-mkt={d2['mean']:+.4f}{[round(x, 4) for x in d2['ci95']]} "
              f"| value(spot+mkt) trades={v['trades']} pnl/trade={v['mean_pnl_per_trade']} ci={v['mean_pnl_ci95']} | verdict={'PASS' if report['verdicts'][h]['passed'] else 'no'}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
