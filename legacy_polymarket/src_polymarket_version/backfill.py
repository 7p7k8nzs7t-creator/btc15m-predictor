"""Historical research backfill (public data only, read-only).

For each past 15m window this joins:
  * Polymarket Gamma: published Price to Beat (opening Chainlink 60s TWAP), final TWAP, outcome.
  * Binance 1-second klines (data-api.binance.vision): spot features at the decision time.
  * Polymarket CLOB prices-history: the market's own probability just before the decision time.

Limits you must keep in mind (also written into the report):
  * Spot is Binance BTCUSDT, not the Chainlink TWAP that settles the market, so distance-to-beat has basis noise.
  * prices-history gives no bid/ask, so executable prices are NOT observed. PnL here assumes
    ask = market price + an assumed half-spread, and is indicative only; the live collector is the
    source of truth for executable-price results.
  * No Coinbase flow or book features (not available historically from public endpoints).
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import (
    cost_per_share,
    distance_z,
    gamma_final_price,
    gamma_price_to_beat,
    normal_cdf,
    parse_jsonish,
    realized_profit_per_share,
)
from .label import metadata_label, outcome_price_label
from .research import (
    chronological_market_split,
    paired_brier_difference,
    probability_report,
    walk_forward_folds,
)

BINANCE_REST = "https://data-api.binance.vision"
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

BACKFILL_FEATURES = [
    "ret_5s", "ret_15s", "ret_30s", "ret_60s", "rsi_10s_14", "trend_eff_60s",
    "taker_imb_15s", "taker_imb_60s", "vol_60s_bps", "distance_to_beat_bps", "distance_z", "seconds_to_close",
]


def _get(url: str, retries: int = 3) -> Any:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "btc15m-research/0.1"})
            with urllib.request.urlopen(req, timeout=15) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(0.5 * (attempt + 1))
    return None


def fetch_window(start: int) -> dict[str, Any] | None:
    event = _get(f"{GAMMA}/events/slug/btc-updown-15m-{start}")
    if not event:
        return None
    beat, final = gamma_price_to_beat(event), gamma_final_price(event)
    label = outcome_price_label(event)
    rule = metadata_label(event)
    if beat is None or label is None or (rule is not None and rule != label):
        return None
    market = (event.get("markets") or [{}])[0]
    tokens = parse_jsonish(market.get("clobTokenIds"), []) or []
    outcomes = [str(o).lower() for o in (parse_jsonish(market.get("outcomes"), []) or [])]
    if "up" not in outcomes or len(tokens) < 2:
        return None
    up_token = tokens[outcomes.index("up")]
    history = _get(f"{CLOB}/prices-history?market={up_token}&startTs={start - 60}&endTs={start + 900}&fidelity=1")
    points = [(float(h["t"]), float(h["p"])) for h in (history or {}).get("history", [])]
    klines = []
    for lo in (start - 70, start + 430):
        chunk = _get(f"{BINANCE_REST}/api/v3/klines?symbol=BTCUSDT&interval=1s&startTime={lo * 1000}&endTime={(lo + 500) * 1000}&limit=1000")
        if chunk is None:
            return None
        klines.extend(chunk)
    return {"start": start, "beat": beat, "final": final, "label": label, "price_history": points,
            "klines": [[int(k[0]) // 1000, float(k[4]), float(k[5]), float(k[9])] for k in klines]}  # t, close, volume, taker_buy_base


def features_at(bundle: dict[str, Any], seconds_to_close: float) -> dict[str, float] | None:
    """Features using only data at or before decision time T = end - seconds_to_close."""
    end = bundle["start"] + 900
    decision_t = end - seconds_to_close
    ks = [k for k in bundle["klines"] if k[0] < decision_t]  # the bar for second t closes at t+1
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
    # RSI over 14 completed 10s bins
    bins = {}
    for ti, ci in zip(t, close):
        bins[int(ti // 10)] = ci
    last_bin = int(decision_t // 10) - 1
    seq = [bins.get(b) for b in range(last_bin - 14, last_bin + 1)]
    if any(v is None for v in seq):
        rsi = 50.0
    else:
        d = np.diff(seq); g, l = np.maximum(d, 0).sum() / 14, np.maximum(-d, 0).sum() / 14
        rsi = 100.0 if l == 0 and g > 0 else 50.0 if l == 0 else 100 - 100 / (1 + g / l)
    dist = math.log(close[-1] / bundle["beat"]) * 1e4
    return {
        "ret_5s": ret(5), "ret_15s": ret(15), "ret_30s": ret(30), "ret_60s": ret(60), "rsi_10s_14": rsi,
        "trend_eff_60s": eff, "taker_imb_15s": imbalance(15), "taker_imb_60s": imbalance(60), "vol_60s_bps": vol60,
        "distance_to_beat_bps": dist, "distance_z": distance_z(dist, vol60, seconds_to_close), "seconds_to_close": seconds_to_close,
    }


def market_point_at(bundle: dict[str, Any], seconds_to_close: float, max_age: float = 150.0) -> tuple[float, float] | None:
    decision_t = bundle["start"] + 900 - seconds_to_close
    prior = [(t, p) for t, p in bundle["price_history"] if t <= decision_t]
    if not prior or decision_t - prior[-1][0] > max_age:
        return None
    return prior[-1]


def build_table(bundles: list[dict[str, Any]], seconds_to_close: float, aligned: bool = False) -> pd.DataFrame:
    """aligned=False: features at the decision time, market price up to ~1 minute older (STALE; flatters the model).
    aligned=True: features computed at the market price's own timestamp, so both see the same moment."""
    rows = []
    for b in bundles:
        point = market_point_at(b, seconds_to_close)
        if point is None:
            continue
        t_price, p = point
        f = features_at(b, (b["start"] + 900 - t_price) if aligned else seconds_to_close)
        if f is None:
            continue
        rows.append({"start": b["start"], "label": b["label"], "market_p": p, "price_age_s": (b["start"] + 900 - seconds_to_close) - t_price, **f})
    return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


def simulate(prob: np.ndarray, market: np.ndarray, y: np.ndarray, half_spread: float, min_edge: float, slippage: float, coinflip_band: float) -> dict[str, Any]:
    pnl, skips = [], 0
    for p, m, label in zip(prob, market, y):
        if abs(p - 0.5) < coinflip_band:
            skips += 1; continue
        best = None
        for side, pr, ask in (("UP", p, m + half_spread), ("DOWN", 1 - p, (1 - m) + half_spread)):
            if not 0 < ask < 1:
                continue
            c = cost_per_share(ask, slippage_per_share=slippage)
            edge = pr - ask - c
            if best is None or edge > best[0]:
                best = (edge, side, ask, c)
        if best is None or best[0] < min_edge:
            skips += 1; continue
        won = (best[1] == "UP") == (label == 1)
        pnl.append(realized_profit_per_share(won, best[2], best[3]))
    arr = np.array(pnl)
    out: dict[str, Any] = {"trades": len(pnl), "skips": skips, "mean_pnl_per_trade": float(arr.mean()) if len(arr) else None,
                           "total_pnl_per_share": float(arr.sum()) if len(arr) else 0.0, "win_rate": None, "mean_pnl_ci95": None}
    if len(arr) >= 2:
        boots = np.random.default_rng(3).choice(arr, size=(2000, len(arr))).mean(axis=1)
        out["mean_pnl_ci95"] = [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]
        out["p_mean_pnl_le_0"] = float(np.mean(boots <= 0))
    return out


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, C: float, features: list[str]) -> np.ndarray:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    model.fit(train[features], train["label"])
    return np.clip(model.predict_proba(test[features])[:, 1], 0.001, 0.999)


def evaluate_horizon(bundles: list[dict[str, Any]], horizon: float, args: argparse.Namespace, aligned: bool = False) -> dict[str, Any]:
    table = build_table(bundles, horizon, aligned)
    if len(table) < 60:
        return {"error": f"only {len(table)} usable windows"}
    ordered = [str(s) for s in table["start"]]
    train_ids, test_ids = chronological_market_split(ordered, args.test_fraction, embargo_markets=1)
    train = table[table["start"].astype(str).isin(set(train_ids))]
    test = table[table["start"].astype(str).isin(set(test_ids))]
    prob = fit_predict(train, test, args.regularization, BACKFILL_FEATURES)
    y = test["label"].to_numpy(); m = np.clip(test["market_p"].to_numpy(), 0.001, 0.999)
    baseline = np.clip(np.array([normal_cdf(z) for z in test["distance_z"]]), 0.001, 0.999)
    result: dict[str, Any] = {
        "features_aligned_to_market_price_time": aligned, "median_market_price_age_s": float(table["price_age_s"].median()),
        "usable_windows": len(table), "train_windows": len(train), "test_windows": len(test),
        "test_period_utc": [pd.to_datetime(test["start"].min(), unit="s", utc=True).isoformat(), pd.to_datetime(test["start"].max() + 900, unit="s", utc=True).isoformat()],
        "up_rate_train": float(train["label"].mean()), "up_rate_test": float(y.mean()),
        "model": probability_report(y, prob), "market_price": probability_report(y, m),
        "distance_z_baseline": probability_report(y, baseline),
        "climatology": probability_report(y, np.full(len(y), train["label"].mean())),
        "model_minus_market_brier": paired_brier_difference(y, prob, m),
        "model_minus_baseline_brier": paired_brier_difference(y, prob, baseline),
        "indicative_pnl_by_half_spread": {},
    }
    for hs in args.half_spreads:
        result["indicative_pnl_by_half_spread"][str(hs)] = simulate(prob, m, y, hs, args.min_edge, args.slippage, args.coinflip_band)
    # walk-forward
    folds = []
    for ftr, fte in walk_forward_folds(ordered, args.walk_forward_folds, max(60, len(ordered) // 3), 1):
        a = table[table["start"].astype(str).isin(set(ftr))]; b = table[table["start"].astype(str).isin(set(fte))]
        if len(b) < 10: continue
        pb = fit_predict(a, b, args.regularization, BACKFILL_FEATURES)
        yb = b["label"].to_numpy(); mb = np.clip(b["market_p"].to_numpy(), 0.001, 0.999)
        folds.append({"windows": len(b), "model_brier": float(np.mean((pb - yb) ** 2)), "market_brier": float(np.mean((mb - yb) ** 2)),
                      "pnl_hs0.01": simulate(pb, mb, yb, 0.01, args.min_edge, args.slippage, args.coinflip_band)["mean_pnl_per_trade"]})
    result["walk_forward"] = folds
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical, public-data research backfill and out-of-sample check.")
    parser.add_argument("--days", type=float, default=12.0)
    parser.add_argument("--horizons", type=float, nargs="*", default=[60.0, 120.0, 300.0])
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--regularization", type=float, default=0.25)
    parser.add_argument("--min-edge", type=float, default=0.03)
    parser.add_argument("--slippage", type=float, default=0.01)
    parser.add_argument("--coinflip-band", type=float, default=0.05)
    parser.add_argument("--half-spreads", type=float, nargs="*", default=[0.005, 0.01, 0.02])
    parser.add_argument("--walk-forward-folds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cache", default="data/backfill_cache.jsonl")
    parser.add_argument("--out", default="models/backfill_report.json")
    args = parser.parse_args()

    now = int(time.time()) // 900 * 900 - 1800  # skip windows that may not be settled yet
    starts = [now - 900 * i for i in range(int(args.days * 96))]
    cache_path = Path(args.cache); cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[int, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            b = json.loads(line); cached[b["start"]] = b
    todo = [s for s in starts if s not in cached]
    print(f"{len(cached)} cached, fetching {len(todo)} windows ...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool, cache_path.open("a") as fh:
        for i, bundle in enumerate(pool.map(fetch_window, todo)):
            if bundle:
                cached[bundle["start"]] = bundle
                fh.write(json.dumps(bundle) + "\n")
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)}")
    bundles = sorted((cached[s] for s in starts if s in cached), key=lambda b: b["start"])
    report: dict[str, Any] = {
        "windows_requested": len(starts), "windows_resolved_with_labels": len(bundles),
        "caveats": [
            "Binance BTCUSDT spot is a proxy for the Chainlink 60s TWAP that settles the market.",
            "prices-history has no bid/ask; PnL assumes ask = market price + assumed half-spread and is indicative only.",
            "Only windows with an observed market price within 150s before the decision time are used (selection effect).",
            "horizons_stale_market_price compares fresh spot features with a market price a median ~45s old; that flatters the model and must not be read as an edge. horizons_aligned is the fair comparison.",
        ],
        "horizons_stale_market_price": {},
        "horizons_aligned": {},
    }
    for h in args.horizons:
        report["horizons_stale_market_price"][str(int(h))] = evaluate_horizon(bundles, h, args, aligned=False)
        report["horizons_aligned"][str(int(h))] = evaluate_horizon(bundles, h, args, aligned=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("ALIGNED (fair) comparison; the stale-price variant is in the report file only.")
    report_view = report["horizons_aligned"]
    print(json.dumps({h: {k: v for k, v in r.items() if k in ("usable_windows", "test_windows", "up_rate_test")} | {
        "model_brier": r.get("model", {}).get("brier"), "market_brier": r.get("market_price", {}).get("brier"),
        "baseline_brier": r.get("distance_z_baseline", {}).get("brier"), "model_minus_market": r.get("model_minus_market_brier"),
        "pnl_hs0.01": r.get("indicative_pnl_by_half_spread", {}).get("0.01")} for h, r in report_view.items()}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
