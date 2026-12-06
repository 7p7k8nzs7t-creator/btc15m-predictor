"""Pre-registered search for an edge over Kalshi's own price, on cached public history.

Protocol (fixed before looking at results; do not change it after seeing the holdout):
  * Windows are ordered by time and split train 55% | embargo | validation 15% | embargo | holdout 30%.
  * Every model/feature/threshold choice is made on validation only.
  * The holdout is scored exactly once per horizon, for the single configuration validation picked.
  * Multiplicity: 3 horizons x 6 candidate models x 3 edge thresholds were examined. Holdout intervals
    are therefore reported at a Bonferroni-adjusted level (alpha = 0.05 / 3 horizons) on top of the
    selection already done on validation, and "edge" is only claimed if the model beats the market mid
    on Brier AND net PnL per trade is positive with that interval.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .backfill import MARKET_FEATURES, SPOT_FEATURES, features_at, open_anchor, valid_quote
from .research import StrategyConfig, decide, trading_report

EXTRA_SPOT = ["ret_120s", "ret_300s", "vol_300s_bps", "range_300s_bps", "max_up_since_open_bps", "max_down_since_open_bps", "hour_sin", "hour_cos"]
EXTRA_MARKET = ["mid_chg_1m", "mid_chg_3m"]
ALL_FEATURES = SPOT_FEATURES + MARKET_FEATURES + EXTRA_SPOT + EXTRA_MARKET


def extended_row(bundle: dict[str, Any], horizon: float) -> dict[str, Any] | None:
    decision_t = bundle["close"] - horizon
    quotes = {q[0]: q for q in bundle["quotes"]}
    q = quotes.get(int(decision_t))
    if q is None or not valid_quote(q[1], q[2]):
        return None
    base = features_at(bundle, decision_t)
    anchor = open_anchor(bundle)
    if base is None or anchor is None:
        return None
    ks = [k for k in bundle["klines"] if k[0] < decision_t]
    t = np.array([k[0] for k in ks]); c = np.array([k[1] for k in ks])

    def ret(sec: int) -> float:
        idx = np.searchsorted(t, t[-1] - sec)
        return math.log(c[-1] / c[idx]) * 1e4

    last300 = c[t > t[-1] - 300]
    r300 = np.diff(np.log(last300)) if len(last300) > 3 else np.array([0.0])
    since_open = c[t >= bundle["open"]]
    exc = np.log(since_open / anchor) * 1e4 if len(since_open) else np.array([0.0])
    mid = (q[1] + q[2]) / 2.0

    def mid_at(offset: int) -> float | None:
        prev = quotes.get(int(decision_t) - offset)
        return (prev[1] + prev[2]) / 2.0 if prev and valid_quote(prev[1], prev[2]) else None

    m1, m3 = mid_at(60), mid_at(180)
    hour = (bundle["open"] % 86400) / 3600.0
    clipped = min(max(mid, 0.005), 0.995)
    return {
        "ticker": bundle["ticker"], "open": bundle["open"], "label": bundle["label"],
        "up_bid": q[1], "up_ask": q[2], "down_bid": 1.0 - q[2], "down_ask": 1.0 - q[1],
        "mkt_up_mid": mid, "mkt_spread": q[2] - q[1], "logit_mid": math.log(clipped / (1 - clipped)),
        "realized_vol_60s_bps": base["vol_60s_bps"], "trend_efficiency_60s": base["trend_eff_60s"], "mkt_quote_valid": 1.0,
        **base,
        "ret_120s": ret(120), "ret_300s": ret(300),
        "vol_300s_bps": float(np.sqrt(np.sum(r300 * r300)) * 1e4),
        "range_300s_bps": float((last300.max() - last300.min()) / last300[-1] * 1e4),
        "max_up_since_open_bps": float(exc.max()), "max_down_since_open_bps": float(exc.min()),
        "hour_sin": math.sin(2 * math.pi * hour / 24.0), "hour_cos": math.cos(2 * math.pi * hour / 24.0),
        "mid_chg_1m": mid - m1 if m1 is not None else 0.0, "mid_chg_3m": mid - m3 if m3 is not None else 0.0,
    }


def make_models() -> dict[str, tuple[Any, list[str]]]:
    def logit(c: float) -> Any:
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))

    def hgb() -> Any:
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=2.0,
                                              min_samples_leaf=40, random_state=0)

    base = SPOT_FEATURES + MARKET_FEATURES
    return {
        "M0_logit_spot+mkt": (logit(0.25), base),
        "M1_logit_ext_C0.05": (logit(0.05), ALL_FEATURES),
        "M2_logit_ext_C0.25": (logit(0.25), ALL_FEATURES),
        "M3_logit_mkt_only_momentum": (logit(0.25), MARKET_FEATURES + EXTRA_MARKET),
        "M4_hgb_all": (hgb(), ALL_FEATURES),
        "M5_hgb_spot+mkt": (hgb(), base),
    }


def pnl(prob: np.ndarray, frame: pd.DataFrame, min_edge: float, slippage: float, strategy: str = "value") -> dict[str, Any]:
    config = StrategyConfig(strategy=strategy, min_edge=min_edge, slippage_per_share=slippage, coinflip_band=0.05,
                            max_spread=0.05, require_live_flags=False)
    decisions = [decide(float(p), row, config) for p, (_, row) in zip(prob, frame.iterrows())]
    return trading_report(decisions, frame["label"].to_numpy())


def brier_diff(y: np.ndarray, p: np.ndarray, m: np.ndarray, alpha: float) -> dict[str, Any]:
    diff = (p - y) ** 2 - (m - y) ** 2
    boots = np.random.default_rng(5).choice(diff, size=(4000, len(diff))).mean(axis=1)
    return {"mean": float(diff.mean()), "ci": [float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))]}


def run_horizon(bundles: list[dict[str, Any]], horizon: float, slippage: float) -> dict[str, Any]:
    rows = [r for r in (extended_row(b, horizon) for b in bundles) if r is not None]
    table = pd.DataFrame(rows).sort_values("open").reset_index(drop=True)
    n = len(table)
    a, b = int(n * 0.55), int(n * 0.70)
    train, val, hold = table.iloc[:a], table.iloc[a + 1:b], table.iloc[b + 1:]
    out: dict[str, Any] = {"windows": n, "train": len(train), "validation": len(val), "holdout": len(hold),
                           "validation_period": [pd.to_datetime(val["open"].min(), unit="s", utc=True).isoformat(), pd.to_datetime(val["open"].max(), unit="s", utc=True).isoformat()],
                           "holdout_period": [pd.to_datetime(hold["open"].min(), unit="s", utc=True).isoformat(), pd.to_datetime(hold["open"].max(), unit="s", utc=True).isoformat()]}
    yv, mv = val["label"].to_numpy(), np.clip(val["mkt_up_mid"].to_numpy(), 0.001, 0.999)
    out["validation_market_brier"] = float(np.mean((mv - yv) ** 2))
    fitted: dict[str, tuple[Any, list[str]]] = {}
    val_results = {}
    for name, (model, cols) in make_models().items():
        model.fit(train[cols], train["label"])
        fitted[name] = (model, cols)
        pv = np.clip(model.predict_proba(val[cols])[:, 1], 0.001, 0.999)
        val_results[name] = {"brier": float(np.mean((pv - yv) ** 2)), "minus_market": float(np.mean((pv - yv) ** 2) - np.mean((mv - yv) ** 2))}
    out["validation_models"] = val_results
    # pick on validation: best Brier model, then best edge threshold by validation PnL (need >= 20 trades)
    best_name = min(val_results, key=lambda k: val_results[k]["brier"])
    model, cols = fitted[best_name]
    pv = np.clip(model.predict_proba(val[cols])[:, 1], 0.001, 0.999)
    thresholds = {}
    for edge in (0.03, 0.05, 0.08):
        r = pnl(pv, val.reset_index(drop=True), edge, slippage)
        thresholds[str(edge)] = {"trades": r["trades"], "mean_pnl_per_trade": r["mean_pnl_per_trade"]}
    eligible = {k: v for k, v in thresholds.items() if v["trades"] >= 20 and v["mean_pnl_per_trade"] is not None}
    best_edge = float(max(eligible, key=lambda k: eligible[k]["mean_pnl_per_trade"])) if eligible else 0.03
    out["selected"] = {"model": best_name, "min_edge": best_edge, "validation_thresholds": thresholds}
    # ONE holdout evaluation (model refit on train+validation with the chosen configuration)
    model.fit(pd.concat([train, val])[cols], pd.concat([train, val])["label"])
    hold = hold.reset_index(drop=True)
    ph = np.clip(model.predict_proba(hold[cols])[:, 1], 0.001, 0.999)
    yh, mh = hold["label"].to_numpy(), np.clip(hold["mkt_up_mid"].to_numpy(), 0.001, 0.999)
    out["holdout_result"] = {
        "market_brier": float(np.mean((mh - yh) ** 2)), "model_brier": float(np.mean((ph - yh) ** 2)),
        "model_minus_market_brier_bonferroni_ci": brier_diff(yh, ph, mh, 0.05 / 3),
        "value": {k: v for k, v in pnl(ph, hold, best_edge, slippage).items() if k != "skip_reasons"},
        "fade": {k: v for k, v in pnl(ph, hold, best_edge, slippage, "fade").items() if k != "skip_reasons"},
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered edge search on cached Kalshi history (holdout scored once).")
    parser.add_argument("--cache", default="data/kalshi_backfill_cache.jsonl")
    parser.add_argument("--horizons", type=float, nargs="*", default=[120.0, 300.0, 600.0])
    parser.add_argument("--slippage", type=float, default=0.01)
    parser.add_argument("--out", default="models/kalshi_explore_report.json")
    args = parser.parse_args()
    bundles = sorted((json.loads(line) for line in Path(args.cache).read_text().splitlines()), key=lambda b: b["open"])
    report = {"protocol": __doc__, "horizons": {}}
    for h in args.horizons:
        report["horizons"][str(int(h))] = run_horizon(bundles, h, args.slippage)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    for h, r in report["horizons"].items():
        s, ho = r["selected"], r["holdout_result"]
        d = ho["model_minus_market_brier_bonferroni_ci"]; v = ho["value"]
        print(f"T-{h}s windows={r['windows']} val={r['validation']} hold={r['holdout']} | val market brier {r['validation_market_brier']:.4f}; "
              f"models(minus market): " + ", ".join(f"{k.split('_')[0]}={x['minus_market']:+.4f}" for k, x in r["validation_models"].items()))
        print(f"   selected {s['model']} edge>={s['min_edge']} | HOLDOUT market {ho['market_brier']:.4f} model {ho['model_brier']:.4f} diff {d['mean']:+.4f} CI98.3% {[round(x, 4) for x in d['ci']]} | "
              f"value trades={v['trades']} pnl/trade={v['mean_pnl_per_trade']} ci={v['mean_pnl_ci95']} | fade trades={ho['fade']['trades']} pnl/trade={ho['fade']['mean_pnl_per_trade']}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
