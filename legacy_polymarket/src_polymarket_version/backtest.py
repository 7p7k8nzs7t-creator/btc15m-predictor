from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import DB_PATH, FEATURE_VERSION, FEATURES, connect_db, finite_features, normal_cdf, parse_jsonish
from .research import (
    StrategyConfig,
    chronological_market_split,
    decide,
    paired_brier_difference,
    probability_report,
    trading_report,
    walk_forward_folds,
)

# A sample is used as the decision snapshot only if it lies this close to the tested horizon.
DECISION_TOLERANCE_SECONDS = 7.5


def load_labeled_rows(feature_version: int = FEATURE_VERSION) -> tuple[pd.DataFrame, dict[str, int]]:
    db = connect_db(DB_PATH)
    rows = db.execute(
        "SELECT * FROM snapshots WHERE label_up IS NOT NULL ORDER BY window_end_ts, timestamp"
    ).fetchall()
    db.close()
    records: list[dict[str, Any]] = []
    excluded = 0
    for row in rows:
        record = dict(row)
        if record.get("feature_version") != feature_version:
            excluded += 1
            continue
        features = finite_features(parse_jsonish(record.pop("features_json"), {}))
        record.update(features)
        records.append(record)
    return pd.DataFrame(records), {"rows_excluded_old_feature_version": excluded}


def one_row_per_market(data: pd.DataFrame, decision_seconds: float, tolerance: float = DECISION_TOLERANCE_SECONDS) -> pd.DataFrame:
    """The snapshot nearest the decision horizon in each window, if one is close enough."""
    chosen = []
    for _, group in data.groupby("market_slug", sort=False):
        gap = (group["seconds_to_close"] - decision_seconds).abs()
        index = gap.idxmin()
        if gap.loc[index] <= tolerance:
            chosen.append(data.loc[index])
    if not chosen:
        return pd.DataFrame(columns=data.columns)
    return pd.DataFrame(chosen).sort_values("window_end_ts").reset_index(drop=True)


def training_rows(data: pd.DataFrame, decision_seconds: float, band_seconds: float) -> tuple[pd.DataFrame, np.ndarray]:
    """Snapshots near the decision horizon, weighted so every window counts once.

    Consecutive 5-second snapshots share one label; unweighted, a window with more
    samples would dominate and the effective sample size would be overstated.
    """
    near = data[(data["seconds_to_close"] - decision_seconds).abs() <= band_seconds].copy()
    counts = near.groupby("market_slug")["market_slug"].transform("count").to_numpy(dtype=float)
    weights = 1.0 / counts if len(counts) else np.array([])
    return near, weights


def fit_model(X: pd.DataFrame, y: pd.Series, weights: np.ndarray, regularization: float) -> Any:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=regularization, max_iter=2_000))
    model.fit(X, y, logisticregression__sample_weight=weights)
    return model


def evaluate_rows(
    probabilities: np.ndarray,
    test: pd.DataFrame,
    config: StrategyConfig,
    climatology: float,
) -> dict[str, Any]:
    """Probability quality vs. market and baselines, plus the simulated strategy."""
    y = test["label_up"].astype(int).to_numpy()
    quoted = (test.get("poly_quote_valid", pd.Series(1.0, index=test.index)).astype(float) >= 0.5).to_numpy()
    quoted &= test["up_bid"].notna().to_numpy() & test["up_ask"].notna().to_numpy()
    baseline = np.array([normal_cdf(z) for z in test["distance_z"].astype(float)])
    report: dict[str, Any] = {
        "windows": int(len(test)),
        "up_rate": float(y.mean()) if len(y) else None,
        "model": probability_report(y, probabilities),
        "baseline_distance_z": probability_report(y, np.clip(baseline, 0.001, 0.999)),
        "climatology": probability_report(y, np.full(len(y), climatology)),
        "quoted_windows": int(quoted.sum()),
    }
    if quoted.any():
        market = test.loc[quoted, "poly_up_mid"].astype(float).clip(0.001, 0.999).to_numpy()
        report["market_mid_on_quoted"] = probability_report(y[quoted], market)
        report["model_on_quoted"] = probability_report(y[quoted], probabilities[quoted])
        report["model_minus_market_brier"] = paired_brier_difference(y[quoted], probabilities[quoted], market)
    decisions = [decide(float(p), row, config) for p, (_, row) in zip(probabilities, test.iterrows())]
    report["trading"] = trading_report(decisions, y)
    return report


def run_split(
    data: pd.DataFrame,
    train_markets: Sequence[str],
    test_markets: Sequence[str],
    *,
    features: Sequence[str],
    decision_seconds: float,
    band_seconds: float,
    regularization: float,
    config: StrategyConfig,
) -> tuple[Any, dict[str, Any]]:
    train_all = data[data["market_slug"].isin(set(train_markets))]
    train, weights = training_rows(train_all, decision_seconds, band_seconds)
    test = one_row_per_market(data[data["market_slug"].isin(set(test_markets))], decision_seconds)
    if train.empty or train["label_up"].nunique() < 2:
        raise RuntimeError("Training windows need both Up and Down outcomes near the decision horizon.")
    if test.empty:
        raise RuntimeError("No held-out window has a snapshot near the decision horizon.")
    model = fit_model(train[list(features)], train["label_up"].astype(int), weights, regularization)
    probabilities = np.clip(model.predict_proba(test[list(features)])[:, 1], 0.001, 0.999)
    climatology = float(np.average(train["label_up"].astype(float), weights=weights))
    report = evaluate_rows(probabilities, test, config, climatology)
    report["train_windows"] = int(train["market_slug"].nunique())
    report["training_snapshots"] = int(len(train))
    report["holdout_start"] = pd.to_datetime(test["window_end_ts"].min(), unit="s", utc=True).isoformat()
    report["holdout_end"] = pd.to_datetime(test["window_end_ts"].max(), unit="s", utc=True).isoformat()
    return model, report


def lead_lag_diagnostics(data: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Correlate spot features with subsequent Polymarket Up-mid changes in 5s sample steps."""
    features = (
        "spot_return_5s_bps",
        "coinbase_return_5s_bps",
        "taker_imbalance_15s",
        "coinbase_taker_imbalance_15s",
        "coinbase_book_imbalance_top10",
        "coinbase_minus_binance_return_5s_bps",
    )
    pairs: dict[int, dict[str, list[tuple[float, float]]]] = {step: {feature: [] for feature in features} for step in (1, 2, 3)}
    for _, market in data.groupby("market_slug", sort=False):
        market = market.sort_values("timestamp")
        odds = market["poly_up_mid"].astype(float)
        quoted = market["up_bid"].notna() & market["up_ask"].notna()
        if "poly_quote_valid" in market:
            quoted &= market["poly_quote_valid"].astype(float) >= 0.5
        for step in pairs:
            future_change = odds.shift(-step) - odds
            future_quoted = quoted.shift(-step, fill_value=False)
            for feature in features:
                values = market[feature].astype(float)
                valid = values.notna() & future_change.notna() & quoted & future_quoted
                pairs[step][feature].extend(zip(values[valid].tolist(), future_change[valid].tolist()))
    result: dict[str, dict[str, float | None]] = {}
    for step, by_feature in pairs.items():
        correlations: dict[str, float | None] = {}
        for feature, observations in by_feature.items():
            x = np.asarray([item[0] for item in observations], dtype=float)
            y = np.asarray([item[1] for item in observations], dtype=float)
            correlations[feature] = None if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0 else float(np.corrcoef(x, y)[0, 1])
        result[f"{step * 5}s_ahead"] = correlations
    return result


def config_from_args(args: argparse.Namespace, *, require_live_flags: bool = True) -> StrategyConfig:
    return StrategyConfig(
        strategy=args.strategy,
        min_edge=args.min_edge,
        fee_model=args.fee_model,
        flat_fee_per_share=args.fees_per_share,
        slippage_per_share=args.slippage_per_share,
        coinflip_band=args.coinflip_band,
        max_spread=args.max_spread,
        min_volatility_bps=args.min_volatility_bps,
        min_trend_efficiency=args.min_trend_efficiency,
        fade_stretch=args.fade_stretch,
        require_live_flags=require_live_flags,
    )


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    trading = report.get("trading", {})
    market = report.get("market_mid_on_quoted", {})
    model_q = report.get("model_on_quoted", {})
    return {
        "windows": report.get("windows"),
        "period": [report.get("holdout_start"), report.get("holdout_end")],
        "model_brier": report["model"].get("brier"),
        "model_brier_quoted": model_q.get("brier"),
        "market_brier_quoted": market.get("brier"),
        "model_minus_market_brier": (report.get("model_minus_market_brier") or {}).get("mean"),
        "trades": trading.get("trades"),
        "mean_pnl_per_trade": trading.get("mean_pnl_per_trade"),
        "total_pnl_per_share": trading.get("total_pnl_per_share"),
    }


def full_evaluation(
    data: pd.DataFrame,
    args: argparse.Namespace,
    *,
    features: Sequence[str],
    config: StrategyConfig,
) -> tuple[Any, dict[str, Any]]:
    """Holdout, chronological sub-periods, alternative horizons, and walk-forward folds."""
    markets = data[["market_slug", "window_end_ts"]].drop_duplicates("market_slug").sort_values("window_end_ts")
    ordered = markets["market_slug"].tolist()
    train_markets, test_markets = chronological_market_split(ordered, args.test_fraction, args.embargo_windows)
    if not train_markets or not test_markets:
        raise RuntimeError("Need more resolved windows for a chronological holdout.")
    common = dict(features=features, band_seconds=args.train_band_seconds, regularization=args.regularization, config=config)
    model, holdout = run_split(data, train_markets, test_markets, decision_seconds=args.decision_seconds, **common)

    # Robustness: the same holdout split into chronological thirds (same fitted model).
    thirds = []
    for chunk in np.array_split(np.asarray(test_markets, dtype=object), 3):
        if len(chunk) == 0:
            continue
        try:
            _, part = run_split(data, train_markets, list(chunk), decision_seconds=args.decision_seconds, **common)
            thirds.append(_summary(part))
        except RuntimeError as exc:
            thirds.append({"error": str(exc)})

    # Robustness: other decision horizons, each with its own horizon-specific fit.
    horizons = {}
    for horizon in args.robustness_horizons:
        try:
            _, part = run_split(data, train_markets, test_markets, decision_seconds=horizon, **common)
            horizons[str(int(horizon))] = _summary(part)
        except RuntimeError as exc:
            horizons[str(int(horizon))] = {"error": str(exc)}

    folds = []
    for fold_train, fold_test in walk_forward_folds(ordered, args.walk_forward_folds, max(20, len(ordered) // 3), args.embargo_windows):
        try:
            _, part = run_split(data, fold_train, fold_test, decision_seconds=args.decision_seconds, **common)
            folds.append(_summary(part))
        except RuntimeError as exc:
            folds.append({"error": str(exc)})

    test_data = data[data["market_slug"].isin(set(test_markets))]
    metrics: dict[str, Any] = {
        "feature_version": FEATURE_VERSION,
        "features": list(features),
        "decision_seconds_before_close": args.decision_seconds,
        "train_band_seconds": args.train_band_seconds,
        "embargo_windows": args.embargo_windows,
        "config": config.as_dict(),
        "total_windows": len(ordered),
        "train_windows": len(train_markets),
        "test_windows": len(test_markets),
        "holdout": holdout,
        "holdout_thirds": thirds,
        "horizons": horizons,
        "walk_forward": folds,
        "lead_lag_vs_future_polymarket_odds": lead_lag_diagnostics(test_data) if "coinbase_return_5s_bps" in data else None,
    }
    return model, metrics


def evidence_verdict(metrics: dict[str, Any], *, min_test_windows: int = 100, min_trades: int = 30) -> dict[str, Any]:
    """Conservative pass/fail with reasons. Passing is necessary, not sufficient, for an edge claim."""
    holdout = metrics.get("holdout", {})
    trading = holdout.get("trading", {})
    reasons = []
    if metrics.get("train_windows", 0) < 100:
        reasons.append("fewer than 100 training windows")
    if metrics.get("test_windows", 0) < min_test_windows:
        reasons.append(f"fewer than {min_test_windows} held-out windows")
    if holdout.get("quoted_windows", 0) < 20:
        reasons.append("fewer than 20 quoted held-out windows")
    diff = (holdout.get("model_minus_market_brier") or {}).get("mean")
    if diff is None or diff >= 0:
        reasons.append("model Brier is not better than the market mid on held-out windows")
    if (trading.get("trades") or 0) < min_trades:
        reasons.append(f"fewer than {min_trades} simulated trades")
    if trading.get("mean_pnl_per_trade") is None or trading["mean_pnl_per_trade"] <= 0:
        reasons.append("mean net PnL per trade is not positive after costs")
    p_le_0 = trading.get("p_mean_pnl_le_0")
    if p_le_0 is None or p_le_0 > 0.05:
        reasons.append("bootstrap does not show mean PnL > 0 with 95% confidence")
    folds = [fold for fold in metrics.get("walk_forward", []) if "error" not in fold and fold.get("trades")]
    positive = [fold for fold in folds if (fold.get("mean_pnl_per_trade") or 0) > 0]
    if len(folds) < 3 or len(positive) < math.ceil(0.67 * len(folds)):
        reasons.append("net PnL is not positive in at least two-thirds of walk-forward folds")
    return {"passed": not reasons, "reasons": reasons}


def add_strategy_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--embargo-windows", type=int, default=1, help="Windows dropped between train and test")
    parser.add_argument("--decision-seconds", type=float, default=60.0)
    parser.add_argument("--train-band-seconds", type=float, default=60.0, help="Train on snapshots within this many seconds of the decision horizon")
    parser.add_argument("--robustness-horizons", type=float, nargs="*", default=[30.0, 120.0, 300.0, 600.0])
    parser.add_argument("--walk-forward-folds", type=int, default=4)
    parser.add_argument("--regularization", type=float, default=0.25)
    parser.add_argument("--min-edge", type=float, default=0.03, help="Minimum EV per share after fees and slippage")
    parser.add_argument("--fee-model", choices=("polymarket", "flat"), default="polymarket", help="polymarket = taker fee 0.05*p*(1-p) per share")
    parser.add_argument("--fees-per-share", type=float, default=0.0, help="Extra flat fee per share (added to the fee model)")
    parser.add_argument("--slippage-per-share", type=float, default=0.01, help="Estimated execution slippage in dollars per share")
    parser.add_argument("--coinflip-band", type=float, default=0.05, help="Skip probabilities this close to 50/50")
    parser.add_argument("--max-spread", type=float, default=0.05, help="Skip when the selected side's spread is wider than this")
    parser.add_argument("--min-volatility-bps", type=float, default=0.0)
    parser.add_argument("--min-trend-efficiency", type=float, default=0.0)
    parser.add_argument("--strategy", choices=("value", "fade"), default="value")
    parser.add_argument("--fade-stretch", type=float, default=0.15)


def validate_strategy_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not 0.05 <= args.test_fraction <= 0.5:
        parser.error("--test-fraction must be between 0.05 and 0.5")
    if not 0.0 <= args.decision_seconds <= 900.0:
        parser.error("--decision-seconds must be between 0 and 900")
    if not 0.0 <= args.min_trend_efficiency <= 1.0:
        parser.error("--min-trend-efficiency must be between 0 and 1")
    if min(args.min_edge, args.fees_per_share, args.slippage_per_share, args.min_volatility_bps) < 0:
        parser.error("edge, fee, slippage, and volatility thresholds cannot be negative")
    if not 0.0 <= args.coinflip_band <= 0.5 or args.max_spread < 0:
        parser.error("--coinflip-band must be between 0 and 0.5 and --max-spread cannot be negative")
    if not 0.0 < args.fade_stretch < 0.5:
        parser.error("--fade-stretch must be between 0 and 0.5")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chronological, window-grouped model fit and backtest on live-collected data.")
    add_strategy_arguments(parser)
    parser.add_argument("--model-path", default="models/btc15m_logistic.joblib")
    args = parser.parse_args()
    validate_strategy_arguments(parser, args)

    data, load_info = load_labeled_rows()
    if data.empty:
        raise SystemExit("No settled, labeled snapshots with the current feature version yet. Run the collector and label resolved windows first.")
    config = config_from_args(args, require_live_flags=True)
    model, metrics = full_evaluation(data, args, features=FEATURES, config=config)
    metrics.update(load_info)
    metrics["verdict"] = evidence_verdict(metrics)

    output = Path(args.model_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "features": FEATURES, "feature_version": FEATURE_VERSION, "trained_markets": metrics["train_windows"]},
        output,
    )
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved model: {output}")
    print(f"Saved holdout metrics: {metrics_path}")
    print("Verdict:", "PASSED conservative checks (still research only)" if metrics["verdict"]["passed"] else "NOT VALIDATED: " + "; ".join(metrics["verdict"]["reasons"]))


if __name__ == "__main__":
    main()
