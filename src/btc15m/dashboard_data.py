"""Read-only data layer for the dashboard.

Nothing here imports Streamlit, places an order, or needs a Kalshi credential. It reads the SQLite
database the collector fills (opened read-only, so the dashboard can never write to it) and the JSON
reports the research scripts write, and derives what the dashboard shows: the probability series,
the skip-gate checklist, the final abstention decision, and collector / data health.

It is kept apart from the page code so the abstention logic can be unit-tested directly.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import common
from .common import FEATURE_VERSION, FEATURES, baseline_probability, finite_features, parse_jsonish
from .research import StrategyConfig, decide

WINDOW_SECONDS = 900.0
SAMPLE_SECONDS = 5.0  # collector cadence
FRESH_SECONDS = 10.0  # a sample or quote older than this can never produce a signal
COINBASE_FRESH_SECONDS = 5.0
HORIZON_TOLERANCE_SECONDS = 10.0
COLLECTOR_LIVE_SECONDS = 20.0  # newest sample younger than this: the collector is writing
COLLECTOR_OFFLINE_SECONDS = 120.0  # older than this: it is not running (between windows it can pause ~1 minute)

# The live-data verdict in btc15m-backtest needs this many windows on each side of the chronological split.
MIN_TRAIN_WINDOWS = 100
MIN_TEST_WINDOWS = 100
TEST_FRACTION = 0.3
EMBARGO_WINDOWS = 1

REASON_TEXT = {
    "passed_all_gates": "Passed every signal gate (not a recommendation)",
    "edge_below_min": "Edge after costs below the minimum",
    "coinflip": "Probability too close to 50/50",
    "wide_spread": "Kalshi spread too wide",
    "low_volatility": "Volatility below the floor",
    "choppy": "Move too choppy",
    "coinbase_stale": "Coinbase proxy stale",
    "coinbase_gap": "Gap in the Coinbase trade feed",
    "no_quote": "No usable Kalshi quote",
    "odds_not_stretched": "Odds not stretched enough to fade",
    "stale_sample": "Collector sample too old",
    "stale_quote": "Kalshi quote too old",
    "rules_not_confirmed": "Settlement rules not confirmed",
}

# Order in which research.decide() evaluates its gates (the first failing one is its `reason`).
DECIDE_ORDER = (
    "no_quote",
    "odds_not_stretched",
    "coinflip",
    "wide_spread",
    "low_volatility",
    "choppy",
    "coinbase_stale",
    "coinbase_gap",
    "edge_below_min",
)

_NUMERIC_COLUMNS = (
    "timestamp",
    "window_start_ts",
    "window_end_ts",
    "price_to_beat",
    "spot_mid",
    "coinbase_mid",
    "coinbase_timestamp",
    "quote_timestamp",
    "up_bid",
    "up_ask",
    "down_bid",
    "down_ask",
    "label_up",
)


def _age_text(seconds: float, suffix: str = "old") -> str:
    return "missing" if not math.isfinite(seconds) else f"{seconds:.1f} s {suffix}"


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# --------------------------------------------------------------------------- database (read-only)


def _db_path(path: Path | str | None = None) -> Path:
    return Path(path) if path else Path(common.DB_PATH)


def open_readonly(path: Path | str | None = None) -> sqlite3.Connection | None:
    """Open the collector database read-only; None if it does not exist yet."""
    target = _db_path(path)
    if not target.exists():
        return None
    try:
        db = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error:
        return None
    db.row_factory = sqlite3.Row
    return db


def latest_sample(path: Path | str | None = None) -> dict[str, Any] | None:
    db = open_readonly(path)
    if db is None:
        return None
    try:
        row = db.execute("SELECT market_slug, timestamp FROM snapshots ORDER BY timestamp DESC LIMIT 1").fetchone()
    except sqlite3.Error:
        return None
    finally:
        db.close()
    return {"ticker": row["market_slug"], "timestamp": float(row["timestamp"])} if row else None


def enrich_window(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the columns the dashboard plots and gates on (all derived from the stored sample)."""
    out = frame.copy()
    for column in _NUMERIC_COLUMNS:
        if column in out:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    out["minute"] = (out["timestamp"] - out["window_start_ts"]) / 60.0
    quoted = out["up_bid"].notna() & out["up_ask"].notna() & (out["up_ask"] >= out["up_bid"])
    out["yes_mid"] = np.where(quoted, (out["up_bid"] + out["up_ask"]) / 2.0, np.nan)
    # The stored distance already reflects the proxy the collector chose (Coinbase, or Binance with its
    # measured offset removed), so the proxy price is reconstructed from it rather than guessed from raw spot.
    out["proxy_price"] = out["price_to_beat"] * np.exp(out["distance_to_beat_bps"] / 1e4)
    out["p_baseline"] = [
        baseline_probability(price, strike, vol, seconds)
        for price, strike, vol, seconds in zip(
            out["proxy_price"], out["price_to_beat"], out["realized_vol_60s_bps"], out["seconds_to_close"]
        )
    ]
    out["coinbase_age"] = out["timestamp"] - out["coinbase_timestamp"]
    out["quote_age"] = out["timestamp"] - out["quote_timestamp"]
    return out


def window_frame(ticker: str, path: Path | str | None = None) -> pd.DataFrame:
    """Every collector sample of one Kalshi window, oldest first, with features expanded into columns."""
    db = open_readonly(path)
    if db is None or not ticker:
        return pd.DataFrame()
    try:
        rows = db.execute(
            "SELECT timestamp, market_slug, window_start_ts, window_end_ts, price_to_beat, spot_mid, coinbase_mid, "
            "coinbase_timestamp, quote_timestamp, up_bid, up_ask, down_bid, down_ask, label_up, features_json "
            "FROM snapshots WHERE market_slug = ? ORDER BY timestamp",
            (ticker,),
        ).fetchall()
    except sqlite3.Error:
        return pd.DataFrame()
    finally:
        db.close()
    if not rows:
        return pd.DataFrame()
    base = pd.DataFrame([dict(row) for row in rows])
    features = pd.DataFrame([finite_features(parse_jsonish(text, {})) for text in base.pop("features_json")])
    return enrich_window(pd.concat([base.reset_index(drop=True), features.reset_index(drop=True)], axis=1))


def with_model_probability(frame: pd.DataFrame, model: Any | None) -> pd.DataFrame:
    out = frame.copy()
    if model is None or out.empty:
        out["p_model"] = np.nan
    else:
        out["p_model"] = np.clip(model.predict_proba(out[FEATURES])[:, 1], 0.001, 0.999)
    return out


def window_decisions(frame: pd.DataFrame, probability_column: str, config: StrategyConfig) -> pd.DataFrame:
    """Run the same decide() gates on every stored sample of the window (for the skip-reason summary)."""
    records = []
    for _, row in frame.iterrows():
        result = decide(float(row[probability_column]), row, config)
        records.append({"minute": float(row["minute"]), "side": result["side"], "reason": result["reason"], "edge": result["edge"]})
    return pd.DataFrame(records, columns=["minute", "side", "reason", "edge"])


def skip_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    if decisions.empty:
        return pd.DataFrame(columns=["gate", "samples", "share"])
    reasons = decisions["reason"].astype(object).where(decisions["reason"].notna(), "passed_all_gates")
    counts = reasons.value_counts()
    table = pd.DataFrame({"code": list(counts.index), "samples": counts.to_numpy()})
    table["gate"] = table["code"].map(lambda code: REASON_TEXT.get(code, str(code)))
    table["share"] = table["samples"] / len(decisions)
    return table[["gate", "samples", "share"]]


def spread_labels(values: list[float], gap: float = 0.12, low: float = 0.04, high: float = 0.96) -> list[float]:
    """Vertical positions for end-of-line labels on a 0-1 axis: keep the order, keep them `gap` apart and inside the plot."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ys = [min(max(values[i], low), high) for i in order]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + gap)
    if ys and ys[-1] > high:
        ys[-1] = high
        for k in range(len(ys) - 2, -1, -1):
            ys[k] = min(ys[k], ys[k + 1] - gap)
    placed = [0.0] * len(values)
    for position, index in enumerate(order):
        placed[index] = ys[position]
    return placed


# --------------------------------------------------------------------------- gates and the final decision


def gate_checklist(
    probability_up: float,
    row: Any,
    candidate: dict[str, Any],
    config: StrategyConfig,
    *,
    sample_age: float,
    quote_age: float,
    coinbase_age: float,
    coinbase_fresh: bool,
    rules_valid: bool,
    remaining: float,
    decision_horizon: float,
    model_present: bool,
    model_validated: bool,
) -> list[dict[str, Any]]:
    """Every abstention gate with its current value, so all blockers are visible at once.

    `coinbase_age` / `coinbase_fresh` describe the Coinbase feed at the moment the sample was taken (as the
    backtest sees it); how old the sample itself is, is a separate gate (`sample_age`).

    `ok` is True (clear), False (blocks a signal) or None (not evaluated because an earlier gate in
    decide() already ended the decision). The rows that mirror decide() carry its reason code, in its
    order; a unit test asserts the first failing one equals decide()'s own reason.
    """
    get = row.get
    checks: list[dict[str, Any]] = []

    def add(label: str, ok: bool | None, now: str, needed: str, reason: str | None = None) -> None:
        checks.append({"check": label, "ok": ok, "now": now if ok is not None else "—", "needed": needed, "reason": reason})

    add("Collector sample is fresh", sample_age <= FRESH_SECONDS, _age_text(sample_age), f"≤ {FRESH_SECONDS:.0f} s", "stale_sample")
    add("Kalshi quote is fresh", quote_age <= FRESH_SECONDS, _age_text(quote_age), f"≤ {FRESH_SECONDS:.0f} s", "stale_quote")
    add("Settlement rules confirmed (BRTI, 60 s average)", bool(rules_valid), "confirmed" if rules_valid else "not confirmed", "confirmed", "rules_not_confirmed")

    # --- decide()'s gates, in decide()'s order
    stop = False
    sides = ["UP", "DOWN"]
    up_mid = _num(get("mkt_up_mid"))

    def valid_ask(value: Any) -> bool:
        ask = _num(value)
        return ask is not None and 0.0 < ask < 1.0

    if config.strategy == "fade":
        mid_ok = up_mid is not None and _num(get("mkt_quote_valid", 1.0)) != 0.0
        add("Kalshi mid-price available", mid_ok, f"{up_mid:.3f}" if up_mid is not None else "none", "a valid quote", "no_quote")
        stop = not mid_ok
        needed = f"≥ {config.fade_stretch:.0%} from 50/50"
        if mid_ok:
            stretch = abs(up_mid - 0.5)
            stretched = stretch >= config.fade_stretch
            add("Yes odds stretched far enough to fade", stretched, f"{stretch:.1%} from 50/50", needed, "odds_not_stretched")
            stop = not stretched
            sides = ["DOWN"] if up_mid > 0.5 else ["UP"]
        else:
            add("Yes odds stretched far enough to fade", None, "", needed, "odds_not_stretched")
    if stop:
        add("Kalshi ask available", None, "", "an ask between 0 and 1", "no_quote")
    else:
        ask_ok = any(valid_ask(get(f"{side.lower()}_ask")) for side in sides)
        add("Kalshi ask available", ask_ok, "yes" if ask_ok else "none", "an ask between 0 and 1", "no_quote")
        stop = not ask_ok

    side = candidate.get("candidate_side")
    ask, edge = candidate.get("ask"), candidate.get("edge")
    bid = _num(get(f"{side.lower()}_bid")) if side else None
    spread = ask - bid if ask is not None and bid is not None else math.inf
    vol, efficiency = _num(get("realized_vol_60s_bps")), _num(get("trend_efficiency_60s"))
    gap = (_num(get("coinbase_flow_gap_detected")) or 0.0) > 0.5

    def gate(label: str, ok: bool, now: str, needed: str, reason: str) -> None:
        add(label, None if stop else ok, now, needed, reason)

    gate("Probability is not a coin flip", abs(probability_up - 0.5) >= config.coinflip_band, f"{abs(probability_up - 0.5):.1%} from 50/50", f"≥ {config.coinflip_band:.1%}", "coinflip")
    gate("Kalshi spread within limit", spread <= config.max_spread, "no bid" if math.isinf(spread) else f"{spread:.3f}", f"≤ {config.max_spread:.3f}", "wide_spread")
    gate("60 s volatility above the floor", vol is not None and vol >= config.min_volatility_bps, "n/a" if vol is None else f"{vol:.2f} bps", f"≥ {config.min_volatility_bps:.2f} bps", "low_volatility")
    gate("60 s move is not choppy", efficiency is not None and efficiency >= config.min_trend_efficiency, "n/a" if efficiency is None else f"{efficiency:.2f}", f"≥ {config.min_trend_efficiency:.2f}", "choppy")
    gate("Coinbase fresh when sampled", bool(coinbase_fresh), _age_text(coinbase_age, "old when sampled"), f"≤ {COINBASE_FRESH_SECONDS:.0f} s", "coinbase_stale")
    gate("No gap in the Coinbase trade feed", not gap, "gap detected" if gap else "no gap", "no gap", "coinbase_gap")
    gate("Edge after fee and slippage", edge is not None and edge >= config.min_edge, "n/a" if edge is None else f"{edge:+.1%} on {side}", f"≥ {config.min_edge:.1%}", "edge_below_min")

    # --- gates applied by the dashboard on top of decide()
    add("At the tested decision horizon", abs(remaining - decision_horizon) <= HORIZON_TOLERANCE_SECONDS, f"{remaining:.0f} s left", f"{decision_horizon:.0f} ± {HORIZON_TOLERANCE_SECONDS:.0f} s left", "wait_for_horizon")
    validated = model_present and model_validated
    add("Model passed the held-out validation", validated, "validated" if validated else ("not validated" if model_present else "no model saved"), "validated for these exact settings", "model_not_validated")
    return checks


def final_action(
    candidate: dict[str, Any],
    *,
    sample_age: float,
    quote_age: float,
    coinbase_fresh: bool,
    rules_valid: bool,
    remaining: float,
    decision_horizon: float,
    model_present: bool,
    model_validated: bool,
) -> tuple[str, list[str]]:
    """Apply the abstention overrides on top of decide(); returns (action, de-duplicated skip reasons)."""
    reasons = [candidate["reason"]] if candidate.get("reason") else []
    if sample_age > FRESH_SECONDS:
        reasons.append("stale_sample")
    if quote_age > FRESH_SECONDS:
        reasons.append("stale_quote")
    if not coinbase_fresh:
        reasons.append("coinbase_stale")
    if not rules_valid:
        reasons.append("rules_not_confirmed")
    action = candidate["side"]
    if action != "SKIP" and (sample_age > FRESH_SECONDS or quote_age > FRESH_SECONDS or not coinbase_fresh or not rules_valid):
        action = "SKIP"
    if action != "SKIP" and abs(remaining - decision_horizon) > HORIZON_TOLERANCE_SECONDS:
        action = "WAIT FOR TESTED HORIZON"
    if not model_present:
        action = "DATA CAPTURE ONLY"
    elif not model_validated:
        action = "MODEL NOT VALIDATED"
    return action, list(dict.fromkeys(reasons))


# --------------------------------------------------------------------------- health


def collector_health(path: Path | str | None = None, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    target = _db_path(path)
    out: dict[str, Any] = {
        "db_exists": False, "db_bytes": 0, "snapshots": 0, "windows": 0, "labeled_windows": 0, "labeled_current_version": 0,
        "pending_windows": 0, "first_ts": None, "last_ts": None, "last_ticker": None, "sample_age": None, "status": "no_data",
    }
    if not target.exists():
        return out
    out["db_exists"], out["db_bytes"] = True, target.stat().st_size
    db = open_readonly(target)
    if db is None:
        return out
    try:
        total, first, last = db.execute("SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM snapshots").fetchone()
        windows = db.execute(
            "SELECT market_slug, MAX(window_end_ts) AS end_ts, MAX(label_up IS NOT NULL) AS labeled, MAX(feature_version) AS fv "
            "FROM snapshots GROUP BY market_slug"
        ).fetchall()
        newest = db.execute("SELECT market_slug FROM snapshots ORDER BY timestamp DESC LIMIT 1").fetchone()
    except sqlite3.Error:
        return out
    finally:
        db.close()
    out.update(
        snapshots=int(total or 0),
        windows=len(windows),
        first_ts=first,
        last_ts=last,
        last_ticker=newest["market_slug"] if newest else None,
        labeled_windows=sum(1 for w in windows if w["labeled"]),
        labeled_current_version=sum(1 for w in windows if w["labeled"] and w["fv"] == FEATURE_VERSION),
        pending_windows=sum(1 for w in windows if not w["labeled"] and w["end_ts"] is not None and w["end_ts"] < now - 60.0),
    )
    if last is not None:
        age = max(now - float(last), 0.0)
        out["sample_age"] = age
        out["status"] = "live" if age <= COLLECTOR_LIVE_SECONDS else "stalled" if age <= COLLECTOR_OFFLINE_SECONDS else "offline"
    return out


def window_health(frame: pd.DataFrame) -> dict[str, Any]:
    """Sampling quality inside one window."""
    if frame.empty:
        return {"samples": 0}
    stamps = frame["timestamp"].to_numpy(dtype=float)
    gaps = np.diff(stamps) if len(stamps) > 1 else np.array([])
    expected = (stamps[-1] - stamps[0]) / SAMPLE_SECONDS + 1.0
    return {
        "samples": int(len(frame)),
        "expected": float(expected),
        "coverage": float(min(len(frame) / expected, 1.0)),
        "first_minute": float(frame["minute"].iloc[0]),
        "max_gap": float(gaps.max()) if gaps.size else 0.0,
        "gaps_over_15s": int((gaps > 15.0).sum()),
        "coinbase_fresh_share": float((frame["coinbase_is_fresh"] >= 0.5).mean()),
        "coinbase_proxy_share": float((frame["proxy_is_coinbase"] >= 0.5).mean()),
        "quote_valid_share": float((frame["mkt_quote_valid"] >= 0.5).mean()),
        "flow_gap_samples": int((frame["coinbase_flow_gap_detected"] >= 0.5).sum()),
    }


def recent_windows(limit: int = 12, path: Path | str | None = None, now: float | None = None) -> pd.DataFrame:
    """One row per captured window, newest first."""
    columns = ["ticker", "window_start_ts", "window_end_ts", "strike", "samples", "coverage", "last_yes_mid", "label_up", "result"]
    now = time.time() if now is None else now
    db = open_readonly(path)
    if db is None:
        return pd.DataFrame(columns=columns)
    try:
        tickers = [r["market_slug"] for r in db.execute(
            "SELECT market_slug, MIN(window_start_ts) AS s FROM snapshots GROUP BY market_slug ORDER BY s DESC LIMIT ?", (int(limit),)
        ).fetchall()]
        if not tickers:
            return pd.DataFrame(columns=columns)
        marks = ",".join("?" * len(tickers))
        rows = db.execute(
            "SELECT market_slug, timestamp, window_start_ts, window_end_ts, price_to_beat, up_bid, up_ask, label_up "
            f"FROM snapshots WHERE market_slug IN ({marks}) ORDER BY timestamp",
            tickers,
        ).fetchall()
    except sqlite3.Error:
        return pd.DataFrame(columns=columns)
    finally:
        db.close()
    data = pd.DataFrame([dict(r) for r in rows])
    for column in ("up_bid", "up_ask", "label_up", "price_to_beat"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    grouped = data.groupby("market_slug", sort=False).agg(
        window_start_ts=("window_start_ts", "first"),
        window_end_ts=("window_end_ts", "first"),
        strike=("price_to_beat", "last"),
        samples=("timestamp", "size"),
        label_up=("label_up", "max"),
        last_bid=("up_bid", "last"),
        last_ask=("up_ask", "last"),
    )
    # Coverage is measured against the time that has actually elapsed, so a window still in progress is not penalised.
    elapsed = (np.minimum(now, grouped["window_end_ts"]) - grouped["window_start_ts"]).clip(lower=SAMPLE_SECONDS)
    grouped["coverage"] = (grouped["samples"] / (elapsed / SAMPLE_SECONDS)).clip(upper=1.0)
    grouped["last_yes_mid"] = (grouped["last_bid"] + grouped["last_ask"]) / 2.0
    grouped["result"] = [
        "Up (Yes)" if label == 1 else "Down (No)" if label == 0 else ("pending label" if end < now else "in progress")
        for label, end in zip(grouped["label_up"], grouped["window_end_ts"])
    ]
    grouped = grouped.reset_index().rename(columns={"market_slug": "ticker"})
    return grouped.sort_values("window_start_ts", ascending=False)[columns].reset_index(drop=True)


def required_labeled_windows(test_fraction: float = TEST_FRACTION, embargo: int = EMBARGO_WINDOWS) -> int:
    """Labeled windows needed before btc15m-backtest can even attempt a verdict at its default split."""
    return int(math.ceil(max(MIN_TRAIN_WINDOWS / (1.0 - test_fraction), MIN_TEST_WINDOWS / test_fraction))) + embargo


# --------------------------------------------------------------------------- saved research reports


def load_report(path: Path | str) -> dict[str, Any] | None:
    target = Path(path)
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _pair(value: Any) -> tuple[Any, Any]:
    return (value[0], value[1]) if isinstance(value, (list, tuple)) and len(value) == 2 else (None, None)


def backfill_rows(report: dict[str, Any] | None) -> pd.DataFrame:
    """One row per tested horizon from models/kalshi_backfill_report.json."""
    if not report:
        return pd.DataFrame()
    rows = []
    for key, horizon in sorted((report.get("horizons") or {}).items(), key=lambda item: float(item[0])):
        verdict = (report.get("verdicts") or {}).get(key, {})
        diff = horizon.get("spot_minus_market_brier") or {}
        trade = (horizon.get("trading_spot_model") or {}).get("value_slip0.01") or {}
        diff_lo, diff_hi = _pair(diff.get("ci95"))
        pnl_lo, pnl_hi = _pair(trade.get("mean_pnl_ci95"))
        rows.append({
            "horizon_s": int(float(key)),
            "test_windows": horizon.get("test_windows"),
            "market_brier": (horizon.get("market_mid") or {}).get("brier"),
            "model_brier": (horizon.get("spot_model") or {}).get("brier"),
            "spot_market_brier": (horizon.get("spot_plus_market_model") or {}).get("brier"),
            "baseline_brier": (horizon.get("distance_z_baseline") or {}).get("brier"),
            "climatology_brier": (horizon.get("climatology") or {}).get("brier"),
            "diff_mean": diff.get("mean"), "diff_lo": diff_lo, "diff_hi": diff_hi,
            "trades": trade.get("trades"), "pnl_per_trade": trade.get("mean_pnl_per_trade"), "pnl_lo": pnl_lo, "pnl_hi": pnl_hi,
            "max_drawdown": trade.get("max_drawdown_shares"),
            "passed": bool(verdict.get("passed")),
            "reasons": "; ".join(verdict.get("reasons") or []),
        })
    return pd.DataFrame(rows)


def explore_rows(report: dict[str, Any] | None) -> pd.DataFrame:
    """One row per horizon from models/kalshi_explore_report.json (holdout scored once)."""
    if not report:
        return pd.DataFrame()
    rows = []
    for key, horizon in sorted((report.get("horizons") or {}).items(), key=lambda item: float(item[0])):
        selected, holdout = horizon.get("selected") or {}, horizon.get("holdout_result") or {}
        diff = holdout.get("model_minus_market_brier_bonferroni_ci") or {}
        value = holdout.get("value") or {}
        diff_lo, diff_hi = _pair(diff.get("ci"))
        pnl_lo, pnl_hi = _pair(value.get("mean_pnl_ci95"))
        rows.append({
            "horizon_s": int(float(key)),
            "chosen_on_validation": selected.get("model"),
            "min_edge": selected.get("min_edge"),
            "holdout_windows": horizon.get("holdout"),
            "market_brier": holdout.get("market_brier"), "model_brier": holdout.get("model_brier"),
            "diff_mean": diff.get("mean"), "diff_lo": diff_lo, "diff_hi": diff_hi,
            "trades": value.get("trades"), "pnl_per_trade": value.get("mean_pnl_per_trade"), "pnl_lo": pnl_lo, "pnl_hi": pnl_hi,
        })
    return pd.DataFrame(rows)
