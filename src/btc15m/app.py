from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from . import kalshi
from .common import (
    DB_PATH,
    FEATURE_VERSION,
    FEATURES,
    baseline_probability,
    connect_db,
    finite_features,
    parse_jsonish,
    probability_from_model,
)
from .research import StrategyConfig, decide


def latest_snapshot(ticker: str) -> dict[str, Any] | None:
    db = connect_db(DB_PATH)
    row = db.execute(
        "SELECT * FROM snapshots WHERE market_slug = ? ORDER BY timestamp DESC LIMIT 1", (ticker,)
    ).fetchone()
    db.close()
    if row is None:
        return None
    result = dict(row)
    result["features"] = finite_features(parse_jsonish(result.pop("features_json"), {}))
    return result


def get_model(path: str) -> tuple[Any | None, int, dict[str, Any] | None, str | None]:
    model_path = Path(path)
    if not model_path.exists():
        return None, 0, None, None
    try:
        payload = joblib.load(model_path)
        if payload.get("features") != FEATURES or payload.get("feature_version") != FEATURE_VERSION:
            raise RuntimeError("This model uses an older feature set or data source. Run btc15m-backtest to retrain it.")
        metrics_path = model_path.with_suffix(".metrics.json")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
        return payload["model"], int(payload.get("trained_markets", 0)), metrics, None
    except Exception as exc:  # Surface a damaged or incompatible local artifact in the UI.
        return None, 0, None, str(exc)


def passed_holdout_checks(metrics: dict[str, Any] | None, config: StrategyConfig) -> bool:
    """True only if the saved evaluation used exactly these settings and passed the conservative verdict.

    The verdict (computed by btc15m-backtest) requires enough windows, a better Brier score
    than the market mid, positive net PnL with bootstrap confidence, and walk-forward stability.
    """
    if not metrics or not (metrics.get("verdict") or {}).get("passed"):
        return False
    saved = metrics.get("config") or {}
    for key, value in config.as_dict().items():
        if key == "require_live_flags":
            continue
        if key == "fade_stretch" and config.strategy != "fade":
            continue
        stored = saved.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if stored is None or not math.isclose(float(stored), float(value), rel_tol=0.0, abs_tol=1e-9):
                return False
        elif stored != value:
            return False
    return True


def position_cost(probability: float, ask: float, fee: float, bankroll: float, cap_fraction: float) -> float:
    effective_price = ask + fee
    if bankroll <= 0 or effective_price >= 1 or probability <= effective_price:
        return 0.0
    full_kelly_fraction = (probability - effective_price) / (1.0 - effective_price)
    # Quarter Kelly, subject to a small configurable maximum share of bankroll.
    return bankroll * min(full_kelly_fraction * 0.25, cap_fraction)


st.set_page_config(page_title="BTC 15m · Kalshi research", page_icon="₿", layout="wide")
st.title("Kalshi BTC 15-minute — research signal")
st.caption(
    "Binance and Coinbase spot flow, Kalshi KXBTC15M quotes, model value or a stretched-odds fade, and strict skip gates. "
    "Read-only: this app cannot place orders and uses no Kalshi credentials."
)

try:
    current = kalshi.current_market()
except Exception:
    current = None
default_ticker = current["ticker"] if current else ""
ticker = st.text_input("Kalshi market ticker", value=default_ticker, help="Example: KXBTC15M-26DEC051915-15 (defaults to the window open now)")

col_a, col_b, col_c = st.columns(3)
with col_a:
    min_edge = st.slider("Minimum edge after estimated costs", min_value=0.0, max_value=0.20, value=0.03, step=0.005)
with col_b:
    fee_model = st.selectbox("Fee model", options=("kalshi", "flat"), format_func=lambda v: "Kalshi taker 0.07·p·(1−p)" if v == "kalshi" else "No fee")
with col_c:
    max_spread = st.slider("Maximum Kalshi spread", min_value=0.0, max_value=0.25, value=0.05, step=0.005)
col_d, col_e = st.columns(2)
with col_d:
    slippage_per_share = st.number_input("Slippage estimate per share ($)", min_value=0.0, max_value=0.50, value=0.01, step=0.005, format="%.3f")
with col_e:
    min_volatility_bps = st.slider("Skip below 60s realized volatility (bps)", min_value=0.0, max_value=10.0, value=0.0, step=0.25)
coinflip_band = st.slider("Skip inside this 50/50 probability band", min_value=0.0, max_value=0.25, value=0.05, step=0.01)
min_trend_efficiency = st.slider("Skip choppy 60s moves below efficiency", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
strategy = st.selectbox("Entry setup", options=("value", "fade"), format_func=lambda value: "Model value vs. odds" if value == "value" else "Fade stretched odds")
fade_stretch = st.slider("Fade only when Yes odds are this far from 50/50", min_value=0.05, max_value=0.45, value=0.15, step=0.01, disabled=strategy != "fade")

model_path = os.environ.get("BTC15M_MODEL", "models/btc15m_logistic.joblib")
model, trained_markets, model_metrics, model_error = get_model(model_path)
strategy_config = StrategyConfig(
    strategy=strategy,
    min_edge=min_edge,
    fee_model=fee_model,
    flat_fee_per_share=0.0,
    slippage_per_share=slippage_per_share,
    coinflip_band=coinflip_band,
    max_spread=max_spread,
    min_volatility_bps=min_volatility_bps,
    min_trend_efficiency=min_trend_efficiency,
    fade_stretch=fade_stretch,
)
model_validated = passed_holdout_checks(model_metrics, strategy_config)
if model_error:
    st.error(f"Could not load the local model: {model_error}")

rules_valid = False
if ticker:
    try:
        market = kalshi.fetch_market(ticker)
        rules_valid = kalshi.rules_are_expected(market)
        if not rules_valid:
            st.warning("This market's rules do not match the BRTI 60-second-average contract the model was built for. Signals are disabled.")
        with st.expander("Settlement rules listed by Kalshi for this market", expanded=False):
            st.write(kalshi.rules_text(market) or "No rules text returned.")
    except Exception as exc:
        st.warning(f"Could not fetch the market from Kalshi: {exc}")


@st.fragment(run_every="5s")
def live_panel() -> None:
    if not ticker:
        st.info("No KXBTC15M window is open right now. Enter a ticker once one opens.")
        return
    snapshot = latest_snapshot(ticker)
    if snapshot is None:
        st.info("No live samples for this window yet. Start the collector; this dashboard refreshes every five seconds.")
        st.code("btc15m-collect --continuous", language="bash")
        return

    features = dict(snapshot["features"])
    spot = float(snapshot["spot_mid"] or 0.0)
    now = time.time()
    up_bid, up_ask = snapshot["up_bid"], snapshot["up_ask"]
    down_bid, down_ask = snapshot["down_bid"], snapshot["down_ask"]
    remaining = max(float(snapshot["window_end_ts"]) - now, 0.0)
    sample_age = max(now - float(snapshot["timestamp"]), 0.0)
    quote_age = max(now - float(snapshot["quote_timestamp"] or 0.0), 0.0)
    coinbase_age = max(now - float(snapshot["coinbase_timestamp"] or 0.0), 0.0)
    coinbase_fresh = (
        snapshot.get("coinbase_mid") is not None and coinbase_age <= 5.0 and float(features.get("coinbase_is_fresh", 0.0)) >= 0.5
    )
    strike = float(snapshot["price_to_beat"])
    proxy_price = float(snapshot["coinbase_mid"]) if coinbase_fresh else spot

    if model is not None:
        probability_up = probability_from_model(model, features)
        probability_label = f"Logistic model · {trained_markets} training windows · {'validation passed' if model_validated else 'validation not passed'}"
    else:
        probability_up = baseline_probability(proxy_price, strike, float(features.get("realized_vol_60s_bps", 1.0)), remaining)
        probability_label = "Uncalibrated zero-drift baseline · data capture only"

    decision_row = {**features, "up_bid": up_bid, "up_ask": up_ask, "down_bid": down_bid, "down_ask": down_ask}
    candidate = decide(probability_up, decision_row, strategy_config)
    action = candidate["side"]
    reasons = [candidate["reason"]] if candidate.get("reason") else []
    if sample_age > 10.0:
        reasons.append("stale_sample")
    if quote_age > 10.0:
        reasons.append("stale_quote")
    if not coinbase_fresh:
        reasons.append("coinbase_stale")
    if not rules_valid:
        reasons.append("rules_not_confirmed")
    if action != "SKIP" and (sample_age > 10.0 or quote_age > 10.0 or not coinbase_fresh or not rules_valid):
        action = "SKIP"
    decision_horizon = float((model_metrics or {}).get("decision_seconds_before_close", 60.0))
    if action != "SKIP" and abs(remaining - decision_horizon) > 10.0:
        action = "WAIT FOR TESTED HORIZON"
    if model is None:
        action = "DATA CAPTURE ONLY"
    elif not model_validated:
        action = "MODEL NOT VALIDATED"

    latest_time = pd.to_datetime(snapshot["timestamp"], unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S UTC")
    headline = st.columns(7)
    headline[0].metric("Model probability · Up (Yes)", f"{probability_up:.1%}")
    headline[1].metric("Binance BTC/USDT", f"${spot:,.2f}")
    headline[2].metric("Coinbase BTC/USD", f"${float(snapshot['coinbase_mid']):,.2f}" if coinbase_fresh else "stale / missing")
    headline[3].metric("Kalshi strike (BRTI 60s avg at open)", f"${strike:,.2f}")
    headline[4].metric("Proxy distance to strike", f"{features['distance_to_beat_bps']:+.2f} bps")
    headline[5].metric("10s RSI · 14", f"{features['rsi_10s_14']:.0f}")
    headline[6].metric("Time to close", f"{int(remaining // 60)}m {int(remaining % 60)}s")

    quotes = st.columns(4)
    quotes[0].metric("Yes bid / ask", f"{up_bid if up_bid is not None else '—'} / {up_ask if up_ask is not None else '—'}")
    quotes[1].metric("No bid / ask", f"{down_bid if down_bid is not None else '—'} / {down_ask if down_ask is not None else '—'}")
    quotes[2].metric("Estimated edge after costs", f"{candidate['edge']:+.1%}" if candidate["edge"] is not None else "—")
    quotes[3].metric("Decision", action)
    if reasons:
        st.info("Abstaining reasons: " + ", ".join(dict.fromkeys(reasons)))
    st.caption(
        f"{probability_label} · {strategy} setup · sample at {latest_time} · Binance age {sample_age:.1f}s · "
        f"Coinbase age {coinbase_age:.1f}s · quote age {quote_age:.1f}s · "
        "Settlement is CF Benchmarks BRTI; spot is a proxy (Coinbase ≈ BRTI within ~1 bp; Binance reads ~17 bps high and is offset-corrected only as a fallback)."
    )

    if model is None:
        st.warning("The baseline forecast is not validated and does not support a trade decision. Collect and label resolved windows, then run `btc15m-backtest`.")
    elif not model_validated:
        st.warning(
            "The saved backtest has not passed its verdict for these exact settings (needs 100+ training and 100+ held-out live windows, "
            "better Brier than the Kalshi mid, positive net PnL with 95% confidence, and walk-forward stability). No position estimate is shown."
        )
    elif action in {"UP", "DOWN"} and candidate["ask"] is not None:
        bankroll = st.number_input("Optional bankroll for a capped sizing estimate ($)", min_value=0.0, value=0.0, step=100.0)
        cap_fraction = st.slider("Maximum bankroll at risk per window", min_value=0.0005, max_value=0.01, value=0.0025, step=0.0005)
        if bankroll > 0:
            side_probability = probability_up if action == "UP" else 1 - probability_up
            cost = position_cost(side_probability, float(candidate["ask"]), float(candidate["costs"] or 0.0), bankroll, cap_fraction)
            st.write(f"Quarter-Kelly cost cap for this one window: **${cost:,.2f}**. This is a research estimate, not an order.")

    with st.expander("Features used by this sample"):
        st.dataframe(pd.DataFrame([features]), width="stretch", hide_index=True)


live_panel()
