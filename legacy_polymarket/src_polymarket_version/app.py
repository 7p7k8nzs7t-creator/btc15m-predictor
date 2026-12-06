from __future__ import annotations

import json
import math
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from .research import StrategyConfig, decide
from .common import (
    DB_PATH,
    FEATURE_VERSION,
    FEATURES,
    baseline_probability,
    connect_db,
    finite_features,
    market_slug_for_now,
    parse_jsonish,
    probability_from_model,
)


def fetch_event(slug: str) -> dict[str, Any]:
    url = f"https://gamma-api.polymarket.com/events/slug/{urllib.parse.quote(slug, safe='')}"
    request = urllib.request.Request(url, headers={"User-Agent": "btc15m-research/0.1"})
    with urllib.request.urlopen(request, timeout=8) as response:
        return json.loads(response.read().decode("utf-8"))


def latest_snapshot(slug: str) -> dict[str, Any] | None:
    db = connect_db(DB_PATH)
    row = db.execute(
        "SELECT * FROM snapshots WHERE market_slug = ? ORDER BY timestamp DESC LIMIT 1", (slug,)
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
            raise RuntimeError("This model uses an older feature set. Run btc15m-backtest to retrain it.")
        metrics_path = model_path.with_suffix(".metrics.json")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
        return payload["model"], int(payload.get("trained_markets", 0)), metrics, None
    except Exception as exc:  # Surface a damaged or incompatible local artifact in the UI.
        return None, 0, None, str(exc)


def passed_holdout_checks(model_path: str, metrics: dict[str, Any] | None, config: StrategyConfig) -> bool:
    """True only if the saved evaluation used exactly these settings and passed the conservative verdict.

    The verdict (computed by btc15m-backtest) requires enough windows, a better Brier score
    than the market mid, positive net PnL with bootstrap confidence, and walk-forward stability.
    """
    if not metrics or not (metrics.get("verdict") or {}).get("passed"):
        return False
    saved = metrics.get("config") or {}
    expected = config.as_dict()
    for key, value in expected.items():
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


def market_rules(event: dict[str, Any]) -> tuple[str, bool, list[float] | None]:
    markets = event.get("markets") or []
    if not markets:
        return "No market metadata returned.", False, None
    market = markets[0]
    rules = " ".join(
        str(market.get(field) or "")
        for field in ("description", "resolutionSource", "resolution_source")
    )
    valid = "chainlink" in rules.lower() and "twap" in rules.lower()
    prices = parse_jsonish(market.get("outcomePrices"), None)
    if prices is not None:
        try:
            prices = [float(value) for value in prices]
        except (TypeError, ValueError):
            prices = None
    return rules, valid, prices


def position_cost(probability: float, ask: float, fee: float, bankroll: float, cap_fraction: float) -> float:
    effective_price = ask + fee
    if bankroll <= 0 or effective_price >= 1 or probability <= effective_price:
        return 0.0
    full_kelly_fraction = (probability - effective_price) / (1.0 - effective_price)
    # Quarter Kelly, subject to a small configurable maximum share of bankroll.
    return bankroll * min(full_kelly_fraction * 0.25, cap_fraction)


st.set_page_config(page_title="BTC 15m Predictor", page_icon="₿", layout="wide")
st.title("BTC Up or Down 15m — research signal")
st.caption("Binance and Coinbase spot flow, Polymarket quotes, model value or a stretched-odds fade, and strict skip gates. No orders are placed.")

default_slug = market_slug_for_now()
market_slug = st.text_input("Polymarket event slug", value=default_slug, help="Example: btc-updown-15m-1796422500")
price_to_beat = st.number_input(
    "Opening Chainlink 60-second TWAP (Price to Beat)",
    min_value=0.0,
    value=0.0,
    step=10.0,
    format="%.2f",
    help="The collector captures this from PolyBolt when credentials are configured. Otherwise, enter the exact displayed value. Spot prices are not the settlement source.",
)
col_a, col_b, col_c = st.columns(3)
with col_a:
    min_edge = st.slider("Minimum edge after estimated costs", min_value=0.0, max_value=0.20, value=0.03, step=0.005)
with col_b:
    fee_model = st.selectbox("Fee model", options=("polymarket", "flat"), format_func=lambda v: "Polymarket taker 0.05·p·(1−p)" if v == "polymarket" else "No fee (flat 0)")
with col_c:
    max_spread = st.slider("Maximum Polymarket spread", min_value=0.0, max_value=0.25, value=0.05, step=0.005)
col_d, col_e = st.columns(2)
with col_d:
    slippage_per_share = st.number_input("Slippage estimate per share ($)", min_value=0.0, max_value=0.50, value=0.01, step=0.005, format="%.3f")
with col_e:
    min_volatility_bps = st.slider("Skip below 60s realized volatility (bps)", min_value=0.0, max_value=10.0, value=0.0, step=0.25)
coinflip_band = st.slider("Skip inside this 50/50 probability band", min_value=0.0, max_value=0.25, value=0.05, step=0.01)
min_trend_efficiency = st.slider("Skip choppy 60s moves below efficiency", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
strategy = st.selectbox("Entry setup", options=("value", "fade"), format_func=lambda value: "Model value vs. odds" if value == "value" else "Fade stretched odds")
fade_stretch = st.slider(
    "Fade only when Up odds are this far from 50/50",
    min_value=0.05,
    max_value=0.45,
    value=0.15,
    step=0.01,
    disabled=strategy != "fade",
)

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
model_validated = passed_holdout_checks(model_path, model_metrics, strategy_config)
if model_error:
    st.error(f"Could not load the local model: {model_error}")

try:
    event = fetch_event(market_slug)
    rules_text, rules_valid, _ = market_rules(event)
    if not rules_valid:
        st.warning("The event metadata does not explicitly show a Chainlink TWAP rule. Confirm the live Rules section before using this market.")
    with st.expander("Settlement rules currently listed for this event", expanded=False):
        st.write(rules_text or "No description found.")
except Exception as exc:
    event = None
    rules_valid = False
    st.warning(f"Could not fetch the event rules from Polymarket: {exc}")

@st.fragment(run_every="5s")
def live_panel() -> None:
    snapshot = latest_snapshot(market_slug)
    if snapshot is None:
        st.info("No live samples for this window yet. Start the collector; this dashboard refreshes every five seconds.")
        st.code(f"btc15m-collect --market-slug {market_slug}", language="bash")
        st.caption("Manual fallback: add `--price-to-beat <opening_twap>` if PolyBolt credentials are unavailable.")
        return

    features = dict(snapshot["features"])
    spot = float(snapshot["spot_mid"] or 0.0)
    oracle_current = float(snapshot["oracle_current"]) if snapshot.get("oracle_current") is not None else None
    up_bid = snapshot["up_bid"]
    up_ask = snapshot["up_ask"]
    down_bid = snapshot["down_bid"]
    down_ask = snapshot["down_ask"]
    remaining = max(float(snapshot["window_end_ts"]) - time.time(), 0.0)
    sample_age = max(time.time() - float(snapshot["timestamp"]), 0.0)
    quote_age = max(time.time() - float(snapshot["quote_timestamp"] or 0.0), 0.0)
    oracle_age = max(time.time() - float(snapshot["oracle_timestamp"] or 0.0), 0.0)
    coinbase_age = max(time.time() - float(snapshot["coinbase_timestamp"] or 0.0), 0.0)
    oracle_fresh = oracle_current is not None and oracle_age <= 5.0
    coinbase_fresh = (
        snapshot.get("coinbase_mid") is not None
        and coinbase_age <= 5.0
        and float(features.get("coinbase_is_fresh", 0.0)) >= 0.5
    )
    captured_beat = float(snapshot["price_to_beat"])
    beat = price_to_beat if price_to_beat > 0 else captured_beat
    beat_mismatch = price_to_beat > 0 and abs(price_to_beat - captured_beat) > 0.05
    settlement_price = oracle_current if oracle_fresh and oracle_current is not None else spot
    if settlement_price > 0 and beat > 0:
        features["distance_to_beat_bps"] = math.log(settlement_price / beat) * 10_000.0
    features["uses_oracle_twap"] = 1.0 if oracle_fresh else 0.0
    features["oracle_basis_bps"] = (
        math.log(spot / oracle_current) * 10_000.0
        if oracle_fresh and oracle_current is not None and spot > 0 else 0.0
    )

    if model is not None:
        probability_up = probability_from_model(model, features)
        probability_label = f"Logistic model · {trained_markets} training windows · {'holdout passed' if model_validated else 'holdout not passed'}"
    else:
        probability_up = baseline_probability(
            settlement_price,
            beat,
            float(features.get("realized_vol_60s_bps", 1.0)),
            remaining,
        )
        probability_label = "Uncalibrated zero-drift baseline · data capture only"

    decision_row = {
        **features,
        "up_bid": up_bid,
        "up_ask": up_ask,
        "down_bid": down_bid,
        "down_ask": down_ask,
    }
    candidate = decide(probability_up, decision_row, strategy_config)
    action = candidate["side"]
    skip_reason = candidate.get("reason")
    if (
        candidate["side"] == "SKIP"
        or sample_age > 10.0
        or quote_age > 10.0
        or not oracle_fresh
        or not coinbase_fresh
        or beat_mismatch
    ):
        action = "SKIP"
    decision_horizon = float((model_metrics or {}).get("decision_seconds_before_close", 60.0))
    probability_label_extra = ""
    tested_horizon_matches = abs(remaining - decision_horizon) <= 10.0
    if action != "SKIP" and not tested_horizon_matches:
        action = "WAIT FOR TESTED HORIZON"
    if model is None:
        action = "DATA CAPTURE ONLY"
    elif not rules_valid:
        action = "SKIP"
    elif not model_validated:
        action = "MODEL NOT VALIDATED"

    latest_time = pd.to_datetime(snapshot["timestamp"], unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S UTC")
    headline = st.columns(7)
    headline[0].metric("Model probability · Up", f"{probability_up:.1%}")
    headline[1].metric("Binance BTC/USDT", f"${spot:,.2f}")
    headline[2].metric("Coinbase BTC/USD", f"${float(snapshot['coinbase_mid']):,.2f}" if coinbase_fresh else "stale / missing")
    headline[3].metric("Chainlink 60s TWAP", f"${oracle_current:,.2f}" if oracle_fresh and oracle_current is not None else "stale / missing")
    headline[4].metric("Distance to beat", f"{features['distance_to_beat_bps']:+.2f} bps")
    headline[5].metric("10s RSI · 14", f"{features['rsi_10s_14']:.0f}")
    headline[6].metric("Time to close", f"{int(remaining // 60)}m {int(remaining % 60)}s")

    quotes = st.columns(4)
    quotes[0].metric("Up bid / ask", f"{up_bid if up_bid is not None else '—'} / {up_ask if up_ask is not None else '—'}")
    quotes[1].metric("Down bid / ask", f"{down_bid if down_bid is not None else '—'} / {down_ask if down_ask is not None else '—'}")
    quotes[2].metric("Estimated edge", f"{candidate['edge']:+.1%}" if candidate["edge"] is not None else "—")
    quotes[3].metric("Decision", action)
    if action == "SKIP":
        reasons = [skip_reason] if skip_reason else []
        if sample_age > 10.0: reasons.append("stale_sample")
        if quote_age > 10.0: reasons.append("stale_quote")
        if not oracle_fresh: reasons.append("oracle_missing")
        if not coinbase_fresh: reasons.append("coinbase_stale")
        if beat_mismatch: reasons.append("beat_mismatch")
        st.info("Abstaining: " + (", ".join(dict.fromkeys(reasons)) or "no qualifying side"))
    st.caption(f"{probability_label} · {strategy} setup · sample at {latest_time} · Binance age {sample_age:.1f}s · Coinbase age {coinbase_age:.1f}s · quote age {quote_age:.1f}s · oracle age {oracle_age:.1f}s")

    if model is None:
        st.warning("The baseline forecast is not validated and does not support a trade decision. Collect and label resolved windows, then run `btc15m-backtest`.")
    elif not model_validated:
        st.warning("The holdout has not passed for these exact settings: 100 training windows, 20 quoted holdout windows, better Brier score than market mid, and positive net profit on at least 20 signals. Re-run the backtest after changing strategy or costs. No position estimate is shown.")
    elif model_validated and action in {"UP", "DOWN"} and candidate["ask"] is not None:
        bankroll = st.number_input("Optional bankroll for a capped sizing estimate ($)", min_value=0.0, value=0.0, step=100.0)
        cap_fraction = st.slider("Maximum bankroll at risk per window", min_value=0.0005, max_value=0.01, value=0.0025, step=0.0005)
        if bankroll > 0:
            side = action
            cost = position_cost(
                probability_up if side == "UP" else 1 - probability_up,
                float(candidate["ask"]),
                float(candidate["costs"] or 0.0),
                bankroll,
                cap_fraction,
            )
            st.write(f"Quarter-Kelly cost cap for this one window: **${cost:,.2f}**. This is a research estimate, not an order.")
    if not rules_valid:
        st.error("Signal disabled: the fetched event did not confirm Chainlink TWAP settlement rules.")
    if beat_mismatch:
        st.error("Signal disabled: the entered opening TWAP differs from the captured reference by more than $0.05. Check the event's Price to Beat.")

    with st.expander("Features used by this sample"):
        st.dataframe(pd.DataFrame([features]), width="stretch", hide_index=True)


live_panel()
