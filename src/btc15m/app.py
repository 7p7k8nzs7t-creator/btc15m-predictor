"""Read-only Streamlit dashboard for the Kalshi KXBTC15M research project.

It never places orders and uses no Kalshi credentials: it reads the local collector database (opened
read-only), the saved research reports, and Kalshi's public market endpoint for the open window and its rules.
Everything that decides "act or abstain" lives in dashboard_data / research and is unit-tested.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from . import common, kalshi
from . import dashboard_data as dd
from .common import FEATURE_VERSION, FEATURES
from .research import StrategyConfig, decide

REFRESH = "5s"
BACKFILL_REPORT = "models/kalshi_backfill_report.json"
EXPLORE_REPORT = "models/kalshi_explore_report.json"
LOCAL_TZ = datetime.now().astimezone().tzinfo

# Series colors follow the entity, not the chart: blue = Kalshi market, orange = our model/baseline, aqua = BTC spot.
# Both sets were checked with the dataviz palette validator (dark surface passes all checks; on the light surface
# orange/aqua fall under 3:1 contrast, which is why every line also has a legend, a direct end label and a table view).
PALETTES = {
    "light": {"market": "#257de0", "model": "#f47230", "spot": "#00b894", "ink": "#31333f", "muted": "#6b7280"},
    "dark": {"market": "#338ced", "model": "#e76624", "spot": "#00a888", "ink": "#fafafa", "muted": "#a3a8b4"},
}


def palette() -> dict[str, str]:
    try:
        kind = st.context.theme.type
    except Exception:  # theme info is unavailable outside a browser session
        kind = "light"
    return PALETTES["dark" if kind == "dark" else "light"]


def clock(ts: float, with_date: bool = False) -> str:
    return datetime.fromtimestamp(float(ts), LOCAL_TZ).strftime("%b %d %H:%M %Z" if with_date else "%H:%M:%S %Z")


def px(value: Any, digits: int = 3) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):.{digits}f}"


def signed_usd(value: float) -> str:
    return f"{'+' if value >= 0 else '−'}${abs(value):,.2f}"


def mmss(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    return f"{seconds // 60}:{seconds % 60:02d}"


# --------------------------------------------------------------------------- model + validation gate


def _load_model_file(path: str, model_mtime: float, metrics_mtime: float) -> tuple[Any, int, dict[str, Any] | None]:
    payload = joblib.load(path)
    if payload.get("features") != FEATURES or payload.get("feature_version") != FEATURE_VERSION:
        raise RuntimeError("This model uses an older feature set or data source. Run btc15m-backtest to retrain it.")
    metrics_path = Path(path).with_suffix(".metrics.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    return payload["model"], int(payload.get("trained_markets", 0)), metrics


_cached_model = st.cache_resource(show_spinner=False)(_load_model_file)


def get_model(path: str) -> tuple[Any | None, int, dict[str, Any] | None, str | None]:
    model_path = Path(path)
    if not model_path.exists():
        return None, 0, None, None
    metrics_path = model_path.with_suffix(".metrics.json")
    try:
        model, trained, metrics = _cached_model(
            str(model_path), model_path.stat().st_mtime, metrics_path.stat().st_mtime if metrics_path.exists() else 0.0
        )
        return model, trained, metrics, None
    except Exception as exc:  # surface a damaged or incompatible local artifact in the UI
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


# --------------------------------------------------------------------------- cached public lookups / files


@st.cache_data(ttl=15, show_spinner=False)
def _open_window() -> dict[str, Any] | None:
    """Kalshi's KXBTC15M window that is open right now (short timeout: a slow API must not stall the page)."""
    try:
        markets = kalshi.get_json("/markets", {"series_ticker": kalshi.SERIES, "status": "open", "limit": 10}, timeout=4.0, retries=1).get("markets", [])
    except Exception:
        return None
    now = time.time()
    for market in markets:
        start, end = kalshi.parse_iso(market.get("open_time")), kalshi.parse_iso(market.get("close_time"))
        if start is not None and end is not None and start <= now < end:
            return market
    return None


def live_window() -> dict[str, Any] | None:
    market = _open_window()
    if market is not None:
        end = kalshi.parse_iso(market.get("close_time"))
        if end is not None and end <= time.time():  # the cached window just closed: look up its successor now
            _open_window.clear()
            market = _open_window()
    return market


@st.cache_data(ttl=60, show_spinner=False)
def market_rules(ticker: str) -> dict[str, Any]:
    try:
        market = kalshi.get_json(f"/markets/{urllib.parse.quote(ticker, safe='')}", timeout=4.0, retries=1)["market"]
    except Exception as exc:
        return {"ok": False, "valid": False, "error": f"{type(exc).__name__}: {exc}", "text": ""}
    return {"ok": True, "valid": kalshi.rules_are_expected(market), "text": kalshi.rules_text(market), "error": None}


@st.cache_data(ttl=20, show_spinner=False)
def recent_windows(limit: int) -> pd.DataFrame:
    return dd.recent_windows(limit)


@st.cache_data(show_spinner=False)
def _report(path: str, mtime: float) -> dict[str, Any] | None:
    return dd.load_report(path)


def report(path: str) -> dict[str, Any] | None:
    target = Path(path)
    return _report(path, target.stat().st_mtime if target.exists() else 0.0)


# --------------------------------------------------------------------------- sidebar: window + settings

st.set_page_config(page_title="BTC 15m · Kalshi research", page_icon="₿", layout="wide", initial_sidebar_state="auto")
# Static styling only: let metric labels and notes wrap and let values shrink on narrow panes instead of being cut off with "…".
st.markdown(
    """
    <style>
    div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] * { font-size: clamp(1.25rem, 2.2vw, 2.2rem) !important; }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *, [data-testid="stMetricDelta"], [data-testid="stMetricDelta"] * {
        white-space: normal !important; overflow: visible !important; text-overflow: clip !important; overflow-wrap: anywhere;
    }
    /* Side-by-side panels stack on narrow panes instead of being squeezed. */
    .st-key-charts [data-testid="stColumn"], .st-key-lower [data-testid="stColumn"] { min-width: 340px; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Window")
    windows_for_picker = recent_windows(40)
    picker_labels = {
        ticker: f"{clock(start, True)} · {result}"
        for ticker, start, result in zip(windows_for_picker["ticker"], windows_for_picker["window_start_ts"], windows_for_picker["result"])
    }
    picked = st.selectbox(
        "Show",
        options=[""] + list(windows_for_picker["ticker"]),
        format_func=lambda t: "Live: follow the open window" if not t else picker_labels.get(t, t),
        help="Live follows Kalshi's open KXBTC15M window and moves to the next one by itself. Pick a captured window to replay it (nothing is live then).",
    )

    st.header("Strategy and skip gates")
    strategy = st.selectbox("Entry setup", options=("value", "fade"), format_func=lambda v: "Model value vs. odds" if v == "value" else "Fade stretched odds")
    min_edge = st.slider("Minimum edge after estimated costs", min_value=0.0, max_value=0.20, value=0.03, step=0.005)
    fee_model = st.selectbox("Fee model", options=("kalshi", "flat"), format_func=lambda v: "Kalshi taker 0.07·p·(1−p)" if v == "kalshi" else "No fee")
    slippage_per_share = st.number_input("Slippage estimate per share ($)", min_value=0.0, max_value=0.50, value=0.01, step=0.005, format="%.3f")
    max_spread = st.slider("Maximum Kalshi spread", min_value=0.0, max_value=0.25, value=0.05, step=0.005)
    coinflip_band = st.slider("Skip inside this 50/50 probability band", min_value=0.0, max_value=0.25, value=0.05, step=0.01)
    min_volatility_bps = st.slider("Skip below 60s realized volatility (bps)", min_value=0.0, max_value=10.0, value=0.0, step=0.25)
    min_trend_efficiency = st.slider("Skip choppy 60s moves below efficiency", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
    fade_stretch = st.slider("Fade only when Yes odds are this far from 50/50", min_value=0.05, max_value=0.45, value=0.15, step=0.01, disabled=strategy != "fade")
    with st.expander("Optional sizing estimate"):
        st.caption("Only used if a validated signal ever fires. A research number, never an order.")
        bankroll = st.number_input("Bankroll ($)", min_value=0.0, value=0.0, step=100.0)
        cap_fraction = st.slider("Max bankroll at risk per window", min_value=0.0005, max_value=0.01, value=0.0025, step=0.0005, format="%.4f")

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
decision_horizon = float((model_metrics or {}).get("decision_seconds_before_close", 60.0))

with st.sidebar:
    st.header("Model")
    if model_error:
        st.error(f"Could not load the local model: {model_error}")
    elif model is None:
        st.write("No trained model saved yet. The charts use an uncalibrated zero-drift baseline.")
    else:
        st.write(f"Logistic model · {trained_markets} training windows · " + ("validation passed" if model_validated else "validation not passed"))
    st.caption("Read-only: no orders, no Kalshi credentials, database opened read-only.")


# --------------------------------------------------------------------------- charts


def _hover(d: pd.DataFrame, x: alt.X, tooltip: list[alt.Tooltip], muted: str) -> tuple[alt.Chart, alt.Chart, alt.Parameter]:
    nearest = alt.selection_point(name="hover", nearest=True, on="pointerover", fields=["minute"], empty=False, clear="pointerout")
    selectors = alt.Chart(d).mark_point().encode(x=x, opacity=alt.value(0)).add_params(nearest)
    rule = alt.Chart(d).mark_rule(color=muted, strokeWidth=1).encode(x=x, tooltip=tooltip).transform_filter(nearest)
    return selectors, rule, nearest


def probability_chart(frame: pd.DataFrame, colors: dict[str, str], market_label: str, model_label: str) -> alt.LayerChart:
    d = frame[["timestamp", "minute", "up_bid", "up_ask", "yes_mid", "p_shown"]].copy()
    d["clock"] = d["timestamp"].map(clock)
    x = alt.X("minute:Q", scale=alt.Scale(domain=[0, 15], nice=False), axis=alt.Axis(values=[0, 3, 6, 9, 12, 15], format="d", title="Minutes since the window opened"))
    y_scale = alt.Scale(domain=[0, 1])
    long = d.melt(id_vars=["minute", "clock"], value_vars=["yes_mid", "p_shown"], var_name="key", value_name="value")
    long["series"] = long["key"].map({"yes_mid": market_label, "p_shown": model_label})
    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=[market_label, model_label], range=[colors["market"], colors["model"]]),
        legend=alt.Legend(orient="top", title=None, symbolType="stroke", symbolStrokeWidth=3),
    )
    y = alt.Y("value:Q", scale=y_scale, axis=alt.Axis(format="%", title="Probability of Up (Yes)"))
    lines = alt.Chart(long.dropna(subset=["value"])).mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
    band = alt.Chart(d.dropna(subset=["up_bid", "up_ask"])).mark_area(opacity=0.2, color=colors["market"]).encode(
        x=x, y=alt.Y("up_bid:Q", scale=y_scale, title=None), y2="up_ask:Q"
    )
    coin = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color=colors["muted"], strokeDash=[2, 4], strokeWidth=1, opacity=0.7).encode(y=alt.Y("y:Q", scale=y_scale))
    settle = alt.Chart(pd.DataFrame({"a": [14.0], "b": [15.0]})).mark_rect(color=colors["muted"], opacity=0.10).encode(x=alt.X("a:Q", scale=alt.Scale(domain=[0, 15])), x2="b:Q")

    last = d.dropna(subset=["yes_mid", "p_shown"]).tail(1)
    layers = [settle, coin, band, lines]
    if not last.empty:
        mid, shown, minute = float(last["yes_mid"].iloc[0]), float(last["p_shown"].iloc[0]), float(last["minute"].iloc[0])
        near_end = minute > 11.5  # no room to the right of the last point: put the labels on its left instead
        ends = pd.DataFrame({
            "minute": [minute, minute],
            "y": dd.spread_labels([mid, shown]),
            "text": [f"Kalshi {mid:.1%}", f"{model_label.split(' P')[0]} {shown:.1%}"],
        })
        layers.append(
            alt.Chart(ends).mark_text(align="right" if near_end else "left", dx=-8 if near_end else 8, fontSize=12, color=colors["ink"]).encode(
                x=x, y=alt.Y("y:Q", scale=y_scale), text="text:N"
            )
        )
    tooltip = [
        alt.Tooltip("clock:N", title="Time"),
        alt.Tooltip("yes_mid:Q", title="Kalshi Yes mid", format=".1%"),
        alt.Tooltip("up_bid:Q", title="Yes bid", format=".3f"),
        alt.Tooltip("up_ask:Q", title="Yes ask", format=".3f"),
        alt.Tooltip("p_shown:Q", title=model_label, format=".1%"),
    ]
    selectors, rule, nearest = _hover(d, x, tooltip, colors["muted"])
    points = lines.mark_point(filled=True, size=45).encode(opacity=alt.condition(nearest, alt.value(1), alt.value(0)))
    return alt.layer(*layers, selectors, rule, points).properties(height=280)


def price_chart(frame: pd.DataFrame, strike: float, colors: dict[str, str]) -> alt.LayerChart:
    d = frame[["timestamp", "minute", "proxy_price", "distance_to_beat_bps"]].copy()
    d["clock"] = d["timestamp"].map(clock)
    x = alt.X("minute:Q", scale=alt.Scale(domain=[0, 15], nice=False), axis=alt.Axis(values=[0, 3, 6, 9, 12, 15], format="d", title="Minutes since the window opened"))
    y = alt.Y("proxy_price:Q", scale=alt.Scale(zero=False), axis=alt.Axis(format="$,.0f", title="BTC settlement proxy (USD)"))
    line = alt.Chart(d).mark_line(strokeWidth=2, color=colors["spot"]).encode(x=x, y=y)
    rule = alt.Chart(pd.DataFrame({"y": [strike]})).mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=colors["muted"]).encode(y=alt.Y("y:Q", scale=alt.Scale(zero=False)))
    # The price starts at the strike by construction, so the label goes at the right-hand end, on the side of the dashed line
    # away from the current price.
    above = bool(d["proxy_price"].iloc[-1] >= strike)
    strike_label = alt.Chart(pd.DataFrame({"minute": [14.9], "y": [strike], "text": [f"Strike ${strike:,.2f}"]})).mark_text(
        align="right", baseline="top" if above else "bottom", dy=5 if above else -5, fontSize=12, color=colors["ink"]
    ).encode(x=x, y=alt.Y("y:Q", scale=alt.Scale(zero=False)), text="text:N")
    last = d.tail(1)
    near_end = float(last["minute"].iloc[0]) > 11.5
    now_label = alt.Chart(pd.DataFrame({"minute": last["minute"], "y": last["proxy_price"], "text": [f"${float(last['proxy_price'].iloc[0]):,.2f}"]})).mark_text(
        align="right" if near_end else "left", dx=-8 if near_end else 8, dy=-9 if near_end else 0, fontSize=12, color=colors["ink"]
    ).encode(x=x, y=alt.Y("y:Q", scale=alt.Scale(zero=False)), text="text:N")
    tooltip = [
        alt.Tooltip("clock:N", title="Time"),
        alt.Tooltip("proxy_price:Q", title="Proxy price", format="$,.2f"),
        alt.Tooltip("distance_to_beat_bps:Q", title="Distance to strike (bps)", format="+.1f"),
    ]
    selectors, hover_rule, nearest = _hover(d, x, tooltip, colors["muted"])
    point = line.mark_point(filled=True, size=45, color=colors["spot"]).encode(opacity=alt.condition(nearest, alt.value(1), alt.value(0)))
    return alt.layer(rule, line, strike_label, now_label, selectors, hover_rule, point).properties(height=280)


def interval_chart(table: pd.DataFrame, value: str, lo: str, hi: str, x_title: str, colors: dict[str, str], fmt: str) -> alt.LayerChart:
    d = table[["horizon_s", value, lo, hi]].dropna().copy()
    d["horizon"] = d["horizon_s"].map(lambda s: f"T−{int(s)} s")
    y = alt.Y("horizon:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False))
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color=colors["muted"], strokeDash=[4, 3]).encode(x="x:Q")
    span = alt.Chart(d).mark_rule(strokeWidth=2, color=colors["model"]).encode(
        y=y, x=alt.X(f"{lo}:Q", title=x_title, scale=alt.Scale(padding=14)), x2=f"{hi}:Q",
    )
    dots = alt.Chart(d).mark_point(filled=True, size=80, color=colors["model"], opacity=1).encode(
        y=y, x=f"{value}:Q",
        tooltip=[alt.Tooltip("horizon:N", title="Horizon"), alt.Tooltip(f"{value}:Q", title="Estimate", format=fmt),
                 alt.Tooltip(f"{lo}:Q", title="95% low", format=fmt), alt.Tooltip(f"{hi}:Q", title="95% high", format=fmt)],
    )
    return alt.layer(zero, span, dots).properties(height=190)


# --------------------------------------------------------------------------- live tab

ACTION_COPY = {
    "DATA CAPTURE ONLY": ("info", "No trained model is saved yet, so this page shows an uncalibrated zero-drift baseline next to Kalshi's own price. It makes no trade recommendation."),
    "MODEL NOT VALIDATED": ("info", "A model is saved, but it has not passed the held-out checks for these exact settings. Its probabilities are for research only and no signal is shown."),
    "WAIT FOR TESTED HORIZON": ("warning", "The validated setup was only tested close to its decision time, so there is no signal outside that moment."),
    "SKIP": ("warning", "At least one gate says to abstain. The checklist below shows which."),
    "UP": ("success", "Research signal only, not an order: the validated model sees positive edge on Yes (Up) after fees and slippage. This dashboard never places orders."),
    "DOWN": ("success", "Research signal only, not an order: the validated model sees positive edge on No (Down) after fees and slippage. This dashboard never places orders."),
    "PAST WINDOW": ("info", "A captured window replayed from the database. Nothing on this tab is live and no signal is produced."),
}


def checklist_frame(checks: list[dict[str, Any]]) -> pd.DataFrame:
    status = {True: "✓ clear", False: "✕ blocks a signal", None: "— not evaluated"}
    return pd.DataFrame([{"Check": c["check"], "Status": status[c["ok"]], "Now": c["now"], "Needed": c["needed"]} for c in checks])


def render_live(frame: pd.DataFrame, ticker: str, window: dict[str, Any] | None, health: dict[str, Any], now: float, replay: bool) -> None:
    colors = palette()
    if frame.empty:
        if ticker:
            st.info(f"Window {ticker} has no stored samples yet. The collector waits up to a minute for Kalshi to publish the strike, then samples every 5 seconds.")
        else:
            st.info("No data yet. Start the collector, then this tab fills in by itself.")
        if health["status"] != "live":
            st.code("./start.sh   # or: btc15m-collect --continuous", language="bash")
        return

    frame = dd.with_model_probability(frame, model)
    probability_column = "p_model" if model is not None else "p_baseline"
    frame["p_shown"] = frame[probability_column]
    row = frame.iloc[-1]
    probability_up = float(row[probability_column])
    reference_now = float(row["timestamp"]) if replay else now

    def age(value: Any) -> float:
        return max(reference_now - float(value), 0.0) if pd.notna(value) else math.inf

    sample_age, quote_age = age(row["timestamp"]), age(row["quote_timestamp"])
    # Coinbase freshness is judged when the sample was taken, exactly as in the backtest; how old the sample is gets its own gate.
    # (Measuring it against the wall clock would flag a perfectly good sample as stale whenever it is more than ~5 s old.)
    coinbase_age = float(row["coinbase_age"]) if pd.notna(row["coinbase_age"]) else math.inf
    coinbase_fresh = bool(pd.notna(row["coinbase_mid"]) and coinbase_age <= dd.COINBASE_FRESH_SECONDS and row["coinbase_is_fresh"] >= 0.5)
    rules = market_rules(ticker)
    rules_valid = bool(rules["ok"] and rules["valid"])
    window_end = float(row["window_end_ts"])
    remaining = max(window_end - reference_now, 0.0)
    strike = float(row["price_to_beat"])

    candidate = decide(probability_up, row, strategy_config)
    action, reasons = dd.final_action(
        candidate, sample_age=sample_age, quote_age=quote_age, coinbase_fresh=coinbase_fresh, rules_valid=rules_valid,
        remaining=remaining, decision_horizon=decision_horizon, model_present=model is not None, model_validated=model_validated,
    )
    checks = dd.gate_checklist(
        probability_up, row, candidate, strategy_config, sample_age=sample_age, quote_age=quote_age, coinbase_age=coinbase_age,
        coinbase_fresh=coinbase_fresh, rules_valid=rules_valid, remaining=remaining, decision_horizon=decision_horizon,
        model_present=model is not None, model_validated=model_validated,
    )
    headline = "PAST WINDOW" if replay else action
    kind, message = ACTION_COPY[headline]

    # ---- status header
    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        st.subheader(headline if not replay else "Past window (replay)")
        getattr(st, kind)(message)
    with right:
        st.markdown(f"**Window** `{ticker}`")
        outcome = frame["label_up"].dropna()
        if replay:
            st.write("Result: " + ("**Up (Yes)**" if len(outcome) and outcome.iloc[-1] == 1 else "**Down (No)**" if len(outcome) else "not labeled yet"))
            st.write(f"Opened {clock(row['window_start_ts'], True)} · closed {clock(window_end)}")
        else:
            st.write(f"Closes {clock(window_end)} · **{mmss(remaining)}** left")
        if health["status"] == "live":
            st.badge("Collector live", icon=":material/check_circle:", color="green")
        else:
            st.badge(f"Collector {health['status']}", icon=":material/warning:", color="red")

    if not replay and sample_age > dd.FRESH_SECONDS:
        st.error(f"The newest stored sample is {sample_age:.0f} s old, so nothing below is current. Open the Collector & data tab.")
    if not rules["ok"]:
        st.warning(f"Could not confirm this window's settlement rules with Kalshi ({rules['error']}). Signals stay disabled until they are confirmed.")
    elif not rules["valid"]:
        st.warning("This market's rules do not match the BRTI 60-second-average contract the model was built for. Signals are disabled.")

    # ---- headline numbers
    yes_mid = row["yes_mid"]
    p_label = "Model P(Up)" if model is not None else "Baseline P(Up)"
    r1 = st.columns(3)
    r1[0].metric("Kalshi Yes (mid)", f"{yes_mid:.1%}" if pd.notna(yes_mid) else "—", delta=f"bid {px(row['up_bid'])} · ask {px(row['up_ask'])}", delta_color="off", delta_arrow="off", border=True,
                 help="What the market says the chance of Up is. Yes pays $1 if the BRTI 60-second average at close is at or above the opening average.")
    r1[1].metric(p_label, f"{probability_up:.1%}", delta="uncalibrated · not validated" if (model is None or not model_validated) else "validated setup", delta_color="off", delta_arrow="off", border=True,
                 help="Zero-drift random-walk baseline until a model passes validation. It is not a forecast anyone should trade.")
    gap = (probability_up - float(yes_mid)) * 100 if pd.notna(yes_mid) else None
    r1[2].metric(f"{p_label.split()[0]} − Kalshi", f"{gap:+.1f} pts" if gap is not None else "—", border=True,
                 help="A gap alone is not an edge. On ~45 days of Kalshi history the market mid had a lower Brier score than every spot-based model and the zero-drift baseline at all four tested horizons, so a large gap usually means the baseline is wrong, not that the market is.")
    r2 = st.columns(3)
    distance = float(row["distance_to_beat_bps"])
    r2[0].metric("Distance to strike", f"{distance:+.1f} bps", delta=f"{signed_usd(float(row['proxy_price']) - strike)} vs ${strike:,.2f}", delta_color="off", delta_arrow="off", border=True,
                 help="Settlement proxy minus Kalshi's published strike (the BRTI 60-second average at the window's open).")
    r2[1].metric("Time to close" + (" (at last sample)" if replay else ""), mmss(remaining), delta=f"closes {clock(window_end)}", delta_color="off", delta_arrow="off", border=True)
    edge = candidate["edge"]
    r2[2].metric("Edge after costs", f"{edge:+.1%}" if edge is not None else "—",
                 delta=(f"{candidate.get('candidate_side', '—')} @ {candidate['ask']:.3f}, costs {candidate['costs']:.3f}" + ("" if model is not None and model_validated else " · unvalidated"))
                 if candidate.get("ask") is not None else None,
                 delta_color="off", delta_arrow="off", border=True,
                 help="Expected profit per $1 share at the displayed ask after the Kalshi taker fee and the slippage setting, if the probability above were right.")

    # ---- charts
    market_label = "Kalshi Yes price (mid)"
    model_label = "Model P(Up)" if model is not None else "Baseline P(Up)"
    with st.container(key="charts"):
        left, right = st.columns([3, 2])
    with left:
        st.markdown("**Kalshi's price vs. our probability**")
        st.altair_chart(probability_chart(frame, colors, market_label, model_label), width="stretch")
        st.caption(
            "Band = Yes bid to ask. Dotted line = 50%. Shaded strip = the final 60 s that settle the contract."
            + (" The baseline is an uncalibrated zero-drift random walk, not a forecast." if model is None else "")
        )
    with right:
        st.markdown("**BTC settlement proxy vs. the strike**")
        st.altair_chart(price_chart(frame, strike, colors), width="stretch")
        st.caption("Above the dashed strike line the contract is currently in the money for Yes. Settlement is CF Benchmarks BRTI: the line is Coinbase (about 1 bp from BRTI) when fresh, otherwise Binance with its measured level offset removed.")
    with st.expander("Table view of the chart data"):
        table = frame[["timestamp", "minute", "up_bid", "up_ask", "yes_mid", "p_shown", "proxy_price", "distance_to_beat_bps"]].copy()
        table.insert(0, "time", table.pop("timestamp").map(clock))
        st.dataframe(table.rename(columns={"p_shown": model_label}), width="stretch", hide_index=True)

    # ---- why it abstains
    with st.container(key="lower"):
        gates_col, side_col = st.columns([3, 2])
    with gates_col:
        st.markdown("**Abstention checklist (every gate, latest sample)**")
        st.dataframe(checklist_frame(checks), width="stretch", hide_index=True, height=(len(checks) + 1) * 35 + 3)
        if reasons and not replay:
            st.caption("Skip reasons right now: " + ", ".join(dd.REASON_TEXT.get(r, r) for r in reasons))
    with side_col:
        st.markdown("**Kalshi quotes**")
        quotes = pd.DataFrame({"Side": ["Yes (Up)", "No (Down)"], "Bid": [row["up_bid"], row["down_bid"]], "Ask": [row["up_ask"], row["down_ask"]]})
        quotes["Spread"] = quotes["Ask"] - quotes["Bid"]
        st.dataframe(quotes, width="stretch", hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("Bid", "Ask", "Spread")})
        st.markdown("**How often each gate blocked this window**")
        summary = dd.skip_summary(dd.window_decisions(frame, probability_column, strategy_config))
        summary["share"] = summary["share"] * 100.0
        st.dataframe(
            summary, width="stretch", hide_index=True,
            column_config={"gate": "Outcome", "samples": st.column_config.NumberColumn("Samples"), "share": st.column_config.ProgressColumn("Share", min_value=0, max_value=100, format="%d%%")},
        )
        st.caption("Only the first failing gate is counted per sample, as in the decision logic. The settings in the sidebar apply.")

    if action in {"UP", "DOWN"} and candidate["ask"] is not None and bankroll > 0 and not replay:
        side_probability = probability_up if action == "UP" else 1 - probability_up
        cost = position_cost(side_probability, float(candidate["ask"]), float(candidate["costs"] or 0.0), bankroll, cap_fraction)
        st.write(f"Quarter-Kelly cost cap for this one window: **${cost:,.2f}**. This is a research estimate, not an order.")

    with st.expander("Settlement rules listed by Kalshi for this market"):
        st.write(rules["text"] or "No rules text returned.")
    with st.expander("Features used by the latest sample"):
        st.dataframe(pd.DataFrame([row[FEATURES].astype(float)]), width="stretch", hide_index=True)


# --------------------------------------------------------------------------- collector & data tab


def render_health(health: dict[str, Any], frame: pd.DataFrame, now: float) -> None:
    status = health["status"]
    labels = {"live": ("Collector live", "green", ":material/check_circle:"), "stalled": ("Collector paused or stalled", "orange", ":material/pause_circle:"),
              "offline": ("Collector offline", "red", ":material/error:"), "no_data": ("No data yet", "gray", ":material/hourglass_empty:")}
    text, color, icon = labels[status]
    st.badge(text, icon=icon, color=color)
    if status in {"stalled", "offline", "no_data"}:
        age = health["sample_age"]
        st.warning(
            ("No sample has ever been stored. " if age is None else f"The newest sample is {age:.0f} s old. A pause of up to a minute is normal at a window boundary. ")
            + "If it persists, start or restart the collector:"
        )
        st.code("./start.sh   # starts the collector and this dashboard if they are not already running\nbtc15m-collect --continuous", language="bash")

    c = st.columns(4)
    c[0].metric("Newest sample", f"{health['sample_age']:.1f} s ago" if health["sample_age"] is not None else "—", border=True)
    c[1].metric("Samples stored", f"{health['snapshots']:,}", border=True)
    c[2].metric("Windows captured", f"{health['windows']:,}", delta=f"{health['pending_windows']} awaiting label", delta_color="off", delta_arrow="off", border=True)
    c[3].metric("Database size", f"{health['db_bytes'] / 1e6:.1f} MB", border=True, help=str(common.DB_PATH))

    st.markdown("**This window's sampling quality**")
    wh = dd.window_health(frame)
    if wh["samples"] == 0:
        st.caption("No samples for the selected window yet.")
    else:
        w = st.columns(4)
        w[0].metric("Samples", f"{wh['samples']} of ~{wh['expected']:.0f}", delta=f"coverage {wh['coverage']:.0%}", delta_color="off", delta_arrow="off", border=True,
                    help="Expected = one sample every 5 s between this window's first and last stored sample.")
        w[1].metric("Longest gap", f"{wh['max_gap']:.0f} s", delta=f"{wh['gaps_over_15s']} gaps over 15 s", delta_color="off", delta_arrow="off", border=True)
        w[2].metric("Coinbase fresh", f"{wh['coinbase_fresh_share']:.0%}", delta=f"{wh['flow_gap_samples']} samples with a feed gap", delta_color="off", delta_arrow="off", border=True)
        w[3].metric("Proxy from Coinbase", f"{wh['coinbase_proxy_share']:.0%}", delta=f"valid Kalshi quote {wh['quote_valid_share']:.0%}", delta_color="off", delta_arrow="off", border=True,
                    help="The rest of the time the proxy is Binance with its measured offset removed.")
        if wh["first_minute"] > 0.5:
            st.caption(f"The collector's first sample in this window was at minute {wh['first_minute']:.1f}; earlier minutes were not captured.")

    st.markdown("**Progress toward a live-data verdict**")
    needed = dd.required_labeled_windows()
    have = health["labeled_current_version"]
    st.progress(min(have / needed, 1.0), text=f"{have} of ~{needed} labeled windows (feature version {FEATURE_VERSION})")
    days_left = max(needed - have, 0) / 96.0
    st.caption(
        f"`btc15m-backtest` needs at least {dd.MIN_TRAIN_WINDOWS} training and {dd.MIN_TEST_WINDOWS} held-out windows, which is about {needed} at its default 70/30 split. "
        f"Kalshi opens 96 windows a day, so roughly {days_left:.1f} more days of uninterrupted collection; more may be needed to reach 30 simulated trades. "
        "Until then the saved 45-day Kalshi history (Evidence tab) is the only out-of-sample evidence."
    )

    st.markdown("**Recent windows**")
    recent = recent_windows(16)
    if recent.empty:
        st.caption("Nothing captured yet.")
    else:
        view = pd.DataFrame({
            "Opened": recent["window_start_ts"].map(lambda t: clock(t, True)),
            "Ticker": recent["ticker"],
            "Strike": recent["strike"],
            "Samples": recent["samples"],
            "Coverage": recent["coverage"] * 100.0,
            "Last Yes mid": recent["last_yes_mid"],
            "Result": recent["result"],
        })
        st.dataframe(view, width="stretch", hide_index=True, column_config={
            "Strike": st.column_config.NumberColumn(format="$%.2f"),
            "Coverage": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
            "Last Yes mid": st.column_config.NumberColumn(format="%.3f"),
        })
    st.caption(
        "Sources: Binance spot (data-stream.binance.vision), Coinbase level-2 + trades, Kalshi public REST order book every 2 s, "
        "sampled every 5 s. All public, no credentials. Settlement is CF Benchmarks BRTI, so spot prices are a proxy."
    )


# --------------------------------------------------------------------------- evidence tab


def render_evidence(health: dict[str, Any]) -> None:
    colors = palette()
    backfill = dd.backfill_rows(report(BACKFILL_REPORT))
    explore = dd.explore_rows(report(EXPLORE_REPORT))
    if backfill.empty:
        st.info("No saved research report yet. Run `btc15m-backfill --days 45` to test the model on Kalshi's public history.")
    else:
        passed = backfill[backfill["passed"]]
        if passed.empty:
            st.warning(
                "**No edge found over Kalshi's own price.** On the held-out final 30% of ~45 days of Kalshi history, the spot-based models never beat the market mid on "
                "Brier score by a significant margin, and no strategy had positive net PnL per trade after Kalshi's fee and 1¢ slippage. Research use only."
            )
        else:
            horizons = ", ".join(f"T−{h} s" for h in passed["horizon_s"])
            st.warning(f"Some horizons passed the pre-set checks ({horizons}). That is necessary, not sufficient: confirm on fresh live data before believing it.")

        st.markdown("**Probability accuracy, held-out windows (Brier score, lower is better)**")
        brier = backfill[["horizon_s", "test_windows", "market_brier", "model_brier", "spot_market_brier", "baseline_brier", "climatology_brier"]].rename(columns={
            "horizon_s": "Seconds before close", "test_windows": "Held-out windows", "market_brier": "Kalshi mid", "model_brier": "Spot model",
            "spot_market_brier": "Spot + market model", "baseline_brier": "Zero-drift baseline", "climatology_brier": "Always base rate"})
        st.dataframe(brier, width="stretch", hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.4f") for c in brier.columns[2:]})

        left, right = st.columns(2)
        with left:
            st.markdown("**Spot model minus Kalshi mid, Brier (95% interval)**")
            st.altair_chart(interval_chart(backfill, "diff_mean", "diff_lo", "diff_hi", "Positive = model is worse than the market", colors, "+.4f"), width="stretch")
            st.caption("An interval entirely left of zero would mean the model beats Kalshi's price. None does.")
        with right:
            st.markdown("**Net PnL per trade, value strategy, 1¢ slippage (95% interval)**")
            st.altair_chart(interval_chart(backfill, "pnl_per_trade", "pnl_lo", "pnl_hi", "Dollars per $1 share, after Kalshi's fee and slippage", colors, "+.3f"), width="stretch")
            st.caption("Intervals that include zero cannot be told apart from no edge.")

        st.markdown("**Verdict by horizon**")
        verdict = backfill[["horizon_s", "trades", "pnl_per_trade", "max_drawdown", "passed", "reasons"]].rename(columns={
            "horizon_s": "Seconds before close", "trades": "Simulated trades", "pnl_per_trade": "Net PnL / trade ($)", "max_drawdown": "Max drawdown ($ per share)",
            "passed": "Passed", "reasons": "Why not"})
        st.dataframe(verdict, width="stretch", hide_index=True, column_config={
            "Net PnL / trade ($)": st.column_config.NumberColumn(format="%+.4f"), "Max drawdown ($ per share)": st.column_config.NumberColumn(format="%.2f")})

    if not explore.empty:
        st.markdown("**Pre-registered search for a better model (holdout scored once)**")
        view = explore[["horizon_s", "chosen_on_validation", "holdout_windows", "market_brier", "model_brier", "diff_mean", "diff_lo", "diff_hi", "trades", "pnl_per_trade"]].rename(columns={
            "horizon_s": "Seconds before close", "chosen_on_validation": "Model picked on validation", "holdout_windows": "Holdout windows", "market_brier": "Kalshi mid Brier",
            "model_brier": "Model Brier", "diff_mean": "Difference", "diff_lo": "98.3% low", "diff_hi": "98.3% high", "trades": "Trades", "pnl_per_trade": "Net PnL / trade ($)"})
        st.dataframe(view, width="stretch", hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.4f") for c in ("Kalshi mid Brier", "Model Brier", "Difference", "98.3% low", "98.3% high", "Net PnL / trade ($)")})
        st.caption("Six candidate models and three edge thresholds were compared on validation only; the final 30% was scored once. Intervals are widened for the three horizons examined.")

    st.markdown("**Live-data backtest (features only the collector can record)**")
    if model_metrics is None:
        needed = dd.required_labeled_windows()
        st.info(f"Not run yet: {health['labeled_current_version']} of ~{needed} labeled live windows collected. Coinbase flow/book and Kalshi order-book features have no public history, so they can only be judged on the collector's own data.")
    else:
        verdict = model_metrics.get("verdict") or {}
        (st.success if verdict.get("passed") else st.warning)(
            ("Passed the conservative checks. Still research only." if verdict.get("passed") else "Not validated: " + "; ".join(verdict.get("reasons") or ["no verdict stored"]))
        )
        st.caption(f"{model_metrics.get('train_windows', '?')} training and {model_metrics.get('test_windows', '?')} held-out windows.")

    with st.expander("What counts as evidence here"):
        st.markdown(
            "- Strict time order: train on the past, validate next, score the final slice once. No random splits, and neighbouring windows are embargoed.\n"
            "- The benchmark is Kalshi's own price, not a coin flip. Beating 50% means nothing when the market is already at 90%.\n"
            "- Costs: Kalshi's taker fee `0.07·p·(1−p)` per contract, rounded up to the cent per 100-contract order, plus a slippage assumption.\n"
            "- A verdict needs 100+ training and 100+ held-out windows, a better Brier score than the market mid, positive net PnL per trade with a 95% bootstrap interval, "
            "and positive PnL in at least two thirds of walk-forward folds.\n"
            "- History has Binance prices only; Binance reads ~13–17 bps above BRTI, so distance to the strike is anchored to Binance's own pre-open average there."
        )


# --------------------------------------------------------------------------- page

st.title("Kalshi BTC 15-minute — research dashboard")
st.caption("Is there any edge over Kalshi's own price? Read-only: no orders, no Kalshi credentials. Refreshes every 5 seconds.")


@st.fragment(run_every=REFRESH)
def dashboard() -> None:
    now = time.time()
    health = dd.collector_health(now=now)
    replay = bool(picked)
    window = None if replay else live_window()
    ticker = picked if replay else (window["ticker"] if window else (health["last_ticker"] or ""))
    frame = dd.window_frame(ticker) if ticker else pd.DataFrame()
    live_tab, health_tab, evidence_tab = st.tabs(["Live window", "Collector & data", "Evidence"])
    with live_tab:
        render_live(frame, ticker, window, health, now, replay)
    with health_tab:
        render_health(health, frame, now)
    with evidence_tab:
        render_evidence(health)


dashboard()
