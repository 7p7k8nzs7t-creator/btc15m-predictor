from __future__ import annotations

import json
import math
import os
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(os.environ.get("BTC15M_DB", "data/btc15m.sqlite3"))

# Bump when feature definitions change. v1 = original collector (mixed trade/mid
# price series, Coinbase level2 that no longer streams without auth). v2 = mid-only
# momentum/volatility, level2_batch, quote-valid flag, distance_z. Training uses
# only rows from the current version so old and new definitions never mix.
FEATURE_VERSION = 2

FEATURES = [
    "spot_return_5s_bps",
    "spot_return_10s_bps",
    "spot_return_15s_bps",
    "spot_return_30s_bps",
    "spot_return_60s_bps",
    "rsi_10s_14",
    "trend_efficiency_60s",
    "taker_imbalance_15s",
    "taker_imbalance_60s",
    "book_imbalance",
    "spot_spread_bps",
    "realized_vol_60s_bps",
    "coinbase_return_5s_bps",
    "coinbase_return_15s_bps",
    "coinbase_taker_imbalance_15s",
    "coinbase_book_imbalance_top10",
    "coinbase_is_fresh",
    "coinbase_flow_gap_detected",
    "coinbase_minus_binance_return_5s_bps",
    "distance_to_beat_bps",
    "seconds_to_close",
    "poly_up_mid",
    "poly_up_mid_change_15s",
    "poly_spread",
    "uses_oracle_twap",
    "oracle_basis_bps",
    "poly_quote_valid",
    "distance_z",
]

# Polymarket charges takers on BTC 15m markets: fee = shares * rate * p * (1 - p),
# paid in USDC (docs.polymarket.com/trading/fees, checked 2026-12-05; the live
# market's feeSchedule showed rate 0.05, exponent 1, takerOnly). Re-check before use.
POLYMARKET_BTC15M_TAKER_FEE_RATE = 0.05


def polymarket_taker_fee_per_share(price: float, rate: float = POLYMARKET_BTC15M_TAKER_FEE_RATE) -> float:
    if not 0.0 < price < 1.0:
        return 0.0
    return round(rate * price * (1.0 - price), 5)


def cost_per_share(
    price: float,
    *,
    fee_model: str = "polymarket",
    flat_fee_per_share: float = 0.0,
    slippage_per_share: float = 0.0,
    fee_rate: float = POLYMARKET_BTC15M_TAKER_FEE_RATE,
) -> float:
    """All-in cost per share above the quoted ask: slippage plus the taker fee on the filled price."""
    filled = min(price + slippage_per_share, 0.999)
    fee = polymarket_taker_fee_per_share(filled, fee_rate) if fee_model == "polymarket" else 0.0
    return slippage_per_share + fee + flat_fee_per_share


def expected_value_per_share(probability: float, ask: float, costs: float) -> float:
    """EV of buying one $1 binary share at `ask` with extra per-share `costs`."""
    return probability - ask - costs


def realized_profit_per_share(won: bool, ask: float, costs: float) -> float:
    return (1.0 if won else 0.0) - ask - costs


def distance_z(distance_bps: float, vol_60s_bps: float, seconds_to_close: float) -> float:
    """Distance to the beat in units of expected remaining move (zero-drift random walk)."""
    horizon = max(seconds_to_close - 30.0, 1.0)
    sigma = max(vol_60s_bps, 0.5) * math.sqrt(horizon / 60.0)
    return distance_bps / sigma


def connect_db(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp REAL NOT NULL,
            market_slug TEXT NOT NULL,
            window_start_ts REAL NOT NULL,
            window_end_ts REAL NOT NULL,
            price_to_beat REAL NOT NULL,
            spot_mid REAL,
            coinbase_mid REAL,
            oracle_current REAL,
            oracle_timestamp REAL,
            coinbase_timestamp REAL,
            quote_timestamp REAL,
            up_bid REAL,
            up_ask REAL,
            down_bid REAL,
            down_ask REAL,
            features_json TEXT NOT NULL,
            label_up INTEGER,
            UNIQUE(market_slug, timestamp)
        )
        """
    )
    columns = {row[1] for row in db.execute("PRAGMA table_info(snapshots)").fetchall()}
    for name, sql_type in (
        ("quote_timestamp", "REAL"),
        ("oracle_current", "REAL"),
        ("oracle_timestamp", "REAL"),
        ("coinbase_mid", "REAL"),
        ("coinbase_timestamp", "REAL"),
        ("price_to_beat_source", "TEXT"),
        ("feature_version", "INTEGER"),
        ("label_source", "TEXT"),
    ):
        if name not in columns:
            db.execute(f"ALTER TABLE snapshots ADD COLUMN {name} {sql_type}")
    db.execute(
        "CREATE INDEX IF NOT EXISTS idx_snapshots_market ON snapshots(market_slug, timestamp)"
    )
    db.commit()
    return db


def finite_features(features: dict[str, Any]) -> dict[str, float]:
    features = dict(features)
    try:
        # Always derived from the stored components so training and live inference agree.
        features["distance_z"] = distance_z(
            float(features.get("distance_to_beat_bps") or 0.0),
            float(features.get("realized_vol_60s_bps") or 0.0),
            float(features.get("seconds_to_close") or 0.0),
        )
    except (TypeError, ValueError):
        features["distance_z"] = 0.0
    clean: dict[str, float] = {}
    for key in FEATURES:
        raw = features.get(key)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.0
        clean[key] = value if math.isfinite(value) else 0.0
    return clean


def insert_snapshot(db: sqlite3.Connection, row: dict[str, Any]) -> None:
    db.execute(
        """
        INSERT OR IGNORE INTO snapshots (
            timestamp, market_slug, window_start_ts, window_end_ts, price_to_beat,
            spot_mid, coinbase_mid, oracle_current, oracle_timestamp, coinbase_timestamp,
            quote_timestamp, up_bid, up_ask,
            down_bid, down_ask, features_json, price_to_beat_source, feature_version, label_up
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
        """,
        (
            row["timestamp"],
            row["market_slug"],
            row["window_start_ts"],
            row["window_end_ts"],
            row["price_to_beat"],
            row.get("spot_mid"),
            row.get("coinbase_mid"),
            row.get("oracle_current"),
            row.get("oracle_timestamp"),
            row.get("coinbase_timestamp"),
            row.get("quote_timestamp"),
            row.get("up_bid"),
            row.get("up_ask"),
            row.get("down_bid"),
            row.get("down_ask"),
            json.dumps(finite_features(row["features"]), separators=(",", ":")),
            row.get("price_to_beat_source"),
            FEATURE_VERSION,
        ),
    )
    db.commit()


def market_slug_for_now(now: float | None = None) -> str:
    import time

    current = now if now is not None else time.time()
    start = int(current // 900) * 900
    return f"btc-updown-15m-{start}"


def parse_jsonish(value: Any, fallback: Any = None) -> Any:
    if value is None:
        return fallback
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return fallback
    return fallback


def probability_from_model(model: Any, features: dict[str, Any]) -> float:
    import pandas as pd

    row = finite_features(features)
    probability = float(model.predict_proba(pd.DataFrame([row], columns=FEATURES))[0, 1])
    return min(max(probability, 0.001), 0.999)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def baseline_probability(spot_mid: float, price_to_beat: float, vol_60s_bps: float, seconds_to_close: float) -> float:
    """Uncalibrated zero-drift Brownian baseline; it is not a trained forecast."""
    if spot_mid <= 0 or price_to_beat <= 0:
        return 0.5
    # End-of-window settlement uses a short TWAP. Subtract half that averaging
    # interval from the remaining horizon when the market is more than 60s away.
    effective_seconds = max(seconds_to_close - 30.0, 1.0)
    forecast_sigma_bps = max(vol_60s_bps, 0.05) * math.sqrt(effective_seconds / 60.0)
    distance_bps = math.log(spot_mid / price_to_beat) * 10_000.0
    return min(max(normal_cdf(distance_bps / forecast_sigma_bps), 0.001), 0.999)


def gamma_price_to_beat(event: dict[str, Any]) -> float | None:
    """Opening Chainlink 60s TWAP that Polymarket publishes in eventMetadata, once set."""
    meta = parse_jsonish(event.get("eventMetadata"), {}) or {}
    try:
        value = float(meta.get("priceToBeat"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def gamma_final_price(event: dict[str, Any]) -> float | None:
    meta = parse_jsonish(event.get("eventMetadata"), {}) or {}
    try:
        value = float(meta.get("finalPrice"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def quote_edge(probability_up: float, up_ask: float | None, down_ask: float | None, fees_per_share: float = 0.0) -> dict[str, Any]:
    """Expected value per share at the displayed ask, before sizing or execution."""
    result: dict[str, Any] = {"side": "SKIP", "edge": None, "price": None}
    candidates = []
    if up_ask is not None and 0 < up_ask < 1:
        candidates.append((probability_up - up_ask - fees_per_share, "UP", up_ask))
    probability_down = 1.0 - probability_up
    if down_ask is not None and 0 < down_ask < 1:
        candidates.append((probability_down - down_ask - fees_per_share, "DOWN", down_ask))
    if candidates:
        edge, side, price = max(candidates)
        result.update({"side": side, "edge": edge, "price": price})
    return result
