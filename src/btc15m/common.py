from __future__ import annotations

import json
import math
import os
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(os.environ.get("BTC15M_DB", "data/btc15m_kalshi.sqlite3"))

# Bump when feature definitions or the data source change. Training only uses rows of the
# current version, so definitions never mix.
#   v1/v2 = Polymarket-era collectors (archived in legacy_polymarket/).
#   v3    = Kalshi KXBTC15M: strike = floor_strike (BRTI 60s average at open), executable
#           quotes from Kalshi's order book, Coinbase/Binance spot as the settlement proxy.
FEATURE_VERSION = 3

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
    "mkt_up_mid",
    "mkt_up_mid_change_15s",
    "mkt_spread",
    "mkt_book_imbalance",
    "mkt_quote_valid",
    "proxy_is_coinbase",
    "distance_z",
]

# Kalshi taker fee (standard markets; KXBTC15M reports fee_type "quadratic", fee_multiplier 1):
#   fee = ceil_to_cent(0.07 * contracts * P * (1 - P)), P in dollars. Resting (maker) orders are not
#   modeled. Checked 2026-12-06 against Kalshi's fee schedule as quoted by CFTC filings and
#   secondary sources; Kalshi's own page says to treat https://kalshi.com/fee-schedule as authoritative.
KALSHI_TAKER_FEE_COEFFICIENT = 0.07
REFERENCE_CONTRACTS = 100  # per-order cent rounding is evaluated at this size


def kalshi_order_fee(price: float, contracts: int = REFERENCE_CONTRACTS, coefficient: float = KALSHI_TAKER_FEE_COEFFICIENT, multiplier: float = 1.0) -> float:
    """Total taker fee in dollars for one order, rounded up to the next cent."""
    if not 0.0 < price < 1.0 or contracts <= 0:
        return 0.0
    raw = coefficient * multiplier * contracts * price * (1.0 - price)
    return math.ceil(round(raw * 100.0, 6)) / 100.0


def kalshi_taker_fee_per_share(price: float, contracts: int = REFERENCE_CONTRACTS, coefficient: float = KALSHI_TAKER_FEE_COEFFICIENT) -> float:
    return kalshi_order_fee(price, contracts, coefficient) / contracts if contracts > 0 else 0.0


def cost_per_share(
    price: float,
    *,
    fee_model: str = "kalshi",
    flat_fee_per_share: float = 0.0,
    slippage_per_share: float = 0.0,
    contracts: int = REFERENCE_CONTRACTS,
) -> float:
    """All-in cost per share above the displayed ask: slippage plus the taker fee on the filled price."""
    filled = min(price + slippage_per_share, 0.999)
    fee = kalshi_taker_fee_per_share(filled, contracts) if fee_model == "kalshi" else 0.0
    return slippage_per_share + fee + flat_fee_per_share


def expected_value_per_share(probability: float, ask: float, costs: float) -> float:
    """EV of buying one $1 binary share at `ask` with extra per-share `costs`."""
    return probability - ask - costs


def realized_profit_per_share(won: bool, ask: float, costs: float) -> float:
    return (1.0 if won else 0.0) - ask - costs


def distance_z(distance_bps: float, vol_60s_bps: float, seconds_to_close: float) -> float:
    """Distance to the strike in units of expected remaining move (zero-drift random walk)."""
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
            market_slug TEXT NOT NULL,          -- Kalshi market ticker, e.g. KXBTC15M-26DEC051915-15
            window_start_ts REAL NOT NULL,
            window_end_ts REAL NOT NULL,
            price_to_beat REAL NOT NULL,        -- Kalshi floor_strike
            spot_mid REAL,                      -- Binance BTCUSDT mid
            coinbase_mid REAL,
            oracle_current REAL,                -- unused on Kalshi (kept for schema compatibility)
            oracle_timestamp REAL,
            coinbase_timestamp REAL,
            quote_timestamp REAL,
            up_bid REAL,                        -- Yes bid
            up_ask REAL,                        -- Yes ask = 1 - best No bid
            down_bid REAL,                      -- No bid
            down_ask REAL,                      -- No ask = 1 - best Yes bid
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
    db.execute("CREATE INDEX IF NOT EXISTS idx_snapshots_market ON snapshots(market_slug, timestamp)")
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
    # Settlement averages the last 60 seconds, so subtract half that interval from the horizon.
    effective_seconds = max(seconds_to_close - 30.0, 1.0)
    forecast_sigma_bps = max(vol_60s_bps, 0.05) * math.sqrt(effective_seconds / 60.0)
    distance_bps = math.log(spot_mid / price_to_beat) * 10_000.0
    return min(max(normal_cdf(distance_bps / forecast_sigma_bps), 0.001), 0.999)
