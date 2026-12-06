"""Synthetic collector rows shared by the dashboard tests."""

import math

from btc15m.common import FEATURES

START = 1_800_000_000.0


def sample(ticker, start, offset, *, bid=0.45, ask=0.46, distance=5.0, strike=43_000.0, vol=2.0, coinbase_fresh=1.0):
    ts = start + offset
    features = {name: 0.0 for name in FEATURES}
    features.update(
        distance_to_beat_bps=distance,
        realized_vol_60s_bps=vol,
        seconds_to_close=900.0 - offset,
        coinbase_is_fresh=coinbase_fresh,
        proxy_is_coinbase=1.0,
        mkt_quote_valid=1.0,
        mkt_up_mid=(bid + ask) / 2,
        trend_efficiency_60s=0.5,
    )
    proxy = strike * math.exp(distance / 1e4)
    return {
        "timestamp": ts, "market_slug": ticker, "window_start_ts": start, "window_end_ts": start + 900.0,
        "price_to_beat": strike, "spot_mid": proxy * 1.0015, "coinbase_mid": proxy,
        "coinbase_timestamp": ts - 0.2, "quote_timestamp": ts - 0.5,
        "up_bid": bid, "up_ask": ask, "down_bid": round(1 - ask, 3), "down_ask": round(1 - bid, 3),
        "features": features, "price_to_beat_source": "kalshi_floor_strike",
    }
