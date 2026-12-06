from __future__ import annotations

import argparse
import asyncio
import heapq
import json
import math
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from typing import Any

import websockets

from .common import DB_PATH, connect_db, gamma_price_to_beat, insert_snapshot, market_slug_for_now, parse_jsonish

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
# stream.binance.com returns HTTP 451 from restricted regions (including the US).
# data-stream.binance.vision is Binance's public market-data-only endpoint with the
# same stream payloads. Override with BTC15M_BINANCE_WS if needed.
BINANCE_WS = os.environ.get(
    "BTC15M_BINANCE_WS",
    "wss://data-stream.binance.vision/stream?streams=btcusdt@aggTrade/btcusdt@bookTicker",
)
COINBASE_WS = "wss://ws-feed.exchange.coinbase.com"
POLYBOLT_WS = "wss://ws-live-v2.polymarket.com/ws"


def get_json(url: str, timeout: float = 8.0) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "btc15m-research/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def polybolt_credentials() -> dict[str, str] | None:
    values = {
        "apiKey": os.environ.get("POLYMARKET_API_KEY", ""),
        "secret": os.environ.get("POLYMARKET_API_SECRET", ""),
        "passphrase": os.environ.get("POLYMARKET_PASSPHRASE", ""),
        "chainlink_api_key": os.environ.get("CHAINLINK_API_KEY", ""),
    }
    return values if all(values.values()) else None


def nearest_oracle_price(prices: deque[tuple[float, float]], target_ts: float, tolerance: float) -> tuple[float, float] | None:
    candidates = [point for point in prices if abs(point[0] - target_ts) <= tolerance]
    return min(candidates, key=lambda point: abs(point[0] - target_ts)) if candidates else None


def latest_oracle_price(prices: deque[tuple[float, float]]) -> tuple[float, float] | None:
    return max(prices, key=lambda point: point[0]) if prices else None


async def stream_chainlink_twap(
    end_ts: float,
    prices: deque[tuple[float, float]],
    state: dict[str, Any],
    credentials: dict[str, str],
) -> None:
    """Stream Polymarket's 60s Chainlink TWAP via authenticated PolyBolt."""
    delay = 1.0
    while time.time() < end_ts:
        try:
            async with websockets.connect(POLYBOLT_WS, ping_interval=20, ping_timeout=20, close_timeout=5) as ws:
                await ws.send(json.dumps({
                    "op": "auth",
                    "rid": "btc15m-auth",
                    "auth": {
                        "apiKey": credentials["apiKey"],
                        "secret": credentials["secret"],
                        "passphrase": credentials["passphrase"],
                    },
                    "chainlink_api_key": credentials["chainlink_api_key"],
                }))
                authenticated = False
                for _ in range(8):
                    acknowledgement = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
                    if acknowledgement.get("op") == "authed":
                        authenticated = True
                        break
                    if acknowledgement.get("op") == "error":
                        raise RuntimeError(f"PolyBolt authentication failed: {acknowledgement.get('code')}")
                if not authenticated:
                    raise RuntimeError("PolyBolt did not acknowledge authentication.")

                await ws.send(json.dumps({
                    "op": "subscribe",
                    "rid": "btc15m-twap",
                    "subscriptions": [{
                        "channel": "price.crypto.twap",
                        "filter": {"symbol": "btcusd", "window_seconds": 60, "provider": "chainlink"},
                    }],
                }))
                state["connected"] = True
                async for raw in ws:
                    message = json.loads(raw)
                    if message.get("op") == "error":
                        raise RuntimeError(f"PolyBolt subscription failed: {message.get('code')}")
                    if message.get("channel") != "price.crypto.twap":
                        continue
                    payload = message.get("payload") or {}
                    points = payload.get("data") or [] if message.get("snapshot") else [payload]
                    for point in points:
                        timestamp_ms = point.get("timestamp")
                        value = point.get("full_accuracy_value") or point.get("value")
                        if timestamp_ms is None or value is None:
                            continue
                        price = float(value)
                        if price > 0:
                            prices.append((float(timestamp_ms) / 1000.0, price))
                    state["last_update"] = time.time()
                    state["dropped"] = int(state.get("dropped", 0)) + int(message.get("dropped") or 0)
                    if message.get("dropped"):
                        print("PolyBolt reported dropped frames; inspect the stream before trusting this window.")
                    if time.time() >= end_ts:
                        break
            if time.time() < end_ts:
                state["connected"] = False
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2.0, 15.0)
        except (OSError, TimeoutError, websockets.WebSocketException, RuntimeError, ValueError) as exc:
            state["connected"] = False
            state["error"] = str(exc)
            if time.time() < end_ts:
                print(f"Chainlink TWAP stream issue: {exc}; reconnecting.")
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2.0, 15.0)


def load_market(slug: str) -> dict[str, Any]:
    event = get_json(f"{GAMMA}/events/slug/{urllib.parse.quote(slug, safe='')}")
    markets = event.get("markets") or []
    if not markets:
        raise RuntimeError(f"No market found for event slug {slug!r}.")
    market = markets[0]
    rules = " ".join(str(market.get(field) or "") for field in ("description", "resolutionSource", "resolution_source"))
    if "chainlink" not in rules.lower() or "twap" not in rules.lower():
        raise RuntimeError(
            "The fetched market rules do not clearly specify a Chainlink TWAP. "
            "Read the live Rules section and do not collect this market under a mismatched label."
        )
    outcomes = parse_jsonish(market.get("outcomes"), []) or []
    tokens = parse_jsonish(market.get("clobTokenIds"), None)
    if tokens is None:
        tokens = parse_jsonish(market.get("positionIds"), []) or []
    if isinstance(tokens, dict):
        up_token = tokens.get("Up") or tokens.get("up")
        down_token = tokens.get("Down") or tokens.get("down")
    else:
        outcome_names = [str(item).lower() for item in outcomes]
        up_index = outcome_names.index("up") if "up" in outcome_names else 0
        down_index = outcome_names.index("down") if "down" in outcome_names else 1
        up_token = tokens[up_index] if len(tokens) > up_index else None
        down_token = tokens[down_index] if len(tokens) > down_index else None
    return {
        "event": event,
        "market": market,
        "up_token": str(up_token) if up_token else None,
        "down_token": str(down_token) if down_token else None,
        "rules": rules,
    }


def best_quote(token_id: str | None) -> tuple[float | None, float | None]:
    if not token_id:
        return None, None
    query = urllib.parse.urlencode({"token_id": token_id})
    book = get_json(f"{CLOB}/book?{query}")
    bids = book.get("bids") or []
    asks = book.get("asks") or []
    bid = max((float(level["price"]) for level in bids), default=None)
    ask = min((float(level["price"]) for level in asks), default=None)
    return bid, ask


def rolling_return(prices: deque[tuple[float, float]], now: float, seconds: float) -> float:
    """Log return in bps over `seconds`; 0 until the buffer actually covers the horizon."""
    if not prices:
        return 0.0
    current = prices[-1][1]
    target = now - seconds
    if prices[0][0] > target + 1.0:
        return 0.0
    # Last observation at or before the target time (no look-ahead into the horizon).
    reference = next((price for stamp, price in reversed(prices) if stamp <= target), prices[0][1])
    return math.log(current / reference) * 10_000.0 if reference > 0 and current > 0 else 0.0


def realized_vol_bps(prices: deque[tuple[float, float]], now: float) -> float:
    recent = [(stamp, price) for stamp, price in prices if stamp >= now - 60.0 and price > 0]
    returns = [math.log(recent[i][1] / recent[i - 1][1]) for i in range(1, len(recent))]
    if len(returns) < 2:
        return 1.0
    return math.sqrt(sum(value * value for value in returns)) * 10_000.0


def trend_efficiency(prices: deque[tuple[float, float]], now: float, seconds: float = 60.0) -> float:
    recent = [(stamp, price) for stamp, price in prices if stamp >= now - seconds and price > 0]
    if len(recent) < 2:
        return 0.0
    returns = [math.log(recent[i][1] / recent[i - 1][1]) for i in range(1, len(recent))]
    path_length = sum(abs(value) for value in returns)
    return min(abs(sum(returns)) / path_length, 1.0) if path_length > 0 else 0.0


def rolling_delta(points: deque[tuple[float, float]], now: float, seconds: float) -> float:
    if not points:
        return 0.0
    reference = next((value for stamp, value in reversed(points) if stamp <= now - seconds), None)
    return points[-1][1] - reference if reference is not None else 0.0


def rsi_from_10s_closes(prices: deque[tuple[float, float]], now: float, period: int = 14) -> float:
    """RSI on completed 10-second bins; neutral until 14 full changes exist."""
    completed_bin = int(now // 10.0) - 1
    closes_by_bin: dict[int, float] = {}
    for stamp, price in prices:
        bucket = int(stamp // 10.0)
        if bucket <= completed_bin and price > 0:
            closes_by_bin[bucket] = price
    final_bins = list(range(completed_bin - period, completed_bin + 1))
    if any(bucket not in closes_by_bin for bucket in final_bins):
        return 50.0
    closes = [closes_by_bin[bucket] for bucket in final_bins]
    gains = [max(closes[i] - closes[i - 1], 0.0) for i in range(1, len(closes))]
    losses = [max(closes[i - 1] - closes[i], 0.0) for i in range(1, len(closes))]
    average_gain = sum(gains) / period
    average_loss = sum(losses) / period
    if average_loss == 0:
        return 100.0 if average_gain > 0 else 50.0
    return 100.0 - (100.0 / (1.0 + average_gain / average_loss))


def top_book(books: dict[str, dict[float, float]], levels: int = 10) -> tuple[float | None, float | None, float]:
    bids = heapq.nlargest(levels, books.get("buy", {}).items(), key=lambda item: item[0])
    asks = heapq.nsmallest(levels, books.get("sell", {}).items(), key=lambda item: item[0])
    bid = bids[0][0] if bids else None
    ask = asks[0][0] if asks else None
    bid_depth = sum(size for _, size in bids)
    ask_depth = sum(size for _, size in asks)
    total = bid_depth + ask_depth
    imbalance = (bid_depth - ask_depth) / total if total > 0 else 0.0
    return bid, ask, imbalance


async def stream_coinbase(
    end_ts: float,
    trades: deque[tuple[float, float, float, float]],
    prices: deque[tuple[float, float]],
    books: dict[str, dict[float, float]],
    state: dict[str, Any],
) -> None:
    """Stream public Coinbase Exchange matches and a synchronized L2 book."""
    delay = 1.0
    while time.time() < end_ts:
        try:
            async with websockets.connect(COINBASE_WS, ping_interval=20, ping_timeout=20, close_timeout=5) as ws:
                state["connected"] = True
                state["error"] = None
                await ws.send(json.dumps({
                    "type": "subscribe",
                    "product_ids": ["BTC-USD"],
                    # Unauthenticated `level2` is rejected ("now require authentication");
                    # `level2_batch` carries the same snapshot/l2update messages batched.
                    "channels": ["level2_batch", "matches", "heartbeat"],
                }))
                async for raw in ws:
                    now = time.time()
                    if now >= end_ts:
                        break
                    message = json.loads(raw)
                    message_type = message.get("type")
                    if message_type == "error":
                        raise RuntimeError(f"Coinbase rejected the subscription: {message.get('message')} {message.get('reason')}")
                    if message_type == "snapshot" and message.get("product_id") == "BTC-USD":
                        books["buy"] = {float(price): float(size) for price, size in message.get("bids", []) if float(size) > 0}
                        books["sell"] = {float(price): float(size) for price, size in message.get("asks", []) if float(size) > 0}
                        state["book_at"] = now
                    elif message_type == "l2update" and message.get("product_id") == "BTC-USD":
                        for side, price_text, size_text in message.get("changes", []):
                            side = "buy" if str(side).lower() == "buy" else "sell"
                            price, size = float(price_text), float(size_text)
                            if size <= 0:
                                books[side].pop(price, None)
                            else:
                                books[side][price] = size
                        state["book_at"] = now
                    elif message_type == "heartbeat" and message.get("product_id") == "BTC-USD":
                        state["heartbeat_at"] = now
                        state["last_trade_id"] = message.get("last_trade_id")
                    elif message_type in {"match", "last_match"} and message.get("product_id") == "BTC-USD":
                        if message_type == "last_match":
                            state["last_match_id"] = int(message.get("trade_id", 0))
                            continue
                        trade_id = int(message.get("trade_id", 0))
                        previous_trade_id = int(state.get("last_match_id") or 0)
                        if previous_trade_id and trade_id > previous_trade_id + 1:
                            state["flow_gap_detected"] = True
                            print(f"Coinbase match gap detected ({previous_trade_id} to {trade_id}); Coinbase flow is incomplete for this window.")
                        state["last_match_id"] = trade_id
                        price = float(message["price"])
                        size = float(message["size"])
                        volume = price * size
                        # Coinbase match.side is the maker side; invert it for aggressor flow.
                        signed_volume = volume if str(message.get("side", "")).lower() == "sell" else -volume
                        trades.append((now, price, signed_volume, volume))

                    if message_type in {"snapshot", "l2update"}:
                        bid, ask, depth_imbalance = top_book(books)
                        if bid is not None and ask is not None and ask >= bid:
                            prices.append((now, (bid + ask) / 2.0))
                            state["mid"] = (bid + ask) / 2.0
                            state["updated_at"] = now
                            state["depth_imbalance_top10"] = depth_imbalance
                if time.time() < end_ts:
                    if state.get("last_match_id") is not None:
                        state["flow_gap_detected"] = True
                    state["connected"] = False
                    await asyncio.sleep(delay + random.random())
                    delay = min(delay * 2.0, 15.0)
        except (OSError, TimeoutError, websockets.WebSocketException, ValueError, KeyError, RuntimeError) as exc:
            if state.get("last_match_id") is not None:
                state["flow_gap_detected"] = True
            state["connected"] = False
            state["error"] = str(exc)
            if time.time() < end_ts:
                print(f"Coinbase feed issue: {exc}; reconnecting.")
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2.0, 15.0)


def fetch_gamma_price_to_beat(slug: str) -> float | None:
    try:
        event = get_json(f"{GAMMA}/events/slug/{urllib.parse.quote(slug, safe='')}")
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        print(f"Could not read Polymarket event metadata: {exc}")
        return None
    return gamma_price_to_beat(event)


async def wait_for_gamma_price_to_beat(slug: str, start_ts: float, wait_seconds: float) -> float | None:
    """Poll Gamma until the window has started and the opening TWAP is published."""
    deadline = max(time.time(), start_ts) + wait_seconds
    while True:
        if time.time() >= start_ts:
            value = await asyncio.to_thread(fetch_gamma_price_to_beat, slug)
            if value is not None:
                return value
        if time.time() >= deadline:
            return None
        await asyncio.sleep(3.0)


async def collect(args: argparse.Namespace) -> None:
    slug = args.market_slug or market_slug_for_now()
    try:
        start_ts = float(slug.rsplit("-", 1)[1])
    except (IndexError, ValueError) as exc:
        raise RuntimeError("Market slug must end in the event start timestamp, e.g. btc-updown-15m-1796422500") from exc
    end_ts = start_ts + 900.0
    if args.price_to_beat is not None and args.price_to_beat <= 0:
        raise RuntimeError("--price-to-beat must be a positive Chainlink opening TWAP")
    market_info = load_market(slug)
    if not market_info["up_token"] or not market_info["down_token"]:
        raise RuntimeError("Could not identify Up and Down outcome IDs from the Polymarket event.")

    credentials = polybolt_credentials()

    oracle_prices: deque[tuple[float, float]] = deque(maxlen=2_000)
    oracle_state: dict[str, Any] = {"connected": False, "last_update": 0.0, "dropped": 0, "error": None}
    oracle_task = None
    if credentials is not None:
        oracle_task = asyncio.create_task(stream_chainlink_twap(end_ts, oracle_prices, oracle_state, credentials))
        wait_until = min(max(time.time() + 8.0, start_ts + args.oracle_tolerance_seconds), end_ts)
        while time.time() < wait_until and nearest_oracle_price(oracle_prices, start_ts, args.oracle_tolerance_seconds) is None:
            await asyncio.sleep(0.1)

    opening_oracle = nearest_oracle_price(oracle_prices, start_ts, args.oracle_tolerance_seconds)
    gamma_beat = await wait_for_gamma_price_to_beat(slug, start_ts, args.beat_wait_seconds)
    price_to_beat_source = None
    if opening_oracle is not None:
        price_to_beat = opening_oracle[1]
        price_to_beat_source = "polybolt_chainlink_twap"
        print(f"Opening Chainlink 60s TWAP captured at {opening_oracle[0]:.3f} UTC.")
        if gamma_beat is not None and abs(gamma_beat - price_to_beat) > 0.05:
            print(f"Warning: PolyBolt opening TWAP differs from Polymarket's published priceToBeat by ${price_to_beat - gamma_beat:.4f}; using the published value.")
            price_to_beat = gamma_beat
            price_to_beat_source = "gamma_event_metadata"
    elif gamma_beat is not None:
        # Polymarket publishes the opening Chainlink TWAP in eventMetadata.priceToBeat.
        price_to_beat = gamma_beat
        price_to_beat_source = "gamma_event_metadata"
        print(f"Using Polymarket's published Price to Beat {gamma_beat:,.4f} (event metadata).")
        if args.price_to_beat is not None and abs(args.price_to_beat - gamma_beat) > 0.05:
            print(f"Warning: --price-to-beat differs from the published value by ${args.price_to_beat - gamma_beat:.4f}; using the published value.")
    elif args.price_to_beat is not None:
        price_to_beat = args.price_to_beat
        price_to_beat_source = "manual"
        print("Using the manually supplied opening TWAP; no published or streamed opening value was available.")
    else:
        if oracle_task is not None:
            oracle_task.cancel()
            await asyncio.gather(oracle_task, return_exceptions=True)
        raise RuntimeError(
            "No opening Price to Beat was available: Polymarket had not published eventMetadata.priceToBeat "
            f"within {args.beat_wait_seconds:.0f}s of the window start, no PolyBolt TWAP sample was captured, "
            "and no --price-to-beat was supplied."
        )

    db = connect_db(DB_PATH)
    trades: deque[tuple[float, float, float, float]] = deque()
    # Quote mids only. Mixing trade prints (which alternate between bid and ask)
    # with mids adds bid-ask bounce to returns, RSI, and volatility.
    prices: deque[tuple[float, float]] = deque()
    coinbase_trades: deque[tuple[float, float, float, float]] = deque()
    coinbase_prices: deque[tuple[float, float]] = deque()
    coinbase_books: dict[str, dict[float, float]] = {"buy": {}, "sell": {}}
    coinbase_state: dict[str, Any] = {
        "connected": False,
        "mid": None,
        "updated_at": 0.0,
        "book_at": 0.0,
        "heartbeat_at": 0.0,
        "last_trade_id": None,
        "last_match_id": None,
        "flow_gap_detected": False,
        "depth_imbalance_top10": 0.0,
        "error": None,
    }
    coinbase_task = asyncio.create_task(
        stream_coinbase(end_ts, coinbase_trades, coinbase_prices, coinbase_books, coinbase_state)
    )
    poly_mid_points: deque[tuple[float, float]] = deque()
    last_book: dict[str, float] = {}
    last_book_at = 0.0
    quote_state: dict[str, float | None] = {
        "up_bid": None,
        "up_ask": None,
        "down_bid": None,
        "down_ask": None,
    }
    next_sample_at = max(time.time(), start_ts)
    quote_refresh_at = 0.0
    quote_updated_at = 0.0

    print(f"Recording {slug} into {DB_PATH}")
    print(f"Rules: {market_info['rules'][:240].strip()}")
    if oracle_task is None:
        print("The supplied opening reference must match the market's Chainlink TWAP price to beat.")
    else:
        print("Using Polymarket PolyBolt's Chainlink 60s TWAP feed for the settlement reference.")

    while time.time() < end_ts:
        try:
            async with websockets.connect(BINANCE_WS, ping_interval=20, ping_timeout=20, close_timeout=5) as ws:
                async for raw in ws:
                    now = time.time()
                    if now >= end_ts:
                        break
                    message = json.loads(raw)
                    payload = message.get("data", message)
                    event = payload.get("e")
                    if event == "aggTrade":
                        price = float(payload["p"])
                        quantity = float(payload["q"])
                        quote_volume = price * quantity
                        # Binance m=true means the buyer was maker, so the taker was selling.
                        signed_volume = -quote_volume if payload.get("m") else quote_volume
                        trades.append((now, price, signed_volume, quote_volume))
                    elif "b" in payload and "a" in payload and "B" in payload and "A" in payload:
                        bid = float(payload["b"])
                        ask = float(payload["a"])
                        bid_size = float(payload["B"])
                        ask_size = float(payload["A"])
                        if bid > 0 and ask > 0:
                            last_book = {
                                "bid": bid,
                                "ask": ask,
                                "bid_size": bid_size,
                                "ask_size": ask_size,
                            }
                            last_book_at = now
                            prices.append((now, (bid + ask) / 2.0))

                    cutoff = now - 900.0
                    while trades and trades[0][0] < cutoff:
                        trades.popleft()
                    while prices and prices[0][0] < cutoff:
                        prices.popleft()
                    while coinbase_trades and coinbase_trades[0][0] < cutoff:
                        coinbase_trades.popleft()
                    while coinbase_prices and coinbase_prices[0][0] < cutoff:
                        coinbase_prices.popleft()
                    while poly_mid_points and poly_mid_points[0][0] < now - 120.0:
                        poly_mid_points.popleft()

                    if now >= quote_refresh_at:
                        try:
                            up_bid, up_ask = await asyncio.to_thread(best_quote, market_info["up_token"])
                            down_bid, down_ask = await asyncio.to_thread(best_quote, market_info["down_token"])
                            quote_state.update({
                                "up_bid": up_bid,
                                "up_ask": up_ask,
                                "down_bid": down_bid,
                                "down_ask": down_ask,
                            })
                            quote_updated_at = now
                        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                            quote_state.update({"up_bid": None, "up_ask": None, "down_bid": None, "down_ask": None})
                            quote_updated_at = 0.0
                            print(f"Polymarket quote refresh failed: {exc}")
                        quote_refresh_at = now + args.quote_poll_seconds

                    if now >= next_sample_at and prices and last_book and now - last_book_at < 15.0:
                        mid = (last_book["bid"] + last_book["ask"]) / 2.0
                        recent_15 = [row for row in trades if row[0] >= now - 15.0]
                        recent_60 = [row for row in trades if row[0] >= now - 60.0]
                        buy_sell_15 = sum(row[2] for row in recent_15)
                        buy_sell_60 = sum(row[2] for row in recent_60)
                        total_15 = sum(row[3] for row in recent_15)
                        total_60 = sum(row[3] for row in recent_60)
                        depth_total = last_book["bid_size"] + last_book["ask_size"]
                        depth_imbalance = (
                            (last_book["bid_size"] - last_book["ask_size"]) / depth_total
                            if depth_total > 0 else 0.0
                        )
                        up_bid = quote_state["up_bid"]
                        up_ask = quote_state["up_ask"]
                        down_bid = quote_state["down_bid"]
                        down_ask = quote_state["down_ask"]
                        quote_valid = up_bid is not None and up_ask is not None and now - quote_updated_at <= 10.0
                        up_mid = (up_bid + up_ask) / 2.0 if up_bid is not None and up_ask is not None else 0.5
                        poly_spread = up_ask - up_bid if up_bid is not None and up_ask is not None else 0.0
                        poly_mid_change_15s = rolling_delta(poly_mid_points, now, 15.0)
                        if up_bid is not None and up_ask is not None:
                            poly_mid_points.append((now, up_mid))
                        oracle_point = latest_oracle_price(oracle_prices)
                        oracle_fresh = oracle_point is not None and now - oracle_point[0] <= 5.0
                        coinbase_fresh = (
                            coinbase_state["connected"]
                            and coinbase_state["mid"] is not None
                            and now - coinbase_state["updated_at"] <= 5.0
                        )
                        coinbase_depth_imbalance = float(coinbase_state["depth_imbalance_top10"])
                        coinbase_mid = coinbase_state["mid"] if coinbase_fresh else None
                        coinbase_recent_15 = [row for row in coinbase_trades if row[0] >= now - 15.0]
                        coinbase_signed_15 = sum(row[2] for row in coinbase_recent_15)
                        coinbase_total_15 = sum(row[3] for row in coinbase_recent_15)
                        coinbase_return_5s = rolling_return(coinbase_prices, now, 5.0) if coinbase_fresh else 0.0
                        settlement_price = oracle_point[1] if oracle_fresh and oracle_point is not None else mid
                        oracle_distance_bps = (
                            math.log(settlement_price / price_to_beat) * 10_000.0
                            if settlement_price > 0 and price_to_beat > 0 else 0.0
                        )
                        features = {
                            "spot_return_5s_bps": rolling_return(prices, now, 5.0),
                            "spot_return_10s_bps": rolling_return(prices, now, 10.0),
                            "spot_return_15s_bps": rolling_return(prices, now, 15.0),
                            "spot_return_30s_bps": rolling_return(prices, now, 30.0),
                            "spot_return_60s_bps": rolling_return(prices, now, 60.0),
                            "rsi_10s_14": rsi_from_10s_closes(prices, now),
                            "trend_efficiency_60s": trend_efficiency(prices, now),
                            "taker_imbalance_15s": buy_sell_15 / total_15 if total_15 > 0 else 0.0,
                            "taker_imbalance_60s": buy_sell_60 / total_60 if total_60 > 0 else 0.0,
                            "book_imbalance": depth_imbalance,
                            "spot_spread_bps": (last_book["ask"] - last_book["bid"]) / mid * 10_000.0,
                            "realized_vol_60s_bps": realized_vol_bps(prices, now),
                            "coinbase_return_5s_bps": coinbase_return_5s,
                            "coinbase_return_15s_bps": rolling_return(coinbase_prices, now, 15.0) if coinbase_fresh else 0.0,
                            "coinbase_taker_imbalance_15s": coinbase_signed_15 / coinbase_total_15 if coinbase_total_15 > 0 else 0.0,
                            "coinbase_book_imbalance_top10": coinbase_depth_imbalance if coinbase_fresh else 0.0,
                            "coinbase_is_fresh": 1.0 if coinbase_fresh else 0.0,
                            "coinbase_flow_gap_detected": 1.0 if coinbase_state["flow_gap_detected"] else 0.0,
                            "coinbase_minus_binance_return_5s_bps": coinbase_return_5s - rolling_return(prices, now, 5.0) if coinbase_fresh else 0.0,
                            "distance_to_beat_bps": oracle_distance_bps,
                            "seconds_to_close": max(end_ts - now, 0.0),
                            "poly_up_mid": up_mid,
                            "poly_up_mid_change_15s": poly_mid_change_15s,
                            "poly_spread": poly_spread,
                            "uses_oracle_twap": 1.0 if oracle_fresh else 0.0,
                            "oracle_basis_bps": math.log(mid / oracle_point[1]) * 10_000.0 if oracle_fresh and oracle_point and mid > 0 else 0.0,
                            "poly_quote_valid": 1.0 if quote_valid else 0.0,
                        }
                        insert_snapshot(db, {
                            "timestamp": now,
                            "market_slug": slug,
                            "window_start_ts": start_ts,
                            "window_end_ts": end_ts,
                            "price_to_beat": price_to_beat,
                            "price_to_beat_source": price_to_beat_source,
                            "spot_mid": mid,
                            "coinbase_mid": coinbase_mid,
                            "oracle_current": oracle_point[1] if oracle_fresh and oracle_point else None,
                            "oracle_timestamp": oracle_point[0] if oracle_fresh and oracle_point else None,
                            "coinbase_timestamp": coinbase_state["updated_at"] if coinbase_fresh else None,
                            "quote_timestamp": quote_updated_at,
                            "up_bid": up_bid,
                            "up_ask": up_ask,
                            "down_bid": down_bid,
                            "down_ask": down_ask,
                            "features": features,
                        })
                        print(
                            f"{time.strftime('%H:%M:%S', time.gmtime(now))}Z "
                            f"BTC {mid:,.2f} | {'oracle' if oracle_fresh else 'spot'} Δ {features['distance_to_beat_bps']:+.2f} bps | "
                            f"Coinbase {'fresh' if coinbase_fresh else 'stale'} | RSI10 {features['rsi_10s_14']:.0f} | "
                            f"Up ask {up_ask if up_ask is not None else 'n/a'}"
                        )
                        next_sample_at = now + args.sample_seconds

                    if now >= end_ts:
                        break
        except (OSError, websockets.WebSocketException) as exc:
            if time.time() < end_ts:
                print(f"Binance stream disconnected: {exc}; reconnecting in 2 seconds.")
                await asyncio.sleep(2)

    db.close()
    if oracle_task is not None:
        oracle_task.cancel()
        await asyncio.gather(oracle_task, return_exceptions=True)
    coinbase_task.cancel()
    await asyncio.gather(coinbase_task, return_exceptions=True)
    print(f"Window ended. Run `btc15m-label --market-slug {slug}` after Polymarket resolves it.")


async def collect_continuously(args: argparse.Namespace) -> None:
    if polybolt_credentials() is None:
        print(
            "PolyBolt credentials are absent: each window's Price to Beat comes from Polymarket's published "
            "event metadata, and the live Chainlink TWAP is unavailable, so distance-to-beat uses the Binance "
            "mid as a proxy (uses_oracle_twap = 0). The dashboard will not enable candidates in this mode."
        )

    async def label_when_resolved(market_slug: str) -> None:
        from .label import label_one

        for attempt in range(60):
            try:
                await asyncio.to_thread(label_one, market_slug)
                return
            except Exception as exc:
                if attempt == 59:
                    print(f"Could not auto-label {market_slug}: {exc}. Run btc15m-label manually after resolution.")
                    return
                await asyncio.sleep(15.0)

    slug = args.market_slug or market_slug_for_now()
    label_tasks: set[asyncio.Task[None]] = set()
    while True:
        label_tasks = {task for task in label_tasks if not task.done()}
        args.market_slug = slug
        args.price_to_beat = None
        try:
            await collect(args)
            label_tasks.add(asyncio.create_task(label_when_resolved(slug)))
        except RuntimeError as exc:
            print(f"Skipping {slug}: {exc}")
        start_ts = float(slug.rsplit("-", 1)[1])
        next_start = start_ts + 900.0
        await asyncio.sleep(max(next_start - time.time(), 0.0))
        slug = f"btc-updown-15m-{int(next_start)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Record live BTC trade flow and Polymarket quotes for one 15m window.")
    parser.add_argument("--market-slug", default=None, help="Polymarket event slug; defaults to the current 15m window")
    parser.add_argument("--price-to-beat", type=float, default=None, help="Exact Chainlink opening TWAP fallback if PolyBolt credentials are unavailable")
    parser.add_argument("--sample-seconds", type=float, default=5.0)
    parser.add_argument("--quote-poll-seconds", type=float, default=3.0)
    parser.add_argument("--oracle-tolerance-seconds", type=float, default=2.0)
    parser.add_argument("--beat-wait-seconds", type=float, default=120.0, help="How long to wait for Polymarket to publish the opening Price to Beat")
    parser.add_argument("--continuous", action="store_true", help="Rotate through new 15-minute windows continuously (requires PolyBolt credentials)")
    args = parser.parse_args()
    if args.sample_seconds < 1 or args.quote_poll_seconds < 1:
        parser.error("sample intervals must be at least 1 second")
    if args.oracle_tolerance_seconds <= 0:
        parser.error("--oracle-tolerance-seconds must be positive")
    if args.continuous:
        if args.price_to_beat is not None:
            parser.error("--continuous uses automatic opening TWAP capture; omit --price-to-beat")
        asyncio.run(collect_continuously(args))
    else:
        asyncio.run(collect(args))


if __name__ == "__main__":
    main()
