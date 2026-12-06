"""Read-only recorder for Kalshi KXBTC15M windows.

Streams public Binance and Coinbase market data, polls Kalshi's public order book, and writes
five-second feature snapshots to SQLite. It reads public data only: no Kalshi credentials are
needed or used, and nothing here can place an order.
"""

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
from collections import deque
from typing import Any

import websockets

from . import kalshi
from .common import DB_PATH, connect_db, insert_snapshot

# stream.binance.com returns HTTP 451 from restricted regions (including the US).
# data-stream.binance.vision is Binance's public market-data-only endpoint with the
# same stream payloads. Override with BTC15M_BINANCE_WS if needed.
BINANCE_WS = os.environ.get(
    "BTC15M_BINANCE_WS",
    "wss://data-stream.binance.vision/stream?streams=btcusdt@aggTrade/btcusdt@bookTicker",
)
COINBASE_WS = "wss://ws-feed.exchange.coinbase.com"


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


async def poll_kalshi_quotes(ticker: str, end_ts: float, state: dict[str, Any], interval: float) -> None:
    """Refresh executable Yes/No quotes from Kalshi's public order book."""
    while time.time() < end_ts:
        started = time.time()
        try:
            quotes = await asyncio.to_thread(kalshi.fetch_quotes, ticker)
            state.update(quotes)
            state["updated_at"] = time.time()
            state["error"] = None
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            state["error"] = str(exc)
            print(f"Kalshi quote refresh failed: {exc}")
        await asyncio.sleep(max(interval - (time.time() - started), 0.2))


def select_market(args: argparse.Namespace) -> dict[str, Any]:
    if args.market_ticker:
        return kalshi.fetch_market(args.market_ticker)
    market = kalshi.current_market()
    if market is None:
        raise RuntimeError("No KXBTC15M market is open right now. Try again in a few seconds, or pass --market-ticker.")
    return market


async def wait_for_strike(ticker: str, wait_seconds: float) -> tuple[dict[str, Any], float | None]:
    """Poll the market until Kalshi publishes floor_strike (the opening 60s BRTI average)."""
    deadline = time.time() + wait_seconds
    while True:
        market = await asyncio.to_thread(kalshi.fetch_market, ticker)
        value = kalshi.strike(market)
        if value is not None or time.time() >= deadline:
            return market, value
        await asyncio.sleep(2.0)


async def collect(args: argparse.Namespace, market: dict[str, Any]) -> None:
    ticker = market["ticker"]
    start_ts = kalshi.parse_iso(market.get("open_time"))
    end_ts = kalshi.parse_iso(market.get("close_time"))
    if start_ts is None or end_ts is None:
        raise RuntimeError(f"{ticker}: market has no open/close time.")
    if not kalshi.rules_are_expected(market):
        raise RuntimeError(
            f"{ticker}: rules text does not match the BRTI 60-second-average contract this project models. "
            "Read the live rules before collecting this market."
        )
    market, strike_value = await wait_for_strike(ticker, args.beat_wait_seconds)
    strike_source = "kalshi_floor_strike"
    if strike_value is None and args.price_to_beat is not None and args.price_to_beat > 0:
        strike_value, strike_source = args.price_to_beat, "manual"
    if strike_value is None:
        raise RuntimeError(f"{ticker}: Kalshi has not published floor_strike within {args.beat_wait_seconds:.0f}s.")
    if end_ts - time.time() < 60.0:
        raise RuntimeError(f"{ticker}: less than a minute left; skipping.")

    db = connect_db(DB_PATH)
    trades: deque[tuple[float, float, float, float]] = deque()
    # Quote mids only. Mixing trade prints (which alternate between bid and ask)
    # with mids adds bid-ask bounce to returns, RSI, and volatility.
    prices: deque[tuple[float, float]] = deque()
    coinbase_trades: deque[tuple[float, float, float, float]] = deque()
    coinbase_prices: deque[tuple[float, float]] = deque()
    coinbase_books: dict[str, dict[float, float]] = {"buy": {}, "sell": {}}
    coinbase_state: dict[str, Any] = {
        "connected": False, "mid": None, "updated_at": 0.0, "book_at": 0.0, "heartbeat_at": 0.0,
        "last_trade_id": None, "last_match_id": None, "flow_gap_detected": False,
        "depth_imbalance_top10": 0.0, "error": None,
    }
    quote_state: dict[str, Any] = {"up_bid": None, "up_ask": None, "down_bid": None, "down_ask": None,
                                   "depth_imbalance": 0.0, "crossed": False, "updated_at": 0.0, "error": None}
    coinbase_task = asyncio.create_task(stream_coinbase(end_ts, coinbase_trades, coinbase_prices, coinbase_books, coinbase_state))
    quote_task = asyncio.create_task(poll_kalshi_quotes(ticker, end_ts, quote_state, args.quote_poll_seconds))
    mkt_mid_points: deque[tuple[float, float]] = deque()
    last_book: dict[str, float] = {}
    last_book_at = 0.0
    next_sample_at = time.time()
    # Binance BTCUSDT trades roughly 17 bps above Kalshi's BRTI, while Coinbase BTC-USD is within about
    # 1 bp of it (measured on 2026-12-03..05 history). Track the live Binance-minus-Coinbase offset
    # so a Binance fallback is not biased by it when Coinbase goes stale.
    binance_offset_bps: float | None = None

    print(f"Recording {ticker} ({time.strftime('%H:%M:%SZ', time.gmtime(start_ts))}-{time.strftime('%H:%M:%SZ', time.gmtime(end_ts))}) "
          f"strike {strike_value:,.2f} into {DB_PATH}")
    print("Settles on CF Benchmarks BRTI (60s average). Spot below is only a proxy, not the settlement value.")

    while time.time() < end_ts:
        try:
            async with websockets.connect(BINANCE_WS, ping_interval=20, ping_timeout=20, close_timeout=5) as ws:
                async for raw in ws:
                    now = time.time()
                    if now >= end_ts:
                        break
                    message = json.loads(raw)
                    payload = message.get("data", message)
                    if payload.get("e") == "aggTrade":
                        price = float(payload["p"])
                        quote_volume = price * float(payload["q"])
                        # Binance m=true means the buyer was maker, so the taker was selling.
                        trades.append((now, price, -quote_volume if payload.get("m") else quote_volume, quote_volume))
                    elif "b" in payload and "a" in payload and "B" in payload and "A" in payload:
                        bid, ask = float(payload["b"]), float(payload["a"])
                        if bid > 0 and ask > 0:
                            last_book = {"bid": bid, "ask": ask, "bid_size": float(payload["B"]), "ask_size": float(payload["A"])}
                            last_book_at = now
                            prices.append((now, (bid + ask) / 2.0))

                    cutoff = now - 900.0
                    for queue in (trades, prices, coinbase_trades, coinbase_prices):
                        while queue and queue[0][0] < cutoff:
                            queue.popleft()
                    while mkt_mid_points and mkt_mid_points[0][0] < now - 120.0:
                        mkt_mid_points.popleft()

                    if now >= next_sample_at and prices and last_book and now - last_book_at < 15.0:
                        mid = (last_book["bid"] + last_book["ask"]) / 2.0
                        recent_15 = [row for row in trades if row[0] >= now - 15.0]
                        recent_60 = [row for row in trades if row[0] >= now - 60.0]
                        total_15, total_60 = sum(r[3] for r in recent_15), sum(r[3] for r in recent_60)
                        signed_15, signed_60 = sum(r[2] for r in recent_15), sum(r[2] for r in recent_60)
                        depth_total = last_book["bid_size"] + last_book["ask_size"]

                        up_bid, up_ask = quote_state["up_bid"], quote_state["up_ask"]
                        down_bid, down_ask = quote_state["down_bid"], quote_state["down_ask"]
                        quote_updated_at = float(quote_state["updated_at"] or 0.0)
                        quote_valid = (
                            up_bid is not None and up_ask is not None and not quote_state["crossed"]
                            and now - quote_updated_at <= 10.0
                        )
                        up_mid = (up_bid + up_ask) / 2.0 if up_bid is not None and up_ask is not None else 0.5
                        mkt_spread = up_ask - up_bid if up_bid is not None and up_ask is not None else 0.0
                        mkt_change_15s = rolling_delta(mkt_mid_points, now, 15.0)
                        if quote_valid:
                            mkt_mid_points.append((now, up_mid))

                        coinbase_fresh = (
                            coinbase_state["connected"] and coinbase_state["mid"] is not None
                            and now - coinbase_state["updated_at"] <= 5.0
                        )
                        coinbase_mid = coinbase_state["mid"] if coinbase_fresh else None
                        cb_recent_15 = [row for row in coinbase_trades if row[0] >= now - 15.0]
                        cb_total_15 = sum(r[3] for r in cb_recent_15)
                        cb_signed_15 = sum(r[2] for r in cb_recent_15)
                        cb_return_5s = rolling_return(coinbase_prices, now, 5.0) if coinbase_fresh else 0.0
                        # Settlement is CF Benchmarks' BRTI, an index across several exchanges
                        # including Coinbase (not Binance). Prefer Coinbase as the proxy.
                        if coinbase_fresh and coinbase_mid and mid > 0:
                            instant = math.log(mid / coinbase_mid) * 10_000.0
                            binance_offset_bps = instant if binance_offset_bps is None else 0.98 * binance_offset_bps + 0.02 * instant
                        if coinbase_fresh and coinbase_mid:
                            proxy_price = coinbase_mid
                            distance_bps = math.log(proxy_price / strike_value) * 10_000.0
                        elif binance_offset_bps is not None and mid > 0:
                            proxy_price = mid
                            distance_bps = math.log(mid / strike_value) * 10_000.0 - binance_offset_bps
                        else:
                            # Neither a fresh Coinbase price nor a measured offset yet (just started):
                            # an uncorrected Binance distance would be biased ~17 bps, so record nothing.
                            next_sample_at = now + 1.0
                            continue
                        features = {
                            "spot_return_5s_bps": rolling_return(prices, now, 5.0),
                            "spot_return_10s_bps": rolling_return(prices, now, 10.0),
                            "spot_return_15s_bps": rolling_return(prices, now, 15.0),
                            "spot_return_30s_bps": rolling_return(prices, now, 30.0),
                            "spot_return_60s_bps": rolling_return(prices, now, 60.0),
                            "rsi_10s_14": rsi_from_10s_closes(prices, now),
                            "trend_efficiency_60s": trend_efficiency(prices, now),
                            "taker_imbalance_15s": signed_15 / total_15 if total_15 > 0 else 0.0,
                            "taker_imbalance_60s": signed_60 / total_60 if total_60 > 0 else 0.0,
                            "book_imbalance": (last_book["bid_size"] - last_book["ask_size"]) / depth_total if depth_total > 0 else 0.0,
                            "spot_spread_bps": (last_book["ask"] - last_book["bid"]) / mid * 10_000.0,
                            "realized_vol_60s_bps": realized_vol_bps(prices, now),
                            "coinbase_return_5s_bps": cb_return_5s,
                            "coinbase_return_15s_bps": rolling_return(coinbase_prices, now, 15.0) if coinbase_fresh else 0.0,
                            "coinbase_taker_imbalance_15s": cb_signed_15 / cb_total_15 if cb_total_15 > 0 else 0.0,
                            "coinbase_book_imbalance_top10": float(coinbase_state["depth_imbalance_top10"]) if coinbase_fresh else 0.0,
                            "coinbase_is_fresh": 1.0 if coinbase_fresh else 0.0,
                            "coinbase_flow_gap_detected": 1.0 if coinbase_state["flow_gap_detected"] else 0.0,
                            "coinbase_minus_binance_return_5s_bps": cb_return_5s - rolling_return(prices, now, 5.0) if coinbase_fresh else 0.0,
                            "distance_to_beat_bps": distance_bps,
                            "seconds_to_close": max(end_ts - now, 0.0),
                            "mkt_up_mid": up_mid,
                            "mkt_up_mid_change_15s": mkt_change_15s,
                            "mkt_spread": mkt_spread,
                            "mkt_book_imbalance": float(quote_state["depth_imbalance"] or 0.0),
                            "mkt_quote_valid": 1.0 if quote_valid else 0.0,
                            "proxy_is_coinbase": 1.0 if coinbase_fresh else 0.0,
                        }
                        insert_snapshot(db, {
                            "timestamp": now,
                            "market_slug": ticker,
                            "window_start_ts": start_ts,
                            "window_end_ts": end_ts,
                            "price_to_beat": strike_value,
                            "price_to_beat_source": strike_source,
                            "spot_mid": mid,
                            "coinbase_mid": coinbase_mid,
                            "coinbase_timestamp": coinbase_state["updated_at"] if coinbase_fresh else None,
                            "quote_timestamp": quote_updated_at,
                            "up_bid": up_bid, "up_ask": up_ask, "down_bid": down_bid, "down_ask": down_ask,
                            "features": features,
                        })
                        print(
                            f"{time.strftime('%H:%M:%S', time.gmtime(now))}Z BTC {proxy_price:,.2f} "
                            f"({'coinbase' if coinbase_fresh else 'binance'} proxy) Δstrike {distance_bps:+.2f} bps | "
                            f"Yes {up_bid if up_bid is not None else 'n/a'}/{up_ask if up_ask is not None else 'n/a'} | "
                            f"T-{max(end_ts - now, 0):.0f}s"
                        )
                        next_sample_at = now + args.sample_seconds
        except (OSError, websockets.WebSocketException) as exc:
            if time.time() < end_ts:
                print(f"Binance stream disconnected: {exc}; reconnecting in 2 seconds.")
                await asyncio.sleep(2)

    db.close()
    for task in (coinbase_task, quote_task):
        task.cancel()
    await asyncio.gather(coinbase_task, quote_task, return_exceptions=True)
    print(f"Window ended. Run `btc15m-label --market-ticker {ticker}` (or `--pending`) after Kalshi settles it.")


async def collect_continuously(args: argparse.Namespace) -> None:
    from .label import label_one

    async def label_when_settled(ticker: str) -> None:
        for attempt in range(40):
            try:
                await asyncio.to_thread(label_one, ticker)
                return
            except Exception as exc:
                if attempt == 39:
                    print(f"Could not auto-label {ticker}: {exc}. Run btc15m-label --pending later.")
                    return
                await asyncio.sleep(15.0)

    label_tasks: set[asyncio.Task[None]] = set()
    last_ticker = None
    while True:
        label_tasks = {task for task in label_tasks if not task.done()}
        try:
            market = await asyncio.to_thread(kalshi.current_market)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"Could not list Kalshi markets: {exc}")
            await asyncio.sleep(5.0)
            continue
        if market is None or market["ticker"] == last_ticker:
            await asyncio.sleep(2.0)
            continue
        last_ticker = market["ticker"]
        try:
            await collect(args, market)
            label_tasks.add(asyncio.create_task(label_when_settled(market["ticker"])))
        except RuntimeError as exc:
            print(f"Skipping {market['ticker']}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record Binance/Coinbase flow and Kalshi KXBTC15M quotes (read-only).")
    parser.add_argument("--market-ticker", "--market-slug", dest="market_ticker", default=None,
                        help="Kalshi market ticker, e.g. KXBTC15M-26DEC051915-15; defaults to the window open now")
    parser.add_argument("--price-to-beat", type=float, default=None, help="Manual strike override, used only if Kalshi has not published floor_strike")
    parser.add_argument("--sample-seconds", type=float, default=5.0)
    parser.add_argument("--quote-poll-seconds", type=float, default=2.0)
    parser.add_argument("--beat-wait-seconds", type=float, default=60.0, help="How long to wait for Kalshi to publish floor_strike")
    parser.add_argument("--continuous", action="store_true", help="Record consecutive windows and label each once settled")
    args = parser.parse_args()
    if args.sample_seconds < 1 or args.quote_poll_seconds < 0.5:
        parser.error("sample interval must be at least 1 second and quote polling at least 0.5 seconds")
    if args.continuous:
        asyncio.run(collect_continuously(args))
    else:
        asyncio.run(collect(args, select_market(args)))


if __name__ == "__main__":
    main()
