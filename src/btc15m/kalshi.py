"""Read-only Kalshi market-data client for the KXBTC15M ("BTC price up in next 15 mins?") series.

Everything here uses Kalshi's public, unauthenticated market-data endpoints. No API key is
needed or read, and there is deliberately no order, portfolio or signing code in this project.
Docs: https://docs.kalshi.com (checked 2026-12-06).

Contract (from the live market's own rules text): the market resolves Yes if the simple average of
the sixty seconds of CF Benchmarks' BRTI before the close is at least the simple average of the
sixty seconds of BRTI before the open. `floor_strike` is that opening average. BRTI is an
index across several spot exchanges (Coinbase is a constituent; Binance is not), and it is
not freely streamable, so spot prices here are only a proxy for the settlement value.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any

KALSHI_API = os.environ.get("KALSHI_API_BASE", "https://api.elections.kalshi.com/trade-api/v2")
SERIES = "KXBTC15M"
WINDOW_SECONDS = 900.0


def get_json(path: str, params: dict[str, Any] | None = None, timeout: float = 10.0, retries: int = 3) -> Any:
    query = f"?{urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})}" if params else ""
    url = f"{KALSHI_API}{path}{query}"
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "btc15m-research/0.2"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(1.0 + attempt * 1.5)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def parse_iso(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def dollars(value: Any) -> float | None:
    """Kalshi returns prices as dollar strings such as "0.4500"; None for missing/blank."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def fetch_market(ticker: str) -> dict[str, Any]:
    return get_json(f"/markets/{urllib.parse.quote(ticker, safe='')}")["market"]


def open_markets(series: str = SERIES) -> list[dict[str, Any]]:
    return get_json("/markets", {"series_ticker": series, "status": "open", "limit": 10}).get("markets", [])


def current_market(series: str = SERIES, now: float | None = None) -> dict[str, Any] | None:
    """The market whose window contains `now` (open_time <= now < close_time), if any."""
    now = time.time() if now is None else now
    for market in open_markets(series):
        start, end = parse_iso(market.get("open_time")), parse_iso(market.get("close_time"))
        if start is not None and end is not None and start <= now < end:
            return market
    return None


def next_market(series: str = SERIES, after_ts: float | None = None) -> dict[str, Any] | None:
    """Earliest listed open market that opens at or after `after_ts`."""
    candidates = []
    for market in open_markets(series):
        start = parse_iso(market.get("open_time"))
        if start is not None and (after_ts is None or start >= after_ts - 1.0):
            candidates.append((start, market))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def list_settled(series: str = SERIES, min_open_ts: float = 0.0, max_pages: int = 60) -> list[dict[str, Any]]:
    """Settled markets newest-first, stopping once markets are older than `min_open_ts`."""
    out: list[dict[str, Any]] = []
    cursor = None
    for _ in range(max_pages):
        page = get_json("/markets", {"series_ticker": series, "status": "settled", "limit": 1000, "cursor": cursor}, timeout=30)
        markets = page.get("markets", [])
        out.extend(markets)
        cursor = page.get("cursor")
        oldest = parse_iso(markets[-1].get("open_time")) if markets else None
        if not cursor or not markets or (oldest is not None and oldest < min_open_ts):
            break
    return [m for m in out if (parse_iso(m.get("open_time")) or 0.0) >= min_open_ts]


def candlesticks(ticker: str, start_ts: int, end_ts: int, series: str = SERIES, period_minutes: int = 1) -> list[dict[str, Any]]:
    path = f"/series/{series}/markets/{urllib.parse.quote(ticker, safe='')}/candlesticks"
    return get_json(path, {"start_ts": int(start_ts), "end_ts": int(end_ts), "period_interval": period_minutes}).get("candlesticks", [])


# --------------------------------------------------------------------------- order book


def _levels(raw: Any) -> list[tuple[float, float]]:
    levels = []
    for item in raw or []:
        try:
            price, size = float(item[0]), float(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        if size > 0 and 0.0 < price < 1.0:
            levels.append((price, size))
    return sorted(levels, key=lambda level: -level[0])  # best (highest) bid first


def quotes_from_orderbook(payload: dict[str, Any], depth_levels: int = 5) -> dict[str, Any]:
    """Executable quotes from Kalshi's bids-only book.

    The book lists resting bids for Yes and for No. A Yes bid at p is equivalent to an offer
    to sell No at 1 - p, so: yes_ask = 1 - best_no_bid and no_ask = 1 - best_yes_bid.
    "Up" in this project means Yes ("price at close >= price at open").
    """
    book = payload.get("orderbook_fp") or payload.get("orderbook") or {}
    yes_bids = _levels(book.get("yes_dollars"))
    no_bids = _levels(book.get("no_dollars"))
    yes_bid = yes_bids[0][0] if yes_bids else None
    no_bid = no_bids[0][0] if no_bids else None
    yes_ask = round(1.0 - no_bid, 4) if no_bid is not None else None
    no_ask = round(1.0 - yes_bid, 4) if yes_bid is not None else None
    yes_depth = sum(size for _, size in yes_bids[:depth_levels])
    no_depth = sum(size for _, size in no_bids[:depth_levels])
    total = yes_depth + no_depth
    return {
        "up_bid": yes_bid,
        "up_ask": yes_ask,
        "down_bid": no_bid,
        "down_ask": no_ask,
        "up_ask_size": no_bids[0][1] if no_bids else None,  # contracts available at the best Yes ask
        "down_ask_size": yes_bids[0][1] if yes_bids else None,
        "depth_imbalance": (yes_depth - no_depth) / total if total > 0 else 0.0,
        "crossed": yes_bid is not None and yes_ask is not None and yes_ask < yes_bid,
    }


def average_fill_price(payload: dict[str, Any], side: str, contracts: float) -> float | None:
    """Average price to buy `contracts` of UP/DOWN by walking the opposite bids; None if too thin."""
    book = payload.get("orderbook_fp") or payload.get("orderbook") or {}
    opposite = _levels(book.get("no_dollars" if side == "UP" else "yes_dollars"))
    remaining, cost = float(contracts), 0.0
    for bid_price, size in opposite:
        take = min(remaining, size)
        cost += take * (1.0 - bid_price)
        remaining -= take
        if remaining <= 1e-9:
            return cost / contracts
    return None


def fetch_quotes(ticker: str) -> dict[str, Any]:
    return quotes_from_orderbook(get_json(f"/markets/{urllib.parse.quote(ticker, safe='')}/orderbook"))


# --------------------------------------------------------------------------- rules / labels


def rules_text(market: dict[str, Any]) -> str:
    return " ".join(str(market.get(key) or "") for key in ("rules_primary", "rules_secondary"))


def rules_are_expected(market: dict[str, Any]) -> bool:
    """True only for the contract this project models: BRTI 60s average, at-least-opening-average => Yes."""
    text = rules_text(market).lower()
    return (
        "brti" in text
        and "sixty seconds" in text
        and "at least" in text
        and str(market.get("strike_type") or "") == "greater_or_equal"
    )


def strike(market: dict[str, Any]) -> float | None:
    value = dollars(market.get("floor_strike"))
    return value if value is not None and value > 0 else None


def result_label(market: dict[str, Any]) -> int | None:
    """1 for Yes (Up), 0 for No (Down); None until the market is settled."""
    if str(market.get("status")) not in {"finalized", "settled"}:
        return None
    result = str(market.get("result") or "").lower()
    return {"yes": 1, "no": 0}.get(result)


def rule_label(market: dict[str, Any]) -> int | None:
    """Re-derive the outcome from the rule: Yes iff expiration_value >= floor_strike."""
    final, opening = dollars(market.get("expiration_value")), strike(market)
    if final is None or final <= 0 or opening is None:
        return None
    return 1 if final >= opening else 0
