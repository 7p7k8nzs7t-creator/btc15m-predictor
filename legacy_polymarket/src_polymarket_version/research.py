"""Pure, testable research helpers: entry decisions, costs, metrics, and splits.

Nothing here places or suggests orders. Decisions are analytical labels used to
score a hypothetical strategy on held-out data.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .common import cost_per_share, expected_value_per_share, realized_profit_per_share


@dataclass(frozen=True)
class StrategyConfig:
    strategy: str = "value"  # "value" or "fade"
    min_edge: float = 0.03
    fee_model: str = "polymarket"  # "polymarket" taker curve or "flat"
    flat_fee_per_share: float = 0.0
    slippage_per_share: float = 0.01
    coinflip_band: float = 0.05
    max_spread: float = 0.05
    min_volatility_bps: float = 0.0
    min_trend_efficiency: float = 0.0
    fade_stretch: float = 0.15
    # Live data has Coinbase/oracle freshness flags. Historical backfill does not,
    # so those gates are applied only when this is true.
    require_live_flags: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def decide(probability_up: float, row: dict[str, Any] | Any, config: StrategyConfig) -> dict[str, Any]:
    """Return {side, edge, ask, costs, reason}. side is UP, DOWN, or SKIP.

    edge is expected value per share after fees and slippage at the displayed ask.
    reason explains every SKIP so abstention can be reported.
    """
    get = row.get if hasattr(row, "get") else (lambda key, default=None: getattr(row, key, default))
    up_ask, down_ask = _num(get("up_ask")), _num(get("down_ask"))
    up_bid, down_bid = _num(get("up_bid")), _num(get("down_bid"))
    result: dict[str, Any] = {"side": "SKIP", "edge": None, "ask": None, "costs": None, "reason": None}

    if config.strategy == "fade":
        up_mid = _num(get("poly_up_mid"))
        if up_mid is None or _num(get("poly_quote_valid", 1.0)) == 0.0:
            result["reason"] = "no_quote"
            return result
        if abs(up_mid - 0.5) < config.fade_stretch:
            result["reason"] = "odds_not_stretched"
            return result
        sides = [("DOWN", down_ask, down_bid)] if up_mid > 0.5 else [("UP", up_ask, up_bid)]
    else:
        sides = [("UP", up_ask, up_bid), ("DOWN", down_ask, down_bid)]

    candidates = []
    for side, ask, bid in sides:
        if ask is None or not 0.0 < ask < 1.0:
            continue
        probability = probability_up if side == "UP" else 1.0 - probability_up
        costs = cost_per_share(
            ask,
            fee_model=config.fee_model,
            flat_fee_per_share=config.flat_fee_per_share,
            slippage_per_share=config.slippage_per_share,
        )
        candidates.append((expected_value_per_share(probability, ask, costs), side, ask, bid, costs))
    if not candidates:
        result["reason"] = "no_quote"
        return result

    edge, side, ask, bid, costs = max(candidates, key=lambda item: item[0])
    result.update({"edge": edge, "ask": ask, "costs": costs, "candidate_side": side})
    spread = ask - bid if bid is not None else math.inf
    vol = _num(get("realized_vol_60s_bps"))
    efficiency = _num(get("trend_efficiency_60s"))

    if abs(probability_up - 0.5) < config.coinflip_band:
        reason = "coinflip"
    elif spread > config.max_spread:
        reason = "wide_spread"
    elif vol is None or vol < config.min_volatility_bps:
        reason = "low_volatility"
    elif efficiency is None or efficiency < config.min_trend_efficiency:
        reason = "choppy"
    elif config.require_live_flags and (_num(get("coinbase_is_fresh")) or 0.0) < 0.5:
        reason = "coinbase_stale"
    elif config.require_live_flags and (_num(get("uses_oracle_twap")) or 0.0) < 0.5:
        reason = "oracle_missing"
    elif config.require_live_flags and (_num(get("coinbase_flow_gap_detected")) or 0.0) > 0.5:
        reason = "coinbase_gap"
    elif edge < config.min_edge:
        reason = "edge_below_min"
    else:
        reason = None
    result["reason"] = reason
    if reason is None:
        result["side"] = side
    return result


# --------------------------------------------------------------------------- metrics


def brier(y: Sequence[int], p: Sequence[float]) -> float:
    y_arr, p_arr = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.mean((p_arr - y_arr) ** 2))


def log_loss(y: Sequence[int], p: Sequence[float], eps: float = 1e-4) -> float:
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return float(-np.mean(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr)))


def calibration_table(y: Sequence[int], p: Sequence[float], bins: int = 10) -> tuple[list[dict[str, Any]], float]:
    """Equal-width reliability bins and expected calibration error."""
    y_arr, p_arr = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    table, ece = [], 0.0
    for i in range(bins):
        upper_ok = p_arr <= edges[i + 1] if i == bins - 1 else p_arr < edges[i + 1]
        mask = (p_arr >= edges[i]) & upper_ok
        n = int(mask.sum())
        if n == 0:
            continue
        mean_p, freq = float(p_arr[mask].mean()), float(y_arr[mask].mean())
        ece += n / len(p_arr) * abs(mean_p - freq)
        table.append({"bin": f"{edges[i]:.1f}-{edges[i + 1]:.1f}", "n": n, "mean_prob": mean_p, "observed_up": freq})
    return table, float(ece)


def probability_report(y: Sequence[int], p: Sequence[float]) -> dict[str, Any]:
    if len(y) == 0:
        return {"n": 0}
    table, ece = calibration_table(y, p)
    return {
        "n": int(len(y)),
        "brier": brier(y, p),
        "log_loss": log_loss(y, p),
        "accuracy": float(np.mean((np.asarray(p) >= 0.5).astype(int) == np.asarray(y))),
        "ece": ece,
        "calibration": table,
    }


def paired_brier_difference(y: Sequence[int], p_model: Sequence[float], p_ref: Sequence[float], *, n_boot: int = 2000, seed: int = 7) -> dict[str, Any]:
    """Model Brier minus reference Brier with a bootstrap 95% interval (negative = model better)."""
    y_arr = np.asarray(y, dtype=float)
    diff = (np.asarray(p_model) - y_arr) ** 2 - (np.asarray(p_ref) - y_arr) ** 2
    if len(diff) == 0:
        return {"n": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    return {"n": int(len(diff)), "mean": float(diff.mean()), "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]}


def max_drawdown(pnl: Sequence[float]) -> float:
    if len(pnl) == 0:
        return 0.0
    equity = np.cumsum(np.asarray(pnl, dtype=float))
    peaks = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    return float(np.max(peaks - equity))


def trading_report(
    decisions: Iterable[dict[str, Any]],
    labels: Iterable[int],
    *,
    n_boot: int = 2000,
    seed: int = 11,
) -> dict[str, Any]:
    """Score one-share-per-signal entries held to settlement, in chronological order."""
    pnl: list[float] = []
    wins: list[int] = []
    skips: dict[str, int] = {}
    edges: list[float] = []
    total = 0
    for decision, label in zip(decisions, labels):
        total += 1
        if decision["side"] == "SKIP":
            reason = decision.get("reason") or "unknown"
            skips[reason] = skips.get(reason, 0) + 1
            continue
        won = (decision["side"] == "UP") == (int(label) == 1)
        pnl.append(realized_profit_per_share(won, decision["ask"], decision["costs"]))
        wins.append(int(won))
        edges.append(float(decision["edge"]))
    report: dict[str, Any] = {
        "opportunities": total,
        "trades": len(pnl),
        "skips": total - len(pnl),
        "skip_reasons": dict(sorted(skips.items(), key=lambda item: -item[1])),
        "win_rate": float(np.mean(wins)) if wins else None,
        "mean_expected_edge": float(np.mean(edges)) if edges else None,
        "total_pnl_per_share": float(np.sum(pnl)) if pnl else 0.0,
        "mean_pnl_per_trade": float(np.mean(pnl)) if pnl else None,
        "max_drawdown_shares": max_drawdown(pnl),
        "mean_pnl_ci95": None,
        "p_mean_pnl_le_0": None,
    }
    if len(pnl) >= 2:
        rng = np.random.default_rng(seed)
        arr = np.asarray(pnl)
        boots = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
        report["mean_pnl_ci95"] = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
        report["p_mean_pnl_le_0"] = float(np.mean(boots <= 0.0))
    return report


# --------------------------------------------------------------------------- splits


def chronological_market_split(
    markets_in_time_order: Sequence[str], test_fraction: float, embargo_markets: int = 1
) -> tuple[list[str], list[str]]:
    """Train on the earliest windows, test on the latest; drop `embargo` windows between them."""
    n = len(markets_in_time_order)
    cutoff = max(1, math.floor(n * (1.0 - test_fraction)))
    train = list(markets_in_time_order[:cutoff])
    test = list(markets_in_time_order[cutoff + embargo_markets:])
    return train, test


def walk_forward_folds(
    markets_in_time_order: Sequence[str], n_folds: int, min_train: int, embargo_markets: int = 1
) -> list[tuple[list[str], list[str]]]:
    """Expanding-window folds: each test block is strictly later than its training data."""
    n = len(markets_in_time_order)
    if n - min_train - embargo_markets < n_folds:
        return []
    remaining = n - min_train
    block = remaining // n_folds
    folds = []
    for k in range(n_folds):
        train_end = min_train + k * block
        test_start = train_end + embargo_markets
        test_end = n if k == n_folds - 1 else min_train + (k + 1) * block
        if test_start >= test_end:
            continue
        folds.append((list(markets_in_time_order[:train_end]), list(markets_in_time_order[test_start:test_end])))
    return folds
