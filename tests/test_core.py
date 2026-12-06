import math
from collections import deque

import numpy as np
import pandas as pd
import pytest

from btc15m import backfill, collector, kalshi
from btc15m.backtest import one_row_per_market, training_rows
from btc15m.common import (
    FEATURES,
    cost_per_share,
    distance_z,
    finite_features,
    kalshi_order_fee,
    kalshi_taker_fee_per_share,
    realized_profit_per_share,
)
from btc15m.label import settled_label
from btc15m.research import (
    StrategyConfig,
    calibration_table,
    chronological_market_split,
    decide,
    max_drawdown,
    trading_report,
    walk_forward_folds,
)


# ---- Kalshi settlement labels --------------------------------------------
def market(result="yes", status="finalized", strike=100.0, final=101.0):
    return {"status": status, "result": result, "floor_strike": str(strike), "expiration_value": str(final)}


RULES = {
    "rules_primary": "If the simple average of the sixty seconds of CF Benchmarks' BRTI before 7:15 PM EST is at least the simple average of the sixty seconds of BRTI before 7:00 PM EST, the market resolves to Yes.",
    "strike_type": "greater_or_equal",
}


def test_labels_and_unsettled():
    assert settled_label(market("yes")) == 1
    assert settled_label(market("no", final=99.0)) == 0
    assert settled_label(market("", status="active")) is None
    assert settled_label(market("yes", status="active")) is None  # not final yet


def test_tie_resolves_yes_per_rules():
    assert kalshi.rule_label(market(strike=100.0, final=100.0)) == 1
    assert kalshi.rule_label(market(strike=100.0, final=99.99)) == 0


def test_conflicting_result_and_rule_refuses_label():
    assert settled_label(market("yes", strike=100.0, final=99.0)) is None
    assert settled_label(market("no", strike=100.0, final=101.0)) is None


def test_rules_recognition():
    assert kalshi.rules_are_expected(RULES)
    assert not kalshi.rules_are_expected({**RULES, "strike_type": "less"})
    assert not kalshi.rules_are_expected({"rules_primary": "Chainlink TWAP up or down", "strike_type": "greater_or_equal"})


# ---- Kalshi order book and quotes ----------------------------------------
BOOK = {"orderbook_fp": {"yes_dollars": [["0.4000", "50"], ["0.4400", "100"], ["0.4300", "30"]],
                         "no_dollars": [["0.5500", "200"], ["0.5000", "10"]]}}


def test_quotes_from_bids_only_book():
    q = kalshi.quotes_from_orderbook(BOOK)
    assert q["up_bid"] == 0.44 and q["down_bid"] == 0.55
    assert q["up_ask"] == pytest.approx(1 - 0.55) and q["down_ask"] == pytest.approx(1 - 0.44)
    assert q["up_ask_size"] == 200 and not q["crossed"]
    assert -1 <= q["depth_imbalance"] <= 1


def test_empty_side_gives_no_quote_not_a_fake_price():
    q = kalshi.quotes_from_orderbook({"orderbook_fp": {"yes_dollars": [["0.40", "5"]], "no_dollars": []}})
    assert q["up_ask"] is None and q["down_bid"] is None and q["up_bid"] == 0.4


def test_average_fill_walks_the_book():
    # buying UP consumes No bids: 200 @ 0.55 (cost 0.45) then 10 @ 0.50 (cost 0.50)
    assert kalshi.average_fill_price(BOOK, "UP", 100) == pytest.approx(0.45)
    assert kalshi.average_fill_price(BOOK, "UP", 205) == pytest.approx((200 * 0.45 + 5 * 0.50) / 205)
    assert kalshi.average_fill_price(BOOK, "UP", 1000) is None  # not enough depth


# ---- fees, EV, costs ----------------------------------------------------
def test_kalshi_fee_matches_published_examples():
    assert kalshi_order_fee(0.50, 100) == pytest.approx(1.75)
    assert kalshi_order_fee(0.10, 100) == pytest.approx(0.63)
    assert kalshi_order_fee(0.90, 100) == pytest.approx(0.63)
    assert kalshi_order_fee(0.50, 1) == pytest.approx(0.02)  # rounds up to the next cent
    assert kalshi_order_fee(1.0, 100) == 0.0
    assert kalshi_taker_fee_per_share(0.5, 100) == pytest.approx(0.0175)


def test_costs_and_profit():
    c = cost_per_share(0.5, slippage_per_share=0.01)
    assert c == pytest.approx(0.01 + kalshi_taker_fee_per_share(0.51, 100))
    assert cost_per_share(0.5, fee_model="flat", slippage_per_share=0.0) == 0.0
    assert realized_profit_per_share(True, 0.5, 0.02) == pytest.approx(0.48)
    assert realized_profit_per_share(False, 0.5, 0.02) == pytest.approx(-0.52)


# ---- decisions / abstention --------------------------------------------
ROW = dict(up_ask=0.50, up_bid=0.49, down_ask=0.52, down_bid=0.50, mkt_up_mid=0.495, realized_vol_60s_bps=3.0,
           trend_efficiency_60s=0.5, coinbase_is_fresh=1.0, coinbase_flow_gap_detected=0.0, mkt_quote_valid=1.0)
CFG = StrategyConfig(min_edge=0.03, slippage_per_share=0.0, fee_model="flat")


def test_value_entry_and_reasons():
    d = decide(0.70, ROW, CFG)
    assert d["side"] == "UP" and d["edge"] == pytest.approx(0.20)
    assert decide(0.52, ROW, CFG)["reason"] == "coinflip"
    assert decide(0.52, ROW, StrategyConfig(min_edge=0.03, coinflip_band=0.0, fee_model="flat", slippage_per_share=0.0))["reason"] == "edge_below_min"
    assert decide(0.70, {**ROW, "up_bid": 0.40}, CFG)["reason"] == "wide_spread"
    assert decide(0.70, {**ROW, "coinbase_is_fresh": 0.0}, CFG)["reason"] == "coinbase_stale"
    assert decide(0.70, {**ROW, "up_ask": None, "down_ask": None}, CFG)["reason"] == "no_quote"
    assert decide(0.70, ROW, StrategyConfig(min_volatility_bps=5, fee_model="flat", slippage_per_share=0))["reason"] == "low_volatility"
    assert decide(0.70, ROW, StrategyConfig(min_trend_efficiency=0.9, fee_model="flat", slippage_per_share=0))["reason"] == "choppy"


def test_costs_reduce_edge_and_can_flip_to_skip():
    free = decide(0.54, ROW, StrategyConfig(min_edge=0.03, coinflip_band=0.0, fee_model="flat", slippage_per_share=0.0))
    paid = decide(0.54, ROW, StrategyConfig(min_edge=0.03, coinflip_band=0.0, fee_model="kalshi", slippage_per_share=0.01))
    assert free["side"] == "UP"
    assert free["edge"] > paid["edge"]
    assert paid["side"] == "SKIP"


def test_fade_only_buys_opposite_of_stretched_favorite():
    row = {**ROW, "mkt_up_mid": 0.80, "up_ask": 0.81, "up_bid": 0.79, "down_ask": 0.21, "down_bid": 0.19}
    cfg = StrategyConfig(strategy="fade", fade_stretch=0.15, min_edge=0.0, coinflip_band=0.0, fee_model="flat", slippage_per_share=0.0)
    assert decide(0.60, row, cfg)["side"] == "DOWN"
    assert decide(0.60, {**row, "mkt_up_mid": 0.55}, cfg)["reason"] == "odds_not_stretched"


def test_trading_report_counts_skips_and_pnl():
    ds = [{"side": "UP", "ask": 0.5, "costs": 0.0, "edge": 0.1},
          {"side": "DOWN", "ask": 0.4, "costs": 0.0, "edge": 0.1},
          {"side": "SKIP", "reason": "coinflip", "edge": None, "ask": None, "costs": None}]
    r = trading_report(ds, [1, 1, 0])
    assert r["trades"] == 2 and r["skips"] == 1 and r["skip_reasons"] == {"coinflip": 1}
    assert r["total_pnl_per_share"] == pytest.approx(0.5 - 0.4)
    assert max_drawdown([1, -2, 1, -1]) == pytest.approx(2.0)


# ---- splits (no leakage) -----------------------------------------------
def test_chronological_split_has_no_overlap_and_embargo():
    ms = [f"m{i}" for i in range(100)]
    tr, te = chronological_market_split(ms, 0.3, embargo_markets=1)
    assert not set(tr) & set(te)
    assert ms.index(te[0]) - ms.index(tr[-1]) == 2
    assert tr == ms[: len(tr)]


def test_walk_forward_is_strictly_forward():
    ms = [f"m{i}" for i in range(120)]
    for tr, te in walk_forward_folds(ms, 4, 40, 1):
        assert not set(tr) & set(te)
        assert max(map(ms.index, tr)) < min(map(ms.index, te))


def frame():
    rows = []
    for i, slug in enumerate(["a", "b"]):
        for k in range(0, 180, 5):
            rows.append(dict(market_slug=slug, window_end_ts=1000 + 900 * i, seconds_to_close=180 - k, label_up=i))
    return pd.DataFrame(rows)


def test_one_row_per_market_picks_nearest_and_skips_far():
    df = frame()
    out = one_row_per_market(df, 60)
    assert len(out) == 2 and (out["seconds_to_close"] == 60).all()
    assert one_row_per_market(df, 600).empty  # no snapshot near 600s -> excluded, not mislabeled


def test_training_weights_give_each_window_unit_mass():
    near, w = training_rows(frame(), 60, 30)
    for slug in ("a", "b"):
        assert w[(near["market_slug"] == slug).to_numpy()].sum() == pytest.approx(1.0)


# ---- feature construction ----------------------------------------------
def test_rolling_return_uses_past_only_and_needs_coverage():
    d = deque([(100.0 + i, 100.0 + i) for i in range(0, 61)])  # prices 100..160 at t=100..160
    now = 160.0
    assert collector.rolling_return(d, now, 10.0) == pytest.approx(math.log(160 / 150) * 1e4)
    short = deque([(150.0, 100.0), (160.0, 101.0)])
    assert collector.rolling_return(short, 160.0, 60.0) == 0.0  # buffer does not cover the horizon


def test_rsi_uses_only_completed_bins_and_neutral_when_short():
    d = deque([(float(t), 100.0 + t) for t in range(0, 200)])
    assert collector.rsi_from_10s_closes(d, 199.0) == 100.0  # monotonic rise
    assert collector.rsi_from_10s_closes(deque([(1.0, 1.0)]), 5.0) == 50.0


def test_backfill_features_have_no_lookahead_and_anchor_to_open():
    base = 43000.0
    klines = [[1000 + i, base + 0.1 * i, 1.0, 0.5] for i in range(-70, 400)]
    bundle = {"open": 1000.0, "close": 1900.0, "strike": 42900.0, "klines": [list(k) for k in klines]}
    decision_t = 1300.0
    f1 = backfill.features_at(bundle, decision_t)
    mutated = {**bundle, "klines": [k if k[0] < decision_t else [k[0], k[1] * 3, k[2], k[3]] for k in bundle["klines"]]}
    f2 = backfill.features_at(mutated, decision_t)
    assert f1 == f2  # nothing at or after the decision time is used
    anchor = np.mean([k[1] for k in klines if 940 <= k[0] < 1000])
    last = [k[1] for k in klines if k[0] < decision_t][-1]
    assert f1["distance_to_beat_bps"] == pytest.approx(math.log(last / anchor) * 1e4)  # not vs the published strike
    assert f1["seconds_to_close"] == pytest.approx(600.0)


def test_backfill_quote_validity():
    assert backfill.valid_quote(0.44, 0.45)
    assert not backfill.valid_quote(None, 0.45)
    assert not backfill.valid_quote(0.5, 0.4)
    assert not backfill.valid_quote(0.01, 0.99)  # empty-book placeholder
    assert not backfill.valid_quote(0.5, 1.0)


def test_distance_z_and_derived_feature_consistent():
    assert distance_z(10.0, 5.0, 90.0) == pytest.approx(10.0 / (5.0 * math.sqrt(1.0)))
    f = finite_features({"distance_to_beat_bps": 10.0, "realized_vol_60s_bps": 5.0, "seconds_to_close": 90.0})
    assert f["distance_z"] == pytest.approx(2.0)
    assert set(f) == set(FEATURES)


def test_finite_features_cleans_nan_inf_missing():
    f = finite_features({"spot_return_5s_bps": float("nan"), "rsi_10s_14": float("inf")})
    assert all(math.isfinite(v) for v in f.values()) and f["rsi_10s_14"] == 0.0


def test_calibration_table_basic():
    table, ece = calibration_table([0, 1, 1, 1], [0.1, 0.9, 0.9, 0.9])
    assert ece == pytest.approx(0.1, abs=1e-9) and sum(r["n"] for r in table) == 4
