import json
import math
import random
import sqlite3

import numpy as np
import pandas as pd
import pytest

from btc15m import dashboard_data as dd
from btc15m.common import FEATURE_VERSION, FEATURES, connect_db, insert_snapshot
from btc15m.research import StrategyConfig, decide

from helpers import START, sample  # noqa: E402


@pytest.fixture()
def db_path(tmp_path):
    path = tmp_path / "snapshots.sqlite3"
    db = connect_db(path)
    # window A: labeled Up; window B: still open (only a few samples)
    for i in range(0, 900, 5):
        insert_snapshot(db, sample("KXBTC15M-A", START, i, bid=0.40 + i / 3000, ask=0.41 + i / 3000, distance=-3.0 + i / 100))
    db.execute("UPDATE snapshots SET label_up = 1, label_source = 'test' WHERE market_slug = 'KXBTC15M-A'")
    db.commit()
    for i in range(0, 60, 5):
        insert_snapshot(db, sample("KXBTC15M-B", START + 900, i, distance=8.0))
    db.close()
    return path


# --------------------------------------------------------------------------- database layer


def test_dashboard_connection_is_read_only(db_path):
    db = dd.open_readonly(db_path)
    with pytest.raises(sqlite3.OperationalError):
        db.execute("DELETE FROM snapshots")
    db.close()
    assert dd.open_readonly(db_path.parent / "missing.sqlite3") is None


def test_window_frame_reconstructs_proxy_and_probability(db_path):
    frame = dd.window_frame("KXBTC15M-A", db_path)
    assert len(frame) == 180 and frame["minute"].is_monotonic_increasing
    assert frame["minute"].iloc[-1] == pytest.approx(14.9167, abs=1e-3)
    # proxy price is rebuilt from the stored distance, and gives back that distance against the strike
    assert np.allclose(np.log(frame["proxy_price"] / frame["price_to_beat"]) * 1e4, frame["distance_to_beat_bps"])
    assert frame["p_baseline"].between(0.001, 0.999).all()
    # below the strike early on, above it by the end: the zero-drift baseline must follow
    assert frame["p_baseline"].iloc[1] < 0.5 < frame["p_baseline"].iloc[-2]
    assert frame["yes_mid"].iloc[0] == pytest.approx(0.405)
    assert frame["coinbase_age"].iloc[0] == pytest.approx(0.2)
    assert dd.window_frame("NOPE", db_path).empty


def test_model_probability_column(db_path):
    class ConstantModel:
        def predict_proba(self, frame):
            assert list(frame.columns) == FEATURES
            return np.column_stack([np.full(len(frame), 0.3), np.full(len(frame), 0.7)])

    frame = dd.window_frame("KXBTC15M-B", db_path)
    assert dd.with_model_probability(frame, None)["p_model"].isna().all()
    assert (dd.with_model_probability(frame, ConstantModel())["p_model"] == 0.7).all()


def test_skip_summary_counts_every_sample(db_path):
    frame = dd.window_frame("KXBTC15M-A", db_path)
    config = StrategyConfig(min_edge=0.03, coinflip_band=0.05, max_spread=0.05)
    decisions = dd.window_decisions(frame, "p_baseline", config)
    summary = dd.skip_summary(decisions)
    assert summary["samples"].sum() == len(frame) and summary["share"].sum() == pytest.approx(1.0)
    assert set(summary["gate"]) <= set(dd.REASON_TEXT.values())
    assert dd.skip_summary(pd.DataFrame(columns=["reason"])).empty


def test_collector_health_and_recent_windows(db_path):
    now = START + 900 + 62  # 2 s after the last sample of window B (offset 55), window A closed a minute ago
    health = dd.collector_health(db_path, now=now + 3.0)
    assert health["status"] == "live" and health["snapshots"] == 180 + 12
    assert health["windows"] == 2 and health["labeled_windows"] == 1 and health["labeled_current_version"] == 1
    assert health["pending_windows"] == 0 and health["last_ticker"] == "KXBTC15M-B"
    assert dd.collector_health(db_path, now=now + 60.0)["status"] == "stalled"
    assert dd.collector_health(db_path, now=now + 3600.0)["status"] == "offline"
    assert dd.collector_health(db_path.parent / "missing.sqlite3")["status"] == "no_data"

    # an unlabeled window that closed more than a minute ago is reported as pending a label
    db = sqlite3.connect(db_path)
    db.execute("UPDATE snapshots SET label_up = NULL WHERE market_slug = 'KXBTC15M-A'")
    db.commit(); db.close()
    assert dd.collector_health(db_path, now=now + 3.0)["pending_windows"] == 1

    recent = dd.recent_windows(5, db_path, now=now)
    assert list(recent["ticker"]) == ["KXBTC15M-B", "KXBTC15M-A"]
    assert recent.loc[0, "result"] == "in progress" and recent.loc[1, "result"] == "pending label"
    assert recent.loc[1, "coverage"] == pytest.approx(1.0) and recent.loc[1, "samples"] == 180


def test_window_health_reports_gaps_and_flags(db_path):
    frame = dd.window_frame("KXBTC15M-A", db_path)
    health = dd.window_health(frame)
    assert health["samples"] == 180 and health["coverage"] == pytest.approx(1.0) and health["max_gap"] == pytest.approx(5.0)
    thinned = frame.drop(index=range(40, 46)).reset_index(drop=True)  # a 35 s hole
    health = dd.window_health(thinned)
    assert health["gaps_over_15s"] == 1 and health["max_gap"] == pytest.approx(35.0) and health["coverage"] < 1.0
    assert dd.window_health(pd.DataFrame()) == {"samples": 0}


def test_required_labeled_windows_matches_backtest_defaults():
    # 100 held-out windows at a 30% test fraction (+ embargo) is the binding requirement
    assert dd.required_labeled_windows() == 335
    assert dd.required_labeled_windows(test_fraction=0.5, embargo=0) == 200


# --------------------------------------------------------------------------- abstention logic


def random_row(rng):
    bid = round(rng.uniform(0.01, 0.95), 3)
    spread = rng.choice([0.001, 0.01, 0.03, 0.08])
    ask = min(round(bid + spread, 3), 0.99)
    row = {
        "up_bid": bid, "up_ask": ask, "down_bid": round(1 - ask, 3), "down_ask": round(1 - bid, 3),
        "mkt_up_mid": (bid + ask) / 2, "mkt_quote_valid": rng.choice([1.0, 1.0, 1.0, 0.0]),
        "realized_vol_60s_bps": rng.uniform(0.0, 10.0), "trend_efficiency_60s": rng.uniform(0.0, 1.0),
        "coinbase_is_fresh": rng.choice([1.0, 1.0, 0.0]), "coinbase_flow_gap_detected": rng.choice([0.0, 0.0, 1.0]),
    }
    if rng.random() < 0.06:
        row["up_ask"] = None
    if rng.random() < 0.06:
        row["down_ask"] = None
    if rng.random() < 0.04:
        row["up_bid"] = None
    return row


def test_checklist_first_blocker_always_equals_decide_reason():
    rng = random.Random(11)
    seen = set()
    for _ in range(4000):
        config = StrategyConfig(
            strategy=rng.choice(["value", "fade"]), min_edge=rng.choice([0.0, 0.03, 0.1]),
            coinflip_band=rng.choice([0.0, 0.05, 0.2]), max_spread=rng.choice([0.0, 0.02, 0.05]),
            min_volatility_bps=rng.choice([0.0, 3.0]), min_trend_efficiency=rng.choice([0.0, 0.5]),
            fade_stretch=rng.choice([0.05, 0.15, 0.3]),
        )
        row = random_row(rng)
        probability = rng.uniform(0.001, 0.999)
        candidate = decide(probability, row, config)
        checks = dd.gate_checklist(
            probability, row, candidate, config, sample_age=1.0, quote_age=1.0, coinbase_age=1.0,
            coinbase_fresh=row["coinbase_is_fresh"] >= 0.5, rules_valid=True, remaining=60.0, decision_horizon=60.0,
            model_present=True, model_validated=True,
        )
        first_blocker = next((c["reason"] for c in checks if c["reason"] in dd.DECIDE_ORDER and c["ok"] is False), None)
        assert first_blocker == candidate["reason"], (config, row, probability, candidate, checks)
        if candidate["reason"] is None:
            assert candidate["side"] in {"UP", "DOWN"}
        seen.add(candidate["reason"])
    # the random sweep exercises every gate, not just the easy ones
    assert seen >= set(dd.DECIDE_ORDER) | {None}


def test_checklist_marks_later_gates_not_evaluated_after_no_quote():
    row = {"up_bid": None, "up_ask": None, "down_bid": None, "down_ask": None, "mkt_up_mid": None}
    config = StrategyConfig()
    candidate = decide(0.6, row, config)
    checks = {c["reason"]: c for c in dd.gate_checklist(
        0.6, row, candidate, config, sample_age=1, quote_age=1, coinbase_age=1, coinbase_fresh=True, rules_valid=True,
        remaining=60, decision_horizon=60, model_present=True, model_validated=True,
    )}
    assert candidate["reason"] == "no_quote" and checks["no_quote"]["ok"] is False
    assert checks["coinflip"]["ok"] is None and checks["edge_below_min"]["ok"] is None


def clear_candidate(side="UP"):
    return {"side": side, "reason": None, "edge": 0.08, "ask": 0.4, "costs": 0.02, "candidate_side": side}


BASE = dict(sample_age=1.0, quote_age=1.0, coinbase_fresh=True, rules_valid=True, remaining=60.0, decision_horizon=60.0,
            model_present=True, model_validated=True)


def test_final_action_requires_a_validated_model_first():
    assert dd.final_action(clear_candidate(), **BASE) == ("UP", [])
    assert dd.final_action(clear_candidate("DOWN"), **BASE)[0] == "DOWN"
    assert dd.final_action(clear_candidate(), **{**BASE, "model_validated": False})[0] == "MODEL NOT VALIDATED"
    assert dd.final_action(clear_candidate(), **{**BASE, "model_present": False})[0] == "DATA CAPTURE ONLY"
    # no model beats every other state, even a stale one
    assert dd.final_action(clear_candidate(), **{**BASE, "model_present": False, "sample_age": 99.0})[0] == "DATA CAPTURE ONLY"


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"sample_age": 11.0}, "stale_sample"),
        ({"quote_age": 11.0}, "stale_quote"),
        ({"coinbase_fresh": False}, "coinbase_stale"),
        ({"rules_valid": False}, "rules_not_confirmed"),
    ],
)
def test_any_stale_input_forces_skip(override, reason):
    action, reasons = dd.final_action(clear_candidate(), **{**BASE, **override})
    assert action == "SKIP" and reason in reasons


def test_signal_only_near_the_tested_horizon():
    assert dd.final_action(clear_candidate(), **{**BASE, "remaining": 69.0})[0] == "UP"
    assert dd.final_action(clear_candidate(), **{**BASE, "remaining": 200.0})[0] == "WAIT FOR TESTED HORIZON"
    skipped = {"side": "SKIP", "reason": "edge_below_min", "edge": 0.0, "ask": 0.5, "costs": 0.02, "candidate_side": "UP"}
    action, reasons = dd.final_action(skipped, **BASE)
    assert action == "SKIP" and reasons == ["edge_below_min"]


# --------------------------------------------------------------------------- saved reports


def test_report_tables_from_saved_json(tmp_path):
    backfill = {
        "horizons": {"300": {
            "test_windows": 1266, "market_mid": {"brier": 0.1295}, "spot_model": {"brier": 0.1328},
            "spot_plus_market_model": {"brier": 0.1317}, "distance_z_baseline": {"brier": 0.1345}, "climatology": {"brier": 0.2497},
            "spot_minus_market_brier": {"mean": 0.0033, "ci95": [0.0001, 0.0066]},
            "trading_spot_model": {"value_slip0.01": {"trades": 443, "mean_pnl_per_trade": -0.0092, "mean_pnl_ci95": [-0.047, 0.0257], "max_drawdown_shares": 12.0}},
        }, "60": {"test_windows": 700, "market_mid": {"brier": 0.05}}},
        "verdicts": {"300": {"passed": False, "reasons": ["a", "b"]}},
    }
    table = dd.backfill_rows(backfill)
    assert list(table["horizon_s"]) == [60, 300]  # numeric order, not string order
    row = table.set_index("horizon_s").loc[300]
    assert row["diff_lo"] == 0.0001 and row["pnl_hi"] == 0.0257 and row["trades"] == 443 and row["reasons"] == "a; b"
    assert not table.set_index("horizon_s").loc[60, "passed"]

    explore = {"horizons": {"120": {"holdout": 1143, "selected": {"model": "M2", "min_edge": 0.03}, "holdout_result": {
        "market_brier": 0.0738, "model_brier": 0.0760,
        "model_minus_market_brier_bonferroni_ci": {"mean": 0.0022, "ci": [-0.0005, 0.005]},
        "value": {"trades": 129, "mean_pnl_per_trade": -0.0787, "mean_pnl_ci95": [-0.153, -0.0023]},
    }}}}
    table = dd.explore_rows(explore)
    assert table.loc[0, "chosen_on_validation"] == "M2" and table.loc[0, "pnl_hi"] == -0.0023
    assert dd.backfill_rows(None).empty and dd.explore_rows({}).empty

    path = tmp_path / "report.json"
    assert dd.load_report(path) is None
    path.write_text("{not json")
    assert dd.load_report(path) is None
    path.write_text(json.dumps({"ok": 1}))
    assert dd.load_report(path) == {"ok": 1}


def test_end_labels_stay_ordered_apart_and_inside_the_plot():
    assert dd.spread_labels([0.30, 0.60]) == [0.30, 0.60]  # already apart: untouched
    assert dd.spread_labels([0.50, 0.52]) == pytest.approx([0.50, 0.62])  # pushed apart upward, order kept
    assert dd.spread_labels([0.52, 0.50]) == pytest.approx([0.62, 0.50])  # same, whichever series is higher
    top = dd.spread_labels([0.999, 0.954])  # both near the ceiling: stay inside, higher value stays on top
    assert top[0] == pytest.approx(0.96) and top[1] == pytest.approx(0.84)
    bottom = dd.spread_labels([0.001, 0.003])
    assert bottom[0] == pytest.approx(0.04) and bottom[1] == pytest.approx(0.16)
    assert dd.spread_labels([0.7]) == [0.7] and dd.spread_labels([]) == []
