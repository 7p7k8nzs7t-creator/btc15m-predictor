"""End-to-end checks of the Streamlit page: what it shows when the abstention gates are, and are not, satisfied."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

from btc15m import common, kalshi
from btc15m.common import FEATURE_VERSION, FEATURES, connect_db, insert_snapshot
from btc15m.research import StrategyConfig

from helpers import sample

ROOT = Path(__file__).resolve().parents[1]
TICKER = "KXBTC15M-TEST-00"
RULES = (
    "If the simple average of the sixty seconds of CF Benchmarks' BRTI before the close is at least the simple average "
    "of the sixty seconds before the open, the market resolves to Yes."
)


def iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


def save_model(directory, *, passed=True, config_overrides=None):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(500, len(FEATURES))), columns=FEATURES)
    labels = (frame["distance_z"] + rng.normal(scale=0.5, size=500) > 0).astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(frame, labels)
    path = directory / "model.joblib"
    joblib.dump({"model": model, "features": FEATURES, "feature_version": FEATURE_VERSION, "trained_markets": 250}, path)
    config = {**StrategyConfig().as_dict(), **(config_overrides or {})}
    metrics = {"verdict": {"passed": passed, "reasons": [] if passed else ["x"]}, "config": config,
               "decision_seconds_before_close": 60.0, "train_windows": 250, "test_windows": 110}
    path.with_suffix(".metrics.json").write_text(json.dumps(metrics))
    return path


def run_page(tmp_path, monkeypatch, *, model=None, age=0.5, remaining=60.0, rules=RULES, bid=0.30, ask=0.31, distance=25.0):
    """A collector database whose newest sample is `age` s old in a window with `remaining` s left."""
    now = time.time()
    end = now + remaining
    start = end - 900.0
    db_file = tmp_path / "live.sqlite3"
    db = connect_db(db_file)
    offset = 0.0
    while start + offset <= now - age:
        insert_snapshot(db, sample(TICKER, start, offset, bid=bid, ask=ask, distance=distance, strike=43_000.0))
        offset += 5.0
    db.close()
    market = {"ticker": TICKER, "open_time": iso(start), "close_time": iso(end), "rules_primary": rules, "rules_secondary": "",
              "strike_type": "greater_or_equal", "floor_strike": 43_000.0, "status": "active"}

    def fake_get_json(path, params=None, timeout=10.0, retries=3):
        if path == "/markets":
            return {"markets": [market]}
        assert path.startswith("/markets/"), path
        return {"market": market}

    monkeypatch.setattr(common, "DB_PATH", db_file)
    monkeypatch.setattr(kalshi, "get_json", fake_get_json)
    monkeypatch.setenv("BTC15M_MODEL", str(model or tmp_path / "no_model.joblib"))
    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def headline(at):
    return at.subheader[0].value


def test_without_a_model_the_page_is_capture_only_even_with_a_huge_gap(tmp_path, monkeypatch):
    at = run_page(tmp_path, monkeypatch)
    assert headline(at) == "DATA CAPTURE ONLY"
    labels = {m.label: m.value for m in at.metric}
    assert labels["Kalshi Yes (mid)"] == "30.5%" and labels["Baseline P(Up)"].endswith("%")
    # the baseline disagrees wildly with Kalshi here; the page must still not call a trade
    assert not any(h in {"UP", "DOWN"} for h in (s.value for s in at.subheader))


def test_validated_model_at_the_tested_horizon_can_signal_but_never_places_orders(tmp_path, monkeypatch):
    at = run_page(tmp_path, monkeypatch, model=save_model(tmp_path))
    assert headline(at) == "UP"
    text = " ".join(str(el.value) for el in at.success)
    assert "never places orders" in text and "not an order" in text


def test_a_model_that_passed_with_different_settings_is_not_trusted(tmp_path, monkeypatch):
    at = run_page(tmp_path, monkeypatch, model=save_model(tmp_path, config_overrides={"min_edge": 0.10}))
    assert headline(at) == "MODEL NOT VALIDATED"
    at = run_page(tmp_path, monkeypatch, model=save_model(tmp_path, passed=False))
    assert headline(at) == "MODEL NOT VALIDATED"


def test_stale_data_forces_skip_and_says_so(tmp_path, monkeypatch):
    at = run_page(tmp_path, monkeypatch, model=save_model(tmp_path), age=45.0)
    assert headline(at) == "SKIP"
    assert any("45 s old" in str(el.value) or "s old, so nothing below is current" in str(el.value) for el in at.error)


def test_unexpected_settlement_rules_disable_signals(tmp_path, monkeypatch):
    at = run_page(tmp_path, monkeypatch, model=save_model(tmp_path), rules="Resolves Yes if the closing price is above the strike.")
    assert headline(at) == "SKIP"
    assert any("do not match" in str(el.value) for el in at.warning)


def test_no_signal_away_from_the_tested_decision_time(tmp_path, monkeypatch):
    at = run_page(tmp_path, monkeypatch, model=save_model(tmp_path), remaining=400.0)
    assert headline(at) == "WAIT FOR TESTED HORIZON"


def test_page_survives_an_empty_database(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DB_PATH", tmp_path / "nothing_yet.sqlite3")
    monkeypatch.setattr(kalshi, "get_json", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setenv("BTC15M_MODEL", str(tmp_path / "no_model.joblib"))
    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("No data yet" in str(el.value) for el in at.info)
