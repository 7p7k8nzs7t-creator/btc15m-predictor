"""Run the read-only collector inside the hosted dashboard process.

On Streamlit Community Cloud there is no separate machine to run `btc15m-collect --continuous`,
so the dashboard starts the same collector on a background thread. It is on automatically when
the app runs on Streamlit Cloud (the repo is mounted under /mount/src) and off locally, where
./start.sh runs the collector as its own process. Override with BTC15M_EMBED_COLLECTOR=1 or 0.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import threading
import time
import traceback


def should_embed() -> bool:
    flag = os.environ.get("BTC15M_EMBED_COLLECTOR", "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if flag in ("0", "false", "no", "off"):
        return False
    return os.path.isdir("/mount/src")


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        market_ticker=None,
        price_to_beat=None,
        sample_seconds=5.0,
        quote_poll_seconds=2.0,
        beat_wait_seconds=60.0,
        continuous=True,
    )


def run_forever() -> None:
    from .collector import collect_continuously

    while True:
        try:
            asyncio.run(collect_continuously(_args()))
        except Exception:  # noqa: BLE001 - keep the recorder alive; log and restart
            traceback.print_exc()
        time.sleep(10.0)


def start() -> threading.Thread:
    thread = threading.Thread(target=run_forever, name="btc15m-collector", daemon=True)
    thread.start()
    return thread
