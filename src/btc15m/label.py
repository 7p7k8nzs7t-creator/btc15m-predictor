from __future__ import annotations

import argparse
import time

from . import kalshi
from .common import DB_PATH, connect_db

# Kalshi publishes floor_strike rounded to two decimals; allow one cent of noise.
STRIKE_TOLERANCE_USD = 0.011


def settled_label(market: dict) -> int | None:
    """Final outcome for a Kalshi market, or None if unsettled or the sources disagree.

    The reported result must agree with the rule re-derived from the published values
    (Yes iff expiration_value >= floor_strike; a tie resolves Yes).
    """
    label = kalshi.result_label(market)
    if label is None:
        return None
    derived = kalshi.rule_label(market)
    if derived is not None and derived != label:
        return None
    return label


def label_one(ticker: str) -> int:
    market = kalshi.fetch_market(ticker)
    label = kalshi.result_label(market)
    if label is None:
        raise RuntimeError("Kalshi has not settled this market yet.")
    derived = kalshi.rule_label(market)
    if derived is not None and derived != label:
        raise RuntimeError(
            f"Reported result ({'Yes' if label else 'No'}) disagrees with expiration_value vs floor_strike. "
            "Not labeling; inspect this market manually."
        )
    db = connect_db(DB_PATH)
    published = kalshi.strike(market)
    if published is not None:
        captured = db.execute(
            "SELECT MIN(price_to_beat), MAX(price_to_beat) FROM snapshots WHERE market_slug = ?", (ticker,)
        ).fetchone()
        if captured[0] is not None and (
            abs(captured[0] - published) > STRIKE_TOLERANCE_USD or abs(captured[1] - published) > STRIKE_TOLERANCE_USD
        ):
            db.close()
            raise RuntimeError(
                f"Captured strike ({captured[0]:.2f}) differs from the published floor_strike ({published:.2f}); "
                "distance features for this window are wrong. Not labeling."
            )
    source = "kalshi_result+rule_check" if derived is not None else "kalshi_result"
    cursor = db.execute("UPDATE snapshots SET label_up = ?, label_source = ? WHERE market_slug = ?", (label, source, ticker))
    db.commit()
    updated = cursor.rowcount
    db.close()
    if updated == 0:
        raise RuntimeError(f"No captured snapshots were found for {ticker!r}.")
    print(f"Labeled {updated} rows for {ticker}: {'UP (Yes)' if label else 'DOWN (No)'} ({source})")
    return label


def label_pending(min_age_seconds: float = 60.0) -> int:
    """Label every unlabeled captured window that ended at least `min_age_seconds` ago."""
    db = connect_db(DB_PATH)
    tickers = [
        row[0]
        for row in db.execute(
            "SELECT DISTINCT market_slug FROM snapshots WHERE label_up IS NULL AND window_end_ts < ? ORDER BY window_end_ts",
            (time.time() - min_age_seconds,),
        )
    ]
    db.close()
    done = 0
    for ticker in tickers:
        try:
            label_one(ticker)
            done += 1
        except Exception as exc:  # keep going; report and retry on the next run
            print(f"Skipped {ticker}: {exc}")
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Kalshi's settled outcome to captured windows.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--market-ticker", "--market-slug", dest="ticker", help="e.g. KXBTC15M-26DEC051915-15")
    group.add_argument("--pending", action="store_true", help="Label every finished, still-unlabeled window")
    args = parser.parse_args()
    if args.pending:
        print(f"Labeled {label_pending()} windows.")
    else:
        label_one(args.ticker)


if __name__ == "__main__":
    main()
