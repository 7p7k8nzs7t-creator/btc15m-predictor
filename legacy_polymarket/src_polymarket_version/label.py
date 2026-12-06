from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from typing import Any

from .common import DB_PATH, connect_db, gamma_final_price, gamma_price_to_beat, parse_jsonish

# Published values are float renderings of the same Chainlink reports; allow rounding noise.
BEAT_TOLERANCE_USD = 0.05


def fetch_event(slug: str) -> dict[str, Any]:
    url = f"https://gamma-api.polymarket.com/events/slug/{urllib.parse.quote(slug, safe='')}"
    request = urllib.request.Request(url, headers={"User-Agent": "btc15m-research/0.1"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def outcome_price_label(event: dict[str, Any]) -> int | None:
    """Label from the closed market's final outcome prices (1/0)."""
    for market in event.get("markets") or []:
        # Binary quotes can briefly touch 1.00/0.00 before resolution. Require
        # Gamma to mark the event or market closed before accepting them.
        if not (market.get("closed") is True or event.get("closed") is True):
            continue
        outcomes = parse_jsonish(market.get("outcomes"), []) or []
        prices = parse_jsonish(market.get("outcomePrices"), []) or []
        if len(outcomes) != len(prices) or not outcomes:
            continue
        try:
            values = {str(outcome).strip().lower(): float(price) for outcome, price in zip(outcomes, prices)}
        except (TypeError, ValueError):
            continue
        if "up" not in values or "down" not in values:
            continue
        if values["up"] >= 0.999 and values["down"] <= 0.001:
            return 1
        if values["down"] >= 0.999 and values["up"] <= 0.001:
            return 0
    return None


def metadata_label(event: dict[str, Any]) -> int | None:
    """Rule check: Up iff closing 60s TWAP >= opening 60s TWAP (ties resolve Up)."""
    beat = gamma_price_to_beat(event)
    final = gamma_final_price(event)
    if beat is None or final is None:
        return None
    return 1 if final >= beat else 0


def resolved_label(event: dict[str, Any]) -> int | None:
    """Final outcome, or None while unresolved or if the two published sources disagree."""
    price_label = outcome_price_label(event)
    if price_label is None:
        return None
    rule_label = metadata_label(event)
    if rule_label is not None and rule_label != price_label:
        return None
    return price_label


def label_one(slug: str) -> int:
    event = fetch_event(slug)
    price_label = outcome_price_label(event)
    rule_label = metadata_label(event)
    if price_label is None:
        raise RuntimeError("Polymarket has not published a clear Up/Down resolution for this market yet.")
    if rule_label is not None and rule_label != price_label:
        raise RuntimeError(
            f"Resolved outcome ({'UP' if price_label else 'DOWN'}) disagrees with published finalPrice vs "
            "priceToBeat. Not labeling; inspect this market manually."
        )
    label = price_label
    db = connect_db(DB_PATH)
    published_beat = gamma_price_to_beat(event)
    if published_beat is not None:
        captured = db.execute(
            "SELECT MIN(price_to_beat), MAX(price_to_beat) FROM snapshots WHERE market_slug = ?", (slug,)
        ).fetchone()
        if captured[0] is not None and (
            abs(captured[0] - published_beat) > BEAT_TOLERANCE_USD or abs(captured[1] - published_beat) > BEAT_TOLERANCE_USD
        ):
            db.close()
            raise RuntimeError(
                f"Captured Price to Beat ({captured[0]:.4f}) differs from the published value ({published_beat:.4f}); "
                "distance features for this window are wrong. Not labeling."
            )
    source = "outcome_prices+metadata" if rule_label is not None else "outcome_prices"
    cursor = db.execute(
        "UPDATE snapshots SET label_up = ?, label_source = ? WHERE market_slug = ?", (label, source, slug)
    )
    db.commit()
    updated = cursor.rowcount
    db.close()
    if updated == 0:
        raise RuntimeError(f"No captured snapshots were found for {slug!r}.")
    print(f"Labeled {updated} rows for {slug}: {'UP' if label else 'DOWN'} ({source})")
    return label


def label_pending(min_age_seconds: float = 120.0) -> int:
    """Label every unlabeled captured window that ended at least `min_age_seconds` ago."""
    import time

    db = connect_db(DB_PATH)
    slugs = [
        row[0]
        for row in db.execute(
            "SELECT DISTINCT market_slug FROM snapshots WHERE label_up IS NULL AND window_end_ts < ? ORDER BY window_end_ts",
            (time.time() - min_age_seconds,),
        )
    ]
    db.close()
    done = 0
    for slug in slugs:
        try:
            label_one(slug)
            done += 1
        except Exception as exc:  # keep going; report and retry on the next run
            print(f"Skipped {slug}: {exc}")
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the settled Polymarket outcome to captured windows.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--market-slug")
    group.add_argument("--pending", action="store_true", help="Label every finished, still-unlabeled window")
    args = parser.parse_args()
    if args.pending:
        print(f"Labeled {label_pending()} windows.")
    else:
        label_one(args.market_slug)


if __name__ == "__main__":
    main()
