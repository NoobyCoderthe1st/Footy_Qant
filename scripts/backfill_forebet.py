import random
import time
from datetime import date, timedelta

from data.forebet_client import fetch_forebet_all
from data.storage import load_forebet_benchmarks, save_forebet_rows

RATE_LIMIT_HINTS = ("403", "429", "503", "cloudflare", "just a moment", "challenge", "captcha")


def _looks_rate_limited(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(hint in msg for hint in RATE_LIMIT_HINTS)


def backfill_forebet(
    days_back: int = 60,
    refresh_recent_days: int = 3,
    min_delay: float = 2.5,
    max_delay: float = 5.5,
    max_days_per_run: int = 20,
    max_consecutive_failures: int = 3,
    cooldown_sec: float = 30.0,
) -> None:
    today = date.today()
    fetched = 0
    consecutive_failures = 0

    for offset in range(days_back, -1, -1):
        if fetched >= max_days_per_run:
            print(f"Reached batch cap ({max_days_per_run} days). Re-run later to continue.")
            break

        d_str = (today - timedelta(days=offset)).isoformat()
        existing = load_forebet_benchmarks(match_date=d_str, limit=5)

        if existing and offset > refresh_recent_days:
            continue

        try:
            rows = fetch_forebet_all(d_str)
            n = save_forebet_rows(rows, d_str)
            print(f"[{d_str}] saved/updated {n} rows ({fetched + 1}/{max_days_per_run})")
            fetched += 1
            consecutive_failures = 0
        except Exception as exc:
            consecutive_failures += 1
            print(f"[{d_str}] failed ({consecutive_failures}/{max_consecutive_failures}): {exc}")

            if consecutive_failures >= max_consecutive_failures:
                print("Too many consecutive failures — aborting cleanly to avoid a longer block.")
                break

            if _looks_rate_limited(exc):
                wait = cooldown_sec * (2 ** (consecutive_failures - 1))
                print(f"Rate-limit/challenge detected — cooling down for {wait:.0f}s...")
                time.sleep(wait)
                continue

        if fetched < max_days_per_run:
            time.sleep(random.uniform(min_delay, max_delay))


if __name__ == "__main__":
    backfill_forebet(
        days_back=60,
        refresh_recent_days=3,
        min_delay=2.5,
        max_delay=5.5,
        max_days_per_run=20,
    )