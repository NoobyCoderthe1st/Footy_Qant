import time
from datetime import date, timedelta

from data.forebet_client import fetch_forebet_ou
from data.storage import load_forebet_ou_benchmarks, save_forebet_ou_rows


def backfill_ou(
    days_back: int = 60,
    batch_cap: int = 20,
    delay_sec: float = 1.5,
    skip_existing: bool = True,
) -> None:
    today = date.today()
    today_iso = today.isoformat()
    dates = [(today - timedelta(days=i)).isoformat() for i in range(days_back)]

    saved_days = 0
    for d in dates:
        if saved_days >= batch_cap:
            print(f"Reached batch cap ({batch_cap} days). Re-run later to continue.")
            break

        if skip_existing and d != today_iso:
            existing = load_forebet_ou_benchmarks(match_date=d, limit=50)
            if len(existing) >= 40:
                print(f"[{d}] skipped (already have {len(existing)}+ rows)")
                continue

        for attempt in range(1, 4):
            try:
                rows = fetch_forebet_ou(d)
                n = save_forebet_ou_rows(rows, d)
                print(f"[{d}] saved/updated {n} O/U rows ({saved_days + 1}/{batch_cap})")
                saved_days += 1
                break
            except Exception as exc:
                print(f"[{d}] failed ({attempt}/3): {exc}")
                if "403" in str(exc) or "429" in str(exc):
                    print("Rate-limit/challenge detected — cooling down for 30s...")
                    time.sleep(30)
                else:
                    time.sleep(3)

        time.sleep(delay_sec)


if __name__ == "__main__":
    backfill_ou(days_back=60, batch_cap=20, delay_sec=1.5)