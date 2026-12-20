import argparse
import sqlite3
import statistics
import sys
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.storage import get_db_path, init_db
from utils.team_registry import team_similarity



def _market_bucket(market: str) -> str:
    m = market.strip().lower()
    if m in ("1x2", "1x2 - 2up"):
        return "1X2 / 2UP"
    if m == "double chance":
        return "Double Chance"
    if m == "over/under":
        return "Over/Under"
    return market.strip()


def _load_clv_pairs(
    db_path: Optional[Path] = None,
    market_filter: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Joins execution closing lines (football_com_live) with sharp benchmark lines
    (pinnacle_sharp) using exact match_key first, then team_similarity + kickoff
    window fallback, and looks up settlements for realized outcome context.
    """
    target = init_db(db_path, auto_migrate=(db_path is None))
    target_mkt_group = _market_group(market_filter) if market_filter else None

    with closing(sqlite3.connect(str(target))) as conn:
        conn.row_factory = sqlite3.Row
        fb_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT *
                FROM closing_lines
                WHERE source = 'football_com_live'
                  AND closing_odds IS NOT NULL
                ORDER BY COALESCE(kickoff, captured_at) DESC
                """
            ).fetchall()
        ]
        pin_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT *
                FROM closing_lines
                WHERE source = 'pinnacle_sharp'
                  AND closing_fair_prob IS NOT NULL
                """
            ).fetchall()
        ]
        scores_by_key = {
            str(r["match_key"]): str(r["final_score"])
            for r in conn.execute(
                "SELECT match_key, final_score FROM settlements WHERE final_score IS NOT NULL"
            ).fetchall()
        }

    results: list[dict[str, Any]] = []
    for fb in fb_rows:
        if target_mkt_group and _market_group(str(fb.get("market") or "")) != target_mkt_group:
            continue

        pin = _find_best_pinnacle_row(fb, pin_rows)
        if pin is None:
            continue

        fb_odds = float(fb["closing_odds"])
        pin_fair_prob = float(pin["closing_fair_prob"])
        true_clv = (fb_odds * pin_fair_prob) - 1.0
        pin_fair_odds = (1.0 / pin_fair_prob) if pin_fair_prob > 0 else None

        final_score = (
            scores_by_key.get(str(fb.get("match_key") or ""))
            or scores_by_key.get(str(pin.get("match_key") or ""))
            or "-"
        )

        results.append(
            {
                "match_key": fb["match_key"],
                "kickoff": (fb.get("kickoff") or "")[:16].replace("T", " "),
                "match": f"{fb['home']} vs {fb['away']}",
                "market": fb["market"],
                "market_bucket": _market_bucket(str(fb["market"])),
                "outcome": fb["outcome"],
                "specifier": fb.get("specifier") or "",
                "fb_odds": fb_odds,
                "pin_odds": float(pin["closing_odds"]) if pin.get("closing_odds") is not None else None,
                "pin_fair_odds": pin_fair_odds,
                "pin_fair_prob": pin_fair_prob,
                "true_clv": true_clv,
                "final_score": final_score,
            }
        )
    return results


def _count_by_source(db_path: Optional[Path] = None) -> dict[str, int]:
    target = init_db(db_path, auto_migrate=(db_path is None))
    with closing(sqlite3.connect(str(target))) as conn:
        rows = conn.execute(
            "SELECT source, COUNT(*) FROM closing_lines GROUP BY source ORDER BY COUNT(*) DESC"
        ).fetchall()
    return {str(src): int(cnt) for src, cnt in rows}


def _print_market_summary(pairs: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in pairs:
        grouped[row["market_bucket"]].append(row["true_clv"])

    preferred_order = ["1X2 / 2UP", "Double Chance", "Over/Under"]
    ordered_keys = [k for k in preferred_order if k in grouped] + sorted(
        k for k in grouped if k not in preferred_order
    )

    print("\n--- Breakdown by Market ---")
    header = f"{'Market':<16}  {'Count':>5}  {'Avg CLV':>8}  {'Median':>8}  {'Beat Pinnacle':>15}"
    print(header)
    print("-" * len(header))

    for key in ordered_keys:
        clvs = grouped[key]
        avg = statistics.fmean(clvs)
        med = statistics.median(clvs)
        beats = sum(1 for c in clvs if c > 0)
        rate = beats / len(clvs)
        print(
            f"{key:<16}  {len(clvs):>5}  {avg:>+7.2%}  {med:>+7.2%}  "
            f"{beats:>4}/{len(clvs):<3} ({rate:>5.1%})"
        )


def print_clv_report(
    db_path: Optional[Path] = None,
    market_filter: Optional[str] = None,
    limit: int = 50,
) -> None:
    src_counts = _count_by_source(db_path)
    pairs = _load_clv_pairs(db_path=db_path, market_filter=market_filter)

    print("=== True CLV Benchmark Report (Football.com vs Pinnacle) ===")
    print(f"DB: {get_db_path(db_path)}")
    print("Closing-line rows by source:", src_counts or "none")
    print()

    if not pairs:
        print("No overlapping (football_com_live x pinnacle_sharp) rows found yet.")
        print(
            "Ensure SharpOddsClient is logging 1X2/totals/derived Double Chance "
            "during your pre-kickoff closing window."
        )
        return

    header = (
        f"{'Kickoff (UTC)':<16}  {'Match':<34}  {'Mkt/Out':<18}  "
        f"{'FB':>5}  {'PinFair':>7}  {'CLV':>7}  {'Score':>6}"
    )
    print(header)
    print("-" * len(header))

    for row in pairs[:limit]:
        mkt_out = f"{row['market']}:{row['outcome']}"
        pin_fair_str = f"{row['pin_fair_odds']:.2f}" if row["pin_fair_odds"] else "-"
        print(
            f"{row['kickoff']:<16}  {row['match'][:34]:<34}  {mkt_out[:18]:<18}  "
            f"{row['fb_odds']:>5.2f}  {pin_fair_str:>7}  {row['true_clv']:>+6.1%}  "
            f"{row['final_score']:>6}"
        )

    clvs = [r["true_clv"] for r in pairs]
    avg_clv = statistics.fmean(clvs)
    med_clv = statistics.median(clvs)
    beat_count = sum(1 for c in clvs if c > 0)
    beat_rate = beat_count / len(clvs)

    print("-" * len(header))
    print(
        f"Overall: {len(pairs)} matched line(s) | "
        f"Avg True CLV: {avg_clv:+.2%} | "
        f"Median: {med_clv:+.2%} | "
        f"Beat Pinnacle: {beat_count}/{len(clvs)} ({beat_rate:.1%})"
    )

    _print_market_summary(pairs)


def _parse_iso_utc(raw: Any) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _market_group(market: str) -> str:
    m = (market or "").strip().lower()
    if m.startswith("1x2"):
        return "1X2"
    if "double chance" in m or m == "dc":
        return "DC"
    if "over/under" in m or "total" in m or m == "o/u":
        return "O/U"
    return m


def _find_best_pinnacle_row(
    fb_row: dict[str, Any],
    pin_rows: list[dict[str, Any]],
    max_ko_diff_hours: float = 2.0,
    min_sim: float = 0.65,
) -> Optional[dict[str, Any]]:
    """
    Matches a football_com_live row against pinnacle_sharp rows:
      1. Exact match_key + market_group + outcome + specifier
      2. Fallback: team_similarity(home) & team_similarity(away) + kickoff within ±2h
    """
    fb_mk = str(fb_row.get("match_key") or "").strip().lower()
    fb_mg = _market_group(str(fb_row.get("market") or ""))
    fb_out = str(fb_row.get("outcome") or "").strip().lower()
    fb_spec = str(fb_row.get("specifier") or "").strip().lower()
    fb_ko = _parse_iso_utc(fb_row.get("kickoff"))
    fb_home = str(fb_row.get("home") or "")
    fb_away = str(fb_row.get("away") or "")
    
    

    # Filter Pinnacle candidates to the same market/outcome/specifier first
    candidates = [
        p for p in pin_rows
        if _market_group(str(p.get("market") or "")) == fb_mg
        and str(p.get("outcome") or "").strip().lower() == fb_out
        and str(p.get("specifier") or "").strip().lower() == fb_spec
    ]
    if not candidates:
        return None

    # 1. Fast path: exact match_key
    for p in candidates:
        if str(p.get("match_key") or "").strip().lower() == fb_mk:
            return p

    # 2. Fallback: normalized team similarity + kickoff window
    best: Optional[dict[str, Any]] = None
    best_score = 0.0
    for p in candidates:
        if fb_ko is not None:
            p_ko = _parse_iso_utc(p.get("kickoff"))
            if p_ko is not None:
                diff_hrs = abs((fb_ko - p_ko).total_seconds()) / 3600.0
                if diff_hrs > max_ko_diff_hours:
                    continue

        h_sim = team_similarity(fb_home, str(p.get("home") or ""))
        a_sim = team_similarity(fb_away, str(p.get("away") or ""))
        if h_sim < 0.55 or a_sim < 0.55:
            continue

        avg = (h_sim + a_sim) / 2.0
        if avg >= min_sim and avg > best_score:
            best_score = avg
            best = p

    return best


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Football.com closing lines against Pinnacle sharp fair probabilities."
    )
    parser.add_argument("--db", type=Path, default=None, help="Optional SQLite DB path override")
    parser.add_argument("--market", default=None, help="Filter by market name (e.g. '1X2', 'Over/Under')")
    parser.add_argument("--limit", type=int, default=50, help="Max rows to print")
    args = parser.parse_args()

    print_clv_report(db_path=args.db, market_filter=args.market, limit=args.limit)


if __name__ == "__main__":
    main()