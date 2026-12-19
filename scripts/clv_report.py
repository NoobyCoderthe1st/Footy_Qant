import argparse
import sqlite3
import statistics
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.storage import get_db_path, init_db


def _load_clv_pairs(
    db_path: Optional[Path] = None,
    market_filter: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Joins execution closing lines (football_com_live) with sharp benchmark lines
    (pinnacle_sharp) on (match_key, market, outcome, specifier), and left-joins
    settlements for realized outcome context.
    """
    target = init_db(db_path, auto_migrate=(db_path is None))
    where_clause = "AND LOWER(fb.market) = LOWER(?)" if market_filter else ""
    params: tuple[Any, ...] = (market_filter,) if market_filter else ()

    query = f"""
        SELECT
            fb.match_key,
            fb.kickoff,
            fb.home,
            fb.away,
            fb.market,
            fb.outcome,
            fb.specifier,
            fb.closing_odds      AS fb_odds,
            fb.closing_fair_prob AS fb_fair_prob,
            pin.closing_odds     AS pin_odds,
            pin.closing_fair_prob AS pin_fair_prob,
            fb.captured_at       AS fb_captured_at,
            pin.captured_at      AS pin_captured_at,
            s.final_score
        FROM closing_lines fb
        INNER JOIN closing_lines pin
            ON  fb.match_key = pin.match_key
            AND fb.market    = pin.market
            AND fb.outcome   = pin.outcome
            AND fb.specifier = pin.specifier
        LEFT JOIN settlements s
            ON fb.match_key = s.match_key
        WHERE fb.source  = 'football_com_live'
          AND pin.source = 'pinnacle_sharp'
          AND fb.closing_odds IS NOT NULL
          AND pin.closing_fair_prob IS NOT NULL
          {where_clause}
        ORDER BY COALESCE(fb.kickoff, fb.captured_at) DESC
    """

    with closing(sqlite3.connect(str(target))) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()

    results: list[dict[str, Any]] = []
    for r in rows:
        fb_odds = float(r["fb_odds"])
        pin_fair_prob = float(r["pin_fair_prob"])
        true_clv = (fb_odds * pin_fair_prob) - 1.0
        pin_fair_odds = (1.0 / pin_fair_prob) if pin_fair_prob > 0 else None
        results.append(
            {
                "match_key": r["match_key"],
                "kickoff": (r["kickoff"] or "")[:16].replace("T", " "),
                "match": f"{r['home']} vs {r['away']}",
                "market": r["market"],
                "outcome": r["outcome"],
                "specifier": r["specifier"] or "",
                "fb_odds": fb_odds,
                "pin_odds": float(r["pin_odds"]) if r["pin_odds"] is not None else None,
                "pin_fair_odds": pin_fair_odds,
                "pin_fair_prob": pin_fair_prob,
                "true_clv": true_clv,
                "final_score": r["final_score"] or "-",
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
            "Note: SharpOddsClient currently logs 1X2 (Home/Draw/Away). "
            "Ensure Football.com 1X2 closing lines exist for the same matches."
        )
        return

    header = (
        f"{'Kickoff (UTC)':<16}  {'Match':<34}  {'Mkt/Out':<14}  "
        f"{'FB':>5}  {'PinFair':>7}  {'CLV':>7}  {'Score':>6}"
    )
    print(header)
    print("-" * len(header))

    for row in pairs[:limit]:
        mkt_out = f"{row['market']}:{row['outcome']}"
        pin_fair_str = f"{row['pin_fair_odds']:.2f}" if row["pin_fair_odds"] else "-"
        print(
            f"{row['kickoff']:<16}  {row['match'][:34]:<34}  {mkt_out[:14]:<14}  "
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
        f"Sample: {len(pairs)} matched line(s) | "
        f"Avg True CLV: {avg_clv:+.2%} | "
        f"Median: {med_clv:+.2%} | "
        f"Beat Pinnacle: {beat_count}/{len(clvs)} ({beat_rate:.1%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Football.com closing lines against Pinnacle sharp fair probabilities."
    )
    parser.add_argument("--db", type=Path, default=None, help="Optional SQLite DB path override")
    parser.add_argument("--market", default=None, help="Filter by market name (e.g. '1X2')")
    parser.add_argument("--limit", type=int, default=50, help="Max rows to print")
    args = parser.parse_args()

    print_clv_report(db_path=args.db, market_filter=args.market, limit=args.limit)


if __name__ == "__main__":
    main()