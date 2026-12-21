import math
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "footy_quant.db"


def _brier(prob: float, outcome: int) -> float:
    return (prob - outcome) ** 2


def _logloss(prob: float, outcome: int, eps: float = 1e-6) -> float:
    p = max(eps, min(1.0 - eps, prob))
    return -(outcome * math.log(p) + (1 - outcome) * math.log(1.0 - p))


def _odds_bucket(odds: float) -> str:
    if odds < 1.35:
        return "1.01 - 1.34"
    if odds < 1.65:
        return "1.35 - 1.64"
    if odds < 2.10:
        return "1.65 - 2.09"
    if odds < 3.00:
        return "2.10 - 2.99"
    return "3.00+"


def _safe_float(val: Any) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def _load_settled_rows(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Joins pick_snapshots, settlements, and closing_lines, returning deduped rows."""
    conn.row_factory = sqlite3.Row
    tables = {
        r["name"]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if "pick_snapshots" not in tables or "settlements" not in tables:
        return []

    snap_cols = {r["name"] for r in conn.execute("PRAGMA table_info(pick_snapshots)").fetchall()}
    settle_cols = {r["name"] for r in conn.execute("PRAGMA table_info(settlements)").fetchall()}
    cl_cols = (
        {r["name"] for r in conn.execute("PRAGMA table_info(closing_lines)").fetchall()}
        if "closing_lines" in tables
        else set()
    )

    # Pick the matching join key present in your schema
    join_key = next(
        (k for k in ("snapshot_id", "pick_id", "id") if k in snap_cols and k in settle_cols),
        None,
    )
    if not join_key:
        return []

    select_cl = (
        f", cl.closing_odds AS cl_closing_odds, cl.closing_prob AS cl_closing_prob"
        if ("closing_lines" in tables and join_key in cl_cols and "closing_odds" in cl_cols)
        else ""
    )
    join_cl = (
        f"LEFT JOIN closing_lines cl ON s.{join_key} = cl.{join_key}"
        if select_cl
        else ""
    )

    query = f"""
        SELECT
            s.*,
            st.won AS settled_won,
            st.result AS settled_result,
            st.profit AS settled_profit
            {select_cl}
        FROM pick_snapshots s
        INNER JOIN settlements st ON s.{join_key} = st.{join_key}
        {join_cl}
    """
    rows = [dict(r) for r in conn.execute(query).fetchall()]

    # Deduplicate by (fixture/match + market + selection) keeping the latest pre-KO snapshot
    deduped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        match_key = str(row.get("match_key") or row.get("fixture_id") or row.get("home_team") or "")
        market = str(row.get("market") or row.get("market_type") or "UNKNOWN")
        selection = str(row.get("selection") or row.get("outcome") or "UNKNOWN")
        key = (match_key, market, selection)
        deduped[key] = row

    return list(deduped.values())


def _extract_outcome(row: dict[str, Any]) -> Optional[int]:
    won = row.get("settled_won")
    if won in (0, 1, True, False):
        return int(bool(won))
    res = str(row.get("settled_result") or "").upper().strip()
    if res in ("WIN", "WON", "W"):
        return 1
    if res in ("LOSS", "LOST", "L"):
        return 0
    return None


def _summarize_group(label: str, items: list[dict[str, Any]]) -> str:
    n = len(items)
    if n == 0:
        return f"{label:24} | N=  0"

    wins = 0
    pnl = 0.0
    briers: list[float] = []
    loglosses: list[float] = []
    clvs: list[float] = []

    for r in items:
        y = r["_y"]
        odds = r["_odds"]
        prob = r["_prob"]
        cl_odds = r["_cl_odds"]

        wins += y
        if odds is not None:
            pnl += (odds - 1.0) if y == 1 else -1.0
        if prob is not None and 0.0 < prob < 1.0:
            briers.append(_brier(prob, y))
            loglosses.append(_logloss(prob, y))
        if odds is not None and cl_odds is not None and cl_odds > 1.0:
            clvs.append((odds / cl_odds) - 1.0)

    hit_rate = 100.0 * wins / n
    roi = 100.0 * pnl / n
    brier_str = f"{sum(briers)/len(briers):.4f}" if briers else "  n/a "
    ll_str = f"{sum(loglosses)/len(loglosses):.4f}" if loglosses else "  n/a "
    clv_str = f"{100.0 * sum(clvs)/len(clvs):+6.2f}%" if clvs else "   n/a "

    return (
        f"{label[:24]:24} | N={n:3d} | Hit={hit_rate:5.1f}% | "
        f"ROI={roi:+6.2f}% | Brier={brier_str} | LogLoss={ll_str} | CLV={clv_str}"
    )


def _print_section(title: str, grouped: dict[str, list[dict[str, Any]]]) -> None:
    print(f"\n=== {title} ===")
    for k in sorted(grouped.keys(), key=lambda x: -len(grouped[x])):
        print(_summarize_group(k, grouped[k]))


def main() -> None:
    if not DB_PATH.exists():
        print(f"Database not found: {DB_PATH}")
        return

    with sqlite3.connect(DB_PATH) as conn:
        raw_rows = _load_settled_rows(conn)

    parsed: list[dict[str, Any]] = []
    for r in raw_rows:
        y = _extract_outcome(r)
        if y is None:
            continue
        r["_y"] = y
        r["_odds"] = _safe_float(r.get("odds") or r.get("taken_odds") or r.get("market_odds"))
        r["_prob"] = _safe_float(r.get("model_prob") or r.get("fair_prob") or r.get("prob"))
        r["_cl_odds"] = _safe_float(r.get("cl_closing_odds") or r.get("closing_odds"))
        parsed.append(r)

    if not parsed:
        print("No settled snapshot rows found yet. Run again after MorningSettle grades finished matches.")
        return

    status = "ACTIONABLE" if len(parsed) >= 150 else ("PRELIMINARY" if len(parsed) >= 30 else "INSUFFICIENT_DATA")
    print(f"FootyQuant Calibration & Leak Audit — Status: {status} (N={len(parsed)} settled)")
    print("-" * 98)
    print(_summarize_group("OVERALL", parsed))

    by_league: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_market: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_odds: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in parsed:
        by_league[str(r.get("league") or "UNKNOWN")].append(r)
        by_market[str(r.get("market") or r.get("market_type") or "UNKNOWN")].append(r)
        if r["_odds"] is not None:
            by_odds[_odds_bucket(r["_odds"])].append(r)

    _print_section("BY LEAGUE", by_league)
    _print_section("BY MARKET TYPE", by_market)
    _print_section("BY ODDS BUCKET", by_odds)


if __name__ == "__main__":
    main()
    