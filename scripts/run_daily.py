import argparse
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from booker.odds_auditor import AuditedLeg, run_hostile_audit
from booker.sportradar_client import SportradarGismoClient
from data.availability_client import FotMobAvailabilityClient
from data.context_client import MatchContextClient
from data.espn_fixture_client import ESPNFixtureClient
from data.fetcher import FootballDataFetcher
from data.fotmob_lineup_client import FotMobLineupClient
from data.storage import get_storage_stats, load_slips
from engine.ai_scout import AIScout
from engine.backtester import run_walk_forward_backtest
from engine.post_mortem import settle_pending_snapshots
from engine.quant_model import propose_frontier_selection
from engine.slip_builder import (
    record_audited_snapshots,
    refresh_closing_lines_for_slips,
)
from models.domain import Fixture, Selection
from utils.team_registry import canonical_pair_key


def _to_utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _in_kickoff_window(
    kickoff: datetime,
    now_utc: datetime,
    window_hours: Optional[float],
) -> bool:
    delta_sec = (_to_utc(kickoff) - _to_utc(now_utc)).total_seconds()
    if delta_sec <= 0:
        return False
    if window_hours is not None and delta_sec > window_hours * 3600.0:
        return False
    return True


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    print(f"[{ts}] {msg}", flush=True)


def run_daily_cycle(
    date_str: str,
    max_fixtures: int = 20,
    delay_sec: float = 0.5,
    window_hours: Optional[float] = None,
    use_ai_scout: bool = False,
    skip_screen: bool = False,
    do_refresh_clv: bool = False,
    do_settle: bool = False,
    min_hours_after_ko: float = 2.0,
    min_train_size: int = 30,
    closing_window_mins: int = 90,
    db_path: Optional[Path] = None,
    now_utc: Optional[datetime] = None,
    # Dependency injection hooks for offline tests
    fetcher: Optional[Any] = None,
    espn_client: Optional[Any] = None,
    sr_client: Optional[Any] = None,
    avail_client: Optional[Any] = None,
    context_client: Optional[Any] = None,
    propose_fn: Callable[[Fixture], Optional[Selection]] = propose_frontier_selection,
    audit_fn: Callable[..., tuple[list[AuditedLeg], list[AuditedLeg]]] = run_hostile_audit,
    injected_clients: bool = False,
) -> dict[str, Any]:
    ref_now = _to_utc(now_utc or datetime.now(timezone.utc))
    sr_enabled = os.getenv("ENABLE_SPORTRADAR_DISCOVERY", "").lower() == "true"

    summary: dict[str, Any] = {
        "date": date_str,
        "window_hours": window_hours,
        "v4_fixtures": 0,
        "sr_fixtures": 0,
        "espn_fixtures": 0,
        "screened_fixtures": 0,
        "candidates": 0,
        "approved": 0,
        "rejected": 0,
        "snapshots_saved": 0,
        "clv_updated": 0,
        "settled": 0,
        "history_synced": 0,
        "warnings": [],
    }

    if not injected_clients:
        if fetcher is None:
            try:
                fetcher = FootballDataFetcher()
            except Exception as exc:
                summary["warnings"].append(f"football-data.org init: {exc}")
        if espn_client is None:
            espn_client = ESPNFixtureClient()
        if sr_client is None and (sr_enabled or do_settle):
            sr_client = SportradarGismoClient()
        if not skip_screen:
            if avail_client is None:
                avail_client = FotMobAvailabilityClient(fotmob_client=FotMobLineupClient())
            if context_client is None:
                context_client = MatchContextClient()

    if not skip_screen:
        fixtures: list[Fixture] = []
        existing_pairs: set[tuple[str, str]] = set()

        # 1. Primary: football-data.org (filter upcoming/window BEFORE capping max_fixtures)
        if fetcher is not None:
            try:
                raw_matches = fetcher.fetch_raw_fixtures(date_str)
                upcoming_raw: list[dict[str, Any]] = []
                for raw in raw_matches:
                    if raw.get("status") not in ("SCHEDULED", "TIMED"):
                        continue
                    utc_raw = raw.get("utcDate")
                    if not isinstance(utc_raw, str):
                        continue
                    try:
                        ko_dt = datetime.fromisoformat(utc_raw.replace("Z", "+00:00"))
                    except ValueError:
                        continue
                    if _in_kickoff_window(ko_dt, ref_now, window_hours):
                        upcoming_raw.append(raw)

                for raw in upcoming_raw[:max_fixtures]:
                    try:
                        fx = fetcher.build_fixture(raw, date_str)
                        if fx is not None:
                            pair = canonical_pair_key(fx.home.name, fx.away.name)
                            if pair not in existing_pairs:
                                fixtures.append(fx)
                                existing_pairs.add(pair)
                    except Exception as exc:
                        summary["warnings"].append(f"v4 build_fixture: {exc}")
                summary["v4_fixtures"] = len(fixtures)
            except Exception as exc:
                summary["warnings"].append(f"football-data.org fetch: {exc}")

        # 2. Optional opt-in Sportradar Gismo discovery
        if sr_enabled and sr_client is not None and len(fixtures) < max_fixtures:
            before_sr = len(fixtures)
            try:
                sr_fxs = sr_client.fetch_daily_fixtures(
                    date_str, max_fixtures=max_fixtures - len(fixtures)
                )
                for fx in sr_fxs:
                    if not _in_kickoff_window(fx.kickoff, ref_now, window_hours):
                        continue
                    pair = canonical_pair_key(fx.home.name, fx.away.name)
                    if pair not in existing_pairs:
                        fixtures.append(fx)
                        existing_pairs.add(pair)
                summary["sr_fixtures"] = len(fixtures) - before_sr
            except Exception as exc:
                summary["warnings"].append(f"Sportradar discovery: {exc}")

        # 3. Secondary: ESPN Soccer API
        if espn_client is not None and len(fixtures) < max_fixtures:
            before_espn = len(fixtures)
            try:
                fetch_cap = max_fixtures if window_hours is not None else (max_fixtures - len(fixtures))
                espn_fxs = espn_client.fetch_daily_fixtures(date_str, max_fixtures=fetch_cap)
                for fx in espn_fxs:
                    if len(fixtures) >= max_fixtures:
                        break
                    if not _in_kickoff_window(fx.kickoff, ref_now, window_hours):
                        continue
                    pair = canonical_pair_key(fx.home.name, fx.away.name)
                    if pair not in existing_pairs:
                        fixtures.append(fx)
                        existing_pairs.add(pair)
                summary["espn_fixtures"] = len(fixtures) - before_espn
            except Exception as exc:
                summary["warnings"].append(f"ESPN discovery: {exc}")

        summary["screened_fixtures"] = len(fixtures)
        _log(
            f"Discovery ({date_str}, window={window_hours or 'all'}h): "
            f"v4={summary['v4_fixtures']} | sr={summary['sr_fixtures'] if sr_enabled else 'off'} "
            f"| espn={summary['espn_fixtures']} -> {len(fixtures)} upcoming fixture(s)"
        )

        # 4. Enrich availability/context & screen candidates
        scout = AIScout() if (use_ai_scout and not injected_clients) else None
        candidates: list[Selection] = []

        for fx in fixtures:
            match_label = f"{fx.home.name} vs {fx.away.name}"
            if avail_client is not None:
                try:
                    fx = avail_client.enrich_fixture_availability(fx, date_str)
                except Exception as exc:
                    summary["warnings"].append(f"avail {match_label}: {exc}")

            if context_client is not None:
                try:
                    fx = context_client.enrich_fixture_context(
                        fx, date_str, fetch_recent_rosters=False
                    )
                except Exception as exc:
                    summary["warnings"].append(f"context {match_label}: {exc}")

            sel = propose_fn(fx)
            if sel is not None:
                if context_client is not None:
                    try:
                        fx = context_client.enrich_fixture_context(
                            fx, date_str, fetch_recent_rosters=True
                        )
                    except Exception as exc:
                        summary["warnings"].append(f"context_rosters {match_label}: {exc}")

                if scout is not None:
                    try:
                        fx, _ = scout.enrich_fixture(fx)
                    except Exception as exc:
                        summary["warnings"].append(f"ai_scout {match_label}: {exc}")

                sel = propose_fn(fx)
                if sel is not None:
                    candidates.append(sel)

        summary["candidates"] = len(candidates)
        if candidates:
            approved, rejected = audit_fn(candidates, delay=delay_sec)
            summary["approved"] = len(approved)
            summary["rejected"] = len(rejected)
            saved = record_audited_snapshots(
                approved,
                rejected,
                snapshot_kind="SCREENED",
                closing_window_mins=closing_window_mins,
                db_path=db_path,
                now_utc=ref_now,
            )
            summary["snapshots_saved"] = saved
            _log(
                f"Audited {len(candidates)} candidate(s): "
                f"approved={len(approved)} | rejected={len(rejected)} | saved={saved} SCREENED snapshot(s)"
            )
        else:
            _log("No candidate selections cleared the Dixon-Coles threshold in this run.")

    # 5. Optional closing-line refresh for pending booked slips
    if do_refresh_clv:
        slips = load_slips(filepath=db_path)
        clv_upd, clv_errs = refresh_closing_lines_for_slips(
            slips, delay=delay_sec, db_path=db_path
        )
        summary["clv_updated"] = clv_upd
        summary["warnings"].extend(f"clv: {e}" for e in clv_errs[:5])
        _log(f"Closing-line refresh: updated={clv_upd} pending leg(s), errors={len(clv_errs)}")

    # 6. Optional auto-settlement of finished SCREENED/BOOKED snapshots
    if do_settle:
        settle_res = settle_pending_snapshots(
            db_path=db_path,
            fetcher=fetcher,
            sr_client=sr_client,
            force_refresh=True,
            min_hours_after_ko=min_hours_after_ko,
            allow_sr_search=sr_enabled,
            now_utc=ref_now,
        )
        summary["settled"] = settle_res["settled"]
        
        if not injected_clients:
            try:
                from engine.ratings_engine import clear_ratings_cache
                from scripts.sync_history import sync_recent_results

                synced = sync_recent_results(days_back=10)
                if synced > 0:
                    clear_ratings_cache()
                summary["history_synced"] = synced
                _log(f"History sync: upserted {synced} finished match(es) into historical_results.")
            except Exception as exc:
                summary["warnings"].append(f"history_sync: {exc}")
                _log(f"History sync skipped: {exc}")

        summary["warnings"].extend(settle_res.get("errors", [])[:5])
        
        _log(
            f"Auto-settle: settled={settle_res['settled']}/{settle_res['candidates']} "
            f"| sources={settle_res['by_source'] or 'none'} "
            f"| still_pending={settle_res['still_pending']} "
            f"| not_yet_due={settle_res['not_finished_yet']}"
        )
        if settle_res.get("needs_review"):
            _log(f"Needs 90m review: {', '.join(settle_res['needs_review'])}")

    # 7. Print compact SQLite & SCREENED backtest status
    db_stats = get_storage_stats(db_path=db_path)
    rep = run_walk_forward_backtest(
        db_path=db_path, snapshot_kind="SCREENED", min_train_size=min_train_size
    )
    summary["readiness"] = rep.readiness
    summary["screened_settled"] = rep.screened_settled
    _log(
        f"DB Status: screened_snaps={db_stats['screened_snapshots']} | "
        f"closing_lines={db_stats['closing_lines']} | settlements={db_stats['settlements']} | "
        f"SCREENED backtest={rep.readiness} (settled={rep.screened_settled}, "
        f"unsettled={rep.unsettled_count}, brier_diff={rep.brier_diff_vs_market})"
    )
    if summary["warnings"]:
        _log(f"Warnings ({len(summary['warnings'])}): " + " | ".join(summary["warnings"][:5]))
    return summary


def main() -> None:
    os.chdir(PROJECT_ROOT)
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    parser = argparse.ArgumentParser(description="Headless daily collector & auto-settler for Footy Quant")
    parser.add_argument("--date", default=date.today().isoformat(), help="Target match date YYYY-MM-DD")
    parser.add_argument("--max-fixtures", type=int, default=20)
    parser.add_argument("--delay", type=float, default=0.5, help="Football.com request delay in seconds")
    parser.add_argument(
        "--window-hours",
        type=float,
        default=None,
        help="Only screen fixtures kicking off within the next N hours (ideal for hourly T-60m waves)",
    )
    parser.add_argument("--with-ai-scout", action="store_true", help="Enable Gemini AIScout (off by default)")
    parser.add_argument("--skip-screen", action="store_true", help="Skip discovery/audit (use with --settle)")
    parser.add_argument("--refresh-clv", action="store_true", help="Refresh closing lines for pending booked slips")
    parser.add_argument("--settle", action="store_true", help="Settle finished SCREENED/BOOKED snapshots")
    parser.add_argument("--min-hours", type=float, default=2.0, help="Hours after kickoff before settling")
    parser.add_argument("--min-train", type=int, default=30)
    parser.add_argument("--db", type=Path, default=None, help="Optional SQLite DB path override")
    args = parser.parse_args()

    try:
        run_daily_cycle(
            date_str=args.date,
            max_fixtures=args.max_fixtures,
            delay_sec=args.delay,
            window_hours=args.window_hours,
            use_ai_scout=args.with_ai_scout,
            skip_screen=args.skip_screen,
            do_refresh_clv=args.refresh_clv,
            do_settle=args.settle,
            min_hours_after_ko=args.min_hours,
            min_train_size=args.min_train,
            db_path=args.db,
        )
    except Exception as exc:
        _log(f"FATAL: {type(exc).__name__}: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()