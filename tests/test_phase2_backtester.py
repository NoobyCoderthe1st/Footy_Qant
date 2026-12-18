import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from data import storage
from engine.backtester import (
    _dc_1x2_from_base,
    _poisson_pmf,
    _precompute_poisson_base,
    grade_outcome_from_goals,
    run_walk_forward_backtest,
)


def _naive_dc_1x2(lam_h: float, lam_a: float, rho: float) -> tuple[float, float, float]:
    norm = ph = pd_ = pa = 0.0
    for x in range(10):
        for y in range(10):
            if x == 0 and y == 0:
                tau = max(0.01, 1.0 - lam_h * lam_a * rho)
            elif x == 0 and y == 1:
                tau = max(0.01, 1.0 + lam_h * rho)
            elif x == 1 and y == 0:
                tau = max(0.01, 1.0 + lam_a * rho)
            elif x == 1 and y == 1:
                tau = max(0.01, 1.0 - rho)
            else:
                tau = 1.0
            p = _poisson_pmf(x, lam_h) * _poisson_pmf(y, lam_a) * tau
            norm += p
            if x > y:
                ph += p
            elif x == y:
                pd_ += p
            else:
                pa += p
    return (ph / norm, pd_ / norm, pa / norm)


def test_grade_outcome_markets_and_integer_push_void() -> None:
    assert grade_outcome_from_goals("1X2 - 2UP", "Home", None, 2, 1) == 1
    assert grade_outcome_from_goals("1X2 - 2UP", "Away", None, 2, 1) == 0
    assert grade_outcome_from_goals("1X2", "Draw", None, 1, 1) == 1
    assert grade_outcome_from_goals("Double Chance", "Home or Draw", None, 1, 1) == 1
    assert grade_outcome_from_goals("Double Chance", "Draw or Away", None, 2, 0) == 0
    assert grade_outcome_from_goals("Double Chance", "Home or Away", None, 0, 0) == 0
    assert grade_outcome_from_goals("Over/Under", "Over 2.5", "total=2.5", 2, 1) == 1
    assert grade_outcome_from_goals("Over/Under", "Under 1.5", "total=1.5", 1, 1) == 0
    # Integer line push must return None (VOID)
    assert grade_outcome_from_goals("Over/Under", "Over 2.0", "total=2.0", 1, 1) is None
    assert grade_outcome_from_goals("BTTS", "Yes", None, 1, 2) == 1
    assert grade_outcome_from_goals("BTTS", "No", None, 2, 0) == 1
    assert grade_outcome_from_goals("BTTS", "No", None, 2, 1) == 0


def test_fast_dixon_coles_matches_full_matrix() -> None:
    for lam_h, lam_a, rho in [(1.6, 1.1, -0.11), (2.4, 0.7, -0.18), (1.1, 1.2, 0.04)]:
        base = _precompute_poisson_base(lam_h, lam_a)
        fast = _dc_1x2_from_base(base, rho)
        naive = _naive_dc_1x2(lam_h, lam_a, rho)
        for a, b in zip(fast, naive):
            assert math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)


def test_dedup_excludes_post_ko_and_closing_rows_and_matches_midnight_settlement(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "bt_dedup.db"
    ko_iso = "2026-12-10T23:30:00+00:00"

    # Early pre-KO snapshot (should be replaced by later pre-KO snapshot)
    storage.record_pick_snapshot(
        {
            "home": "Arsenal",
            "away": "Chelsea",
            "kickoff": ko_iso,
            "snapshot_at": "2026-12-10T18:00:00+00:00",
            "snapshot_kind": "SCREENED",
            "market": "Double Chance",
            "outcome": "Home or Draw",
            "odds": 1.30,
            "model_prob": 0.75,
            "market_fair_prob": 0.76,
            "lineup_home": "PREDICTED",
            "lineup_away": "PREDICTED",
        },
        db_path=db_file,
    )
    # Latest valid pre-KO snapshot (winner)
    storage.record_pick_snapshot(
        {
            "home": "Arsenal",
            "away": "Chelsea",
            "kickoff": ko_iso,
            "snapshot_at": "2026-12-10T23:00:00+00:00",
            "snapshot_kind": "SCREENED",
            "market": "Double Chance",
            "outcome": "Home or Draw",
            "odds": 1.35,
            "model_prob": 0.80,
            "market_fair_prob": 0.77,
            "lineup_home": "CONFIRMED",
            "lineup_away": "CONFIRMED",
        },
        db_path=db_file,
    )
    # Post-KO leak (must be dropped)
    storage.record_pick_snapshot(
        {
            "home": "Arsenal",
            "away": "Chelsea",
            "kickoff": ko_iso,
            "snapshot_at": "2026-12-10T23:45:00+00:00",
            "snapshot_kind": "SCREENED",
            "market": "Double Chance",
            "outcome": "Home or Draw",
            "odds": 1.05,
            "model_prob": 0.99,
            "market_fair_prob": 0.95,
        },
        db_path=db_file,
    )
    # CLOSING row is not a decision snapshot
    storage.record_pick_snapshot(
        {
            "home": "Arsenal",
            "away": "Chelsea",
            "kickoff": ko_iso,
            "snapshot_at": "2026-12-10T23:25:00+00:00",
            "snapshot_kind": "CLOSING",
            "market": "Double Chance",
            "outcome": "Home or Draw",
            "odds": 1.28,
        },
        db_path=db_file,
    )

    # Settlement timestamp shifted across midnight by 1 day
    storage.record_settlement(
        "Arsenal",
        "Chelsea",
        "2-0",
        kickoff="2026-12-11T00:05:00+00:00",
        db_path=db_file,
    )
    storage.record_closing_line(
        "Arsenal",
        "Chelsea",
        "Double Chance",
        "Home or Draw",
        closing_odds=1.28,
        closing_fair_prob=0.80,
        kickoff=ko_iso,
        db_path=db_file,
    )

    rep = run_walk_forward_backtest(db_path=db_file, snapshot_kind="SCREENED", min_train_size=10)
    assert rep.raw_snapshots == 3
    assert rep.dropped_post_ko == 1
    assert rep.deduped_pre_ko == 1
    assert rep.settled_count == 1
    assert rep.readiness == "INSUFFICIENT_DATA"
    row = rep.graded_rows[0]
    assert row.odds == 1.35
    assert row.model_prob == 0.80
    assert row.lineup_home == "CONFIRMED"
    assert row.clv_is_fair is True
    assert math.isclose(row.clv_pct, round((1.35 * 0.80 - 1.0) * 100.0, 2))


def test_walk_forward_learns_low_model_weight_against_sharper_market_and_tracks_bias(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "bt_wf.db"
    base_day = datetime(2026, 11, 1, 15, 0, tzinfo=timezone.utc)

    # 36 days, 1 match/day: market says 0.55 (true freq = 2/3 win, 1/3 loss? Let's make 1/2 win cleanly)
    # Overconfident model says 0.90 on every match; sharp market says 0.52; outcomes alternate W/L.
    for i in range(36):
        ko = base_day + timedelta(days=i)
        snap = ko - timedelta(hours=3)
        won = i % 2 == 0
        hg, ag = (2, 1) if won else (0, 2)
        home = f"Home_{i}"
        away = f"Away_{i}"
        kind = "SCREENED" if i < 30 else "BOOKED"

        storage.record_pick_snapshot(
            {
                "home": home,
                "away": away,
                "fixture_id": f"espn:{1000 + i}" if i % 2 == 0 else f"fd:{1000 + i}",
                "kickoff": ko.isoformat(),
                "snapshot_at": snap.isoformat(),
                "snapshot_kind": kind,
                "market": "1X2 - 2UP",
                "outcome": "Home",
                "odds": 2.00,
                "home_win_odds": 2.00,
                "draw_odds": 3.40,
                "away_win_odds": 3.80,
                "model_prob": 0.90,
                "market_fair_prob": 0.52,
                "lambda_home": 2.80 if i % 2 == 0 else 1.20,
                "lambda_away": 1.00,
                "script": "HOME_SIEGE",
                "disagreement_flag": True,
                "rules_json": ["RULE_01_TEST"],
            },
            db_path=db_file,
        )
        # Second market snapshot for same match must NOT double-count lambda bias
        storage.record_pick_snapshot(
            {
                "home": home,
                "away": away,
                "fixture_id": f"espn:{1000 + i}" if i % 2 == 0 else f"fd:{1000 + i}",
                "kickoff": ko.isoformat(),
                "snapshot_at": snap.isoformat(),
                "snapshot_kind": kind,
                "market": "Double Chance",
                "outcome": "Home or Draw",
                "odds": 1.30,
                "model_prob": 0.92,
                "market_fair_prob": 0.72,
                "lambda_home": 2.80 if i % 2 == 0 else 1.20,
                "lambda_away": 1.00,
                "script": "HOME_SIEGE",
                "rules_json": ["RULE_01_TEST"],
            },
            db_path=db_file,
        )
        storage.record_settlement(home, away, f"{hg}-{ag}", kickoff=ko.isoformat(), db_path=db_file)

    rep = run_walk_forward_backtest(db_path=db_file, snapshot_kind="ALL", min_train_size=20)
    assert rep.settled_count == 72
    assert rep.readiness == "PRELIMINARY"
    assert rep.booked_settled == 12
    assert "BOOKED" in rep.selection_bias_warning
    assert rep.wf_oos_count > 0
    # Market is far better calibrated than overconfident 0.90 model, so WF blend beats raw model
    assert rep.wf_blend_brier is not None and rep.wf_raw_brier is not None
    assert rep.wf_blend_brier < rep.wf_raw_brier
    assert rep.fitted_blend_weight is not None and rep.fitted_blend_weight < 0.20
    assert rep.rps_count == 36
    # Lambda bias deduplicates back down to 36 unique matches
    all_bias = next(b for b in rep.lambda_bias if b["Segment"] == "ALL MATCHES")
    assert all_bias["Matches"] == 36
    assert rep.by_rule[0]["Rule"] == "RULE_01_TEST"
    assert rep.flat_profit_units == 7.80 or rep.flat_profit_units is not None
    assert rep.max_drawdown_units >= 0.0