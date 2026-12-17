from datetime import datetime, timezone

from data.fetcher import FootballDataFetcher
from engine.ai_scout import propose_selection
from engine.post_mortem import (
    compute_post_mortem_stats,
    grade_pick,
    match_pick_to_finished_game,
)
from engine.rules import evaluate_selection
from models.domain import Fixture, LegAudit, Pick, Selection, Slip, TeamMetrics


def test_goal_profile_extracts_real_over_15_rate_and_avg_goals() -> None:
    finished = [
        {"utcDate": "2026-12-10T18:00:00Z", "homeTeam": {"id": 1}, "awayTeam": {"id": 2}, "score": {"fullTime": {"home": 2, "away": 1}}},  # 3g (O1.5)
        {"utcDate": "2026-12-06T18:00:00Z", "homeTeam": {"id": 3}, "awayTeam": {"id": 1}, "score": {"fullTime": {"home": 0, "away": 0}}},  # 0g
        {"utcDate": "2026-12-01T18:00:00Z", "homeTeam": {"id": 1}, "awayTeam": {"id": 4}, "score": {"fullTime": {"home": 1, "away": 1}}},  # 2g (O1.5)
        {"utcDate": "2026-11-25T18:00:00Z", "homeTeam": {"id": 5}, "awayTeam": {"id": 1}, "score": {"fullTime": {"home": 1, "away": 0}}},  # 1g
    ]
    ga, avg_tg, o15 = FootballDataFetcher._compute_goal_profile(finished, 1)
    assert ga == 3
    assert avg_tg == 1.5
    assert o15 == 0.5


def test_rule_19_vetoes_low_over_15_hit_rate_even_with_default_shots() -> None:
    fixture = Fixture(
        fixture_id="low_tempo",
        league="Serie A",
        league_tier=1,
        league_size=20,
        kickoff=datetime(2026, 12, 14, 20, 0, tzinfo=timezone.utc),
        home=TeamMetrics(name="Torino", rank=10, last_5=["D", "L", "W", "D", "L"], avg_total_goals_last_5=1.6, over_15_rate_last_5=0.40),
        away=TeamMetrics(name="Empoli", rank=12, last_5=["D", "D", "L", "W", "L"], avg_total_goals_last_5=1.8, over_15_rate_last_5=0.60),
    )
    sel = Selection(fixture=fixture, market="Over/Under", specifier="total=1.5", outcome="Over 1.5")
    failed = {r.rule_id for r in evaluate_selection(sel).failed_rules}
    assert "RULE_19" in failed


def test_propose_selection_prefers_double_chance_for_form_and_rank_edge() -> None:
    fixture = Fixture(
        fixture_id="benfica_braga",
        league="Primeira Liga",
        league_tier=1,
        league_size=18,
        kickoff=datetime(2026, 12, 14, 20, 0, tzinfo=timezone.utc),
        home=TeamMetrics(name="SL Benfica", rank=2, last_5=["W", "W", "W", "W", "W"]),
        away=TeamMetrics(name="Braga", rank=6, last_5=["W", "D", "W", "W", "L"]),
    )
    sel = propose_selection(fixture)
    assert sel is not None
    assert sel.market == "Double Chance"
    assert sel.outcome == "Home or Draw"


def test_grade_pick_markets_and_fuzzy_match() -> None:
    p_o15 = Pick(home="SL Benfica", away="Braga", market="Over/Under", specifier="total=1.5", outcome="Over 1.5")
    p_dc = Pick(home="Juventus", away="Monza", market="Double Chance", outcome="Home or Draw")
    p_2up = Pick(home="Arsenal", away="Wolves", market="1X2 - 2UP", outcome="Home")

    assert grade_pick(p_o15, 2, 0)[0] == "WON"
    assert grade_pick(p_o15, 1, 0)[0] == "LOST"
    assert grade_pick(p_dc, 1, 1)[0] == "WON"
    assert grade_pick(p_dc, 0, 1)[0] == "LOST"
    status_2up, note_2up = grade_pick(p_2up, 2, 2)
    assert status_2up == "LOST"
    assert "2UP" in note_2up

    finished = [
        {"homeTeam": {"name": "Sport Lisboa e Benfica", "shortName": "Benfica"}, "awayTeam": {"name": "SC Braga", "shortName": "Braga"}}
    ]
    assert match_pick_to_finished_game(p_o15, finished) is not None


def test_post_mortem_stats_aggregation() -> None:
    slip = Slip(
        id="slip_01",
        created_at="2026-12-14T15:00:00+00:00",
        picks=[
            Pick(home="Benfica", away="Braga", market="Over/Under", specifier="total=1.5", outcome="Over 1.5", rules_checked=["RULE_19"]),
            Pick(home="Juventus", away="Monza", market="Double Chance", outcome="Home or Draw", rules_checked=["RULE_01", "RULE_19"]),
        ],
        audits=[
            LegAudit(home="Benfica", away="Braga", market="Over/Under", outcome="Over 1.5", final_score="2-1", status="WON"),
            LegAudit(home="Juventus", away="Monza", market="Double Chance", outcome="Home or Draw", final_score="0-1", status="LOST", rule_tag="RULE_01_BOUNCE"),
        ],
    )
    stats = compute_post_mortem_stats([slip])
    assert stats["overall_hit_rate"] == 50.0
    assert stats["slips_settled"] == 1
    assert stats["slips_won"] == 0
    assert stats["failure_tags"] == [{"Post-Mortem Rule Tag": "RULE_01_BOUNCE", "Losses": 1}]


def test_espn_fallback_grades_jleague_and_uwcl_slips(monkeypatch) -> None:
    from engine import post_mortem
    from models.domain import LegAudit, Pick, Slip

    sample_entries = [
        {
            "event_id": "401916972",
            "home": "Bayern Munich",
            "away": "Barcelona",
            "home_score": 4,
            "away_score": 2,
            "completed": True,
            "status_name": "STATUS_FULL_TIME",
            "detail": "FT",
        },
        {
            "event_id": "401877526",
            "home": "Gamba Osaka",
            "away": "Kashiwa Reysol",
            "home_score": 1,
            "away_score": 0,
            "completed": True,
            "status_name": "STATUS_FULL_TIME",
            "detail": "FT",
        },
    ]

    monkeypatch.setattr(post_mortem, "resolve_event_id", lambda h, a: None)
    monkeypatch.setattr(
        post_mortem,
        "_fetch_espn_scoreboard_scores",
        lambda d_str, cache, league_slug="all", force_refresh=False: (
            sample_entries if d_str == "2026-12-16" else []
        ),
    )

    slip = Slip(
        id="slip_4cfe5465",
        created_at="2026-12-16T09:00:00+00:00",
        booking_code="XZJSPB",
        picks=[
            Pick(
                home="G Osaka",
                away="Kashiwa",
                market="Double Chance",
                outcome="Draw or Away",
            ),
            Pick(
                home="Munich",
                away="Barcelona",
                market="Over/Under",
                specifier="total=2.5",
                outcome="Over 2.5",
            ),
        ],
        audits=[
            LegAudit(
                home="G Osaka",
                away="Kashiwa",
                market="Double Chance",
                outcome="Draw or Away",
                status="PENDING",
                notes="Awaiting FT score.",
            ),
        ],
    )

    scored = post_mortem.score_slip(slip, fetcher=None, force_refresh=True)
    by_home = {a.home: a for a in scored.audits}

    assert by_home["G Osaka"].final_score == "1-0"
    assert by_home["G Osaka"].status == "LOST"
    assert by_home["G Osaka"].notes == "ESPN #401877526"

    assert by_home["Munich"].final_score == "4-2"
    assert by_home["Munich"].status == "WON"
    assert by_home["Munich"].notes == "ESPN #401916972"