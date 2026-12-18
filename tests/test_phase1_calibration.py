import math
from datetime import datetime, timezone
from decimal import Decimal

from engine.post_mortem import compute_post_mortem_stats
from models.domain import Fixture, LegAudit, MarketContext, Pick, Slip, TeamMetrics
from utils.calibration import (
    brier_score,
    compute_clv,
    devig_multiplicative,
    devig_power,
    devig_shin,
    evaluate_market_disagreement,
    log_loss,
    market_fair_prob_from_context,
    ranked_probability_score,
)
from utils.team_registry import normalize_team_name, team_similarity


def test_team_registry_handles_aliases_nordic_chars_and_conflicts() -> None:
    assert normalize_team_name("HB Køge") == "hb koge"
    assert normalize_team_name("F.C. København") == "copenhagen"
    assert team_similarity("G Osaka", "Gamba Osaka") == 1.0
    assert team_similarity("G Osaka", "Cerezo Osaka") < 0.30
    assert team_similarity("Man Utd", "Manchester United") == 1.0
    assert team_similarity("Manchester United", "Manchester City") < 0.30
    assert team_similarity("Real Madrid", "Atletico Madrid") < 0.30
    assert team_similarity("Inter Milan", "AC Milan") < 0.30
    assert team_similarity("Barcelona", "Barcelona B") < 0.30
    assert team_similarity("Munich", "1860 Munich") < 0.30


def test_fixture_allows_36_team_uefa_table_without_relegation_flag() -> None:
    fx = Fixture(
        fixture_id="espn:401915627",
        league="UEFA Conference League",
        league_tier=1,
        league_size=36,
        kickoff=datetime(2026, 12, 17, 20, 0, tzinfo=timezone.utc),
        home=TeamMetrics(name="AS Monaco", rank=34, last_5=["L", "L", "D", "L", "L"]),
        away=TeamMetrics(name="Lincoln Red Imps", rank=35, last_5=["L", "L", "L", "D", "L"]),
    )
    assert fx.league_size == 36
    assert fx.is_relegation_six_pointer is False


def test_devig_methods_normalize_and_correct_favorite_longshot_bias() -> None:
    odds = [1.25, 4.00]
    p_mult = devig_multiplicative(odds)
    p_pow = devig_power(odds)
    p_shin = devig_shin(odds)

    assert math.isclose(sum(p_mult), 1.0, abs_tol=1e-9)
    assert math.isclose(sum(p_pow), 1.0, abs_tol=1e-9)
    assert math.isclose(sum(p_shin), 1.0, abs_tol=1e-9)

    # Power and Shin assign slightly higher fair probability to the favorite than naive division
    assert p_pow[0] > p_mult[0]
    assert p_shin[0] > p_mult[0]

    # Exact 1X2-derived Double Chance fair prob
    ctx = MarketContext(
        home_win_odds=Decimal("1.80"),
        draw_odds=Decimal("3.60"),
        away_win_odds=Decimal("4.50"),
    )
    dc_prob, method = market_fair_prob_from_context(ctx, "Double Chance", "Home or Draw")
    assert method == "power_1x2_derived"
    assert dc_prob is not None and 0.75 < dc_prob < 0.85


def test_disagreement_alarm_and_scoring_rules() -> None:
    dis = evaluate_market_disagreement(0.82, 0.68, odds=1.40, lineup_confirmed=False)
    assert dis["alarm"] is True
    assert dis["gap"] == 0.14
    assert dis["blended_prob"] < 0.72  # Shrunk heavily toward market while unconfirmed

    assert math.isclose(brier_score(0.8, 1), 0.04, abs_tol=1e-9)
    assert math.isclose(log_loss(0.5, 1), math.log(2.0), abs_tol=1e-6)
    assert ranked_probability_score([0.7, 0.2, 0.1], 0) < ranked_probability_score(
        [0.7, 0.2, 0.1], 2
    )

    clv_fair, is_fair = compute_clv(1.90, closing_fair_prob=0.55)
    assert is_fair is True
    assert clv_fair is not None and math.isclose(clv_fair, 0.045, abs_tol=1e-9)

    clv_raw, is_fair_raw = compute_clv(1.90, closing_odds=2.00)
    assert is_fair_raw is False
    assert clv_raw is not None and math.isclose(clv_raw, -0.05, abs_tol=1e-9)


def test_post_mortem_stats_reports_brier_logloss_and_clv() -> None:
    slip = Slip(
        id="slip_cal_01",
        created_at="2026-12-17T10:00:00+00:00",
        picks=[
            Pick(
                home="Ajax",
                away="Getafe",
                market="Double Chance",
                outcome="Home or Draw",
                est_odds=1.35,
                model_prob=0.80,
                closing_fair_prob=0.78,
            ),
            Pick(
                home="G Osaka",
                away="Kashiwa",
                market="Double Chance",
                outcome="Draw or Away",
                est_odds=1.50,
                model_prob=0.70,
                closing_odds=1.60,
            ),
        ],
        audits=[
            LegAudit(
                home="Ajax",
                away="Getafe",
                market="Double Chance",
                outcome="Home or Draw",
                final_score="2-0",
                status="WON",
            ),
            LegAudit(
                home="G Osaka",
                away="Kashiwa",
                market="Double Chance",
                outcome="Draw or Away",
                final_score="1-0",
                status="LOST",
            ),
        ],
    )
    stats = compute_post_mortem_stats([slip])
    assert stats["calibration_count"] == 2
    assert stats["brier_score"] == round((0.04 + 0.49) / 2, 4)
    assert stats["clv_count"] == 2
    assert stats["clv_fair_count"] == 1
    assert stats["log_loss"] is not None
    assert len(stats["calibration_buckets"]) == 2


def test_team_registry_founding_year_and_nuremberg_alias() -> None:
    from utils.team_registry import team_similarity

    assert team_similarity("VfL Osnabruck", "VfL 1899 Osnabruck") >= 0.85
    assert team_similarity("SC Telstar", "Telstar 1963") >= 0.85
    assert team_similarity("1. FC Nürnberg", "1 FC Nuremberg") == 1.0

    # Existing conflict guards must stay intact
    assert team_similarity("TSV 1860 Munich", "Bayern Munich") <= 0.25
    assert team_similarity("Ajax", "Ajax 2") <= 0.25
    assert team_similarity("Club 1899", "Club 1904") <= 0.25
    assert team_similarity("1. FC Nuremberg", "1. FC Nuremberg Women") <= 0.25


def test_team_registry_saturday_probe_aliases_and_guards() -> None:
    from utils.team_registry import canonical_pair_key, team_similarity

    assert team_similarity("Elversberg", "SV 07 Elversberg") >= 0.85
    assert team_similarity("HSV", "Hamburger SV") == 1.0
    assert canonical_pair_key("Elversberg", "HSV") == canonical_pair_key(
        "SV Elversberg", "Hamburg SV"
    )
    assert team_similarity("Mainz", "1. FSV Mainz 05") >= 0.85
    assert team_similarity("1. FC Köln", "Cologne") == 1.0
    assert team_similarity("SC Paderborn 07", "Paderborn") >= 0.85
    assert team_similarity("QPR", "Queens Park Rangers") == 1.0
    assert team_similarity("Excelsior", "Excelsior Rotterdam") >= 0.85
    assert team_similarity("AZ", "Alkmaar") >= 0.85
    assert team_similarity("Barça", "Barcelona") == 1.0

    # Squad & numeric guards stay intact
    assert team_similarity("AZ Alkmaar", "Jong AZ Alkmaar") <= 0.25
    assert team_similarity("Bayern Munich", "Bayern Munich W") <= 0.25
    assert team_similarity("Ajax", "Ajax 2") <= 0.25
    assert team_similarity("Club 1899", "Club 1904") <= 0.25