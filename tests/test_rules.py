from datetime import datetime
from decimal import Decimal
from typing import Any

from engine.rules import evaluate_selection, validate_slip_portfolio
from models.domain import Fixture, MarketContext, ScoutFlags, Selection, TeamMetrics


def make_fixture(**overrides: Any) -> Fixture:
    defaults: dict[str, Any] = {
        "fixture_id": "f1",
        "league": "La Liga",
        "league_tier": 1,
        "league_size": 20,
        "kickoff": datetime(2026, 12, 14, 20, 0),
        "home": TeamMetrics(name="Real Madrid", rank=1, last_5=["W", "W", "W", "D", "W"]),
        "away": TeamMetrics(name="Osasuna", rank=12, last_5=["L", "L", "D", "L", "W"]),
        "h2h_played": 10,
        "h2h_draws": 2,
    }
    defaults.update(overrides)
    return Fixture(**defaults)


def test_clean_banker_passes_all_21_match_rules():
    sel = Selection(
        fixture=make_fixture(),
        market="1X2 - 2UP",
        outcome="Home",
        market_ctx=MarketContext(opening_odds=Decimal("1.20"), current_odds=Decimal("1.20")),
    )
    report = evaluate_selection(sel)
    assert report.is_approved is True
    assert len(report.results) == 21


def test_rule_01_and_12_catch_le_havre_away_dc_trap():
    fixture = make_fixture(
        home=TeamMetrics(name="Le Havre", rank=18, last_5=["W", "L", "L", "L", "L"], last_match_clean_sheet=True),
        away=TeamMetrics(name="Le Mans", rank=13, last_5=["W", "D", "W", "D", "L"]),
    )
    sel = Selection(
        fixture=fixture,
        market="Double Chance",
        outcome="Draw or Away",
        market_ctx=MarketContext(current_odds=Decimal("1.46"), home_win_odds=Decimal("2.50"), away_win_odds=Decimal("2.60")),
    )
    failed = {r.rule_id for r in evaluate_selection(sel).failed_rules}
    assert {"RULE_01", "RULE_12"}.issubset(failed)


def test_rule_07_10_11_15_catch_scout_and_market_alarms():
    fixture = make_fixture(
        home=TeamMetrics(name="Lazio", rank=4, last_5=["W", "W", "W", "W", "W"], missing_key_spine=True),
        scout=ScoutFlags(is_local_derby=True, favorite_played_away_europe_72h=True),
    )
    sel = Selection(
        fixture=fixture,
        market="1X2 - 2UP",
        outcome="Home",
        market_ctx=MarketContext(opening_odds=Decimal("1.35"), current_odds=Decimal("1.50")),
    )
    failed = {r.rule_id for r in evaluate_selection(sel).failed_rules}
    assert {"RULE_07", "RULE_10", "RULE_11", "RULE_15"}.issubset(failed)


def test_rule_19_catches_low_shot_volume_over_15():
    fixture = make_fixture(
        home=TeamMetrics(name="Team A", rank=8, last_5=["D", "W", "L", "D", "W"], avg_shots_last_5=9.0, avg_sot_last_5=3.0),
        away=TeamMetrics(name="Team B", rank=9, last_5=["D", "L", "W", "D", "L"], avg_shots_last_5=10.0, avg_sot_last_5=3.0),
    )
    sel = Selection(fixture=fixture, market="Over/Under", specifier="total=1.5", outcome="Over 1.5")
    failed = {r.rule_id for r in evaluate_selection(sel).failed_rules}
    assert "RULE_19" in failed


def test_rule_23_catches_clustered_kickoff_wave():
    sels = [
        Selection(fixture=make_fixture(fixture_id=f"f{i}", league=f"L{i}"), market="Double Chance", outcome="Home or Draw")
        for i in range(10)
    ]
    results = validate_slip_portfolio(sels)
    rule_23 = next(r for r in results if r.rule_id == "RULE_23")
    assert rule_23.passed is False