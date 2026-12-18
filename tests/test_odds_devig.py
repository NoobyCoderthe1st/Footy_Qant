from datetime import datetime, timezone
from decimal import Decimal

import pytest

from booker import odds_auditor
from booker.client import (
    extract_1x2_full_odds,
    extract_1x2_odds,
    extract_opposite_odds,
    match_event_id,
)
from models.domain import Fixture, Selection, TeamMetrics
from utils.calibration import market_fair_prob_from_context

SAMPLE_MARKETS = [
    # Empty stub market with same name to verify skipping
    {"id": "0", "desc": "1X2", "specifier": None, "outcomes": []},
    {
        "id": "1",
        "desc": "1X2",
        "specifier": None,
        "outcomes": [
            {"id": "1", "desc": "Home", "odds": "1.80"},
            {"id": "2", "desc": "Draw", "odds": "3.60"},
            {"id": "3", "desc": "Away", "odds": "4.50"},
        ],
    },
    {
        "id": "10",
        "desc": "Double Chance",
        "specifier": None,
        "outcomes": [
            {"id": "9", "desc": "Home or Draw", "odds": "1.22"},
            {"id": "10", "desc": "Home or Away", "odds": "1.28"},
            {"id": "11", "desc": "Draw or Away", "odds": "1.95"},
        ],
    },
    {
        "id": "18",
        "desc": "Over/Under",
        "specifier": "total=2.5",
        "outcomes": [
            {"id": "12", "desc": "Over 2.5", "odds": "1.75"},
            {"id": "13", "desc": "Under 2.5", "odds": "2.08"},
        ],
    },
    {
        "id": "18",
        "desc": "Over/Under",
        "specifier": "total=1.5",
        "outcomes": [
            {"id": "12", "desc": "Over 1.5", "odds": "1.25", "isActive": 1},
            {"id": "13", "desc": "Under 1.5", "odds": "3.90", "isActive": 0},
        ],
    },
]


def _make_fixture() -> Fixture:
    return Fixture(
        fixture_id="espn:401915731",
        league="UEFA Conference League",
        league_tier=1,
        league_size=36,
        kickoff=datetime(2026, 12, 17, 20, 0, tzinfo=timezone.utc),
        home=TeamMetrics(name="Ajax Amsterdam", rank=5, last_5=["W", "W", "D", "W", "W"]),
        away=TeamMetrics(name="Getafe", rank=18, last_5=["L", "D", "L", "W", "L"]),
    )


def test_extract_1x2_full_odds_and_backwards_compat() -> None:
    assert extract_1x2_full_odds(SAMPLE_MARKETS) == (
        Decimal("1.80"),
        Decimal("3.60"),
        Decimal("4.50"),
    )
    assert extract_1x2_odds(SAMPLE_MARKETS) == (Decimal("1.80"), Decimal("4.50"))

    short_labels = [
        {
            "id": "1",
            "desc": "1X2",
            "outcomes": [
                {"id": "1", "desc": "1", "odds": "2.10"},
                {"id": "2", "desc": "X", "odds": "3.30"},
                {"id": "3", "desc": "2", "odds": "3.50"},
            ],
        }
    ]
    assert extract_1x2_full_odds(short_labels) == (
        Decimal("2.10"),
        Decimal("3.30"),
        Decimal("3.50"),
    )


def test_extract_opposite_odds_respects_specifier_arity_and_active_flag() -> None:
    assert (
        extract_opposite_odds(
            SAMPLE_MARKETS,
            {"marketId": "18", "specifier": "total=2.5", "outcomeId": "12"},
        )
        == Decimal("2.08")
    )
    # Inactive opposite outcome returns None
    assert (
        extract_opposite_odds(
            SAMPLE_MARKETS,
            {"marketId": "18", "specifier": "total=1.5", "outcomeId": "12"},
        )
        is None
    )
    # 3-way markets never return opposite_odds
    assert (
        extract_opposite_odds(
            SAMPLE_MARKETS,
            {"marketId": "1", "specifier": None, "outcomeId": "1"},
        )
        is None
    )
    assert (
        extract_opposite_odds(
            SAMPLE_MARKETS,
            {"marketId": "10", "specifier": None, "outcomeId": "9"},
        )
        is None
    )


def test_run_hostile_audit_populates_exact_devig_context(monkeypatch) -> None:
    monkeypatch.setattr(odds_auditor, "resolve_event_id", lambda h, a: "sr:match:12345")
    monkeypatch.setattr(odds_auditor, "fetch_event_markets", lambda eid: SAMPLE_MARKETS)

    fx = _make_fixture()
    sels = [
        Selection(fixture=fx, market="Over/Under", outcome="Over 2.5", specifier="total=2.5"),
        Selection(fixture=fx, market="Double Chance", outcome="Home or Draw"),
        Selection(fixture=fx, market="1X2 - 2UP", outcome="Home"),
    ]

    approved, rejected = odds_auditor.run_hostile_audit(sels, delay=0.0)
    legs = approved + rejected
    by_market = {leg.report.selection.market: leg.report.selection for leg in legs}

    ou_sel = by_market["Over/Under"]
    assert ou_sel.market_ctx.opposite_odds == Decimal("2.08")
    ou_fair, ou_method = market_fair_prob_from_context(ou_sel.market_ctx, ou_sel.market, ou_sel.outcome)
    assert ou_method == "power"
    assert ou_fair is not None and 0.50 < ou_fair < 0.60

    dc_sel = by_market["Double Chance"]
    assert dc_sel.market_ctx.opposite_odds is None
    assert dc_sel.market_ctx.draw_odds == Decimal("3.60")
    dc_fair, dc_method = market_fair_prob_from_context(dc_sel.market_ctx, dc_sel.market, dc_sel.outcome)
    assert dc_method == "power_1x2_derived"
    assert dc_fair is not None and 0.75 < dc_fair < 0.85

    # 1X2 - 2UP falls back to base 1X2 market cleanly
    win_sel = by_market["1X2"]
    assert win_sel.market_ctx.opposite_odds is None
    assert win_sel.market_ctx.home_win_odds == Decimal("1.80")
    win_fair, win_method = market_fair_prob_from_context(
        win_sel.market_ctx, win_sel.market, win_sel.outcome
    )
    assert win_method == "power"
    assert win_fair is not None and 0.50 < win_fair < 0.58


def test_match_event_id_uses_team_registry_and_blocks_variants() -> None:
    events = [
        {
            "eventId": "sr:match:1",
            "homeTeamName": "Manchester City",
            "awayTeamName": "Chelsea",
        },
        {
            "eventId": "sr:match:2",
            "homeTeamName": "FC Copenhagen",
            "awayTeamName": "Universitatea Craiova SRL",
        },
        {
            "eventId": "sr:match:3",
            "homeTeamName": "FC Copenhagen",
            "awayTeamName": "Universitatea Craiova",
        },
    ]
    assert match_event_id(events, "F.C. København", "U Craiova") == "sr:match:3"
    with pytest.raises(ValueError):
        match_event_id(events, "Manchester United", "Chelsea")


def test_resolve_event_id_sanitizes_keywords_for_nuremberg_osnabruck(monkeypatch) -> None:
    import booker.client as bc

    seen_keywords: list[str] = []

    def fake_search(kw: str) -> list[dict]:
        seen_keywords.append(kw)
        if kw == "nurnberg":
            return [
                {
                    "eventId": "sr:match:nurn",
                    "homeTeamName": "1 FC Nuremberg",
                    "awayTeamName": "VfL 1899 Osnabruck",
                },
                {
                    "eventId": "sr:match:women",
                    "homeTeamName": "1. FC Nuremberg",
                    "awayTeamName": "Werder Bremen",
                },
            ]
        return []

    monkeypatch.setattr(bc, "search_events", fake_search)
    eid = bc.resolve_event_id("1. FC Nürnberg", "VfL Osnabruck")
    assert eid == "sr:match:nurn"
    assert seen_keywords == ["nurnberg"]


def test_resolve_event_id_handles_srl_sittard_barca_and_jong(monkeypatch) -> None:
    import booker.client as bc

    data = {
        "fortuna sittard": [
            {"eventId": "srl:1", "homeTeamName": "Fortuna Sittard SRL", "awayTeamName": "Sparta Rotterdam SRL"},
            {"eventId": "x:2", "homeTeamName": "Caledonia AIA", "awayTeamName": "Point Fortin FC"},
        ],
        "fortuna": [
            {"eventId": "srl:1", "homeTeamName": "Fortuna Sittard SRL", "awayTeamName": "Sparta Rotterdam SRL"},
        ],
        "sittard": [
            {"eventId": "srl:1", "homeTeamName": "Fortuna Sittard SRL", "awayTeamName": "Sparta Rotterdam SRL"},
            {"eventId": "real:sit", "homeTeamName": "Fortuna Sittard", "awayTeamName": "Sparta Rotterdam"},
        ],
        "barcelona": [
            {"eventId": "srl:2", "homeTeamName": "Barcelona SRL", "awayTeamName": "Real Sociedad SRL"},
            {"eventId": "real:bar", "homeTeamName": "Barcelona", "awayTeamName": "Real Sociedad"},
        ],
        "excelsior": [
            {"eventId": "srl:3", "homeTeamName": "Excelsior Rotterdam Srl", "awayTeamName": "AZ Alkmaar SRL"},
            {"eventId": "real:exc", "homeTeamName": "Excelsior Rotterdam", "awayTeamName": "Alkmaar"},
        ],
        "az alkmaar": [
            {"eventId": "jong:1", "homeTeamName": "Helmond Sport", "awayTeamName": "Jong AZ Alkmaar"},
        ],
    }

    monkeypatch.setattr(bc, "search_events", lambda kw: data.get(kw.lower(), []))

    assert bc.resolve_event_id("Fortuna Sittard", "Sparta Rotterdam") == "real:sit"
    assert bc.resolve_event_id("Barça", "Real Sociedad") == "real:bar"
    assert bc.resolve_event_id("Excelsior", "AZ") == "real:exc"
    assert bc._is_blocked_variant(
        {"homeTeamName": "Helmond Sport", "awayTeamName": "Jong AZ Alkmaar"},
        "Helmond Sport",
        "AZ Alkmaar",
    )