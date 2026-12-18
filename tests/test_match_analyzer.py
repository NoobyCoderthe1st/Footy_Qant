from datetime import datetime, timezone

import pytest

from engine.match_analyzer import (
    MarketQuote,
    analyze_match,
    compute_score_matrix,
    extract_market_probs,
    parse_match_query,
    power_devig,
    resolve_fixture,
)
from models.domain import Fixture, TeamMetrics


def _make_fx(
    home: str = "Arsenal",
    away: str = "Burnley",
    h_att: float = 2.3,
    h_def: float = 0.7,
    a_att: float = 0.8,
    a_def: float = 1.9,
    lineup: str = "CONFIRMED",
) -> Fixture:
    return Fixture(
        fixture_id="test:1",
        league="Premier League",
        league_tier=1,
        league_size=20,
        kickoff=datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc),
        home=TeamMetrics(
            name=home,
            rank=2,
            last_5=["W", "W", "W", "D", "W"],
            home_attack_rate=h_att,
            home_concede_rate=h_def,
            lineup_status=lineup,
        ),
        away=TeamMetrics(
            name=away,
            rank=18,
            last_5=["L", "L", "D", "L", "W"],
            away_attack_rate=a_att,
            away_concede_rate=a_def,
            lineup_status=lineup,
        ),
    )


def test_parse_match_query_variants() -> None:
    assert parse_match_query("Arsenal vs Man Utd") == ("Arsenal", "Man Utd")
    assert parse_match_query("Lecce v. Inter Milan") == ("Lecce", "Inter Milan")
    assert parse_match_query("Frosinone - Lazio") == ("Frosinone", "Lazio")
    with pytest.raises(ValueError):
        parse_match_query("Arsenal")


def test_power_devig_normalizes_and_applies_flb_correction() -> None:
    odds = [1.45, 4.60, 7.20]
    implied = [1.0 / o for o in odds]
    fair = power_devig(odds)

    assert abs(sum(fair) - 1.0) < 1e-9
    # Power method shaves proportionally more from longshots than favorites
    assert (fair[0] / implied[0]) > (fair[2] / implied[2])


def test_matrix_and_analyze_match_blend_and_rankings() -> None:
    grid = compute_score_matrix(2.2, 0.7, -0.05)
    assert abs(sum(sum(r) for r in grid) - 1.0) < 1e-9
    probs = extract_market_probs(grid)
    assert abs((probs[("1X2", "Home")] + probs[("1X2", "Draw")] + probs[("1X2", "Away")]) - 1.0) < 1e-9

    fx = _make_fx()
    quotes = [
        MarketQuote("1X2", "Home", 1.38),
        MarketQuote("1X2", "Draw", 5.00),
        MarketQuote("1X2", "Away", 8.50),
        MarketQuote("Double Chance", "Home or Draw", 1.09, opposite_odds=8.50),
        MarketQuote("Over/Under", "Over 2.5", 1.95),
        MarketQuote("Over/Under", "Under 2.5", 1.95),
        MarketQuote("BTTS", "Yes", 2.05),
        MarketQuote("BTTS", "No", 1.80),
    ]
    res = analyze_match(fx, quotes=quotes, model_weight=0.30)

    assert res.most_likely_1x2 is not None and res.most_likely_1x2.outcome == "Home"
    assert res.most_likely_market is not None and res.most_likely_market.market != "Draw No Bet"
    assert len(res.top_scorelines) == 5

    home_ev = next(e for e in res.evaluations if e.market == "1X2" and e.outcome == "Home")
    assert home_ev.blended_prob is not None and home_ev.market_fair_prob is not None
    lo, hi = sorted((home_ev.model_prob, home_ev.market_fair_prob))
    assert lo <= home_ev.blended_prob <= hi

    # Over/Under quote without opposite stays un-devigged rather than using raw vig
    unpaired = analyze_match(fx, quotes=[MarketQuote("Over/Under", "Over 2.5", 1.80)])
    o25 = next(e for e in unpaired.evaluations if e.market == "Over/Under" and e.outcome == "Over 2.5")
    assert o25.market_fair_prob is None and o25.blended_prob is None and o25.devig_method == "unavailable"


def test_resolve_fixture_detects_reversed_venue() -> None:
    fx = _make_fx(home="US Lecce", away="FC Internazionale Milano")

    class FakeFetcher:
        def fetch_raw_fixtures(self, date_str: str):
            return [
                {
                    "homeTeam": {"name": "US Lecce"},
                    "awayTeam": {"name": "FC Internazionale Milano"},
                }
            ]

        def build_fixture(self, raw: dict, date_str: str):
            return fx

    found, warns = resolve_fixture("Inter", "Lecce", "2026-12-18", fetcher=FakeFetcher())
    assert found is not None and found.home.name == "US Lecce"
    assert any("reversed venue" in w for w in warns)