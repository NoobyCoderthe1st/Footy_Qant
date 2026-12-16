from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

from booker.odds_auditor import AuditedLeg
from engine.quant_model import analyze_match_flow, build_5x_verdict_slip
from models.domain import Fixture, MarketContext, Selection, TeamMetrics


def _make_audited_leg(sel: Selection) -> AuditedLeg:
    report_stub = SimpleNamespace(
        selection=sel,
        passed=True,
        checks=[],
        failed_rules=[],
    )
    return AuditedLeg(report=report_stub, lookup_error=None)  # type: ignore[arg-type]


def _make_fixture(
    fid: str,
    league: str,
    hour: int,
    h_rank: int,
    a_rank: int,
    h_att: float,
    h_def: float,
    a_att: float,
    a_def: float,
    is_derby: bool = False,
) -> Fixture:
    return Fixture(
        fixture_id=fid,
        league=league,
        league_tier=1,
        league_size=20,
        kickoff=datetime(2026, 12, 16, hour, 0, tzinfo=timezone.utc),
        is_derby=is_derby,
        home=TeamMetrics(
            name=f"Home_{fid}",
            rank=h_rank,
            last_5=["W", "W", "W", "D", "W"],
            goals_last_5=round(h_att * 5),
            goals_conceded_last_5=round(h_def * 5),
            home_attack_rate=h_att,
            home_concede_rate=h_def,
        ),
        away=TeamMetrics(
            name=f"Away_{fid}",
            rank=a_rank,
            last_5=["L", "D", "L", "L", "W"],
            goals_last_5=round(a_att * 5),
            goals_conceded_last_5=round(a_def * 5),
            away_attack_rate=a_att,
            away_concede_rate=a_def,
        ),
    )


def test_dixon_coles_probabilities_normalize_and_classify_home_siege() -> None:
    fx = _make_fixture(
        "f1", "La Liga", 19, h_rank=2, a_rank=17, h_att=2.3, h_def=0.6, a_att=0.7, a_def=1.9
    )
    flow = analyze_match_flow(fx)
    assert abs((flow.prob_home + flow.prob_draw + flow.prob_away) - 1.0) < 0.01
    assert flow.script == "HOME_SIEGE"
    assert flow.prob_1x >= 0.85


def test_not_possible_today_triggers_when_slate_falls_short_of_5x() -> None:
    fx1 = _make_fixture(
        "f1", "La Liga", 19, h_rank=2, a_rank=17, h_att=2.3, h_def=0.6, a_att=0.7, a_def=1.9
    )
    sel1 = Selection(
        fixture=fx1,
        market="Double Chance",
        outcome="Home or Draw",
        market_ctx=MarketContext(current_odds=Decimal("1.25")),
    )
    leg1 = _make_audited_leg(sel1)

    verdict = build_5x_verdict_slip([leg1], target_odds=Decimal("5.00"))
    assert verdict.possible_today is False
    assert "NOT POSSIBLE TODAY" in verdict.headline
    assert verdict.selected_legs[0].report.selection.fixture.fixture_id == "f1"


def test_5x_slip_clears_with_three_uncorrelated_plus_ev_legs() -> None:
    legs: list[AuditedLeg] = []
    for idx, (lg, hr) in enumerate([("La Liga", 18), ("Serie A", 19), ("Bundesliga", 20)]):
        fx = _make_fixture(
            f"f_{idx}", lg, hr, h_rank=2, a_rank=16, h_att=2.2, h_def=0.7, a_att=0.8, a_def=1.8
        )
        sel = Selection(
            fixture=fx,
            market="1X2 - 2UP",
            outcome="Home",
            market_ctx=MarketContext(current_odds=Decimal("1.75")),
        )
        legs.append(_make_audited_leg(sel))

    verdict = build_5x_verdict_slip(legs, target_odds=Decimal("5.00"))
    assert verdict.possible_today is True
    assert verdict.total_odds == Decimal("5.36")
    assert len(verdict.selected_legs) == 3    


def test_availability_injuries_and_fatigue_discount_home_lambda() -> None:
    baseline_fx = _make_fixture(
        "f_base", "La Liga", 19, h_rank=2, a_rank=16, h_att=2.2, h_def=0.7, a_att=0.8, a_def=1.8
    )
    injured_fx = baseline_fx.model_copy(deep=True)
    object.__setattr__(injured_fx, "home_missing_key_players", 2)
    object.__setattr__(injured_fx, "home_fatigue", True)

    base_flow = analyze_match_flow(baseline_fx)
    inj_flow = analyze_match_flow(injured_fx)

    assert inj_flow.lambda_home < base_flow.lambda_home
    assert "Availability:" in inj_flow.script_rationale


def test_youth_reserve_squad_caps_market_at_double_chance() -> None:
    fx = _make_fixture(
        "f_nxt",
        "Belgium - Challenger Pro League",
        19,
        h_rank=1,
        a_rank=12,
        h_att=2.4,
        h_def=0.6,
        a_att=0.7,
        a_def=2.0,
    )
    fx.home.name = "Beerschot"
    fx.away.name = "NXT"

    flow = analyze_match_flow(fx)
    assert flow.recommended_market == "Double Chance"
    assert flow.recommended_outcome == "Home or Draw"
    assert "Youth/Reserve Volatility" in flow.script_rationale