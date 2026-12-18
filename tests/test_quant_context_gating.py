from datetime import datetime, timezone
from decimal import Decimal

from booker.odds_auditor import AuditedLeg
from engine.quant_model import analyze_match_flow, build_5x_verdict_slip
from models.domain import (
    EvaluationReport,
    Fixture,
    FixtureContext,
    MarketContext,
    Selection,
    TeamMatchContext,
    TeamMetrics,
)


def _base_fixture(
    fid: str = "fx_1",
    league: str = "Premier League",
    h_att: float = 2.4,
    h_def: float = 0.7,
    a_att: float = 0.8,
    a_def: float = 2.2,
    h_rank: int = 2,
    a_rank: int = 16,
    lineup_status: str = "CONFIRMED",
    ctx: FixtureContext | None = None,
    h_rot_bool: bool = False,
) -> Fixture:
    return Fixture(
        fixture_id=fid,
        league=league,
        league_tier=1,
        league_size=20,
        kickoff=datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc),
        home=TeamMetrics(
            name="Home FC",
            rank=h_rank,
            last_5=["W", "W", "W", "D", "W"],
            home_attack_rate=h_att,
            home_concede_rate=h_def,
            lineup_status=lineup_status,  # type: ignore[arg-type]
            rotation_risk=h_rot_bool,
        ),
        away=TeamMetrics(
            name="Away FC",
            rank=a_rank,
            last_5=["L", "D", "L", "L", "W"],
            away_attack_rate=a_att,
            away_concede_rate=a_def,
            lineup_status=lineup_status,  # type: ignore[arg-type]
        ),
        context=ctx or FixtureContext(),
    )


def test_high_lambda_grid_normalizes_without_truncation_bias() -> None:
    fx = _base_fixture(h_att=3.2, a_def=2.9, a_att=1.9, h_def=1.8)
    flow = analyze_match_flow(fx)
    assert abs((flow.prob_home + flow.prob_draw + flow.prob_away) - 1.0) < 0.005
    assert flow.lambda_home == 3.60


def test_unexplained_drops_adjust_lambda_without_double_counting_legacy_rotation() -> None:
    base = analyze_match_flow(_base_fixture())
    with_unexp = analyze_match_flow(
        _base_fixture(
            ctx=FixtureContext(home=TeamMatchContext(unexplained_drops=4, rotation_risk=0.35))
        )
    )
    assert with_unexp.lambda_home < base.lambda_home
    assert with_unexp.lambda_away > base.lambda_away

    legacy_only = analyze_match_flow(_base_fixture(h_rot_bool=True))
    legacy_plus_unexp = analyze_match_flow(
        _base_fixture(
            h_rot_bool=True,
            ctx=FixtureContext(home=TeamMatchContext(unexplained_drops=4)),
        )
    )
    assert legacy_only.lambda_home == legacy_plus_unexp.lambda_home
    assert legacy_only.lambda_away == legacy_plus_unexp.lambda_away


def test_dead_rubber_and_high_uncertainty_cap_2up_at_double_chance() -> None:
    clean = analyze_match_flow(_base_fixture(lineup_status="CONFIRMED"))
    assert clean.recommended_market == "1X2 - 2UP"
    assert clean.uncertainty_score < 0.30

    dead = analyze_match_flow(
        _base_fixture(
            lineup_status="UNCONFIRMED",
            ctx=FixtureContext(
                home=TeamMatchContext(stakes="DEAD_RUBBER", rotation_risk=0.55)
            ),
        )
    )
    assert dead.uncertainty_score >= 0.55
    assert dead.recommended_market == "Double Chance"


def test_mutual_draw_and_friendly_block_recommendations() -> None:
    even_base = analyze_match_flow(
        _base_fixture(h_att=1.3, h_def=1.2, a_att=1.2, a_def=1.3, h_rank=9, a_rank=10)
    )
    even_draw = analyze_match_flow(
        _base_fixture(
            h_att=1.3,
            h_def=1.2,
            a_att=1.2,
            a_def=1.3,
            h_rank=9,
            a_rank=10,
            ctx=FixtureContext(mutual_draw_benefit=True),
        )
    )
    assert even_draw.expected_total_goals < even_base.expected_total_goals
    assert even_draw.prob_draw > even_base.prob_draw
    assert even_draw.recommended_market is None

    friendly = analyze_match_flow(_base_fixture(ctx=FixtureContext(tie_format="FRIENDLY")))
    assert friendly.script == "VOLATILE_TRAP"
    assert friendly.recommended_market is None


def test_verdict_ranks_aligned_leg_over_alarm_and_gates_when_enabled() -> None:
    # Leg A: large model-vs-market disagreement (alarm) despite higher raw EV
    fx_alarm = _base_fixture(
        fid="fx_alarm", league="League A", h_att=2.7, a_def=2.4, a_att=0.6, h_def=0.6
    )
    sel_alarm = Selection(
        fixture=fx_alarm,
        market="1X2 - 2UP",
        outcome="Home",
        odds=Decimal("1.40"),
        market_ctx=MarketContext(
            current_odds=Decimal("1.40"),
            home_win_odds=Decimal("1.40"),
            draw_odds=Decimal("4.60"),
            away_win_odds=Decimal("7.50"),
        ),
    )

    # Leg B: modest edge, closely aligned with market fair odds (no alarm)
    fx_clean = _base_fixture(
        fid="fx_clean", league="League B", h_att=2.0, a_def=1.8, a_att=0.8, h_def=0.9
    )
    clean_flow = analyze_match_flow(fx_clean)
    # Build 1X2 odds closely matching clean_flow.prob_home with ~5% vig
    h_o = Decimal(str(round(1.0 / (clean_flow.prob_home * 1.03), 2)))
    d_o = Decimal(str(round(1.0 / (clean_flow.prob_draw * 1.08), 2)))
    a_o = Decimal(str(round(1.0 / (clean_flow.prob_away * 1.08), 2)))
    # Ensure slightly +EV raw edge on Home while staying well within 10% gap
    h_o_plus = Decimal(str(round(1.04 / clean_flow.prob_home, 2)))
    sel_clean = Selection(
        fixture=fx_clean,
        market="1X2 - 2UP",
        outcome="Home",
        odds=h_o_plus,
        market_ctx=MarketContext(
            current_odds=h_o_plus,
            home_win_odds=h_o_plus,
            draw_odds=d_o,
            away_win_odds=a_o,
        ),
    )

    # Leg C: unconfirmed high rotation risk
    fx_rot = _base_fixture(
        fid="fx_rot",
        league="League C",
        lineup_status="UNCONFIRMED",
        ctx=FixtureContext(home=TeamMatchContext(rotation_risk=0.70)),
    )
    sel_rot = Selection(
        fixture=fx_rot,
        market="Double Chance",
        outcome="Home or Draw",
        odds=Decimal("1.30"),
    )

    def _wrap(s: Selection) -> AuditedLeg:
        return AuditedLeg(report=EvaluationReport(selection=s, results=[]))

    verdict_ranked = build_5x_verdict_slip(
        [_wrap(sel_alarm), _wrap(sel_clean), _wrap(sel_rot)],
        target_odds=Decimal("5.0"),
        block_disagreement_alarms=False,
    )
    # High rotation leg is gated out; clean non-alarm leg ranks FIRST ahead of alarm outlier
    assert verdict_ranked.selected_legs[0].report.selection.fixture.fixture_id == "fx_clean"
    assert "fx_rot" in verdict_ranked.excluded_reasons

    verdict_guarded = build_5x_verdict_slip(
        [_wrap(sel_alarm), _wrap(sel_clean), _wrap(sel_rot)],
        target_odds=Decimal("5.0"),
        block_disagreement_alarms=True,
    )
    chosen_ids = [lg.report.selection.fixture.fixture_id for lg in verdict_guarded.selected_legs]
    assert chosen_ids == ["fx_clean"]
    assert "MISSING_INFO_ALARM" in verdict_guarded.excluded_reasons["fx_alarm"]