import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, SkipValidation

from booker.odds_auditor import AuditedLeg
from models.domain import Fixture, Selection, TeamMatchContext, TeamMetrics
from utils.calibration import evaluate_market_disagreement, market_fair_prob_from_context

GameScript = Literal[
    "HOME_SIEGE",
    "AWAY_CONTROL",
    "OPEN_EXCHANGE",
    "CAGE_GRIND",
    "VOLATILE_TRAP",
]

LEAGUE_AVG_HOME_GOALS = 1.48
LEAGUE_AVG_AWAY_GOALS = 1.16
DIXON_COLES_RHO = -0.11
SCORE_GRID_MAX = 10  # 0..9 goals per team keeps tail truncation < 0.5% even at lambda=3.6

YOUTH_RESERVE_TOKENS = (
    "u23",
    "u21",
    "u19",
    "youth",
    "next gen",
    "reserve",
    "reserves",
    "jong ",
    " nxt",
    " ii",
)

POS_DEF_WEIGHT = {"GK": 0.14, "DEF": 0.10, "MID": 0.04, "FWD": 0.01}
STATUS_PROB_OUT = {"OUT": 1.0, "SUSPENDED": 1.0, "DOUBTFUL": 0.45}


class MatchFlowAnalysis(BaseModel):
    fixture_id: str
    match_label: str
    lambda_home: float
    lambda_away: float
    expected_total_goals: float
    script: GameScript
    script_rationale: str
    prob_home: float
    prob_draw: float
    prob_away: float
    prob_1x: float
    prob_x2: float
    prob_12: float
    prob_over_15: float
    prob_over_25: float
    prob_btts: float
    recommended_market: Optional[str] = None
    recommended_outcome: Optional[str] = None
    recommended_specifier: Optional[str] = None
    recommended_prob: float = 0.0
    confidence_score: float = 0.0
    uncertainty_score: float = 0.0
    uncertainty_reasons: list[str] = Field(default_factory=list)
    top_scorelines: str = ""
    data_source: str = "Goals Proxy (No Optical xG)"


class DailySlateVerdict(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    possible_today: bool
    headline: str
    reason: str
    selected_legs: list[Annotated[AuditedLeg, SkipValidation]] = Field(default_factory=list)
    total_odds: Decimal = Decimal("1.00")
    combined_win_prob: float = 0.0
    expected_value: float = 0.0
    analyses: dict[str, MatchFlowAnalysis] = Field(default_factory=dict)
    excluded_reasons: dict[str, str] = Field(default_factory=dict)


def _poisson_pmf(k: int, lam: float) -> float:
    return (lam**k) * math.exp(-lam) / math.factorial(k)


def _dixon_coles_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float) -> float:
    if x == 0 and y == 0:
        return max(0.01, 1.0 - lam_h * lam_a * rho)
    if x == 0 and y == 1:
        return max(0.01, 1.0 + lam_h * rho)
    if x == 1 and y == 0:
        return max(0.01, 1.0 + lam_a * rho)
    if x == 1 and y == 1:
        return max(0.01, 1.0 - rho)
    return 1.0


def _effective_dixon_coles_rho(fixture: Fixture) -> float:
    ctx = fixture.context
    if ctx.mutual_draw_benefit:
        return -0.18
    if ctx.tie_format == "TWO_LEG_FIRST":
        return -0.14
    return DIXON_COLES_RHO


def _form_momentum_multiplier(last_5: Sequence[str]) -> float:
    """Weights recent matches heavier (oldest -> newest) into a [0.86, 1.14] scalar."""
    if not last_5:
        return 1.0
    weights = [0.6, 0.8, 1.0, 1.2, 1.4][-len(last_5) :]
    pts_map = {"W": 3.0, "D": 1.0, "L": 0.0}
    earned = sum(pts_map.get(c, 1.0) * w for c, w in zip(last_5, weights))
    max_pts = 3.0 * sum(weights)
    ratio = earned / max(0.1, max_pts)
    return 0.86 + (0.28 * ratio)


def _is_youth_or_reserve_fixture(fixture: Fixture) -> bool:
    """Detects U23/reserve squads where senior first-team drop-downs create lineup swings."""
    haystack = f" {fixture.league} {fixture.home.name} {fixture.away.name} ".lower()
    if any(tok in haystack for tok in YOUTH_RESERVE_TOKENS):
        return True
    return fixture.home.name.lower().endswith(" b") or fixture.away.name.lower().endswith(" b")


def _extract_issue_count(obj: object, attr_names: tuple[str, ...]) -> int:
    for name in attr_names:
        val = getattr(obj, name, None)
        if isinstance(val, bool):
            if val:
                return 1
        elif isinstance(val, int) and val > 0:
            return val
        elif isinstance(val, (list, tuple, set)) and len(val) > 0:
            return len(val)
    return 0


def _has_flag(obj: object, attr_names: tuple[str, ...]) -> bool:
    for name in attr_names:
        val = getattr(obj, name, None)
        if isinstance(val, bool) and val:
            return True
    return False


def _team_context_multipliers(
    team_ctx: TeamMatchContext,
    opp_ctx: TeamMatchContext,
    label: str,
    already_fatigued: bool,
    already_rotated: bool,
) -> tuple[float, float, list[str]]:
    """
    Conservative, bounded FixtureContext adjustments separated from forced injury shocks
    to avoid double-counting rest_days, legacy rotation_risk, or documented absences.
    """
    ctx_own_att = 1.0
    ctx_opp_att = 1.0
    notes: list[str] = []

    # Unexplained starter drops catch tactical/rest rotation absent from injury lists.
    if not already_rotated and team_ctx.unexplained_drops is not None:
        if team_ctx.unexplained_drops >= 4:
            ctx_own_att *= 0.92
            ctx_opp_att *= 1.05
            notes.append(f"{label} unexplained rotation ({team_ctx.unexplained_drops} dropped)")
        elif team_ctx.unexplained_drops >= 2:
            ctx_own_att *= 0.96
            ctx_opp_att *= 1.02
            notes.append(f"{label} minor rotation ({team_ctx.unexplained_drops} dropped)")

    # Heavy 14d fixture load only applies if rest_days < 3 / fatigue didn't already trigger.
    if not already_fatigued and (team_ctx.games_last_14d or 0) >= 4:
        ctx_own_att *= 0.96
        ctx_opp_att *= 1.03
        notes.append(f"{label} {team_ctx.games_last_14d}g/14d load")

    # Forward schedule sandwich is distinct from past rest days.
    if (
        team_ctx.next_match_days is not None
        and team_ctx.next_match_days <= 3
        and team_ctx.next_match_higher_priority
    ):
        ctx_own_att *= 0.95
        ctx_opp_att *= 1.03
        notes.append(f"{label} sandwich (bigger game in {team_ctx.next_match_days}d)")

    if team_ctx.long_travel_flag:
        ctx_own_att *= 0.96
        ctx_opp_att *= 1.02
        notes.append(f"{label} long travel")

    if team_ctx.stakes == "DEAD_RUBBER":
        ctx_own_att *= 0.93
        ctx_opp_att *= 1.05
        notes.append(f"{label} dead rubber")
    elif team_ctx.stakes == "MUST_WIN" and opp_ctx.stakes in ("NORMAL", "DEAD_RUBBER"):
        ctx_own_att *= 1.04
        notes.append(f"{label} must-win urgency")

    return (
        max(0.85, min(1.08, ctx_own_att)),
        max(0.95, min(1.12, ctx_opp_att)),
        notes,
    )


def _team_availability_shocks(
    team: TeamMetrics,
    fixture: Fixture,
    side: Literal["home", "away"],
) -> tuple[float, float, list[str]]:
    """
    Computes directional multipliers (own_attack_mult, opponent_attack_mult, notes):
    - Missing FWD/MID creators reduce own_attack_mult (< 1.0).
    - Missing GK/DEF starters inflate opponent_attack_mult (> 1.0).
    - Applies non-duplicated FixtureContext signals (sandwich, dead rubber, unexplained drops).
    """
    own_att = 1.0
    opp_att = 1.0
    notes: list[str] = []
    label = "Home" if side == "home" else "Away"

    if team.absences:
        for p in team.absences:
            p_out = STATUS_PROB_OUT.get(p.status, 1.0)
            net_loss = 1.0 - p.replacement_quality

            if p.position in ("FWD", "MID") and p.goal_involvement_share > 0:
                att_shock = p_out * p.goal_involvement_share * net_loss
                own_att *= max(0.75, 1.0 - att_shock)
                if att_shock >= 0.035:
                    notes.append(f"{label} {p.name} ({p.status}, -{att_shock:.0%} att)")

            def_base = POS_DEF_WEIGHT.get(p.position, 0.04)
            if p.minutes_share >= 0.35 and def_base >= 0.07:
                def_shock = p_out * def_base * (p.minutes_share**1.5) * net_loss * 1.6
                opp_att *= min(1.30, 1.0 + def_shock)
                if def_shock >= 0.025:
                    notes.append(f"{label} {p.name} ({p.status}, +{def_shock:.0%} opp xG)")
    else:
        legacy_missing = min(
            3,
            _extract_issue_count(
                fixture, (f"{side}_missing_key_players", f"{side}_injuries", f"{side}_absences")
            )
            + team.attacking_injuries,
        )
        if legacy_missing > 0:
            own_att *= 0.94**legacy_missing
            notes.append(f"{label} -{legacy_missing} key att")
        if team.missing_key_spine:
            opp_att *= 1.09
            notes.append(f"{label} missing spine (+9% opp xG)")

    side_rest = (
        team.rest_days if team.rest_days is not None else getattr(fixture, f"{side}_rest_days", None)
    )
    is_fatigued = (
        _has_flag(fixture, (f"{side}_fatigue", f"{side}_congestion"))
        or (isinstance(side_rest, int) and 0 <= side_rest < 3)
        or (
            side == "home"
            and fixture.scout.favorite_played_away_europe_72h
            and fixture.home.rank < fixture.away.rank
        )
        or (
            side == "away"
            and fixture.scout.favorite_played_away_europe_72h
            and fixture.away.rank < fixture.home.rank
        )
    )
    if is_fatigued:
        own_att *= 0.93
        opp_att *= 1.05
        notes.append(f"{label} short rest/fatigue")

    is_rotated = (
        team.rotation_risk
        or (team.confirmed_starters_count is not None and team.confirmed_starters_count <= 7)
        or _has_flag(fixture, (f"{side}_rotation_risk",))
    )
    if is_rotated:
        own_att *= 0.90
        opp_att *= 1.07
        if team.confirmed_starters_count is not None and team.confirmed_starters_count <= 7:
            notes.append(f"{label} rotation ({team.confirmed_starters_count}/11 starters)")
        else:
            notes.append(f"{label} rotation risk")

    team_ctx = fixture.context.home if side == "home" else fixture.context.away
    opp_ctx = fixture.context.away if side == "home" else fixture.context.home
    ctx_own_att, ctx_opp_att, ctx_notes = _team_context_multipliers(
        team_ctx,
        opp_ctx,
        label,
        already_fatigued=is_fatigued,
        already_rotated=is_rotated,
    )
    own_att *= ctx_own_att
    opp_att *= ctx_opp_att
    notes.extend(ctx_notes)

    return max(0.70, own_att), min(1.35, opp_att), notes


def _availability_adjustments(fixture: Fixture) -> tuple[float, float, float, float, list[str]]:
    h_own_att, h_opp_att, h_notes = _team_availability_shocks(fixture.home, fixture, "home")
    a_own_att, a_opp_att, a_notes = _team_availability_shocks(fixture.away, fixture, "away")
    return h_own_att, h_opp_att, a_own_att, a_opp_att, h_notes + a_notes


def _compute_uncertainty(
    fixture: Fixture,
    is_youth_reserve: bool,
    is_derby: bool,
    h2h_draw_heavy: bool,
) -> tuple[float, list[str]]:
    """Computes a [0.0, 1.0] uncertainty proxy from lineup status, context, and sample quality."""
    score = 0.0
    reasons: list[str] = []
    ctx = fixture.context

    unconf_sides = [
        lbl
        for lbl, tm in (("H", fixture.home), ("A", fixture.away))
        if tm.lineup_status == "UNCONFIRMED"
    ]
    pred_sides = [
        lbl
        for lbl, tm in (("H", fixture.home), ("A", fixture.away))
        if tm.lineup_status == "PREDICTED"
    ]
    if unconf_sides:
        score += 0.15 * len(unconf_sides)
        reasons.append(f"unconfirmed XI ({'/'.join(unconf_sides)})")
    if pred_sides:
        score += 0.05 * len(pred_sides)
        reasons.append(f"predicted XI ({'/'.join(pred_sides)})")

    if is_youth_reserve:
        score += 0.25
        reasons.append("youth/reserve squad")

    if fixture.home.home_attack_rate is None or fixture.away.away_attack_rate is None:
        score += 0.10
        reasons.append("L5 fallback rates")

    for lbl, tm, tctx in (
        ("H", fixture.home, ctx.home),
        ("A", fixture.away, ctx.away),
    ):
        if tctx.rotation_risk >= 0.45:
            if tm.lineup_status != "CONFIRMED":
                score += 0.20
                reasons.append(f"{lbl} high rotation risk ({int(tctx.rotation_risk * 100)}%)")
            else:
                score += 0.10
                reasons.append(f"{lbl} cohesion rotation ({int(tctx.rotation_risk * 100)}%)")
        elif tctx.rotation_risk >= 0.30:
            score += 0.08
            reasons.append(f"{lbl} moderate rotation risk ({int(tctx.rotation_risk * 100)}%)")
        if (
            tctx.unexplained_drops is not None
            and tctx.unexplained_drops >= 3
            and tctx.rotation_risk < 0.45
        ):
            score += 0.12
            reasons.append(f"{lbl} unexplained drops ({tctx.unexplained_drops})")
        if tctx.stakes == "DEAD_RUBBER":
            score += 0.15
            reasons.append(f"{lbl} dead rubber")
        if tctx.new_manager_games is not None and tctx.new_manager_games <= 4:
            score += 0.15
            reasons.append(f"{lbl} new manager ({tctx.new_manager_games}g)")

    if ctx.tie_format == "FRIENDLY":
        score += 0.35
        reasons.append("friendly fixture")
    elif ctx.tie_format == "TWO_LEG_SECOND":
        score += 0.10
        reasons.append("2nd leg knockout variance")

    if ctx.mutual_draw_benefit:
        score += 0.20
        reasons.append("mutual draw incentive")
    if ctx.weather_or_pitch_risk:
        score += 0.12
        reasons.append("weather/pitch risk")
    if is_derby or h2h_draw_heavy:
        score += 0.20
        reasons.append("derby/H2H draw volatility")

    return round(min(1.0, max(0.0, score)), 2), reasons


def _estimate_lambdas(fixture: Fixture, xg_weight: float = 0.75) -> tuple[float, float]:
    """Combines venue-split rates, L5 goal volume, form momentum, availability, and context."""
    h = fixture.home
    a = fixture.away
    ctx = fixture.context

    h_att = h.home_attack_rate if h.home_attack_rate is not None else (h.goals_last_5 / 5.0)
    h_def = h.home_concede_rate if h.home_concede_rate is not None else (h.goals_conceded_last_5 / 5.0)
    a_att = a.away_attack_rate if a.away_attack_rate is not None else (a.goals_last_5 / 5.0)
    a_def = a.away_concede_rate if a.away_concede_rate is not None else (a.goals_conceded_last_5 / 5.0)

    h_recent_att = (h.xg_last_5 if h.xg_last_5 is not None else h.goals_last_5) / 5.0
    a_recent_att = (a.xg_last_5 if a.xg_last_5 is not None else a.goals_last_5) / 5.0
    h_att_blend = 0.70 * h_att + 0.30 * h_recent_att
    a_att_blend = 0.70 * a_att + 0.30 * a_recent_att

    base_home = fixture.league_avg_home_goals or LEAGUE_AVG_HOME_GOALS
    base_away = fixture.league_avg_away_goals or LEAGUE_AVG_AWAY_GOALS

    # Optional FotMob team-level xG/xGA blend (default: 75% xG, 25% goals when present)
    w_xg = min(max(float(xg_weight), 0.0), 1.0)
    w_g = 1.0 - w_xg

    h_xg_f = getattr(h, "xg_for_pg", None)
    h_xg_a = getattr(h, "xg_against_pg", None)
    a_xg_f = getattr(a, "xg_for_pg", None)
    a_xg_a = getattr(a, "xg_against_pg", None)

    if isinstance(h_xg_f, (int, float)) and h_xg_f > 0:
        h_att_blend = w_g * h_att_blend + w_xg * float(h_xg_f)
    if isinstance(h_xg_a, (int, float)) and h_xg_a > 0:
        h_def = w_g * h_def + w_xg * float(h_xg_a)
    if isinstance(a_xg_f, (int, float)) and a_xg_f > 0:
        a_att_blend = w_g * a_att_blend + w_xg * float(a_xg_f)
    if isinstance(a_xg_a, (int, float)) and a_xg_a > 0:
        a_def = w_g * a_def + w_xg * float(a_xg_a)

    from engine.ratings_engine import load_league_ratings

    mle_pair: Optional[tuple[float, float]] = None
    try:
        ratings = load_league_ratings(fixture.league)
        if ratings is not None:
            mle_pair = ratings.predict_lambdas(h.name, a.name)
    except Exception:
        mle_pair = None

    h_own_att, h_opp_att, a_own_att, a_opp_att, _ = _availability_adjustments(fixture)

    if mle_pair is not None:
        # Opponent-adjusted time-decayed Dixon-Coles MLE base rates
        lam_h = mle_pair[0] * h_own_att * a_opp_att
        lam_a = mle_pair[1] * a_own_att * h_opp_att
    else:
        # Fallback heuristic for leagues with < 30 finished matches or unrated teams
        raw_lam_h = (h_att_blend / base_home) * (a_def / base_home) * base_home
        raw_lam_a = (a_att_blend / base_away) * (h_def / base_away) * base_away

        h_mom = _form_momentum_multiplier(h.last_5)
        a_mom = _form_momentum_multiplier(a.last_5)
        rank_edge = (a.rank - h.rank) / max(10, fixture.league_size)

        lam_h = raw_lam_h * h_mom * (1.0 + 0.14 * rank_edge) * h_own_att * a_opp_att
        lam_a = raw_lam_a * a_mom * (1.0 - 0.14 * rank_edge) * a_own_att * h_opp_att

    # Msatch-level tempo suppressors
    if ctx.mutual_draw_benefit:
        lam_h *= 0.86
        lam_a *= 0.86
    elif ctx.tie_format == "TWO_LEG_FIRST":
        lam_h *= 0.94
        lam_a *= 0.94

    if ctx.weather_or_pitch_risk:
        lam_h *= 0.93
        lam_a *= 0.93

    # Regress U23/reserve matchups 12% toward parity to reflect unpredictable senior drop-downs
    if _is_youth_or_reserve_fixture(fixture):
        mid = (lam_h + lam_a) / 2.0
        lam_h = 0.88 * lam_h + 0.12 * mid
        lam_a = 0.88 * lam_a + 0.12 * mid

    return round(max(0.25, min(lam_h, 3.60)), 3), round(max(0.20, min(lam_a, 3.20)), 3)


def analyze_match_flow(fixture: Fixture) -> MatchFlowAnalysis:
    """Predicts match flow, scoreline distribution, uncertainty, availability/context notes, and market."""
    lam_h, lam_a = _estimate_lambdas(fixture)
    exp_total = round(lam_h + lam_a, 2)
    rho = _effective_dixon_coles_rho(fixture)
    ctx = fixture.context

    matrix: list[list[float]] = []
    norm = 0.0
    for x in range(SCORE_GRID_MAX):
        row: list[float] = []
        for y in range(SCORE_GRID_MAX):
            p = (
                _poisson_pmf(x, lam_h)
                * _poisson_pmf(y, lam_a)
                * _dixon_coles_tau(x, y, lam_h, lam_a, rho)
            )
            row.append(p)
            norm += p
        matrix.append(row)

    p_home = p_draw = p_away = p_o15 = p_o25 = p_btts = 0.0
    score_probs: list[tuple[float, str]] = []
    for x in range(SCORE_GRID_MAX):
        for y in range(SCORE_GRID_MAX):
            p = matrix[x][y] / norm
            score_probs.append((p, f"{x}-{y}"))
            if x > y:
                p_home += p
            elif x == y:
                p_draw += p
            else:
                p_away += p

            if x + y >= 2:
                p_o15 += p
            if x + y >= 3:
                p_o25 += p
            if x >= 1 and y >= 1:
                p_btts += p

    score_probs.sort(reverse=True)
    top_scores_str = ", ".join(f"{sc} ({pr:.0%})" for pr, sc in score_probs[:3])

    p_1x = p_home + p_draw
    p_x2 = p_away + p_draw
    p_12 = p_home + p_away

    is_derby = bool(getattr(fixture, "is_derby", False))
    h2h_draw_heavy = fixture.h2h_played >= 3 and fixture.h2h_draw_rate >= 0.45
    rank_gap = fixture.away.rank - fixture.home.rank
    is_youth_reserve = _is_youth_or_reserve_fixture(fixture)
    _, _, _, _, avail_notes = _availability_adjustments(fixture)
    uncertainty_score, uncertainty_reasons = _compute_uncertainty(
        fixture, is_youth_reserve, is_derby, h2h_draw_heavy
    )

    can_step_to_2up = (
        not is_youth_reserve
        and uncertainty_score < 0.55
        and ctx.home.stakes != "DEAD_RUBBER"
        and ctx.away.stakes != "DEAD_RUBBER"
        and max(ctx.home.rotation_risk, ctx.away.rotation_risk) < 0.55
    )

    script: GameScript = "CAGE_GRIND"
    rationale: str = ""
    rec_market: Optional[str] = None
    rec_outcome: Optional[str] = None
    rec_spec: Optional[str] = None
    rec_prob = 0.0

    if ctx.tie_format == "FRIENDLY":
        script = "VOLATILE_TRAP"
        rationale = "Friendly fixture carries extreme rotation and tempo variance; skipped."
    elif is_derby or h2h_draw_heavy:
        script = "VOLATILE_TRAP"
        rationale = (
            "Local derby or heavy H2H draw history distorts baseline form; high variance."
        )
    elif ctx.mutual_draw_benefit:
        script = "CAGE_GRIND"
        rationale = (
            f"Mutual draw benefit elevates 0-0/1-1 incentives ({exp_total} Est. xG, "
            f"{p_draw:.0%} draw); avoiding 1X2/Overs."
        )
    elif exp_total < 2.05 and p_draw >= 0.30:
        script = "CAGE_GRIND"
        rationale = (
            f"Low projected tempo ({exp_total} Est. xG) and {p_draw:.0%} draw likelihood; high 0-0 / 1-0 risk."
        )
    elif (lam_h - lam_a) >= 0.70 and rank_gap >= 5 and p_1x >= 0.78:
        script = "HOME_SIEGE"
        rationale = (
            f"Home territorial control ({lam_h} vs {lam_a} Est. xG, +{rank_gap} rank edge); "
            f"1X holds {p_1x:.0%} probability."
        )
        if (p_home >= 0.68 and (lam_h - lam_a) >= 1.00 and can_step_to_2up) or (
            p_1x >= 0.89 and p_home >= 0.68 and can_step_to_2up
        ):
            rec_market, rec_outcome, rec_prob = "1X2 - 2UP", "Home", p_home
        else:
            rec_market, rec_outcome, rec_prob = "Double Chance", "Home or Draw", p_1x
            if p_home >= 0.68 and (lam_h - lam_a) >= 1.00 and not can_step_to_2up and not is_youth_reserve:
                rationale += " [Uncertainty/Context Guard — capped at DC]"
    elif (lam_a - lam_h) >= 0.65 and (-rank_gap) >= 6 and p_x2 >= 0.76:
        script = "AWAY_CONTROL"
        rationale = (
            f"Away tactical superiority ({lam_a} vs {lam_h} Est. xG, +{-rank_gap} rank edge); "
            f"X2 holds {p_x2:.0%} probability."
        )
        if p_away >= 0.68 and (lam_a - lam_h) >= 1.05 and can_step_to_2up:
            rec_market, rec_outcome, rec_prob = "1X2 - 2UP", "Away", p_away
        else:
            rec_market, rec_outcome, rec_prob = "Double Chance", "Draw or Away", p_x2
            if p_away >= 0.68 and (lam_a - lam_h) >= 1.05 and not can_step_to_2up and not is_youth_reserve:
                rationale += " [Uncertainty/Context Guard — capped at DC]"
    elif lam_h >= 1.15 and lam_a >= 1.10 and p_o15 >= 0.76:
        script = "OPEN_EXCHANGE"
        if p_o15 >= 0.87 and p_o25 >= 0.68 and not ctx.weather_or_pitch_risk:
            rationale = (
                f"High-tempo shoot-out ({lam_h} + {lam_a} = {exp_total} Est. xG); "
                f"Over 1.5 is juiced ({p_o15:.0%}), stepping up to Over 2.5 ({p_o25:.0%})."
            )
            rec_market, rec_outcome, rec_spec, rec_prob = "Over/Under", "Over 2.5", "total=2.5", p_o25
        else:
            rationale = (
                f"Two-way attacking tempo ({lam_h} + {lam_a} = {exp_total} Est. xG); "
                f"Over 1.5 projects at {p_o15:.0%}."
            )
            rec_market, rec_outcome, rec_spec, rec_prob = "Over/Under", "Over 1.5", "total=1.5", p_o15
    elif p_o15 >= 0.78 and exp_total >= 2.45:
        script = "OPEN_EXCHANGE"
        if p_o15 >= 0.87 and p_o25 >= 0.68 and not ctx.weather_or_pitch_risk:
            rationale = (
                f"Asymmetric high goal volume ({exp_total} Est. xG); "
                f"Over 1.5 is juiced ({p_o15:.0%}), stepping up to Over 2.5 ({p_o25:.0%})."
            )
            rec_market, rec_outcome, rec_spec, rec_prob = "Over/Under", "Over 2.5", "total=2.5", p_o25
        else:
            rationale = f"Asymmetric high goal volume ({exp_total} Est. xG); Over 1.5 projects at {p_o15:.0%}."
            rec_market, rec_outcome, rec_spec, rec_prob = "Over/Under", "Over 1.5", "total=1.5", p_o15
    else:
        script = "CAGE_GRIND"
        rationale = (
            f"Balanced matchup ({lam_h} vs {lam_a} Est. xG) with no dominant edge across 1X2, DC, or O1.5."
        )

    if is_youth_reserve:
        rationale += " [Youth/Reserve Volatility — capped at DC/O1.5]"
    if avail_notes:
        rationale += f" [Availability: {', '.join(avail_notes)}]"
    if ctx.evidence_notes:
        rationale += f" [Notes: {'; '.join(ctx.evidence_notes[:2])}]"

    confidence = round(min(99.0, max(0.0, (rec_prob - 0.50) * 200.0)), 1) if rec_market else 0.0

    return MatchFlowAnalysis(
        fixture_id=fixture.fixture_id,
        match_label=f"{fixture.home.name} vs {fixture.away.name}",
        lambda_home=lam_h,
        lambda_away=lam_a,
        expected_total_goals=exp_total,
        script=script,
        script_rationale=rationale,
        prob_home=round(p_home, 4),
        prob_draw=round(p_draw, 4),
        prob_away=round(p_away, 4),
        prob_1x=round(p_1x, 4),
        prob_x2=round(p_x2, 4),
        prob_12=round(p_12, 4),
        prob_over_15=round(p_o15, 4),
        prob_over_25=round(p_o25, 4),
        prob_btts=round(p_btts, 4),
        recommended_market=rec_market,
        recommended_outcome=rec_outcome,
        recommended_specifier=rec_spec,
        recommended_prob=round(rec_prob, 4),
        confidence_score=confidence,
        uncertainty_score=uncertainty_score,
        uncertainty_reasons=uncertainty_reasons,
        top_scorelines=top_scores_str,
    )


def propose_frontier_selection(fixture: Fixture) -> Optional[Selection]:
    """Builds a Selection only if MatchFlowAnalysis identifies a high-confidence game script."""
    flow = analyze_match_flow(fixture)
    if not flow.recommended_market or not flow.recommended_outcome:
        return None
    if flow.recommended_prob < 0.72:
        return None

    return Selection.model_validate(
        {
            "fixture": fixture,
            "market": flow.recommended_market,
            "outcome": flow.recommended_outcome,
            "specifier": flow.recommended_specifier,
        }
    )


def _resolve_selection_odds(sel: Selection) -> Optional[Decimal]:
    """Reads top-level Selection.odds with fallback to market_ctx.current_odds."""
    if sel.odds is not None:
        return sel.odds
    if sel.market_ctx is not None and sel.market_ctx.current_odds is not None:
        return sel.market_ctx.current_odds
    return None


def _selection_model_prob(flow: MatchFlowAnalysis, sel: Selection) -> float:
    mkt = sel.market.strip().lower()
    out = sel.outcome.strip().lower()
    if "1x2" in mkt:
        if out in {"home", "1"}:
            return flow.prob_home
        if out in {"away", "2"}:
            return flow.prob_away
        if out in {"draw", "x"}:
            return flow.prob_draw
    if "double chance" in mkt or mkt == "dc":
        if out in {"home or draw", "1x"}:
            return flow.prob_1x
        if out in {"draw or away", "x2"}:
            return flow.prob_x2
        if out in {"home or away", "12"}:
            return flow.prob_12
    if "over/under" in mkt:
        if "1.5" in out or "1.5" in (sel.specifier or ""):
            return flow.prob_over_15
        if "2.5" in out or "2.5" in (sel.specifier or ""):
            return flow.prob_over_25
    if "btts" in mkt:
        return flow.prob_btts
    return flow.recommended_prob


def evaluate_uncertainty_adjusted_blend(
    flow: MatchFlowAnalysis,
    sel: Selection,
    leg_odds: Optional[Decimal] = None,
) -> dict[str, Any]:
    """
    Computes market-fair probability, canonical disagreement alarm (>=10%),
    and an uncertainty-shrunk Bayesian blend for slip ranking.
    """
    p_model = max(0.0, min(1.0, float(_selection_model_prob(flow, sel))))
    odds_dec = leg_odds if leg_odds is not None else _resolve_selection_odds(sel)
    odds_f = float(odds_dec) if odds_dec is not None and float(odds_dec) > 1.0 else None
    raw_ev = (p_model * odds_f - 1.0) if odds_f is not None else None

    p_mkt_fair, mkt_method = market_fair_prob_from_context(
        sel.market_ctx, sel.market, sel.outcome, fallback_odds=odds_dec
    )
    h_st = sel.fixture.home.lineup_status
    a_st = sel.fixture.away.lineup_status
    both_conf = h_st == "CONFIRMED" and a_st == "CONFIRMED"
    both_pred_or_conf = h_st in ("PREDICTED", "CONFIRMED") and a_st in ("PREDICTED", "CONFIRMED")

    dis = evaluate_market_disagreement(
        p_model, p_mkt_fair, odds_f, lineup_confirmed=both_conf
    )

    if p_mkt_fair is None:
        blended_prob = p_model
        eff_weight = 1.0
    else:
        base_w = 0.35 if both_conf else (0.25 if both_pred_or_conf else 0.20)
        eff_weight = max(0.10, base_w * (1.0 - 0.50 * flow.uncertainty_score))
        blended_prob = eff_weight * p_model + (1.0 - eff_weight) * p_mkt_fair

    blended_ev = (blended_prob * odds_f - 1.0) if odds_f is not None else None
    return {
        "p_model": p_model,
        "raw_ev": raw_ev,
        "p_mkt_fair": p_mkt_fair,
        "mkt_method": mkt_method,
        "gap": dis["gap"],
        "alarm": bool(dis["alarm"]),
        "alarm_label": str(dis["alarm_label"]),
        "model_weight": round(eff_weight, 3),
        "blended_prob": round(blended_prob, 4),
        "blended_ev": round(blended_ev, 4) if blended_ev is not None else None,
    }


def build_5x_verdict_slip(
    approved_legs: list[AuditedLeg],
    target_odds: Decimal = Decimal("5.00"),
    min_acceptable_odds: Decimal = Decimal("4.50"),
    max_acceptable_odds: Decimal = Decimal("6.50"),
    min_leg_prob: float = 0.68,
    min_leg_ev: float = 0.02,
    max_legs: int = 5,
    block_disagreement_alarms: bool = False,
    max_rotation_risk: float = 0.65,
    min_blended_ev: Optional[float] = None,
    rank_by: Literal["blended_ev", "raw_ev"] = "blended_ev",
) -> DailySlateVerdict:
    """
    Constructs a disciplined ~5.0x slip from +EV, uncorrelated legs.
    Ranks non-alarm legs first by uncertainty-adjusted blended EV to reduce winner's curse.
    Returns possible_today=False ('NOT POSSIBLE TODAY') if the slate cannot support >= 4.50x safely.
    """
    analyses: dict[str, MatchFlowAnalysis] = {}
    excluded_reasons: dict[str, str] = {}
    # (not_alarm, rank_metric, -uncertainty, p_model, leg_odds, leg)
    scored_candidates: list[tuple[bool, float, float, float, Decimal, AuditedLeg]] = []

    for leg in approved_legs:
        sel = leg.report.selection
        fx = sel.fixture
        fid = fx.fixture_id
        match_lbl = f"{fx.home.name} vs {fx.away.name}"
        leg_odds = _resolve_selection_odds(sel)
        if leg_odds is None or leg_odds <= Decimal("1.12"):
            excluded_reasons[fid] = f"{match_lbl}: odds missing or <= 1.12"
            continue

        flow = analyze_match_flow(fx)
        analyses[fid] = flow
        blend = evaluate_uncertainty_adjusted_blend(flow, sel, leg_odds=leg_odds)

        p_model = float(blend["p_model"])
        ev = float(blend["raw_ev"]) if blend["raw_ev"] is not None else -1.0
        blended_ev = float(blend["blended_ev"]) if blend["blended_ev"] is not None else ev
        is_alarm = bool(blend["alarm"])

        if fx.context.mutual_draw_benefit:
            excluded_reasons[fid] = f"{match_lbl}: MUTUAL_DRAW_BENEFIT"
            continue

        max_rot = max(fx.context.home.rotation_risk, fx.context.away.rotation_risk)
        rot_unconfirmed = (
            (fx.context.home.rotation_risk >= max_rotation_risk and fx.home.lineup_status != "CONFIRMED")
            or (fx.context.away.rotation_risk >= max_rotation_risk and fx.away.lineup_status != "CONFIRMED")
        )
        if rot_unconfirmed:
            excluded_reasons[fid] = (
                f"{match_lbl}: HIGH_ROTATION_RISK ({int(max_rot * 100)}%, unconfirmed XI)"
            )
            continue

        if p_model < min_leg_prob or ev < min_leg_ev:
            excluded_reasons[fid] = (
                f"{match_lbl}: prob {p_model:.0%} / raw EV {ev:+.1%} below floor"
            )
            continue

        if block_disagreement_alarms and is_alarm:
            excluded_reasons[fid] = f"{match_lbl}: {blend['alarm_label']}"
            continue

        if min_blended_ev is not None and blended_ev < min_blended_ev:
            excluded_reasons[fid] = (
                f"{match_lbl}: blended EV {blended_ev:+.1%} < {min_blended_ev:+.1%}"
            )
            continue

        rank_metric = ev if rank_by == "raw_ev" else blended_ev
        scored_candidates.append(
            (not is_alarm, rank_metric, -flow.uncertainty_score, p_model, leg_odds, leg)
        )

    if not scored_candidates:
        held_by_guard = any(
            any(tag in msg for tag in ("MISSING_INFO_ALARM", "HIGH_ROTATION_RISK", "MUTUAL_DRAW", "blended EV"))
            for msg in excluded_reasons.values()
        )
        headline = (
            "NOT POSSIBLE TODAY — Zero Safe Unflagged +EV Legs"
            if held_by_guard
            else "NOT POSSIBLE TODAY — Zero +EV High-Probability Legs"
        )
        reason = (
            f"Inspected {len(approved_legs)} rule-approved leg(s); {len(excluded_reasons)} held back "
            "by probability, EV, disagreement-alarm, or context/rotation guards."
            if held_by_guard
            else (
                f"Inspected {len(approved_legs)} rule-approved leg(s), but none cleared both "
                f">= {min_leg_prob:.0%} Dixon-Coles win probability and >= +{min_leg_ev:.0%} edge "
                "against live Football.com odds."
            )
        )
        return DailySlateVerdict(
            possible_today=False,
            headline=headline,
            reason=reason,
            analyses=analyses,
            excluded_reasons=excluded_reasons,
        )

    scored_candidates.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)

    chosen: list[AuditedLeg] = []
    used_leagues: set[str] = set()
    kickoff_buckets: dict[int, int] = {}
    running_odds = Decimal("1.00")
    running_prob = 1.0

    for _, _, _, p_model, leg_odds, leg in scored_candidates:
        sel = leg.report.selection
        fid = sel.fixture.fixture_id
        match_lbl = f"{sel.fixture.home.name} vs {sel.fixture.away.name}"
        if len(chosen) >= max_legs:
            excluded_reasons[fid] = f"{match_lbl}: max legs ({max_legs}) reached"
            continue

        if sel.fixture.league in used_leagues:
            excluded_reasons[fid] = f"{match_lbl}: duplicate league ({sel.fixture.league})"
            continue
        hour_bucket = sel.fixture.kickoff.hour
        if kickoff_buckets.get(hour_bucket, 0) >= 2:
            excluded_reasons[fid] = f"{match_lbl}: kickoff wave cap ({hour_bucket:02d}:00)"
            continue

        candidate_odds = (running_odds * leg_odds).quantize(Decimal("0.01"))
        if candidate_odds > max_acceptable_odds and running_odds >= min_acceptable_odds:
            excluded_reasons[fid] = f"{match_lbl}: exceeds max slip odds ({max_acceptable_odds}x)"
            continue

        chosen.append(leg)
        used_leagues.add(sel.fixture.league)
        kickoff_buckets[hour_bucket] = kickoff_buckets.get(hour_bucket, 0) + 1
        running_odds = candidate_odds
        running_prob *= p_model

        if running_odds >= target_odds and len(chosen) >= 3:
            break

    if running_odds < min_acceptable_odds:
        return DailySlateVerdict(
            possible_today=False,
            headline=f"NOT POSSIBLE TODAY — Max Safe Odds Only Reached {running_odds}x (Target {target_odds}x)",
            reason=(
                f"Only {len(chosen)} uncorrelated +EV leg(s) survived today's slate, compounding to "
                f"{running_odds}x (below the {min_acceptable_odds}x minimum floor). Refusing to pad "
                "with negative-EV filler."
            ),
            selected_legs=chosen,
            total_odds=running_odds,
            combined_win_prob=round(running_prob, 4),
            expected_value=round((running_prob * float(running_odds)) - 1.0, 4),
            analyses=analyses,
            excluded_reasons=excluded_reasons,
        )

    slip_ev = round((running_prob * float(running_odds)) - 1.0, 4)
    return DailySlateVerdict(
        possible_today=True,
        headline=f"SLIP CLEARED — {len(chosen)} Legs @ {running_odds}x (+{slip_ev:.1%} Slip EV)",
        reason=(
            f"All {len(chosen)} legs passed the 24-Rule Veto Engine, Dixon-Coles Match-Flow filter, "
            f"and +EV threshold with {running_prob:.1%} combined model probability."
        ),
        selected_legs=chosen,
        total_odds=running_odds,
        combined_win_prob=round(running_prob, 4),
        expected_value=slip_ev,
        analyses=analyses,
        excluded_reasons=excluded_reasons,
    )


def classify_low_block_profile(
    possession_pct: Optional[float],
    gf_per_game: Optional[float],
    ga_per_game: Optional[float],
) -> str:
    """
    Classifies a team's tactical profile using possession and scoring/conceding rates:
      - 'PROACTIVE': possession >= 48% and GF/gm >= 1.50
      - 'FAILED_LOW_BLOCK': possession < 43% and GA/gm >= 1.50 (sieve / fade target)
      - 'EFFECTIVE_LOW_BLOCK': possession < 43%, GF/gm < 1.40, and GA/gm < 1.30
      - 'NEUTRAL': everything in between or missing data
    """
    if gf_per_game is None or ga_per_game is None:
        return "NEUTRAL"

    if possession_pct is not None:
        if possession_pct >= 48.0 and gf_per_game >= 1.50:
            return "PROACTIVE"
        if possession_pct < 43.0 and ga_per_game >= 1.50:
            return "FAILED_LOW_BLOCK"
        if possession_pct < 43.0 and gf_per_game < 1.40 and ga_per_game < 1.30:
            return "EFFECTIVE_LOW_BLOCK"
        return "NEUTRAL"

    # Fallback when possession % is unavailable (pure GF/GA proxy)
    if gf_per_game >= 1.50 and ga_per_game <= 1.35:
        return "PROACTIVE"
    if gf_per_game < 1.10 and ga_per_game >= 1.50:
        return "FAILED_LOW_BLOCK"
    if gf_per_game < 1.40 and ga_per_game < 1.30:
        return "EFFECTIVE_LOW_BLOCK"
    return "NEUTRAL"


def evaluate_tactical_matchup(
    home_profile: str,
    away_profile: str,
    away_ga_per_game: Optional[float] = None,
    away_gf_per_game: Optional[float] = None,
    home_ga_per_game: Optional[float] = None,
    home_gf_per_game: Optional[float] = None,
) -> dict[str, Any]:
    """Maps all (home_profile, away_profile) matchups to scripts, allowed markets, and fades."""
    h_gf = home_gf_per_game or 0.0
    h_ga = home_ga_per_game or 0.0
    a_gf = away_gf_per_game or 0.0
    a_ga = away_ga_per_game or 0.0

    # --- 1. HOME PROACTIVE ---
    if home_profile == "PROACTIVE":
        if away_profile == "FAILED_LOW_BLOCK":
            return {
                "script": "HOME_SIEGE",
                "allowed_markets": ["HOME_WIN", "1X", "HOME_1UP", "OVER_1_5"],
                "avoid_markets": ["BTTS_YES", "OVER_2_5"] if a_gf < 0.9 else [],
                "note": "Proactive home side vs failed low-block visitor.",
            }
        if away_profile == "NEUTRAL":
            if a_ga >= 1.50:
                return {
                    "script": "HOME_PRESSURE_VS_LEAKY_MIDBLOCK",
                    "allowed_markets": ["HOME_WIN", "1X", "OVER_1_5"],
                    "avoid_markets": ["BTTS_YES"] if a_gf < 0.9 else [],
                    "note": "Proactive home side vs leaky visitor (possession >= 43%).",
                }
            if h_ga >= 1.30 and a_gf >= 1.10:
                return {
                    "script": "OPEN_HOME_LEAN_BTTS",
                    "allowed_markets": ["BTTS_YES", "OVER_2_5", "1X"],
                    "avoid_markets": ["UNDER_2_5"],
                    "note": "Proactive home side concedes chances while visitor carries threat.",
                }
            return {
                "script": "HOME_CONTROL_LEAN",
                "allowed_markets": ["1X", "OVER_1_5"],
                "avoid_markets": ["AWAY_WIN"],
                "note": "Proactive home side holds territorial edge vs structured neutral visitor.",
            }
        if away_profile == "EFFECTIVE_LOW_BLOCK":
            return {
                "script": "STALEMATE_RISK",
                "allowed_markets": ["UNDER_2_5", "1X"],
                "avoid_markets": ["HOME_WIN", "OVER_2_5", "BTTS_YES"],
                "note": "Visitor holds an effective low block; watch for 0-0 / 1-0 grind.",
            }
        if away_profile == "PROACTIVE":
            if h_ga >= 1.10 and a_ga >= 1.10:
                return {
                    "script": "OPEN_SHOOTOUT",
                    "allowed_markets": ["OVER_2_5", "BTTS_YES", "OVER_1_5"],
                    "avoid_markets": ["UNDER_2_5", "DRAW"],
                    "note": "Two proactive, open defenses — high transition volume expected.",
                }
            return {
                "script": "TACTICAL_CHESS_MATCH",
                "allowed_markets": ["BTTS_YES", "OVER_1_5"],
                "avoid_markets": ["UNDER_1_5"],
                "note": "Two proactive sides with relatively tight structures.",
            }

    # --- 2. AWAY PROACTIVE ---
    if away_profile == "PROACTIVE":
        if home_profile == "FAILED_LOW_BLOCK":
            return {
                "script": "AWAY_SIEGE",
                "allowed_markets": ["AWAY_WIN", "X2", "AWAY_1UP", "OVER_1_5"],
                "avoid_markets": ["BTTS_YES", "OVER_2_5"] if h_gf < 0.9 else [],
                "note": "Proactive visitor vs failed low-block home side.",
            }
        if home_profile == "NEUTRAL":
            if h_ga >= 1.50:
                return {
                    "script": "AWAY_PRESSURE_VS_LEAKY_MIDBLOCK",
                    "allowed_markets": ["AWAY_WIN", "X2", "OVER_1_5"],
                    "avoid_markets": ["BTTS_YES"] if h_gf < 0.9 else [],
                    "note": "Proactive visitor vs leaky neutral home side.",
                }
            if a_ga >= 1.30 and h_gf >= 1.10:
                return {
                    "script": "OPEN_AWAY_LEAN_BTTS",
                    "allowed_markets": ["BTTS_YES", "OVER_2_5", "X2"],
                    "avoid_markets": ["UNDER_2_5"],
                    "note": "Proactive visitor concedes chances while home side carries threat.",
                }
            return {
                "script": "AWAY_CONTROL_LEAN",
                "allowed_markets": ["X2", "OVER_1_5"],
                "avoid_markets": ["HOME_WIN"],
                "note": "Proactive visitor controls possession vs structured neutral host.",
            }
        if home_profile == "EFFECTIVE_LOW_BLOCK":
            return {
                "script": "HOME_BUS_STALEMATE_RISK",
                "allowed_markets": ["UNDER_2_5", "X2"],
                "avoid_markets": ["AWAY_WIN", "OVER_2_5", "BTTS_YES"],
                "note": "Host holds an effective low block; watch for tight low-scoring match.",
            }

    # --- 3. LOW-BLOCK & LEAKY MATCHUPS ---
    if home_profile == "EFFECTIVE_LOW_BLOCK" and away_profile == "EFFECTIVE_LOW_BLOCK":
        return {
            "script": "DOUBLE_LOW_BLOCK_GRIND",
            "allowed_markets": ["UNDER_2_5", "UNDER_1_5", "BTTS_NO"],
            "avoid_markets": ["OVER_2_5", "BTTS_YES"],
            "note": "Both sides defend deep effectively — strong under/cage-match profile.",
        }

    if home_profile == "FAILED_LOW_BLOCK" and away_profile == "FAILED_LOW_BLOCK":
        return {
            "script": "CHAOTIC_LEAKY_DEFENSES",
            "allowed_markets": ["OVER_2_5", "BTTS_YES", "OVER_1_5"],
            "avoid_markets": ["UNDER_2_5", "BTTS_NO"],
            "note": "Both deep blocks leak heavily — high variance, goals favored.",
        }

    if home_profile == "EFFECTIVE_LOW_BLOCK" and h_ga < 1.10:
        return {
            "script": "HOME_CONTAINMENT_EDGE",
            "allowed_markets": ["UNDER_2_5", "1X"],
            "avoid_markets": ["OVER_2_5", "AWAY_WIN"],
            "note": "Host controls space well defensively against non-proactive visitor.",
        }

    if away_profile == "EFFECTIVE_LOW_BLOCK" and a_ga < 1.10:
        return {
            "script": "AWAY_CONTAINMENT_EDGE",
            "allowed_markets": ["UNDER_2_5", "X2"],
            "avoid_markets": ["OVER_2_5", "HOME_WIN"],
            "note": "Visitor controls space well defensively against non-proactive host.",
        }

    if home_profile == "NEUTRAL" and away_profile == "FAILED_LOW_BLOCK" and a_ga >= 1.50:
        return {
            "script": "HOME_TRANSITION_EDGE",
            "allowed_markets": ["1X", "OVER_1_5"],
            "avoid_markets": ["AWAY_WIN"],
            "note": "Balanced host facing a leaky failed low-block visitor.",
        }

    if home_profile == "FAILED_LOW_BLOCK" and away_profile == "NEUTRAL" and h_ga >= 1.50:
        return {
            "script": "AWAY_TRANSITION_EDGE",
            "allowed_markets": ["X2", "OVER_1_5"],
            "avoid_markets": ["HOME_WIN"],
            "note": "Balanced visitor facing a leaky failed low-block host.",
        }

    if home_profile == "NEUTRAL" and away_profile == "NEUTRAL" and h_ga >= 1.40 and a_ga >= 1.40:
        return {
            "script": "NEUTRAL_OPEN_GAME",
            "allowed_markets": ["OVER_1_5", "BTTS_YES"],
            "avoid_markets": ["UNDER_1_5"],
            "note": "Two neutral sides both conceding 1.4+ per game.",
        }

    return {
        "script": "NO_EDGE",
        "allowed_markets": [],
        "avoid_markets": [],
        "note": "No strong tactical mismatch detected.",
    }


def _safe_div(num: float, den: float) -> float:
    return round(num / den, 2) if den > 0 else 0.0


def evaluate_rich_forebet_signals(rich: dict[str, Any]) -> dict[str, Any]:
    """Full venue-split, HT1/HT2, goals-timing, and market-edge analysis from parse_forebet_rich_html()."""
    h_ft = rich.get("home", {}).get("ft", {})
    a_ft = rich.get("away", {}).get("ft", {})
    h_ht1 = rich.get("home", {}).get("ht1", {})
    a_ht1 = rich.get("away", {}).get("ht1", {})
    h_ht2 = rich.get("home", {}).get("ht2", {})
    a_ht2 = rich.get("away", {}).get("ht2", {})

    if not h_ft or not a_ft:
        return {"flags": [], "suggested_markets": [], "warnings": [], "comparison": [], "markets": []}

    h_pl = max(1, h_ft["pl"][1])
    a_pl = max(1, a_ft["pl"][2])

    h_gf_pg, h_ga_pg = _safe_div(h_ft["scr"][1], h_pl), _safe_div(h_ft["cnd"][1], h_pl)
    a_gf_pg, a_ga_pg = _safe_div(a_ft["scr"][2], a_pl), _safe_div(a_ft["cnd"][2], a_pl)
    h_da_pg = _safe_div(h_ft["dan_attacks"][1], h_pl)
    a_da_pg = _safe_div(a_ft["dan_attacks"][2], a_pl)
    h_sh_pg = _safe_div(h_ft["shots_total"][1], h_pl)
    a_sh_pg = _safe_div(a_ft["shots_total"][2], a_pl)
    h_sot_pg = _safe_div(h_ft["shots_on_target"][1], h_pl)
    a_sot_pg = _safe_div(a_ft["shots_on_target"][2], a_pl)
    h_crn_pg = _safe_div(h_ft["total_corners"][1], h_pl)
    a_crn_pg = _safe_div(a_ft["total_corners"][2], a_pl)
    h_yc_pg = _safe_div(h_ft["yellowcards"][1], h_pl)
    a_yc_pg = _safe_div(a_ft["yellowcards"][2], a_pl)

    h_u25_pct = round((h_ft["un2.5"][1] / h_pl) * 100)
    a_u25_pct = round((a_ft["un2.5"][2] / a_pl) * 100)
    h_btts_pct = round((h_ft["bts"][1] / h_pl) * 100)
    a_btts_pct = round((a_ft["bts"][2] / a_pl) * 100)

    comparison = [
        {"Metric": "Sample (Venue)", "Home (at H)": f"{h_pl} games", "Away (at A)": f"{a_pl} games"},
        {"Metric": "GF / GA per game", "Home (at H)": f"{h_gf_pg} / {h_ga_pg}", "Away (at A)": f"{a_gf_pg} / {a_ga_pg}"},
        {"Metric": "HT1 GF / GA", "Home (at H)": f"{h_ht1['scr'][1]} / {h_ht1['cnd'][1]}", "Away (at A)": f"{a_ht1['scr'][2]} / {a_ht1['cnd'][2]}"},
        {"Metric": "HT2 GF / GA", "Home (at H)": f"{h_ht2['scr'][1]} / {h_ht2['cnd'][1]}", "Away (at A)": f"{a_ht2['scr'][2]} / {a_ht2['cnd'][2]}"},
        {"Metric": "Possession", "Home (at H)": f"{h_ft['ball_poss'][1]}%", "Away (at A)": f"{a_ft['ball_poss'][2]}%"},
        {"Metric": "Dangerous Attacks / gm", "Home (at H)": f"{h_da_pg}", "Away (at A)": f"{a_da_pg}"},
        {"Metric": "Shots / SOT per game", "Home (at H)": f"{h_sh_pg} / {h_sot_pg}", "Away (at A)": f"{a_sh_pg} / {a_sot_pg}"},
        {"Metric": "Clean Sheets / Scored In", "Home (at H)": f"{h_ft['ch'][1]}/{h_pl} | {h_ft['sn'][1]}/{h_pl}", "Away (at A)": f"{a_ft['ch'][2]}/{a_pl} | {a_ft['sn'][2]}/{a_pl}"},
        {"Metric": "Under 2.5 / BTTS Yes", "Home (at H)": f"{h_u25_pct}% / {h_btts_pct}%", "Away (at A)": f"{a_u25_pct}% / {a_btts_pct}%"},
        {"Metric": "1st Goal Min (For / Ag)", "Home (at H)": f"{h_ft['1st_goal_scr_min'][1]}' / {h_ft['1st_goal_cnd_min'][1]}'", "Away (at A)": f"{a_ft['1st_goal_scr_min'][2]}' / {a_ft['1st_goal_cnd_min'][2]}'"},
        {"Metric": "Corners / Yellows pg", "Home (at H)": f"{h_crn_pg} / {h_yc_pg}", "Away (at A)": f"{a_crn_pg} / {a_yc_pg}"},
    ]

    flags: list[str] = []
    suggested: list[str] = []
    warnings: list[str] = []

    if a_da_pg - h_da_pg >= 12.0:
        flags.append(f"AWAY_TERRITORIAL_EDGE ({a_da_pg} vs {h_da_pg} dan. att/gm)")
        suggested.extend(["AWAY_WIN", "X2"])
    elif h_da_pg - a_da_pg >= 12.0:
        flags.append(f"HOME_TERRITORIAL_EDGE ({h_da_pg} vs {a_da_pg} dan. att/gm)")
        suggested.extend(["HOME_WIN", "1X"])

    if h_ht2["cnd"][1] >= 2 * max(1, h_ht1["cnd"][1]):
        flags.append(f"HOME_2H_COLLAPSE (HT1 GA={h_ht1['cnd'][1]} → HT2 GA={h_ht2['cnd'][1]})")
        suggested.append("2H_AWAY_GOAL")
    if a_ht2["cnd"][2] >= 2 * max(1, a_ht1["cnd"][2]):
        flags.append(f"AWAY_2H_COLLAPSE (HT1 GA={a_ht1['cnd'][2]} → HT2 GA={a_ht2['cnd'][2]})")
        suggested.append("2H_HOME_GOAL")

    if (h_ht1["cnd"][1] + a_ht1["cnd"][2]) <= 4:
        flags.append("LOW_EVENT_HT1")
        suggested.append("HT_UNDER_1_5")

    if h_u25_pct >= 65 and a_u25_pct >= 50:
        flags.append(f"UNDER_LEAN ({h_u25_pct}% H / {a_u25_pct}% A)")
        suggested.append("UNDER_2_5")

    if h_yc_pg + a_yc_pg >= 4.0:
        warnings.append(f"High card tempo ({h_yc_pg + a_yc_pg:.1f} yellows/gm combined)")

    # Build Forebet market edge table
    mkts = rich.get("markets", {})
    market_rows: list[dict[str, Any]] = []

    def _add_mkt(name: str, labels: list[str], probs: list[str], odds: list[str]) -> None:
        num_probs = [float(p) for p in probs if p.replace(".", "", 1).isdigit()]
        num_odds = [float(o) for o in odds if o.replace(".", "", 1).isdigit()]
        for i, lbl in enumerate(labels):
            p = num_probs[i] / 100.0 if i < len(num_probs) else None
            o = num_odds[i] if i < len(num_odds) else None
            edge = round((p - 1.0 / o) * 100, 1) if (p is not None and o and o > 1.0) else None
            market_rows.append({
                "Market": name,
                "Pick": lbl,
                "Forebet %": f"{p * 100:.0f}%" if p is not None else "—",
                "Odds": f"{o:.2f}" if o is not None else "—",
                "Raw Edge": f"{edge:+.1f}%" if edge is not None else "—",
            })

    if "m1x2" in mkts:
        _add_mkt("1X2", ["1 (Home)", "X (Draw)", "2 (Away)"], mkts["m1x2"].get("probs", []), mkts["m1x2"].get("odds", []))
    if "uo" in mkts:
        _add_mkt("O/U 2.5", ["Under 2.5", "Over 2.5"], mkts["uo"].get("probs", []), mkts["uo"].get("odds", []))
    if "bts" in mkts:
        _add_mkt("BTTS", ["BTTS No", "BTTS Yes"], mkts["bts"].get("probs", []), mkts["bts"].get("odds", []))

    return {
        "flags": flags,
        "suggested_markets": list(dict.fromkeys(suggested)),
        "warnings": warnings,
        "comparison": comparison,
        "markets": market_rows,
    }


def build_analyst_brief(
    rich: dict[str, Any],
    h_prof: str,
    a_prof: str,
    verdict: dict[str, Any],
    sig: dict[str, Any],
) -> dict[str, Any]:
    """
    Produces a structured, opinionated scouting report in plain English
    from Forebet's venue-split payload—so the user never has to interpret
    raw numbers manually.
    """
    h_ft = rich.get("home", {}).get("ft", {})
    a_ft = rich.get("away", {}).get("ft", {})
    h_ht1 = rich.get("home", {}).get("ht1", {})
    a_ht1 = rich.get("away", {}).get("ht1", {})
    h_ht2 = rich.get("home", {}).get("ht2", {})
    a_ht2 = rich.get("away", {}).get("ht2", {})

    if not h_ft or not a_ft:
        return {
            "headline": "PASS — Insufficient venue-split data in uploaded HTML.",
            "confidence": "LOW",
            "action": "SKIP",
            "best_angle": "None",
            "tactical_story": ["Could not extract full get_ovd() venue splits."],
            "red_flags": ["Incomplete HTML payload."],
            "avoid": [],
        }

    h_pl = max(1, h_ft["pl"][1])
    a_pl = max(1, a_ft["pl"][2])

    h_gf, h_ga = h_ft["scr"][1] / h_pl, h_ft["cnd"][1] / h_pl
    a_gf, a_ga = a_ft["scr"][2] / a_pl, a_ft["cnd"][2] / a_pl
    h_da = h_ft["dan_attacks"][1] / h_pl
    a_da = a_ft["dan_attacks"][2] / a_pl
    h_u25 = (h_ft["un2.5"][1] / h_pl) * 100
    a_u25 = (a_ft["un2.5"][2] / a_pl) * 100
    h_sn = (h_ft["sn"][1] / h_pl) * 100
    a_sn = (a_ft["sn"][2] / a_pl) * 100

    story: list[str] = []
    red_flags: list[str] = []
    avoid: list[str] = list(verdict.get("avoid_markets") or [])

    # 1. Territorial & attacking profile
    da_diff = a_da - h_da
    if da_diff >= 12:
        story.append(
            f"Away side dictates the dangerous zones ({a_da:.1f} vs {h_da:.1f} dangerous attacks/gm at these venues)."
        )
    elif da_diff <= -12:
        story.append(
            f"Home side carries the territorial threat ({h_da:.1f} vs {a_da:.1f} dangerous attacks/gm at these venues)."
        )
    else:
        story.append(
            f"Even territorial battle ({h_da:.1f} H vs {a_da:.1f} A dangerous attacks/gm) — fine margins likely."
        )

    # 2. Half-by-half game script
    if h_ht2 and h_ht2["cnd"][1] >= 2 * max(1, h_ht1["cnd"][1]):
        story.append(
            f"Home side fades badly after the break (concedes {h_ht1['cnd'][1]} in 1H vs {h_ht2['cnd'][1]} in 2H at home). "
            f"Expect a tighter first half and a late opening."
        )
    if a_ht2 and a_ht2["cnd"][2] >= 2 * max(1, a_ht1["cnd"][2]):
        story.append(
            f"Away side leaks after halftime on the road ({a_ht1['cnd'][2]} 1H GA → {a_ht2['cnd'][2]} 2H GA)."
        )

    # 3. Goal environment
    if h_u25 >= 65 and a_u25 >= 50:
        story.append(
            f"Low-scoring profile: Under 2.5 hits in {h_u25:.0f}% of home games and {a_u25:.0f}% of away games."
        )
    if h_sn <= 55:
        story.append(f"Home attack blanks regularly here (scored in only {h_sn:.0f}% of home fixtures).")
    if a_sn <= 55:
        story.append(f"Away attack struggles to score on the road (scored in only {a_sn:.0f}% of away fixtures).")

    # 4. Pull best positive-edge market from Forebet table
    best_mkt = None
    best_edge = -999.0
    for row in sig.get("markets", []):
        edge_str = str(row.get("Raw Edge", "—")).replace("%", "").replace("+", "").strip()
        try:
            edge_val = float(edge_str)
            if edge_val > best_edge:
                best_edge = edge_val
                best_mkt = row
        except ValueError:
            continue

    # 5. Red flags
    if h_pl < 5 or a_pl < 5:
        red_flags.append(f"Thin venue sample (Home n={h_pl}, Away n={a_pl}) — treat splits with caution.")
    for w in sig.get("warnings", []):
        red_flags.append(w)

    # 6. Final Action & Confidence
    flags_str = " ".join(sig.get("flags", []))
    score = 0
    if "TERRITORIAL_EDGE" in flags_str:
        score += 1
    if "2H_COLLAPSE" in flags_str:
        score += 1
    if "UNDER_LEAN" in flags_str:
        score += 1
    if best_mkt and best_edge >= 5.0:
        score += 2
    elif best_mkt and best_edge >= 0.0:
        score += 1
    if h_pl < 5 or a_pl < 5:
        score -= 2

    if score >= 3 and best_mkt and best_edge > 0:
        action = "PLAY"
        confidence = "HIGH" if score >= 4 else "MEDIUM"
        best_angle = f"{best_mkt['Market']} — {best_mkt['Pick']} ({best_mkt['Forebet %']} @ {best_mkt['Odds']}, Edge {best_mkt['Raw Edge']})"
    elif score >= 2 and best_mkt:
        action = "LEAN"
        confidence = "MEDIUM"
        best_angle = f"{best_mkt['Market']} — {best_mkt['Pick']} ({best_mkt['Forebet %']} @ {best_mkt['Odds']}, Edge {best_mkt['Raw Edge']})"
    else:
        action = "PASS"
        confidence = "LOW"
        best_angle = "No standout angle — better options on the board."

    script_label = verdict.get("script", "NO_EDGE")
    if action in ("PLAY", "LEAN") and script_label == "NO_EDGE":
        if "TERRITORIAL_EDGE" in flags_str or "2H_COLLAPSE" in flags_str or "UNDER_LEAN" in flags_str:
            script_label = "RICH_SIGNAL_EDGE"
    headline = f"{action} ({confidence} Confidence) — {script_label}"
    return {
        "headline": headline,
        "confidence": confidence,
        "action": action,
        "best_angle": best_angle,
        "tactical_story": story,
        "red_flags": red_flags,
        "avoid": list(dict.fromkeys(avoid)),
    }


def _poisson_pmf(k: int, lam: float) -> float:
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def _dc_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float = -0.06) -> float:
    """Dixon-Coles low-score correlation adjustment."""
    if x == 0 and y == 0:
        return 1.0 - (lam_h * lam_a * rho)
    if x == 0 and y == 1:
        return 1.0 + (lam_h * rho)
    if x == 1 and y == 0:
        return 1.0 + (lam_a * rho)
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def compute_venue_split_dixon_coles(
    home_gf: float,
    home_ga: float,
    away_gf: float,
    away_ga: float,
    home_games: int = 6,
    away_games: int = 6,
    league_avg_goals: float = 1.35,
    prior_weight: float = 3.0,
    rho: float = -0.06,
    max_goals: int = 7,
) -> dict[str, Any]:
    """
    Computes a venue-split Dixon-Coles scoreline matrix with Bayesian shrinkage
    toward league_avg_goals for small sample sizes.
    """
    # Shrink small venue samples toward league average
    h_gf_s = (home_gf * home_games + league_avg_goals * prior_weight) / (home_games + prior_weight)
    h_ga_s = (home_ga * home_games + league_avg_goals * prior_weight) / (home_games + prior_weight)
    a_gf_s = (away_gf * away_games + league_avg_goals * prior_weight) / (away_games + prior_weight)
    a_ga_s = (away_ga * away_games + league_avg_goals * prior_weight) / (away_games + prior_weight)

    # Expected goals (geometric blend of attack vs opponent defense)
    lam_h = max(0.25, min(4.2, math.sqrt(max(0.05, h_gf_s) * max(0.05, a_ga_s))))
    lam_a = max(0.20, min(3.8, math.sqrt(max(0.05, a_gf_s) * max(0.05, h_ga_s))))

    matrix: list[tuple[str, float]] = []
    p1 = px = p2 = p_over25 = p_btts = 0.0
    total_mass = 0.0

    for x in range(max_goals + 1):
        for y in range(max_goals + 1):
            p = (
                _poisson_pmf(x, lam_h)
                * _poisson_pmf(y, lam_a)
                * max(0.0, _dc_tau(x, y, lam_h, lam_a, rho=rho))
            )
            total_mass += p
            matrix.append((f"{x}-{y}", p))

    if total_mass <= 0:
        return {}

    norm_matrix = [(sc, p / total_mass) for sc, p in matrix]
    for sc, p in norm_matrix:
        hx, ay = map(int, sc.split("-"))
        if hx > ay:
            p1 += p
        elif hx == ay:
            px += p
        else:
            p2 += p
        if hx + ay >= 3:
            p_over25 += p
        if hx >= 1 and ay >= 1:
            p_btts += p

    top_scores = sorted(norm_matrix, key=lambda kv: -kv[1])[:5]

    return {
        "lambda_home": round(lam_h, 2),
        "lambda_away": round(lam_a, 2),
        "total_xg": round(lam_h + lam_a, 2),
        "p_home": round(p1, 4),
        "p_draw": round(px, 4),
        "p_away": round(p2, 4),
        "p_over25": round(p_over25, 4),
        "p_under25": round(1.0 - p_over25, 4),
        "p_btts_yes": round(p_btts, 4),
        "p_btts_no": round(1.0 - p_btts, 4),
        "top_scorelines": [(sc, round(p * 100.0, 1)) for sc, p in top_scores],
    }


def apply_odds_context_correction(
    dc: dict[str, Any],
    live_quotes: list[Any],
    min_games: int = 6,
    disagreement_threshold: float = 0.12,
    h2h: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Market-anchored residual correction with optional H2H Bayesian nudge:
      1. Strips bookmaker vig per market group to get Market Fair %.
      2. Lightly nudges DC fair % with recent H2H (capped at ±8%, weighted by H2H sample).
      3. Adaptively shrinks the H2H-adjusted model % toward Market Fair % based on
         venue sample size and |Model - Market| disagreement gap.
      4. Flags HIDDEN_CONTEXT_RISK when an unexplained gap >= disagreement_threshold.
    """
    if not dc or not live_quotes:
        return {"rows": [], "context_alerts": [], "escalate_context": False}

    # Base model weight by venue sample size
    if min_games >= 8:
        base_w = 0.35
    elif min_games >= 5:
        base_w = 0.25
    else:
        base_w = 0.15

    # Build H2H implied rates if sample >= 3
    h2h_n = int((h2h or {}).get("games") or 0)
    h2h_rates: dict[tuple[str, str], float] = {}
    if h2h and h2h_n >= 3:
        if h2h_n >= 6:
            w_h2h = 0.12
        elif h2h_n >= 4:
            w_h2h = 0.10
        else:
            w_h2h = 0.06

        h2h_rates = {
            ("1X2", "1"): float(h2h.get("home_wins", 0)) / h2h_n,
            ("1X2", "X"): float(h2h.get("draws", 0)) / h2h_n,
            ("1X2", "2"): float(h2h.get("away_wins", 0)) / h2h_n,
            ("OVER/UNDER", "OVER 2.5"): float(h2h.get("over25_pct", 50)) / 100.0,
            ("OVER/UNDER", "UNDER 2.5"): 1.0 - float(h2h.get("over25_pct", 50)) / 100.0,
            ("BTTS", "YES"): float(h2h.get("btts_pct", 50)) / 100.0,
            ("BTTS", "NO"): 1.0 - float(h2h.get("btts_pct", 50)) / 100.0,
        }
    else:
        w_h2h = 0.0

    fair_map = {
        ("1X2", "1"): dc.get("p_home"),
        ("1X2", "X"): dc.get("p_draw"),
        ("1X2", "2"): dc.get("p_away"),
        ("OVER/UNDER", "OVER 2.5"): dc.get("p_over25"),
        ("OVER/UNDER", "UNDER 2.5"): dc.get("p_under25"),
        ("BTTS", "YES"): dc.get("p_btts_yes"),
        ("BTTS", "NO"): dc.get("p_btts_no"),
    }

    # Group raw quotes by canonical market so we can strip vig per market
    grouped: dict[str, list[tuple[str, float, float]]] = {}
    for q in live_quotes:
        mkt_u = str(getattr(q, "market", "")).upper()
        out_u = str(getattr(q, "outcome", "")).upper()
        odds_v = float(getattr(q, "odds", 0.0) or 0.0)
        if odds_v <= 1.01:
            continue

        if "1X2" in mkt_u and out_u in ("1", "X", "2"):
            key = "1X2"
        elif "OVER/UNDER" in mkt_u and out_u in ("OVER 2.5", "UNDER 2.5"):
            key = "OVER/UNDER"
        elif "BTTS" in mkt_u and out_u in ("YES", "NO"):
            key = "BTTS"
        else:
            continue

        grouped.setdefault(key, []).append((out_u, odds_v, 1.0 / odds_v))

    rows: list[dict[str, Any]] = []
    context_alerts: list[str] = []
    escalate = False

    for mkt_key, items in grouped.items():
        expected_n = 3 if mkt_key == "1X2" else 2
        imp_sum = sum(it[2] for it in items)
        has_full_book = len(items) >= expected_n and imp_sum > 0

        for out_u, odds_v, imp_p in items:
            dc_p = fair_map.get((mkt_key, out_u))
            if dc_p is None:
                continue

            dc_f = float(dc_p)

            # Light H2H nudge (capped at ±8% so old meetings can't hijack current form)
            h2h_p = h2h_rates.get((mkt_key, out_u))
            if h2h_p is not None and w_h2h > 0:
                raw_nudge = w_h2h * (h2h_p - dc_f)
                h2h_nudge = max(-0.08, min(0.08, raw_nudge))
                adj_p = max(0.01, min(0.99, dc_f + h2h_nudge))
            else:
                h2h_nudge = 0.0
                adj_p = dc_f

            # Multiplicative de-vig when full book is present; approx 5.5% margin otherwise
            if has_full_book:
                mkt_fair = imp_p / imp_sum
                devig_tag = "exact"
            else:
                mkt_fair = max(0.01, min(0.99, imp_p / 1.055))
                devig_tag = "approx"

            gap = adj_p - mkt_fair
            abs_gap = abs(gap)

            # Check if H2H agrees with or fights the market relative to pure DC
            dc_gap_abs = abs(dc_f - mkt_fair)
            h2h_vs_mkt = ""
            if h2h_nudge != 0.0:
                h2h_vs_mkt = "Aligned" if abs_gap < dc_gap_abs else "Fights Mkt"

            if abs_gap >= disagreement_threshold:
                w = base_w * 0.50
                status = "HIDDEN_CONTEXT_RISK"
                escalate = True
                h2h_note = f" [H2H {h2h_nudge*100:+.1f}%: {h2h_vs_mkt}]" if h2h_vs_mkt else ""
                context_alerts.append(
                    f"{mkt_key} {out_u}: Model {adj_p*100:.1f}% vs Mkt Fair {mkt_fair*100:.1f}% "
                    f"({gap*100:+.1f}% gap){h2h_note} — check rotation/injuries/motivation."
                )
            else:
                w = base_w
                status = "OK"

            blended_p = w * adj_p + (1.0 - w) * mkt_fair
            raw_edge = adj_p - imp_p
            corrected_edge = blended_p - imp_p

            if status == "HIDDEN_CONTEXT_RISK":
                verdict = "HOLD (Check Context)"
            elif corrected_edge >= 0.02 and abs_gap < disagreement_threshold:
                verdict = "REAL_EDGE"
            elif corrected_edge > 0.0:
                verdict = "LEAN_EDGE"
            else:
                verdict = "NO_VALUE"

            rows.append(
                {
                    "Market": mkt_key,
                    "Pick": out_u,
                    "Live Odds": round(odds_v, 2),
                    "Implied %": f"{imp_p*100:.1f}%",
                    "Mkt Fair %": f"{mkt_fair*100:.1f}%{'*' if devig_tag == 'approx' else ''}",
                    "DC %": f"{dc_f*100:.1f}%",
                    "H2H Nudge": f"{h2h_nudge*100:+.1f}%" if h2h_nudge != 0.0 else "—",
                    "Adj %": f"{adj_p*100:.1f}%",
                    "Gap": f"{gap*100:+.1f}%",
                    "Blended %": f"{blended_p*100:.1f}%",
                    "Corr. Edge": f"{corrected_edge*100:+.1f}%",
                    "Verdict": verdict,
                }
            )

    return {
        "rows": rows,
        "context_alerts": context_alerts,
        "escalate_context": escalate,
    }