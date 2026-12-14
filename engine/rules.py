from collections import Counter
from decimal import Decimal

from models.domain import EvaluationReport, RuleResult, Selection, TeamMetrics


def _backed_and_opponent(sel: Selection) -> tuple[TeamMetrics, TeamMetrics]:
    """Returns (backed_team, opponent_team) for result markets."""
    if sel.outcome in ("Home", "Home or Draw"):
        return sel.fixture.home, sel.fixture.away
    return sel.fixture.away, sel.fixture.home


# --- POST-MORTEM CORE RULES (1 - 6) ---

def rule_01_fade_bottom_reversal(sel: Selection) -> RuleResult:
    """Ban Away Double Chance (1.40+) against a bottom-4 home side after a win/clean sheet or coin-flip odds."""
    f = sel.fixture
    is_away_dc = sel.market == "Double Chance" and sel.outcome == "Draw or Away"
    if not is_away_dc or sel.odds is None or sel.odds < Decimal("1.40"):
        return RuleResult(rule_id="RULE_01", passed=True, reason="Not a 1.40+ Away DC fade.")

    home_bottom_4 = f.home.rank >= (f.league_size - 3)
    home_reversed = f.home.last_5[0] == "W" or f.home.last_match_clean_sheet
    if home_bottom_4 and home_reversed:
        return RuleResult(rule_id="RULE_01", passed=False, reason="Bottom-4 home side just won or kept a clean sheet.")

    if sel.market_ctx.home_win_odds and sel.market_ctx.away_win_odds:
        p_home = 1 / float(sel.market_ctx.home_win_odds)
        p_away = 1 / float(sel.market_ctx.away_win_odds)
        if abs(p_away - p_home) < 0.10:
            return RuleResult(rule_id="RULE_01", passed=False, reason="Coin-flip market (<10% implied probability gap).")

    return RuleResult(rule_id="RULE_01", passed=True, reason="No reversal or coin-flip trap.")


def rule_02_both_sides_goal_threat(sel: Selection) -> RuleResult:
    """Over 1.5 requires two-way goal threat or an elite attack (2.2+ xG/gm), without 4+ attacking injuries."""
    if sel.market != "Over/Under" or sel.outcome != "Over 1.5":
        return RuleResult(rule_id="RULE_02", passed=True, reason="Not an Over 1.5 pick.")

    f = sel.fixture
    home_xg_pg = f.home.xg_last_5 / 5
    away_xg_pg = f.away.xg_last_5 / 5
    elite_attack = max(home_xg_pg, away_xg_pg) >= 2.2

    if not elite_attack and (f.home.goals_last_5 <= 2 or f.away.goals_last_5 <= 2):
        return RuleResult(rule_id="RULE_02", passed=False, reason="One-sided attack: one team scored <=2 goals in L5.")
    if max(f.home.attacking_injuries, f.away.attacking_injuries) >= 4:
        return RuleResult(rule_id="RULE_02", passed=False, reason="4+ attacking/midfield injuries degrade Over 1.5.")
    return RuleResult(rule_id="RULE_02", passed=True, reason="Two-way goal threat verified.")


def rule_03_tier2_straight_win_ban(sel: Selection) -> RuleResult:
    """Upgrade Tier 2 (e.g. Championship) 1X2 - 2UP to Double Chance unless massive mismatch (rank gap >= 12)."""
    f = sel.fixture
    if sel.market == "1X2 - 2UP" and f.league_tier == 2:
        backed, opp = _backed_and_opponent(sel)
        if (opp.rank - backed.rank) < 12 or opp.is_pragmatic_low_block:
            return RuleResult(
                rule_id="RULE_03",
                passed=False,
                reason="Tier 2 straight win against low-block or <12 rank gap. Downgrade to Double Chance.",
            )
    return RuleResult(rule_id="RULE_03", passed=True, reason="Tier 2 straight-win check passed.")


def rule_04_bogey_h2h_and_draw_rate(sel: Selection) -> RuleResult:
    """Veto 1X2 - 2UP on >=35% H2H draw rate; veto Double Chance on bogey opponent (2+ wins in L3) or 7+ no-draw streak."""
    f = sel.fixture
    if sel.market == "1X2 - 2UP" and f.h2h_played >= 4 and f.h2h_draw_rate >= 0.35:
        return RuleResult(rule_id="RULE_04", passed=False, reason=f"H2H draw rate {f.h2h_draw_rate:.0%} >= 35%.")
    if sel.market == "Double Chance":
        if f.h2h_underdog_wins_last_3 >= 2:
            return RuleResult(rule_id="RULE_04", passed=False, reason="Bogey H2H: opponent won 2+ of last 3 meetings.")
        if f.h2h_consecutive_no_draws >= 7:
            return RuleResult(rule_id="RULE_04", passed=False, reason="Binary H2H: 0 draws in 7+ straight meetings.")
    return RuleResult(rule_id="RULE_04", passed=True, reason="H2H profile clean.")


def rule_05_lower_tier_odds_floor(sel: Selection) -> RuleResult:
    """No sub-1.25 odds in Tier 3 or Tier 4 leagues (League One / League Two)."""
    if sel.fixture.league_tier >= 3 and sel.odds is not None and sel.odds < Decimal("1.25"):
        return RuleResult(rule_id="RULE_05", passed=False, reason=f"Tier {sel.fixture.league_tier} odds ({sel.odds}) below 1.25 floor.")
    return RuleResult(rule_id="RULE_05", passed=True, reason="Lower-tier floor passed.")


def rule_06_stabilizing_underdog(sel: Selection) -> RuleResult:
    """Veto backing a <1.30 favorite against an underdog with <=1 loss in last 5."""
    if sel.market == "Over/Under" or sel.odds is None or sel.odds >= Decimal("1.30"):
        return RuleResult(rule_id="RULE_06", passed=True, reason="Not a low-odds favorite trap.")
    _, opp = _backed_and_opponent(sel)
    if len(opp.last_5) == 5 and opp.last_5.count("L") <= 1:
        return RuleResult(rule_id="RULE_06", passed=False, reason=f"Stabilizing underdog ({''.join(opp.last_5)}) at {sel.odds}.")
    return RuleResult(rule_id="RULE_06", passed=True, reason="Underdog form poses no trap.")


# --- SCHEDULE, FATIGUE & MOTIVATION (7 - 10) ---

def rule_07_european_hangover(sel: Selection) -> RuleResult:
    """No 1X2 - 2UP if backed team played an away European match within 72h."""
    if sel.market == "1X2 - 2UP" and sel.fixture.scout.favorite_played_away_europe_72h:
        return RuleResult(rule_id="RULE_07", passed=False, reason="European hangover: away UCL/UEL/UECL within 72h.")
    return RuleResult(rule_id="RULE_07", passed=True, reason="No European travel hangover.")


def rule_08_new_manager_bounce(sel: Selection) -> RuleResult:
    """Freeze any match where the underdog appointed a new manager within 14 days."""
    if sel.fixture.scout.underdog_new_manager_14d:
        return RuleResult(rule_id="RULE_08", passed=False, reason="New manager bounce freeze (appointed within 14 days).")
    return RuleResult(rule_id="RULE_08", passed=True, reason="No new manager bounce.")


def rule_09_look_ahead_trap(sel: Selection) -> RuleResult:
    """No 1X2 - 2UP or Over 1.5 if favorite has a knockout/derby within 3 days."""
    if sel.market in ("1X2 - 2UP", "Over/Under") and sel.fixture.scout.favorite_has_big_match_within_3d:
        return RuleResult(rule_id="RULE_09", passed=False, reason="Look-ahead rotation risk: big fixture within 3 days.")
    return RuleResult(rule_id="RULE_09", passed=True, reason="No look-ahead trap.")


def rule_10_local_derby_neutralization(sel: Selection) -> RuleResult:
    """Ban 1X2 - 2UP in fierce local derbies."""
    if sel.market == "1X2 - 2UP" and sel.fixture.scout.is_local_derby:
        return RuleResult(rule_id="RULE_10", passed=False, reason="Local derby: 1X2 banned. Use Double Chance or skip.")
    return RuleResult(rule_id="RULE_10", passed=True, reason="Derby check passed.")


# --- MARKET & LINE MOVEMENT (11 - 13) ---

def rule_11_reverse_line_movement(sel: Selection) -> RuleResult:
    """Cut if odds drifted upward by >=10% from opening price."""
    op, cur = sel.market_ctx.opening_odds, sel.market_ctx.current_odds
    if op and cur and cur >= op * Decimal("1.10"):
        return RuleResult(rule_id="RULE_11", passed=False, reason=f"Reverse line movement: drifted {op} -> {cur}.")
    return RuleResult(rule_id="RULE_11", passed=True, reason="No adverse line drift.")


def rule_12_implied_probability_floor(sel: Selection) -> RuleResult:
    """If backing Away Double Chance, home win odds must not be < 2.60."""
    if sel.market == "Double Chance" and sel.outcome == "Draw or Away":
        hw = sel.market_ctx.home_win_odds
        if hw is not None and hw < Decimal("2.60"):
            return RuleResult(rule_id="RULE_12", passed=False, reason=f"Market respects home side (Home win {hw} < 2.60).")
    return RuleResult(rule_id="RULE_12", passed=True, reason="Market probability aligned.")


def rule_13_sub_115_tax(sel: Selection) -> RuleResult:
    if sel.odds is not None and sel.odds < Decimal("1.15"):
        return RuleResult(
            rule_id="RULE_13",
            passed=False,
            reason=f"Sub-1.15 odds tax ({sel.odds} < 1.15).",
        )
    return RuleResult(rule_id="RULE_13", passed=True, reason="Odds meet 1.15 floor.")
# --- TACTICAL & GAME-STATE MECHANICS (14 - 17) ---


def rule_14_xg_regression_check(sel: Selection) -> RuleResult:
    """Veto backing a team on a 4+ win streak overperforming xG by >= 4.0 goals in L5."""
    if sel.market == "Over/Under":
        return RuleResult(rule_id="RULE_14", passed=True, reason="Goal market exempt from win-streak xG check.")
    backed, _ = _backed_and_opponent(sel)
    if backed.last_5.count("W") >= 4 and (backed.goals_last_5 - backed.xg_last_5) >= 4.0:
        return RuleResult(rule_id="RULE_14", passed=False, reason=f"xG regression risk: {backed.goals_last_5}G from {backed.xg_last_5:.1f} xG.")
    return RuleResult(rule_id="RULE_14", passed=True, reason="No extreme finishing overperformance.")


def rule_15_key_spine_rule(sel: Selection) -> RuleResult:
    """Veto result markets if backed team is missing starting GK, primary CB, or sole #6."""
    if sel.market != "Over/Under":
        backed, _ = _backed_and_opponent(sel)
        if backed.missing_key_spine:
            return RuleResult(rule_id="RULE_15", passed=False, reason=f"{backed.name} missing key defensive spine.")
    return RuleResult(rule_id="RULE_15", passed=True, reason="Key spine intact.")


def rule_16_style_clash(sel: Selection) -> RuleResult:
    """Veto high-possession favorite (65%+) on 1X2 if they dropped points in 2+ of L3 vs low blocks."""
    if sel.market == "1X2 - 2UP":
        backed, opp = _backed_and_opponent(sel)
        if backed.avg_possession_pct >= 65.0 and opp.is_pragmatic_low_block and backed.dropped_pts_vs_low_blocks_last_3 >= 2:
            return RuleResult(rule_id="RULE_16", passed=False, reason="Style clash: possession favorite struggles vs low blocks.")
    return RuleResult(rule_id="RULE_16", passed=True, reason="No tactical style clash.")


def rule_17_weather_and_turf(sel: Selection) -> RuleResult:
    """Veto Over 1.5 and away favorites in severe weather or artificial turf."""
    if sel.fixture.scout.severe_weather_or_turf:
        if sel.market == "Over/Under" or sel.outcome in ("Away", "Draw or Away"):
            return RuleResult(rule_id="RULE_17", passed=False, reason="Severe weather or artificial turf equalizer.")
    return RuleResult(rule_id="RULE_17", passed=True, reason="Pitch/weather conditions acceptable.")


# --- GOAL MARKETS (18 - 20) & ONE-REASON CUT (24) ---

def rule_18_early_lead_lockout(sel: Selection) -> RuleResult:
    """Avoid Over 1.5 when a pragmatic 1-0 home specialist faces a weak away attack."""
    if sel.market == "Over/Under" and sel.outcome == "Over 1.5":
        f = sel.fixture
        if f.home.is_pragmatic_low_block and f.away.goals_last_5 <= 3:
            return RuleResult(rule_id="RULE_18", passed=False, reason="Early-lead lockout risk: pragmatic home vs weak away attack.")
    return RuleResult(rule_id="RULE_18", passed=True, reason="No 1-0 lockout profile.")


def rule_19_shot_and_goal_volume(sel: Selection) -> RuleResult:
    if sel.market != "Over/Under" or "Under" in sel.outcome:
        return RuleResult(rule_id="RULE_19", passed=True, reason="Not an Over goals pick.")

    h, a = sel.fixture.home, sel.fixture.away
    combined_shots = h.avg_shots_last_5 + a.avg_shots_last_5
    combined_sot = h.avg_sot_last_5 + a.avg_sot_last_5

    if combined_shots < 22.0 or combined_sot < 7.5:
        return RuleResult(
            rule_id="RULE_19",
            passed=False,
            reason=f"Low volume: {combined_shots:.1f} shots / {combined_sot:.1f} SOT.",
        )

    # Real finished-match goal tempo check (fixes default shot bypass)
    if h.over_15_rate_last_5 is not None and a.over_15_rate_last_5 is not None:
        avg_o15 = (h.over_15_rate_last_5 + a.over_15_rate_last_5) / 2
        avg_gpg = (
            (h.avg_total_goals_last_5 or 0.0) + (a.avg_total_goals_last_5 or 0.0)
        ) / 2

        min_rate = 0.80 if "2.5" in sel.outcome else 0.70
        min_gpg = 2.8 if "2.5" in sel.outcome else 2.2

        if h.over_15_rate_last_5 < 0.40 or a.over_15_rate_last_5 < 0.40:
            return RuleResult(
                rule_id="RULE_19",
                passed=False,
                reason=(
                    f"Low-scoring anchor: O1.5 rates "
                    f"{h.over_15_rate_last_5:.0%} vs {a.over_15_rate_last_5:.0%}."
                ),
            )

        if avg_o15 < min_rate or avg_gpg < min_gpg:
            return RuleResult(
                rule_id="RULE_19",
                passed=False,
                reason=f"Weak goal tempo: {avg_o15:.0%} O1.5 rate, {avg_gpg:.2f} goals/gm.",
            )

        return RuleResult(
            rule_id="RULE_19",
            passed=True,
            reason=f"Strong goal tempo: {avg_o15:.0%} O1.5 rate, {avg_gpg:.2f} goals/gm.",
        )

    return RuleResult(
        rule_id="RULE_19",
        passed=True,
        reason=f"Shot volume OK ({combined_shots:.1f} shots / {combined_sot:.1f} SOT).",
    )


def rule_20_relegation_six_pointer(sel: Selection) -> RuleResult:
    """Globally veto bottom-4 relegation six-pointers."""
    if sel.fixture.is_relegation_six_pointer:
        return RuleResult(
            rule_id="RULE_20",
            passed=False,
            reason=f"Relegation six-pointer: {sel.fixture.home.rank}th vs {sel.fixture.away.rank}th.",
        )
    return RuleResult(rule_id="RULE_20", passed=True, reason="Not a bottom-4 clash.")


def rule_24_one_reason_cut(sel: Selection) -> RuleResult:
    """If it takes >160 characters to justify a leg, cut it."""
    if len(sel.rationale.strip()) > 160:
        return RuleResult(rule_id="RULE_24", passed=False, reason="Rationale exceeds 160 chars (mental gymnastics veto).")
    return RuleResult(rule_id="RULE_24", passed=True, reason="Concise single-line rationale.")


MATCH_RULES = [
    rule_01_fade_bottom_reversal,
    rule_02_both_sides_goal_threat,
    rule_03_tier2_straight_win_ban,
    rule_04_bogey_h2h_and_draw_rate,
    rule_05_lower_tier_odds_floor,
    rule_06_stabilizing_underdog,
    rule_07_european_hangover,
    rule_08_new_manager_bounce,
    rule_09_look_ahead_trap,
    rule_10_local_derby_neutralization,
    rule_11_reverse_line_movement,
    rule_12_implied_probability_floor,
    rule_13_sub_115_tax,
    rule_14_xg_regression_check,
    rule_15_key_spine_rule,
    rule_16_style_clash,
    rule_17_weather_and_turf,
    rule_18_early_lead_lockout,
    rule_19_shot_and_goal_volume,
    rule_20_relegation_six_pointer,
    rule_24_one_reason_cut,
]


def evaluate_selection(sel: Selection) -> EvaluationReport:
    return EvaluationReport(selection=sel, results=[fn(sel) for fn in MATCH_RULES])


# --- PORTFOLIO RULES (21 - 23) ---

def validate_slip_portfolio(selections: list[Selection]) -> list[RuleResult]:
    results: list[RuleResult] = []
    total = len(selections)

    # Rule 21: Cap 1X2 - 2UP at 20% of slip (for 5+ legs)
    if total >= 5:
        sw = sum(1 for s in selections if s.market == "1X2 - 2UP")
        results.append(RuleResult(rule_id="RULE_21", passed=(sw / total) <= 0.20, reason=f"1X2 share: {sw}/{total} (max 20%)."))

    # Rule 22: Max 5 legs per league
    overloaded = {lg: c for lg, c in Counter(s.fixture.league for s in selections).items() if c > 5}
    results.append(RuleResult(rule_id="RULE_22", passed=not overloaded, reason=f"Overloaded leagues: {overloaded}" if overloaded else "League cap OK."))

    # Rule 23: Kickoff Wave Structure (for 10+ legs, max 60% in the same kickoff hour)
    if total >= 10:
        wave_counts = Counter(s.fixture.kickoff.strftime("%Y-%m-%d %H") for s in selections)
        peak_wave, peak_count = wave_counts.most_common(1)[0]
        results.append(
            RuleResult(
                rule_id="RULE_23",
                passed=(peak_count / total) <= 0.60,
                reason=f"Peak kickoff wave ({peak_wave}:00) holds {peak_count}/{total} legs (max 60%).",
            )
        )

    return results