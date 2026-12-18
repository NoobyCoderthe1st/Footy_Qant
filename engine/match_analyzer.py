import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import fsum
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field
from data.availability_client import FotMobAvailabilityClient
from data.context_client import MatchContextClient
from data.espn_fixture_client import ESPNFixtureClient
from data.fetcher import FootballDataFetcher
from data.fotmob_lineup_client import FotMobLineupClient
from engine.quant_model import (
    _dixon_coles_tau,
    _effective_dixon_coles_rho,
    _estimate_lambdas,
    _poisson_pmf,
    analyze_match_flow,
)
from models.domain import Fixture
from utils.team_registry import canonical_pair_key, team_similarity

ConfidenceTier = Literal["HIGH", "MED", "LOW"]

_SPLIT_RE = re.compile(r"\s+(?:vs\.?|v\.?)\s+|\s+-\s+", re.IGNORECASE)

_OU_LINES: tuple[str, ...] = ("1.5", "2.5", "3.5")
_DC_COMPLEMENT_1X2: dict[str, str] = {
    "Home or Draw": "Away",
    "Draw or Away": "Home",
    "Home or Away": "Draw",
}
_DC_COMPONENTS_1X2: dict[str, tuple[str, str]] = {
    "Home or Draw": ("Home", "Draw"),
    "Draw or Away": ("Draw", "Away"),
    "Home or Away": ("Home", "Away"),
}


@dataclass(frozen=True)
class MarketQuote:
    market: str
    outcome: str
    odds: float
    opposite_odds: Optional[float] = None
    specifier: Optional[str] = None
    order_payload: Optional[dict[str, Any]] = None


@dataclass(frozen=True)
class MarketEvaluation:
    market: str
    outcome: str
    model_prob: float
    odds: Optional[float] = None
    market_fair_prob: Optional[float] = None
    devig_method: str = "unavailable"
    blended_prob: Optional[float] = None
    ev: Optional[float] = None
    gap: Optional[float] = None
    disagreement_flag: bool = False
    specifier: Optional[str] = None
    order_payload: Optional[dict[str, Any]] = None

    @property
    def best_prob(self) -> float:
        return self.blended_prob if self.blended_prob is not None else self.model_prob


@dataclass
class MatchAnalysis:
    fixture: Fixture
    lambda_home: float
    lambda_away: float
    rho: float
    expected_total_goals: float
    top_scorelines: list[tuple[str, float]]
    evaluations: list[MarketEvaluation]
    most_likely_1x2: Optional[MarketEvaluation]
    most_likely_market: Optional[MarketEvaluation]
    best_ev_play: Optional[MarketEvaluation]
    confidence: ConfidenceTier
    model_weight: float
    uncertainty_score: float = 0.0
    rationale: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_leg_candidates(
        self,
        include_push_markets: bool = False,
        require_odds: bool = True,
    ) -> list[Any]:
        from engine.mega_slip_builder import LegCandidate

        ko_str = self.fixture.kickoff.isoformat()
        h_key, a_key = canonical_pair_key(self.fixture.home.name, self.fixture.away.name)
        match_key = f"{h_key}__{a_key}__{ko_str[:10]}"

        h_st = str(getattr(self.fixture.home, "lineup_status", "UNCONFIRMED")).upper()
        a_st = str(getattr(self.fixture.away, "lineup_status", "UNCONFIRMED")).upper()
        if h_st == "CONFIRMED" and a_st == "CONFIRMED":
            lineup_status = "CONFIRMED"
        elif "PREDICTED" in (h_st, a_st) or "CONFIRMED" in (h_st, a_st):
            lineup_status = "PREDICTED"
        else:
            lineup_status = "UNCONFIRMED"

        legs: list[LegCandidate] = []
        for ev in self.evaluations:
            if not include_push_markets and ev.market == "Draw No Bet":
                continue
            if require_odds and (ev.odds is None or ev.odds <= 1.01):
                continue
            legs.append(
                LegCandidate(
                    match_key=match_key,
                    home=self.fixture.home.name,
                    away=self.fixture.away.name,
                    league=self.fixture.league,
                    kickoff=ko_str,
                    market=ev.market,
                    outcome=ev.outcome,
                    odds=ev.odds or 1.01,
                    model_prob=ev.model_prob,
                    market_fair_prob=ev.market_fair_prob,
                    blended_prob=ev.blended_prob,
                    uncertainty_score=self.uncertainty_score,
                    lineup_status=lineup_status,
                    disagreement_flag=ev.disagreement_flag,
                    specifier=ev.specifier,
                    order_payload=ev.order_payload,
                )
            )
        return legs


def parse_match_query(query: str) -> tuple[str, str]:
    """Parses 'Home vs Away', 'Home v Away', or 'Home - Away' into (home, away)."""
    parts = _SPLIT_RE.split(query.strip(), maxsplit=1)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError("Enter a fixture like 'Arsenal vs Man Utd' or 'Lecce v Inter'.")
    return parts[0].strip(), parts[1].strip()


def power_devig(odds_list: list[float]) -> list[float]:
    """
    Removes bookmaker margin using the power method (solving sum((1/o_i)^k) = 1).
    Falls back to proportional normalization if the book shows no positive overround.
    """
    if not odds_list or any(o <= 1.0 for o in odds_list):
        raise ValueError("All decimal odds must be > 1.0.")

    implied = [1.0 / float(o) for o in odds_list]
    total = fsum(implied)
    if total <= 1.0:
        return [q / total for q in implied]

    lo, hi = 1.0, 2.0
    while fsum(q ** hi for q in implied) > 1.0 and hi < 64.0:
        hi *= 2.0

    for _ in range(60):
        mid = (lo + hi) / 2.0
        if fsum(q ** mid for q in implied) > 1.0:
            lo = mid
        else:
            hi = mid

    k = (lo + hi) / 2.0
    raw = [q ** k for q in implied]
    norm = fsum(raw)
    return [p / norm for p in raw]


def compute_score_matrix(
    lam_h: float,
    lam_a: float,
    rho: float,
    max_goals: Optional[int] = None,
) -> list[list[float]]:
    """Builds a normalized Dixon-Coles scoreline matrix with adaptive tail cap."""
    lh = max(0.05, float(lam_h))
    la = max(0.05, float(lam_a))
    cap = max_goals if max_goals is not None else min(18, max(10, int(max(lh, la) * 4.5 + 4)))

    pmf_h = [_poisson_pmf(h, lh) for h in range(cap + 1)]
    pmf_a = [_poisson_pmf(a, la) for a in range(cap + 1)]

    grid: list[list[float]] = []
    flat: list[float] = []
    for h in range(cap + 1):
        row: list[float] = []
        for a in range(cap + 1):
            w = max(0.0, pmf_h[h] * pmf_a[a] * _dixon_coles_tau(h, a, lh, la, rho))
            row.append(w)
            flat.append(w)
        grid.append(row)

    total = fsum(flat)
    if total <= 0.0:
        raise ValueError("Scoreline matrix mass collapsed to zero.")
    return [[cell / total for cell in row] for row in grid]


def extract_market_probs(grid: list[list[float]]) -> dict[tuple[str, str], float]:
    """Derives exact probabilities across 1X2, DC, DNB, O/U 1.5-3.5, and BTTS."""
    n = len(grid)
    p_home = fsum(grid[h][a] for h in range(n) for a in range(n) if h > a)
    p_draw = fsum(grid[h][a] for h in range(n) for a in range(n) if h == a)
    p_away = fsum(grid[h][a] for h in range(n) for a in range(n) if h < a)
    p_btts = fsum(grid[h][a] for h in range(1, n) for a in range(1, n))

    probs: dict[tuple[str, str], float] = {
        ("1X2", "Home"): p_home,
        ("1X2", "Draw"): p_draw,
        ("1X2", "Away"): p_away,
        ("Double Chance", "Home or Draw"): p_home + p_draw,
        ("Double Chance", "Draw or Away"): p_draw + p_away,
        ("Double Chance", "Home or Away"): p_home + p_away,
        ("BTTS", "Yes"): p_btts,
        ("BTTS", "No"): max(0.0, 1.0 - p_btts),
    }

    no_draw = p_home + p_away
    if no_draw > 1e-9:
        probs[("Draw No Bet", "Home")] = p_home / no_draw
        probs[("Draw No Bet", "Away")] = p_away / no_draw

    for line_str in _OU_LINES:
        thresh = int(float(line_str)) + 1  # Over 1.5 -> >= 2 goals
        p_over = fsum(grid[h][a] for h in range(n) for a in range(n) if h + a >= thresh)
        probs[("Over/Under", f"Over {line_str}")] = p_over
        probs[("Over/Under", f"Under {line_str}")] = max(0.0, 1.0 - p_over)

    return probs


def _devig_quotes(
    quotes: list[MarketQuote],
) -> tuple[dict[tuple[str, str], tuple[float, str]], dict[tuple[str, str], MarketQuote]]:
    by_key: dict[tuple[str, str], MarketQuote] = {}
    for q in quotes:
        if q.odds and q.odds > 1.0:
            by_key[(q.market, q.outcome)] = q

    fair: dict[tuple[str, str], tuple[float, str]] = {}

    # 1. 1X2 three-way power de-vig
    trio = [("1X2", "Home"), ("1X2", "Draw"), ("1X2", "Away")]
    if all(k in by_key for k in trio):
        ps = power_devig([by_key[k].odds for k in trio])
        for k, p in zip(trio, ps):
            fair[k] = (p, "power")

    # 2. Binary market groups
    binary_groups: list[list[tuple[str, str]]] = [
        [("BTTS", "Yes"), ("BTTS", "No")],
        [("Draw No Bet", "Home"), ("Draw No Bet", "Away")],
    ]
    for line_str in _OU_LINES:
        binary_groups.append(
            [("Over/Under", f"Over {line_str}"), ("Over/Under", f"Under {line_str}")]
        )

    for pair in binary_groups:
        if all(k in by_key for k in pair):
            ps = power_devig([by_key[k].odds for k in pair])
            for k, p in zip(pair, ps):
                fair[k] = (p, "power")
        else:
            for k in pair:
                q = by_key.get(k)
                if q and q.opposite_odds and q.opposite_odds > 1.0:
                    fair[k] = (power_devig([q.odds, q.opposite_odds])[0], "power")

    # 3. Double Chance: prefer direct opposite_odds (complement 1X2 outcome), else derived 1X2
    for dc_out, opp_1x2 in _DC_COMPLEMENT_1X2.items():
        key = ("Double Chance", dc_out)
        q = by_key.get(key)
        if q is None:
            continue
        if q.opposite_odds and q.opposite_odds > 1.0:
            fair[key] = (power_devig([q.odds, q.opposite_odds])[0], "power")
        else:
            c1, c2 = _DC_COMPONENTS_1X2[dc_out]
            if ("1X2", c1) in fair and ("1X2", c2) in fair:
                fair[key] = (fair[("1X2", c1)][0] + fair[("1X2", c2)][0], "derived_1x2")

    return fair, by_key


def _classify_confidence(
    fixture: Fixture,
    uncertainty_score: float,
    evaluations: list[MarketEvaluation],
) -> ConfidenceTier:
    h_st = str(getattr(fixture.home, "lineup_status", "UNCONFIRMED")).upper()
    a_st = str(getattr(fixture.away, "lineup_status", "UNCONFIRMED")).upper()
    both_confirmed = h_st == "CONFIRMED" and a_st == "CONFIRMED"
    any_unconfirmed = h_st == "UNCONFIRMED" or a_st == "UNCONFIRMED"

    trio_gaps = [
        abs(e.gap) for e in evaluations if e.market == "1X2" and e.gap is not None
    ]
    max_gap = max(trio_gaps) if trio_gaps else None

    if any_unconfirmed or uncertainty_score >= 0.40 or (max_gap is not None and max_gap >= 0.12):
        return "LOW"
    if both_confirmed and uncertainty_score < 0.25 and (max_gap is None or max_gap < 0.08):
        return "HIGH"
    return "MED"


def analyze_match(
    fixture: Fixture,
    quotes: Optional[list[MarketQuote]] = None,
    model_weight: float = 0.30,
    min_ev_odds: float = 1.15,
    disagreement_threshold: float = 0.10,
) -> MatchAnalysis:
    """
    Produces full Dixon-Coles projections, optional market-anchored blend,
    top-5 exact scorelines, most likely outcome, and best +EV play for any Fixture.
    """
    w = min(max(float(model_weight), 0.0), 1.0)
    lam_h, lam_a = _estimate_lambdas(fixture)
    rho = _effective_dixon_coles_rho(fixture)
    grid = compute_score_matrix(lam_h, lam_a, rho)
    probs = extract_market_probs(grid)

    flow = analyze_match_flow(fixture)
    uncertainty = float(getattr(flow, "uncertainty_score", 0.0) or 0.0)
    rationale = str(getattr(flow, "script_rationale", "") or "")

    n = len(grid)
    scoreline_cells = sorted(
        ((f"{h}-{a}", grid[h][a]) for h in range(n) for a in range(n)),
        key=lambda item: -item[1],
    )
    top_scorelines = scoreline_cells[:5]

    fair_map, quote_map = _devig_quotes(quotes or [])
    p_draw_ref = fair_map[("1X2", "Draw")][0] if ("1X2", "Draw") in fair_map else probs[("1X2", "Draw")]

    evaluations: list[MarketEvaluation] = []
    warnings: list[str] = []

    for (market, outcome), model_p in probs.items():
        q = quote_map.get((market, outcome))
        fair_entry = fair_map.get((market, outcome))
        odds_val = q.odds if q else None
        fair_p = fair_entry[0] if fair_entry else None
        method = fair_entry[1] if fair_entry else "unavailable"

        blended_p: Optional[float] = None
        gap: Optional[float] = None
        disagree = False
        ev_val: Optional[float] = None

        if fair_p is not None:
            blended_p = w * model_p + (1.0 - w) * fair_p
            gap = model_p - fair_p
            disagree = abs(gap) >= disagreement_threshold

        if odds_val is not None:
            p_for_ev = blended_p if blended_p is not None else model_p
            if market == "Draw No Bet":
                # Account for push refund on draw: EV = (1 - P_draw) * (P_cond * odds - 1)
                ev_val = (1.0 - p_draw_ref) * (p_for_ev * odds_val - 1.0)
            else:
                ev_val = p_for_ev * odds_val - 1.0

        evaluations.append(
            MarketEvaluation(
                market=market,
                outcome=outcome,
                model_prob=model_p,
                odds=odds_val,
                market_fair_prob=fair_p,
                devig_method=method,
                blended_prob=blended_p,
                ev=ev_val,
                gap=gap,
                disagreement_flag=disagree,
                specifier=q.specifier if q else None,
                order_payload=q.order_payload if q else None,
            )
        )

    # 1. Most likely straight 1X2
    trio_evals = [e for e in evaluations if e.market == "1X2"]
    most_likely_1x2 = max(trio_evals, key=lambda e: e.best_prob) if trio_evals else None

    # 2. Most likely unconditional market (exclude push-conditioned DNB)
    uncond_evals = [e for e in evaluations if e.market != "Draw No Bet"]
    most_likely_market = max(uncond_evals, key=lambda e: e.best_prob) if uncond_evals else None

    # 3. Best +EV play among quoted legs >= min_ev_odds (prefer non-disagreement alarms)
    ev_pool = [
        e
        for e in evaluations
        if e.ev is not None and e.odds is not None and e.odds >= min_ev_odds
    ]
    clean_ev_pool = [e for e in ev_pool if not e.disagreement_flag]
    pick_pool = clean_ev_pool or ev_pool
    best_ev_play = max(pick_pool, key=lambda e: e.ev or -999.0) if pick_pool else None

    if not quotes:
        warnings.append("No live market quotes attached; rankings use raw Dixon-Coles probabilities only.")
    elif not fair_map:
        warnings.append("Quoted odds lacked opposite outcomes; skipping de-vig blend to avoid vig bias.")

    if any(e.disagreement_flag for e in evaluations if e.market == "1X2"):
        warnings.append(
            f"Model and fair market diverge by >= {int(disagreement_threshold * 100)}% on 1X2 — verify team news."
        )

    confidence = _classify_confidence(fixture, uncertainty, evaluations)

    return MatchAnalysis(
        fixture=fixture,
        lambda_home=lam_h,
        lambda_away=lam_a,
        rho=rho,
        expected_total_goals=lam_h + lam_a,
        top_scorelines=top_scorelines,
        evaluations=evaluations,
        most_likely_1x2=most_likely_1x2,
        most_likely_market=most_likely_market,
        best_ev_play=best_ev_play,
        confidence=confidence,
        model_weight=w,
        uncertainty_score=uncertainty,
        rationale=rationale,
        warnings=warnings,
    )


def resolve_fixture(
    home: str,
    away: str,
    date_str: str,
    fetcher: Optional[Any] = None,
    espn_client: Optional[Any] = None,
    min_sim: float = 0.55,
    max_espn_fixtures: int = 120,
) -> tuple[Optional[Fixture], list[str]]:
    """
    Resolves a single fixture by team names + date across football-data.org -> ESPN.
    Returns (Fixture | None, warnings).
    """
    warnings: list[str] = []

    def _score_pair(cand_h: str, cand_a: str) -> tuple[float, bool]:
        direct_h = team_similarity(home, cand_h)
        direct_a = team_similarity(away, cand_a)
        if direct_h >= min_sim and direct_a >= min_sim:
            return (direct_h + direct_a) / 2.0, False
        swap_h = team_similarity(home, cand_a)
        swap_a = team_similarity(away, cand_h)
        if swap_h >= min_sim and swap_a >= min_sim:
            return (swap_h + swap_a) / 2.0, True
        return 0.0, False

    # 1. Primary: football-data.org
    if fetcher is not None:
        try:
            raw_matches = fetcher.fetch_raw_fixtures(date_str)
            best_raw: Optional[dict[str, Any]] = None
            best_score = 0.0
            best_swapped = False
            for raw in raw_matches:
                ht = (raw.get("homeTeam") or {}).get("name") or (raw.get("homeTeam") or {}).get("shortName") or ""
                at = (raw.get("awayTeam") or {}).get("name") or (raw.get("awayTeam") or {}).get("shortName") or ""
                sc, swapped = _score_pair(str(ht), str(at))
                if sc > best_score:
                    best_score, best_raw, best_swapped = sc, raw, swapped
            if best_raw is not None:
                fx = fetcher.build_fixture(best_raw, date_str)
                if fx is not None:
                    if best_swapped:
                        warnings.append(
                            f"Found reversed venue on football-data.org: {fx.home.name} vs {fx.away.name}."
                        )
                    return fx, warnings
        except Exception as exc:
            warnings.append(f"football-data.org lookup failed: {exc}")

    # 2. Secondary: ESPN Soccer API
    if espn_client is not None:
        try:
            espn_fxs = espn_client.fetch_daily_fixtures(date_str, max_fixtures=max_espn_fixtures)
            best_fx: Optional[Fixture] = None
            best_score = 0.0
            best_swapped = False
            for fx in espn_fxs:
                sc, swapped = _score_pair(fx.home.name, fx.away.name)
                if sc > best_score:
                    best_score, best_fx, best_swapped = sc, fx, swapped
            if best_fx is not None:
                if best_swapped:
                    warnings.append(
                        f"Found reversed venue on ESPN: {best_fx.home.name} vs {best_fx.away.name}."
                    )
                return best_fx, warnings
        except Exception as exc:
            warnings.append(f"ESPN lookup failed: {exc}")

    warnings.append(f"No fixture match found for '{home} vs {away}' on {date_str}.")
    return None, warnings


def analyze_any_match(
    home: str,
    away: str,
    date_str: str,
    quote_fn: Optional[Callable[[Fixture], list[MarketQuote]]] = None,
    model_weight: float = 0.30,
    enrich_availability: bool = True,
    enrich_context: bool = True,
) -> tuple[Optional[MatchAnalysis], list[str]]:
    """Convenience end-to-end single-match analyzer across all configured feeds."""
    warnings: list[str] = []
    fetcher: Optional[Any] = None
    try:
        fetcher = FootballDataFetcher()
    except Exception as exc:
        warnings.append(f"football-data.org init skipped: {exc}")

    espn = ESPNFixtureClient()
    fx, res_warns = resolve_fixture(home, away, date_str, fetcher=fetcher, espn_client=espn)
    warnings.extend(res_warns)
    if fx is None:
        return None, warnings

    if enrich_availability:
        try:
            avail = FotMobAvailabilityClient(fotmob_client=FotMobLineupClient())
            fx = avail.enrich_fixture_availability(fx, date_str)
        except Exception as exc:
            warnings.append(f"Availability enrichment failed: {exc}")

    if enrich_availability:
        try:
            avail = FotMobAvailabilityClient(fotmob_client=FotMobLineupClient())
            fx = avail.enrich_fixture_availability(fx, date_str)
        except Exception as exc:
            warnings.append(f"Availability enrichment failed: {exc}")

    try:
        from data import fotmob_xg_client

        fx = fotmob_xg_client.enrich_fixture_xg(fotmob_xg_client.FotMobXGClient(), fx)
    except Exception as exc:
        warnings.append(f"xG enrichment failed: {exc}")

    if enrich_context:
        try:
            ctx = MatchContextClient()
            fx = ctx.enrich_fixture_context(fx, date_str, fetch_recent_rosters=True)
        except Exception as exc:
            warnings.append(f"Context enrichment failed: {exc}")

    quotes: list[MarketQuote] = []
    if quote_fn is not None:
        try:
            quotes = quote_fn(fx)
        except Exception as exc:
            warnings.append(f"Live odds lookup failed: {exc}")

    analysis = analyze_match(fx, quotes=quotes, model_weight=model_weight)
    analysis.warnings = warnings + analysis.warnings
    return analysis, analysis.warnings