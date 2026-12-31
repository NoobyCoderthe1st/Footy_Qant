from collections import defaultdict
from dataclasses import dataclass, field
from math import exp, log
from typing import Any, Literal, Optional

MegaSlipMode = Literal["max_hit_prob", "safest_legs", "max_ev"]

_LAMBDAS: tuple[float, ...] = (
    0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90,
    0.97, 1.00, 1.03, 1.08, 1.15, 1.25, 1.40, 1.65, 2.00, 2.60,
)


def _clamp_prob(p: float) -> float:
    return min(max(float(p), 1e-6), 1.0 - 1e-6)


@dataclass(frozen=True)
class LegCandidate:
    match_key: str
    home: str
    away: str
    league: str
    kickoff: str
    market: str
    outcome: str
    odds: float
    model_prob: float
    market_fair_prob: Optional[float] = None
    blended_prob: Optional[float] = None
    uncertainty_score: float = 0.0
    lineup_status: str = "UNCONFIRMED"
    disagreement_flag: bool = False
    specifier: Optional[str] = None
    order_payload: Optional[dict[str, Any]] = None
    league_brier: Optional[float] = None  # <-- NEW: empirical Forebet Lg Brier

    @property
    def prob(self) -> float:
        base = self.blended_prob if self.blended_prob is not None else self.model_prob
        return _clamp_prob(base)

    @property
    def fair_prob(self) -> Optional[float]:
        return _clamp_prob(self.market_fair_prob) if self.market_fair_prob is not None else None

    @property
    def ev(self) -> float:
        return self.prob * self.odds - 1.0

    @property
    def log_prob(self) -> float:
        return log(self.prob)

    @property
    def log_odds(self) -> float:
        return log(max(self.odds, 1.0001))

    @property
    def log_prob_per_log_odds(self) -> float:
        return self.log_prob / self.log_odds

    @property
    def log_edge_per_log_odds(self) -> float:
        return log(max(self.prob * self.odds, 1e-6)) / self.log_odds


@dataclass
class MegaSlipResult:
    legs: list[LegCandidate]
    total_odds: float
    combined_prob: float
    combined_fair_prob: Optional[float]
    expected_return: float
    est_vig_retention: Optional[float]
    target_odds: float
    target_met: bool
    mode: MegaSlipMode
    ranked_pool: list[LegCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _filter_candidates(
    candidates: list[LegCandidate],
    min_leg_odds: float,
    max_leg_odds: Optional[float],
    min_leg_prob: float,
    max_uncertainty: Optional[float],
    exclude_disagreements: bool,
    max_league_brier: Optional[float] = None,
    require_known_league: bool = False,
) -> list[LegCandidate]:
    out: list[LegCandidate] = []
    for c in candidates:
        if c.odds <= 1.01 or c.odds < min_leg_odds:
            continue
        if max_leg_odds is not None and c.odds > max_leg_odds:
            continue
        if c.prob < min_leg_prob:
            continue
        if max_uncertainty is not None and c.uncertainty_score > max_uncertainty:
            continue
        if exclude_disagreements and c.disagreement_flag:
            continue
        if require_known_league and c.league_brier is None:
            continue
        if max_league_brier is not None and c.league_brier is not None and c.league_brier > max_league_brier:
            continue
        out.append(c)
    return out


def _summarize_slip(
    chosen: list[LegCandidate],
    target_odds: float,
    mode: MegaSlipMode,
    ranked_pool: list[LegCandidate],
    warnings: list[str],
) -> MegaSlipResult:
    if not chosen:
        return MegaSlipResult(
            legs=[],
            total_odds=1.0,
            combined_prob=1.0,
            combined_fair_prob=None,
            expected_return=1.0,
            est_vig_retention=None,
            target_odds=target_odds,
            target_met=False,
            mode=mode,
            ranked_pool=ranked_pool,
            warnings=warnings,
        )

    total_log_odds = sum(c.log_odds for c in chosen)
    total_log_prob = sum(c.log_prob for c in chosen)
    total_odds = exp(total_log_odds)
    combined_prob = exp(total_log_prob)

    if all(c.fair_prob is not None for c in chosen):
        fair_log = sum(log(c.fair_prob) for c in chosen if c.fair_prob is not None)
        combined_fair: Optional[float] = exp(fair_log)
        vig_retention: Optional[float] = exp(fair_log + total_log_odds)
    else:
        combined_fair = None
        vig_retention = None

    return MegaSlipResult(
        legs=sorted(chosen, key=lambda c: (-c.prob, -c.ev)),
        total_odds=round(total_odds, 2),
        combined_prob=combined_prob,
        combined_fair_prob=combined_fair,
        expected_return=combined_prob * total_odds,
        est_vig_retention=vig_retention,
        target_odds=target_odds,
        target_met=total_odds >= target_odds * 0.999,
        mode=mode,
        ranked_pool=ranked_pool,
        warnings=warnings,
    )


def _trim_overshoot(
    chosen: list[LegCandidate],
    by_match: dict[str, list[LegCandidate]],
    target_log_odds: float,
    max_overshoot_ratio: float = 1.15,
) -> list[LegCandidate]:
    """Downgrades oversized legs when a safer leg on the same match still clears target_odds."""
    legs = list(chosen)
    max_log = target_log_odds + log(max_overshoot_ratio)
    improved = True

    while improved and sum(c.log_odds for c in legs) > max_log:
        improved = False
        cur_log_odds = sum(c.log_odds for c in legs)
        best_swap: Optional[tuple[float, int, LegCandidate]] = None

        for idx, cur in enumerate(legs):
            base_odds = cur_log_odds - cur.log_odds
            for alt in by_match.get(cur.match_key, ()):
                if alt.odds >= cur.odds:
                    continue
                new_odds = base_odds + alt.log_odds
                if new_odds < target_log_odds:
                    continue
                prob_gain = alt.log_prob - cur.log_prob
                if prob_gain > 1e-9:
                    if best_swap is None or prob_gain > best_swap[0]:
                        best_swap = (prob_gain, idx, alt)

        if best_swap is not None:
            _, idx, alt = best_swap
            legs[idx] = alt
            improved = True

    # Also drop redundant legs if removing one still stays >= target_odds with higher prob
    legs.sort(key=lambda c: c.log_odds)
    kept: list[LegCandidate] = list(legs)
    for leg in list(legs):
        rem_odds = sum(c.log_odds for c in kept) - leg.log_odds
        if rem_odds >= target_log_odds:
            kept.remove(leg)
    return kept


def _pick_for_target(
    ordered: list[LegCandidate],
    target_log_odds: float,
    max_legs: int,
) -> list[LegCandidate]:
    chosen: list[LegCandidate] = []
    acc_log_odds = 0.0
    for leg in ordered:
        if len(chosen) >= max_legs:
            break
        chosen.append(leg)
        acc_log_odds += leg.log_odds
        if acc_log_odds >= target_log_odds:
            break
    return chosen


def build_mega_slip(
    candidates: list[LegCandidate],
    target_odds: float = 100.0,
    mode: MegaSlipMode = "max_hit_prob",
    max_legs: int = 50,
    min_leg_odds: float = 1.01,
    max_leg_odds: Optional[float] = None,
    min_leg_prob: float = 0.0,
    max_uncertainty: Optional[float] = None,
    exclude_disagreements: bool = False,
    max_overshoot_ratio: float = 1.20,
    max_league_brier: Optional[float] = None,
    require_known_league: bool = False,
) -> MegaSlipResult:
    """
    Constructs a target-odds accumulator (e.g. 100x–1,000x+) with at most one leg per match.

    Modes:
    - "max_hit_prob": Lagrangian lambda-sweep + downgrade polish maximizing total slip probability.
    - "safest_legs": Picks highest individual probability leg per match first (shows vig-drag trade-off).
    - "max_ev": Prioritizes legs with highest log(p * o) / log(o) compounding growth rate.
    """
    if target_odds <= 1.0:
        raise ValueError("target_odds must be greater than 1.0")
    if max_legs < 1:
        raise ValueError("max_legs must be >= 1")

    warnings: list[str] = []
    if max_legs > 50:
        warnings.append("Football.com Nigeria allows at most 50 selections per betslip; capping max_legs=50.")
        max_legs = 50

    eligible = _filter_candidates(
        candidates,
        min_leg_odds=min_leg_odds,
        max_leg_odds=max_leg_odds,
        min_leg_prob=min_leg_prob,
        max_uncertainty=max_uncertainty,
        exclude_disagreements=exclude_disagreements,
    )
    if not eligible:
        warnings.append("No legs cleared the active filters.")
        return _summarize_slip([], target_odds, mode, [], warnings)

    by_match: dict[str, list[LegCandidate]] = defaultdict(list)
    for c in eligible:
        by_match[c.match_key].append(c)

    target_log = log(target_odds)

    # Ranked pool (one best leg per match) ordered by likelihood of hitting / value
    if mode == "max_ev":
        ranked_pool = sorted(
            (max(ms, key=lambda c: c.log_edge_per_log_odds) for ms in by_match.values()),
            key=lambda c: (-c.log_edge_per_log_odds, -c.prob),
        )
        chosen = _pick_for_target(ranked_pool, target_log, max_legs)
    elif mode == "safest_legs":
        ranked_pool = sorted(
            (max(ms, key=lambda c: (c.prob, c.ev)) for ms in by_match.values()),
            key=lambda c: (-c.prob, -c.ev),
        )
        chosen = _pick_for_target(ranked_pool, target_log, max_legs)
    else:
        ranked_pool = sorted(
            (max(ms, key=lambda c: (c.log_prob_per_log_odds, c.prob)) for ms in by_match.values()),
            key=lambda c: (-c.log_prob_per_log_odds, -c.prob),
        )
        trials: list[list[LegCandidate]] = []

        # Baseline: pure ratio ordering
        trials.append(_trim_overshoot(_pick_for_target(ranked_pool, target_log, max_legs), by_match, target_log, max_overshoot_ratio))

        # Lagrangian sweep across risk/odds trade-offs
        for lam in _LAMBDAS:
            per_match_best = [
                max(ms, key=lambda c, l=lam: c.log_prob + l * c.log_odds)
                for ms in by_match.values()
            ]
            ordered_score = sorted(
                per_match_best, key=lambda c, l=lam: -(c.log_prob + l * c.log_odds)
            )
            ordered_ratio = sorted(
                per_match_best, key=lambda c: (-c.log_prob_per_log_odds, -c.prob)
            )
            for ordering in (ordered_score, ordered_ratio):
                cand = _pick_for_target(ordering, target_log, max_legs)
                cand = _trim_overshoot(cand, by_match, target_log, max_overshoot_ratio)
                trials.append(cand)

        meeting = [t for t in trials if t and sum(c.log_odds for c in t) >= target_log - 1e-9]
        if meeting:
            chosen = max(
                meeting,
                key=lambda t: (
                    sum(c.log_prob for c in t),
                    -abs(sum(c.log_odds for c in t) - target_log),
                ),
            )
        else:
            # Pool couldn't reach target_odds within max_legs; return highest-odds reachable combo
            best_odds_per_match = sorted(
                (max(ms, key=lambda c: c.odds) for ms in by_match.values()),
                key=lambda c: (-c.odds, -c.prob),
            )
            chosen = best_odds_per_match[:max_legs]

    result = _summarize_slip(chosen, target_odds, mode, ranked_pool, warnings)
    if not result.target_met:
        result.warnings.append(
            f"Pool topped out at {result.total_odds:.2f}x across {len(result.legs)} match(es) "
            f"(target: {target_odds:.2f}x). Scan more fixtures or relax min_leg_prob / min_leg_odds."
        )
    if result.combined_prob < 0.01:
        result.warnings.append(
            f"Estimated slip hit probability is {result.combined_prob * 100:.3f}% "
            f"(~1 in {round(1.0 / result.combined_prob):,})."
        )
    return result


def load_forebet_mega_pool(
    match_dates: list[str],
    min_league_samples: int = 15,
    include_1x2: bool = True,
    include_ou: bool = True,
    max_brier_ou: float = 0.23,
    min_prob_ou: float = 0.55,
    shrink_ou: float = 0.75,
) -> list[LegCandidate]:
    """
    Builds a Weekend Mega-Slip LegCandidate pool from cached SQLite forebet_benchmarks
    (1X2) and forebet_ou_benchmarks (calibrated O/U 2.5) using rolling League Brier scores.
    """
    from data.storage import load_forebet_benchmarks, load_forebet_ou_benchmarks
    from engine.forebet_eval import evaluate_forebet_ou_benchmarks
    from engine.rollover_screener import (
        _cached_forebet_stats,
        _calibrate_prob,
        _compute_ou_bucket_calibration,
    )

    if not match_dates:
        return []

    ref_date = min(match_dates)
    candidates: list[LegCandidate] = []

    if include_1x2:
        eval_summary, _ = _cached_forebet_stats(ref_date)
        league_briers: dict[str, float] = {
            row["league_tag"]: float(row["brier_1x2"])
            for row in eval_summary.by_league
            if row["n"] >= min_league_samples
        }

        for m_date in dict.fromkeys(match_dates):
            rows = load_forebet_benchmarks(match_date=m_date, limit=1000)
            for r in rows:
                home = str(r.get("home_team") or r.get("home") or "").strip()
                away = str(r.get("away_team") or r.get("away") or "").strip()
                if not home or not away:
                    continue

                league = str(r.get("league_tag") or "").strip()
                kickoff = str(r.get("kickoff") or m_date)
                match_key = f"{m_date}:{home.lower()}:{away.lower()}"
                lg_brier = league_briers.get(league)

                for pick_lbl, p_key, o_key in (
                    ("1", "prob_1", "odds_1"),
                    ("X", "prob_x", "odds_x"),
                    ("2", "prob_2", "odds_2"),
                ):
                    raw_p = r.get(p_key)
                    raw_o = r.get(o_key)
                    if raw_p is None or raw_o is None:
                        continue
                    try:
                        p = float(raw_p)
                        o = float(raw_o)
                    except (TypeError, ValueError):
                        continue
                    if p > 1.0:
                        p /= 100.0
                    if p <= 0.0 or o <= 1.01:
                        continue

                    candidates.append(
                        LegCandidate(
                            match_key=match_key,
                            home=home,
                            away=away,
                            league=league,
                            kickoff=kickoff,
                            market="1X2",
                            outcome=pick_lbl,
                            odds=o,
                            model_prob=p,
                            league_brier=lg_brier,
                        )
                    )

    if include_ou:
        ou_eval = evaluate_forebet_ou_benchmarks(limit=25000)
        ou_briers: dict[str, float] = {
            row["league_tag"]: float(row["brier_ou25"])
            for row in ou_eval["by_league"]
            if row["n"] >= min_league_samples
        }

        ou_hist = [
            r
            for r in load_forebet_ou_benchmarks(limit=25000)
            if str(r.get("match_date") or "") < ref_date
        ]
        ou_buckets = _compute_ou_bucket_calibration(ou_hist, min_bucket_samples=25)

        for m_date in dict.fromkeys(match_dates):
            for r in load_forebet_ou_benchmarks(match_date=m_date, limit=1000):
                home = str(r.get("home_team") or r.get("home") or "").strip()
                away = str(r.get("away_team") or r.get("away") or "").strip()
                if not home or not away:
                    continue

                league = str(r.get("league_tag") or "").strip()
                lg_brier = ou_briers.get(league)
                if lg_brier is not None and lg_brier > max_brier_ou:
                    continue

                kickoff = str(r.get("kickoff_raw") or m_date)
                match_key = f"{m_date}:{home.lower()}:{away.lower()}"

                p_u = r.get("prob_under_25")
                p_o = r.get("prob_over_25")
                if p_u is None or p_o is None:
                    continue
                try:
                    p_u_f = float(p_u)
                    p_o_f = float(p_o)
                except (TypeError, ValueError):
                    continue

                if p_u_f > 1.0:
                    p_u_f /= 100.0
                if p_o_f > 1.0:
                    p_o_f /= 100.0

                for outcome, raw_p, raw_o in (
                    ("Under 2.5", p_u_f, r.get("odds_under_25") or r.get("odds")),
                    ("Over 2.5", p_o_f, r.get("odds_over_25") or r.get("odds")),
                ):
                    if raw_o is None:
                        continue
                    try:
                        o = float(raw_o)
                    except (TypeError, ValueError):
                        continue
                    if o <= 1.01:
                        continue

                    cal_p = _calibrate_prob(raw_p, ou_buckets, shrink=shrink_ou)
                    if cal_p < min_prob_ou:
                        continue

                    candidates.append(
                        LegCandidate(
                            match_key=match_key,
                            home=home,
                            away=away,
                            league=league,
                            kickoff=kickoff,
                            market="Over/Under 2.5",
                            outcome=outcome,
                            odds=o,
                            model_prob=cal_p,
                            league_brier=lg_brier,
                        )
                    )

    return candidates