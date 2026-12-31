from dataclasses import dataclass
from typing import Any, Optional

from data.storage import load_forebet_benchmarks
from engine.forebet_eval import evaluate_forebet_benchmarks
from itertools import combinations

@dataclass
class RolloverCandidate:
    match_id: str
    home: str
    away: str
    league_tag: str
    kickoff_raw: str
    pick: str
    model_prob: float
    implied_odds: Optional[float]
    market_edge: Optional[float]
    league_brier: Optional[float]
    tactical_script: Optional[str] = None
    allowed_markets: Optional[list[str]] = None


def build_rollover_slate(
    match_date: str,
    min_prob: float = 0.55,
    max_league_brier: float = 0.64,
    min_league_samples: int = 15,
    max_legs: int = 3,
) -> list[RolloverCandidate]:
    """Ranks daily Forebet rows into high-floor rollover candidates."""
    eval_summary = evaluate_forebet_benchmarks(limit=5000)
    league_briers: dict[str, float] = {
        row["league_tag"]: row["brier_1x2"]
        for row in eval_summary.by_league
        if row["n"] >= min_league_samples
    }

    rows = load_forebet_benchmarks(match_date=match_date, limit=1000)
    candidates: list[RolloverCandidate] = []

    for r in rows:
        lg = str(r.get("league_tag") or "")
        lg_brier = league_briers.get(lg)
        # Skip leagues that have enough samples and are known to be noisy
        if lg_brier is not None and lg_brier > max_league_brier:
            continue

        pick = str(r.get("predicted_pick") or "").strip().upper()
        prob_map = {"1": r.get("prob_1"), "X": r.get("prob_x"), "2": r.get("prob_2")}
        odds_map = {"1": r.get("odds_1"), "X": r.get("odds_x"), "2": r.get("odds_2")}

        p = prob_map.get(pick)
        if p is None or float(p) < min_prob:
            continue

        odds = odds_map.get(pick)
        odds_f = float(odds) if odds is not None and float(odds) > 1.0 else None
        edge = round(float(p) - (1.0 / odds_f), 4) if odds_f else None

        candidates.append(
            RolloverCandidate(
                match_id=str(r["match_id"]),
                home=str(r["home"]),
                away=str(r["away"]),
                league_tag=lg,
                kickoff_raw=str(r.get("kickoff_raw") or ""),
                pick=pick,
                model_prob=round(float(p), 3),
                implied_odds=odds_f,
                market_edge=edge,
                league_brier=lg_brier,
            )
        )

    # Sort by highest model probability, then sharpest league Brier
    candidates.sort(
        key=lambda c: (-c.model_prob, c.league_brier if c.league_brier is not None else 0.65)
    )
    return candidates[: max(1, max_legs * 4)]


def select_best_rollover_slip(
    candidates: list[RolloverCandidate],
    target_odds: float = 2.15,
    min_odds: float = 1.90,
    max_odds: float = 2.60,
    max_legs: int = 3,
) -> tuple[list[RolloverCandidate], float]:
    """Picks the highest-quality 1-to-max_legs combo closest to target_odds."""
    priced = [
        c for c in candidates
        if c.implied_odds is not None and c.implied_odds > 1.05
    ]
    if not priced:
        return [], 1.0

    best_combo: tuple[RolloverCandidate, ...] = ()
    best_score = float("-inf")
    best_prod = 1.0

    # Check 1-leg up to max_legs combinations from top 12 candidates
    pool = priced[:12]
    for r in range(1, min(max_legs, len(pool)) + 1):
        for combo in combinations(pool, r):
            prod = 1.0
            for c in combo:
                prod *= c.implied_odds or 1.0
            if prod < min_odds or prod > max_odds:
                continue

            # Reward higher combined probability, better avg edge, and closeness to target_odds
            comb_prob = 1.0
            for c in combo:
                comb_prob *= c.model_prob
            avg_edge = sum((c.market_edge or -0.15) for c in combo) / r
            dist_penalty = abs(prod - target_odds) * 0.25
            score = (comb_prob * 2.0) + (avg_edge * 1.5) - dist_penalty

            if score > best_score:
                best_score = score
                best_combo = combo
                best_prod = prod

    return list(best_combo), round(best_prod, 2)