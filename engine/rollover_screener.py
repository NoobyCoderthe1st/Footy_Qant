
from typing import Any, Optional
from data.storage import load_forebet_benchmarks
from engine.forebet_eval import evaluate_forebet_benchmarks
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

from engine.forebet_eval import evaluate_forebet_benchmarks
from data.storage import load_forebet_benchmarks, load_forebet_ou_benchmarks
from engine.forebet_eval import (
    evaluate_forebet_benchmarks,
    evaluate_forebet_ou_benchmarks,
)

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
    raw_prob: Optional[float] = None
    league_samples: int = 0
    tactical_script: Optional[str] = None
    allowed_markets: Optional[list[str]] = None


def _compute_bucket_calibration(
    settled_rows: list[dict],
    min_bucket_samples: int = 25,
) -> dict[int, float]:
    """Maps 10% prob bucket (e.g. 50 -> [0.50, 0.60)) to empirical win rate."""
    buckets: dict[int, list[int]] = {}
    for r in settled_rows:
        actual = str(r.get("actual_result") or "").strip().upper()
        pick = str(r.get("predicted_pick") or "").strip().upper()
        if actual not in ("1", "X", "2") or pick not in ("1", "X", "2"):
            continue

        prob_map = {"1": r.get("prob_1"), "X": r.get("prob_x"), "2": r.get("prob_2")}
        p = prob_map.get(pick)
        if p is None:
            continue

        b_key = int(min(90, max(0, float(p) * 100 // 10 * 10)))
        buckets.setdefault(b_key, []).append(1 if actual == pick else 0)

    return {
        b: sum(vals) / len(vals)
        for b, vals in buckets.items()
        if len(vals) >= min_bucket_samples
    }


def _compute_ou_bucket_calibration(
    settled_rows: list[dict],
    min_bucket_samples: int = 25,
) -> dict[int, float]:
    """Maps 10% O/U 2.5 confidence bucket (50..90) to empirical hit rate."""
    buckets: dict[int, list[int]] = {}
    for r in settled_rows:
        ft = str(r.get("ft_score") or "")
        if "-" not in ft:
            continue
        try:
            hg, ag = map(int, ft.split("-", 1))
        except ValueError:
            continue
        p_u = r.get("prob_under_25")
        p_o = r.get("prob_over_25")
        if p_u is None or p_o is None:
            continue

        p_u_f, p_o_f = float(p_u), float(p_o)
        p_pick = max(p_u_f, p_o_f)
        pick_over = p_o_f > p_u_f
        actual_over = (hg + ag) >= 3
        b_key = int(min(90, max(50, (p_pick * 100) // 10 * 10)))
        buckets.setdefault(b_key, []).append(1 if pick_over == actual_over else 0)

    return {
        b: sum(vals) / len(vals)
        for b, vals in buckets.items()
        if len(vals) >= min_bucket_samples
    }


def _calibrate_prob(raw_p: float, bucket_rates: dict[int, float], shrink: float = 0.5) -> float:
    """Blends raw Forebet prob with empirical bucket hit rate (shrink=0.5 prevents overfitting)."""
    b_key = int(min(90, max(0, raw_p * 100 // 10 * 10)))
    emp = bucket_rates.get(b_key)
    if emp is None:
        return round(raw_p, 4)
    return round((1.0 - shrink) * raw_p + shrink * emp, 4)


import time

_STATS_CACHE: dict[str, tuple[float, object, dict[int, float]]] = {}
_STATS_CACHE_TTL_SEC = 300.0  # 5 minutes


def _cached_forebet_stats(
    match_date: str,
    limit: int = 25000,
    min_bucket_samples: int = 25,
):
    """Caches evaluated league Brier scores and bucket calibration for 5 minutes."""
    now = time.monotonic()
    hit = _STATS_CACHE.get(match_date)
    if hit is not None and (now - hit[0]) < _STATS_CACHE_TTL_SEC:
        return hit[1], hit[2]

    eval_summary = evaluate_forebet_benchmarks(limit=limit)
    hist_rows = load_forebet_benchmarks(limit=limit)
    settled_hist = [
        r for r in hist_rows
        if str(r.get("match_date") or "") < match_date
    ]
    bucket_rates = _compute_bucket_calibration(
        settled_hist, min_bucket_samples=min_bucket_samples
    )
    _STATS_CACHE[match_date] = (now, eval_summary, bucket_rates)
    return eval_summary, bucket_rates


def clear_forebet_stats_cache() -> None:
    """Call after syncing a new daily slate or running a backfill."""
    _STATS_CACHE.clear()


def build_rollover_slate(
    match_date: str,
    min_prob: float = 0.55,
    max_league_brier: float = 0.63,
    min_league_samples: int = 15,
    max_legs: int = 3,
    require_known_league: bool = False,
) -> list[RolloverCandidate]:
    """Ranks daily Forebet rows using cached rolling league Brier scores and empirical calibration."""
    eval_summary, bucket_rates = _cached_forebet_stats(match_date)

    league_briers: dict[str, float] = {
        row["league_tag"]: row["brier_1x2"]
        for row in eval_summary.by_league
        if row["n"] >= min_league_samples
    }
    league_counts: dict[str, int] = {
        row["league_tag"]: row["n"] for row in eval_summary.by_league
    }

    rows = load_forebet_benchmarks(match_date=match_date, limit=1000)

    # Build empirical calibration from historical settled rows (excluding target date)
    hist_rows = load_forebet_benchmarks(limit=10000)
    settled_hist = [
        r for r in hist_rows
        if str(r.get("match_date") or "") < match_date
    ]

    candidates: list[RolloverCandidate] = []

    for r in rows:
        lg = str(r.get("league_tag") or "")
        lg_brier = league_briers.get(lg)
        lg_n = league_counts.get(lg, 0)

        if require_known_league and lg_brier is None:
            continue
        if lg_brier is not None and lg_brier > max_league_brier:
            continue

        pick = str(r.get("predicted_pick") or "").strip().upper()
        prob_map = {"1": r.get("prob_1"), "X": r.get("prob_x"), "2": r.get("prob_2")}
        odds_map = {"1": r.get("odds_1"), "X": r.get("odds_x"), "2": r.get("odds_2")}

        raw_p = prob_map.get(pick)
        if raw_p is None:
            continue
        raw_pf = float(raw_p)
        cal_p = _calibrate_prob(raw_pf, bucket_rates, shrink=0.5)
        if cal_p < min_prob:
            continue

        odds = odds_map.get(pick)
        odds_f = float(odds) if odds is not None and float(odds) > 1.0 else None
        edge = round(cal_p - (1.0 / odds_f), 4) if odds_f else None

        candidates.append(
            RolloverCandidate(
                match_id=str(r["match_id"]),
                home=str(r["home"]),
                away=str(r["away"]),
                league_tag=lg,
                kickoff_raw=str(r.get("kickoff_raw") or ""),
                pick=pick,
                model_prob=round(cal_p, 3),
                raw_prob=round(raw_pf, 3),
                implied_odds=odds_f,
                market_edge=edge,
                league_brier=lg_brier,
                league_samples=lg_n,
            )
        )

    # Sort: proven leagues first, then highest calibrated prob, then sharpest Brier
    candidates.sort(
        key=lambda c: (
            0 if c.league_brier is not None else 1,
            -c.model_prob,
            c.league_brier if c.league_brier is not None else 0.70,
        )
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


def build_combined_rollover_slate(
    match_date: str,
    min_prob_1x2: float = 0.55,
    max_brier_1x2: float = 0.63,
    min_prob_ou: float = 0.58,
    max_brier_ou: float = 0.23,
    min_league_samples: int = 15,
) -> list[RolloverCandidate]:
    """
    Combines 1X2 and O/U 2.5 Forebet candidates for match_date, applies each market's
    own League Brier noise filter, and keeps only the single best pick per match.
    """
    from data.storage import load_forebet_ou_benchmarks
    
    # 1. Existing 1X2 slate (already uses cached rolling Brier scores)
    cands_1x2 = build_rollover_slate(
        match_date,
        min_prob=min_prob_1x2,
        max_league_brier=max_brier_1x2,
        min_league_samples=min_league_samples,
    )

    # 2. O/U 2.5 slate using binary Brier (coin-flip baseline = 0.25) + bucket calibration
    ou_eval = evaluate_forebet_ou_benchmarks(limit=25000)
    ou_briers: dict[str, float] = {
        r["league_tag"]: r["brier_ou25"]
        for r in ou_eval["by_league"]
        if r["n"] >= min_league_samples
    }
    ou_counts: dict[str, int] = {
        r["league_tag"]: r["n"] for r in ou_eval["by_league"]
    }

    ou_hist = [
        r for r in load_forebet_ou_benchmarks(limit=25000)
        if str(r.get("match_date") or "") < match_date
    ]
    ou_buckets = _compute_ou_bucket_calibration(ou_hist, min_bucket_samples=25)

    cands_ou: list[RolloverCandidate] = []
    for r in load_forebet_ou_benchmarks(match_date=match_date, limit=1000):
        lg = str(r.get("league_tag") or "")
        lg_brier = ou_briers.get(lg)
        if lg_brier is not None and lg_brier > max_brier_ou:
            continue

        p_u = float(r.get("prob_under_25") or 0.0)
        p_o = float(r.get("prob_over_25") or 0.0)
        if p_u >= p_o:
            pick, raw_prob, odds = "Under 2.5", p_u, r.get("odds_under_25") or r.get("odds")
        else:
            pick, raw_prob, odds = "Over 2.5", p_o, r.get("odds_over_25") or r.get("odds")

        cal_prob = _calibrate_prob(raw_prob, ou_buckets, shrink=0.75)
        if cal_prob < min_prob_ou:
            continue

        odds_f = float(odds) if odds is not None and float(odds) > 1.0 else None
        edge = round(cal_prob - (1.0 / odds_f), 4) if odds_f else None

        cands_ou.append(
            RolloverCandidate(
                match_id=str(r.get("match_id") or ""),
                home=str(r.get("home") or ""),
                away=str(r.get("away") or ""),
                league_tag=lg,
                kickoff_raw=str(r.get("kickoff_raw") or match_date),
                pick=pick,
                model_prob=round(cal_prob, 3),
                raw_prob=round(raw_prob, 3),
                implied_odds=odds_f,
                market_edge=edge,
                league_brier=lg_brier,
                league_samples=ou_counts.get(lg, 0),
            )
        )

    # 3. Consolidate: keep at most 1 best pick per match (highest edge if priced, else highest prob)
    best_by_match: dict[str, RolloverCandidate] = {}
    for c in cands_1x2 + cands_ou:
        key = f"{c.home.strip().lower()}::{c.away.strip().lower()}"
        prev = best_by_match.get(key)
        if prev is None:
            best_by_match[key] = c
            continue

        c_score = (c.market_edge is not None, c.market_edge or -9.0, c.model_prob)
        p_score = (prev.market_edge is not None, prev.market_edge or -9.0, prev.model_prob)
        if c_score > p_score:
            best_by_match[key] = c

    return sorted(
        best_by_match.values(),
        key=lambda x: (-x.model_prob, -(x.market_edge or -9.0)),
    )