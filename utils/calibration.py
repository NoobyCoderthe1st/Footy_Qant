import math
from decimal import Decimal
from typing import Any, Optional, Sequence

from models.domain import MarketContext, MarketType

DEFAULT_ASSUMED_MARGIN = 0.055  # Typical retail bookmaker overround when opposite odds aren't available
DISAGREEMENT_THRESHOLD = 0.10   # 10 percentage points triggers a missing-info warning


def _validate_odds(odds: Sequence[float]) -> list[float]:
    cleaned = [float(o) for o in odds]
    if len(cleaned) < 2:
        raise ValueError("De-vigging requires at least two market outcomes.")
    for o in cleaned:
        if not math.isfinite(o) or o <= 1.0:
            raise ValueError(f"Decimal odds must be finite and > 1.0, got {o}.")
    return cleaned


def devig_multiplicative(odds: Sequence[float]) -> list[float]:
    """Proportional normalization baseline (p_i = q_i / sum(q))."""
    vals = _validate_odds(odds)
    raw_q = [1.0 / o for o in vals]
    total = sum(raw_q)
    return [q / total for q in raw_q]


def devig_power(odds: Sequence[float], max_iter: int = 100) -> list[float]:
    """Power-method de-vigging: solves sum((1/o_i)^k) = 1 to reduce favorite-longshot bias."""
    vals = _validate_odds(odds)
    raw_q = [1.0 / o for o in vals]
    total = sum(raw_q)
    if abs(total - 1.0) < 1e-12:
        return raw_q

    lo, hi = 0.01, 20.0
    if total > 1.0:
        lo = 1.0
    else:
        hi = 1.0

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        s = sum(q**mid for q in raw_q)
        if abs(s - 1.0) < 1e-12:
            return [q**mid for q in raw_q]
        # sum(q^k) strictly decreases with k for 0 < q < 1
        if s > 1.0:
            lo = mid
        else:
            hi = mid

    k = 0.5 * (lo + hi)
    probs = [q**k for q in raw_q]
    norm = sum(probs)
    return [p / norm for p in probs]


def devig_shin(odds: Sequence[float], max_iter: int = 100) -> list[float]:
    """Shin (1993) insider-trading de-vigging for 2-way, 3-way, or N-way markets."""
    vals = _validate_odds(odds)
    raw_q = [1.0 / o for o in vals]
    s = sum(raw_q)
    if s <= 1.0 + 1e-12:
        return [q / s for q in raw_q]

    def _shin_probs(z: float) -> list[float]:
        denom = 2.0 * (1.0 - z)
        return [
            (math.sqrt(z * z + 4.0 * (1.0 - z) * (q * q) / s) - z) / denom
            for q in raw_q
        ]

    lo, hi = 0.0, 1.0 - 1e-9
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        probs = _shin_probs(mid)
        total_p = sum(probs)
        if abs(total_p - 1.0) < 1e-12:
            return probs
        if total_p > 1.0:
            lo = mid
        else:
            hi = mid

    probs = _shin_probs(0.5 * (lo + hi))
    norm = sum(probs)
    return [p / norm for p in probs]


def single_side_fair_prob_estimate(
    odds: float,
    assumed_margin: float = DEFAULT_ASSUMED_MARGIN,
) -> float:
    """Approximate fair prob when only one leg's odds are available (proportional margin discount)."""
    if not math.isfinite(odds) or odds <= 1.0:
        raise ValueError(f"Odds must be > 1.0, got {odds}.")
    raw_q = 1.0 / float(odds)
    return max(0.01, min(0.99, raw_q / (1.0 + assumed_margin)))


def market_fair_prob_from_context(
    market_ctx: MarketContext,
    market: MarketType,
    outcome: str,
    fallback_odds: Optional[Decimal] = None,
    assumed_margin: float = DEFAULT_ASSUMED_MARGIN,
) -> tuple[Optional[float], str]:
    """
    Computes market-fair probability and labels exactness:
    ('power' | 'power_1x2_derived' | 'approx_margin' | 'unavailable').
    """
    cur = market_ctx.current_odds or fallback_odds
    opp = market_ctx.opposite_odds
    out_l = outcome.strip().lower()

    # Exact 2-way de-vig when opposite side is present
    if cur is not None and opp is not None:
        return devig_power([float(cur), float(opp)])[0], "power"

    # Exact 3-way de-vig when full 1X2 book is present
    h_o, d_o, a_o = market_ctx.home_win_odds, market_ctx.draw_odds, market_ctx.away_win_odds
    if h_o is not None and d_o is not None and a_o is not None:
        p_h, p_d, p_a = devig_power([float(h_o), float(d_o), float(a_o)])
        if "1x2" in market.lower():
            if out_l == "home":
                return p_h, "power"
            if out_l == "away":
                return p_a, "power"
        elif market == "Double Chance":
            if out_l == "home or draw":
                return p_h + p_d, "power_1x2_derived"
            if out_l == "draw or away":
                return p_d + p_a, "power_1x2_derived"
            if out_l == "home or away":
                return p_h + p_a, "power_1x2_derived"

    if cur is not None:
        return single_side_fair_prob_estimate(float(cur), assumed_margin=assumed_margin), "approx_margin"
    return None, "unavailable"


def evaluate_market_disagreement(
    p_model: float,
    p_market_fair: Optional[float],
    odds: Optional[float],
    lineup_confirmed: bool = False,
    threshold: float = DISAGREEMENT_THRESHOLD,
) -> dict[str, Any]:
    """
    Compares standalone model probability against fair market probability,
    computes a conservative Bayesian blend, and flags large divergences as missing-info alarms.
    """
    if p_market_fair is None:
        return {
            "gap": None,
            "blended_prob": p_model,
            "blended_ev": (p_model * odds - 1.0) if odds else None,
            "alarm": False,
            "alarm_label": "",
        }

    gap = p_model - p_market_fair
    weight = 0.35 if lineup_confirmed else 0.20
    blended = weight * p_model + (1.0 - weight) * p_market_fair
    blended_ev = (blended * odds - 1.0) if odds else None
    alarm = abs(gap) >= threshold
    alarm_label = f"MISSING_INFO_ALARM ({gap:+.1%} vs mkt)" if alarm else ""

    return {
        "gap": round(gap, 4),
        "blended_prob": round(blended, 4),
        "blended_ev": round(blended_ev, 4) if blended_ev is not None else None,
        "alarm": alarm,
        "alarm_label": alarm_label,
    }


def brier_score(prob: float, outcome: int) -> float:
    """Binary Brier score (0 = perfect, 0.25 = coin-flip baseline)."""
    p = max(0.0, min(1.0, float(prob)))
    y = 1.0 if outcome else 0.0
    return (p - y) ** 2


def log_loss(prob: float, outcome: int, eps: float = 1e-6) -> float:
    """Binary cross-entropy / log loss (lower is better; 0.693 = coin-flip baseline)."""
    p = max(eps, min(1.0 - eps, float(prob)))
    y = 1.0 if outcome else 0.0
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def ranked_probability_score(probs: Sequence[float], outcome_index: int) -> float:
    """Ordered 3-way (or R-way) Ranked Probability Score; lower is better."""
    r = len(probs)
    if r < 2 or not (0 <= outcome_index < r):
        raise ValueError("Invalid probability vector or outcome_index for RPS.")
    cum_p = 0.0
    cum_y = 0.0
    total = 0.0
    for idx in range(r - 1):
        cum_p += float(probs[idx])
        cum_y += 1.0 if idx == outcome_index else 0.0
        total += (cum_p - cum_y) ** 2
    return total / (r - 1)


def compute_clv(
    pick_odds: Optional[float],
    closing_fair_prob: Optional[float] = None,
    closing_odds: Optional[float] = None,
) -> tuple[Optional[float], bool]:
    """
    Returns (clv_decimal, is_fair_clv).
    Fair CLV = pick_odds * closing_fair_prob - 1 (preferred, margin-invariant).
    Fallback raw CLV = pick_odds / closing_odds - 1.
    """
    if pick_odds is None or pick_odds <= 1.0:
        return None, False
    if closing_fair_prob is not None and 0.0 < closing_fair_prob < 1.0:
        return (pick_odds * closing_fair_prob) - 1.0, True
    if closing_odds is not None and closing_odds > 1.0:
        return (pick_odds / closing_odds) - 1.0, False
    return None, False


def build_calibration_table(observations: Sequence[tuple[float, int]]) -> list[dict[str, Any]]:
    """Groups (predicted_prob, won_0_or_1) pairs into calibration reliability buckets."""
    buckets: list[tuple[str, float, float]] = [
        ("0–50%", 0.0, 0.50),
        ("50–60%", 0.50, 0.60),
        ("60–70%", 0.60, 0.70),
        ("70–80%", 0.70, 0.80),
        ("80–90%", 0.80, 0.90),
        ("90–100%", 0.90, 1.01),
    ]
    rows: list[dict[str, Any]] = []
    for label, lo, hi in buckets:
        items = [(p, y) for p, y in observations if lo <= p < hi]
        if not items:
            continue
        avg_p = sum(p for p, _ in items) / len(items)
        hit = sum(y for _, y in items) / len(items)
        rows.append(
            {
                "Bucket": label,
                "Count": len(items),
                "Avg Pred %": round(avg_p * 100.0, 1),
                "Actual Hit %": round(hit * 100.0, 1),
                "Gap %": round((hit - avg_p) * 100.0, 1),
            }
        )
    return rows