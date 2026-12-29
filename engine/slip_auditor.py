import itertools
import math
from typing import Literal, Optional

from pydantic import BaseModel, Field

Verdict = Literal["KEEP", "SWAP MARKET", "CUT"]


class AuditedLeg(BaseModel):
    match_num: int
    event_id: str
    match_key: str
    kickoff: str
    home: str
    away: str
    league: str = ""
    market: str
    specifier: str = ""
    outcome: str
    odds: float
    implied_prob: float = Field(description="Exact (1 / odds) * 100")
    verified_stats: str = Field(description="Last 5 form + H2H summary, or DATA UNVERIFIED")
    verified_team_news: str = Field(description="Confirmed injuries/suspensions + motivation")
    risk_score: int = Field(ge=1, le=10, description="1=Ultra Safe, 10=Pure Gamble")
    verdict: Verdict
    suggested_swap: Optional[str] = None
    reason: str = Field(description="Concise 1-sentence verdict rationale")


class TrimmedSlipResult(BaseModel):
    surviving: list[AuditedLeg]
    cut: list[AuditedLeg]
    original_odds: float
    final_odds: float
    target_odds: float
    tier_log: list[str]


def _product(legs: list[AuditedLeg]) -> float:
    return math.prod(leg.odds for leg in legs) if legs else 1.0


def trim_slip_to_target_odds(
    legs: list[AuditedLeg],
    min_odds: float = 450.0,
    max_odds: float = 550.0,
    target_odds: float = 500.0,
) -> TrimmedSlipResult:
    """
    Prunes highest Risk Score legs first until combined odds land inside
    [min_odds, max_odds], choosing the closest subset to target_odds.
    """
    original_odds = _product(legs)
    surviving = list(legs)
    cut: list[AuditedLeg] = []
    tier_log: list[str] = [f"Original ({len(surviving)} legs): {original_odds:,.2f}"]

    for tier in range(10, 0, -1):
        current = _product(surviving)
        if current <= max_odds:
            break

        tier_legs = [leg for leg in surviving if leg.risk_score == tier]
        if not tier_legs:
            continue

        rest = [leg for leg in surviving if leg.risk_score != tier]
        rest_prod = _product(rest)

        # If dropping the entire tier still leaves us above max_odds, drop all of them
        if rest_prod > max_odds:
            surviving = rest
            cut.extend(tier_legs)
            tier_log.append(
                f"Dropped Risk {tier} ({len(tier_legs)} legs) -> {rest_prod:,.2f} ({len(surviving)} legs)"
            )
            continue

        # Otherwise, find the smallest subset of this tier to drop that lands closest to target_odds
        best_keep: Optional[list[AuditedLeg]] = None
        best_dist = float("inf")

        for k in range(1, len(tier_legs) + 1):
            for drop_combo in itertools.combinations(tier_legs, k):
                drop_ids = {l.match_num for l in drop_combo}
                kept_from_tier = [l for l in tier_legs if l.match_num not in drop_ids]
                cand_prod = rest_prod * _product(kept_from_tier)
                if min_odds <= cand_prod <= max_odds:
                    dist = abs(cand_prod - target_odds)
                    if dist < best_dist:
                        best_dist = dist
                        best_keep = kept_from_tier

        # Fallback if no combo hits [min_odds, max_odds] strictly: closest under max_odds
        if best_keep is None:
            for k in range(1, len(tier_legs) + 1):
                for drop_combo in itertools.combinations(tier_legs, k):
                    drop_ids = {l.match_num for l in drop_combo}
                    kept_from_tier = [l for l in tier_legs if l.match_num not in drop_ids]
                    cand_prod = rest_prod * _product(kept_from_tier)
                    if cand_prod <= max_odds and abs(cand_prod - target_odds) < best_dist:
                        best_dist = abs(cand_prod - target_odds)
                        best_keep = kept_from_tier

        kept_ids = {l.match_num for l in (best_keep or [])}
        dropped_here = [l for l in tier_legs if l.match_num not in kept_ids]
        surviving = rest + (best_keep or [])
        cut.extend(dropped_here)
        tier_log.append(
            f"Pruned {len(dropped_here)} from Risk {tier} -> {_product(surviving):,.2f} ({len(surviving)} legs)"
        )
        break

    surviving.sort(key=lambda x: x.match_num)
    cut.sort(key=lambda x: x.match_num)
    return TrimmedSlipResult(
        surviving=surviving,
        cut=cut,
        original_odds=original_odds,
        final_odds=_product(surviving),
        target_odds=target_odds,
        tier_log=tier_log,
    )