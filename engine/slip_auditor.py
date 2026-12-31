import itertools
import math
import os
import time

from typing import Literal, Optional
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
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


class _LegAuditPatch(BaseModel):
    match_num: int
    verified_stats: str = Field(
        description="Concise last 5 form & H2H summary, or 'DATA UNVERIFIED' if uncertain."
    )
    verified_team_news: str = Field(
        description="Confirmed injuries/suspensions & motivation, or 'No major news verified'."
    )
    risk_score: int = Field(ge=1, le=10, description="1 = Ultra Safe, 10 = Pure Gamble")
    verdict: Literal["KEEP", "SWAP MARKET", "CUT"]
    suggested_swap: Optional[str] = None
    reason: str = Field(description="1-sentence objective rationale.")


class _BatchAuditResponse(BaseModel):
    audits: list[_LegAuditPatch]


def run_gemini_slip_audit(
    legs: list[AuditedLeg],
    batch_size: int = 10,
    model_name: str = "gemini-3.5-flash",
) -> tuple[list[AuditedLeg], list[str]]:
    """
    Runs batched Gemini structured audits over AuditedLeg items.
    Preserves exact Python-computed implied_prob and decimal odds.
    Returns (updated_legs, warnings).
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return legs, ["GEMINI_API_KEY missing; kept implied-probability baseline risk scores."]

    client = genai.Client(api_key=api_key)
    by_num: dict[int, AuditedLeg] = {leg.match_num: leg for leg in legs}
    warnings: list[str] = []

    for start in range(0, len(legs), batch_size):
        chunk = legs[start : start + batch_size]
        payload = [
            {
                "match_num": leg.match_num,
                "fixture": f"{leg.home} vs {leg.away}",
                "market": leg.market,
                "specifier": leg.specifier,
                "outcome": leg.outcome,
                "odds": leg.odds,
                "implied_prob_pct": leg.implied_prob,
                "existing_context": leg.verified_stats,
            }
            for leg in chunk
        ]

        prompt = (
            "Act as an objective sports data analyst auditing accumulator legs.\n"
            "Rules:\n"
            "1. Audit EVERY match_num individually; do not skip or group any.\n"
            "2. Do not fabricate stats or injuries. If you cannot verify a stat or team news item, "
            "write 'DATA UNVERIFIED' or 'No major news verified'.\n"
            "3. Keep existing odds and implied_prob_pct unchanged.\n"
            "4. Assign Risk Score (1=Ultra Safe, 10=Pure Gamble), Verdict (KEEP / SWAP MARKET / CUT), "
            "and a concise 1-sentence reason.\n\n"
            f"Matches:\n{payload}"
        )

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_BatchAuditResponse,
                    temperature=0.1,
                ),
            )
            parsed = _BatchAuditResponse.model_validate_json(response.text)
            for patch in parsed.audits:
                if patch.match_num in by_num:
                    orig = by_num[patch.match_num]
                    by_num[patch.match_num] = orig.model_copy(
                        update={
                            "verified_stats": patch.verified_stats,
                            "verified_team_news": patch.verified_team_news,
                            "risk_score": patch.risk_score,
                            "verdict": patch.verdict,
                            "suggested_swap": patch.suggested_swap,
                            "reason": patch.reason,
                        }
                    )
        except Exception as exc:
            warnings.append(f"Batch {start + 1}-{start + len(chunk)} Gemini audit failed: {exc}")

    updated = [by_num[leg.match_num] for leg in legs]
    return updated, warnings


def _generate_with_fallback(
    client,
    prompt: str,
    schema,
    models=("gemini-3.5-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite"),
):
    last_exc = None
    for model_name in models:
        for attempt in range(2):
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0.1,
                    ),
                )
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if "503" in msg or "UNAVAILABLE" in msg or "429" in msg:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
    raise last_exc