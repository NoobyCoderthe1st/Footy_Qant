import json
import os
from collections.abc import Sequence
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from models.domain import (
    AbsenceStatus,
    Fixture,
    PlayerAbsence,
    PlayerPosition,
    ScoutFlags,
    Selection,
    TeamMetrics,
)


class ScoutPlayerOut(BaseModel):
    name: str
    position: PlayerPosition = "MID"
    status: AbsenceStatus = "OUT"
    goal_involvement_share: float = Field(default=0.15, ge=0.0, le=0.5)


class ScoutOutput(BaseModel):
    scout: ScoutFlags = Field(default_factory=ScoutFlags)
    home_missing_key_spine: bool = False
    away_missing_key_spine: bool = False
    home_attacking_injuries: int = Field(ge=0, default=0)
    away_attacking_injuries: int = Field(ge=0, default=0)
    home_absences: list[ScoutPlayerOut] = Field(default_factory=list)
    away_absences: list[ScoutPlayerOut] = Field(default_factory=list)
    summary: str = "No major qualitative red flags found."


def _form_points(last_5: Sequence[str]) -> int:
    pts = {"W": 3, "D": 1, "L": 0}
    return sum(pts.get(ch, 0) for ch in last_5)


def propose_selection(fixture: Fixture) -> Optional[Selection]:
    """Proposes the highest-edge market using rank gap, L5 form points, and real O1.5 tempo."""
    if fixture.is_relegation_six_pointer:
        return None

    h, a = fixture.home, fixture.away
    rank_gap = a.rank - h.rank  # Positive = Home ranked higher
    h_pts, a_pts = _form_points(h.last_5), _form_points(a.last_5)
    h_losses, a_losses = h.last_5.count("L"), a.last_5.count("L")

    # 1. Straight 2UP Banker (dominant Tier 1 mismatch + clean form + low H2H draw rate)
    if (
        fixture.league_tier == 1
        and fixture.h2h_draw_rate < 0.35
        and ((rank_gap >= 10) or (rank_gap >= 8 and h_pts - a_pts >= 6))
        and h_losses <= 1
    ):
        return Selection(
            fixture=fixture,
            market="1X2 - 2UP",
            outcome="Home",
            rationale=f"Home mismatch: rank {h.rank} vs {a.rank}, L5 pts {h_pts} vs {a_pts}.",
        )

    if (
        fixture.league_tier == 1
        and fixture.h2h_draw_rate < 0.35
        and ((rank_gap <= -10) or (rank_gap <= -8 and a_pts - h_pts >= 6))
        and a_losses <= 1
    ):
        return Selection(
            fixture=fixture,
            market="1X2 - 2UP",
            outcome="Away",
            rationale=f"Away mismatch: rank {a.rank} vs {h.rank}, L5 pts {a_pts} vs {h_pts}.",
        )

    # 2. Double Chance (rank edge OR decisive form edge with low loss rate)
    home_dc_edge = (
        (rank_gap >= 4 and h_pts >= a_pts and h_losses <= 1)
        or (rank_gap >= 2 and (h_pts - a_pts) >= 5 and h_losses <= 1)
        or (h_pts >= 10 and a_losses >= 3)
    )
    if home_dc_edge:
        return Selection(
            fixture=fixture,
            market="Double Chance",
            outcome="Home or Draw",
            rationale=f"Home DC edge: ranks {h.rank} vs {a.rank}, L5 pts {h_pts} vs {a_pts}.",
        )

    away_dc_edge = (
        (rank_gap <= -5 and a_pts >= h_pts and a_losses <= 1)
        or (rank_gap <= -3 and (a_pts - h_pts) >= 6 and a_losses <= 1)
    )
    if away_dc_edge:
        return Selection(
            fixture=fixture,
            market="Double Chance",
            outcome="Draw or Away",
            rationale=f"Away DC edge: ranks {a.rank} vs {h.rank}, L5 pts {a_pts} vs {h_pts}.",
        )

    # 3. Over 1.5 Goals (only if real finished-match goal tempo qualifies)
    if h.over_15_rate_last_5 is not None and a.over_15_rate_last_5 is not None:
        avg_o15 = (h.over_15_rate_last_5 + a.over_15_rate_last_5) / 2
        avg_gpg = (
            (h.avg_total_goals_last_5 or 0.0) + (a.avg_total_goals_last_5 or 0.0)
        ) / 2
        if avg_o15 >= 0.70 and avg_gpg >= 2.2:
            return Selection(
                fixture=fixture,
                market="Over/Under",
                specifier="total=1.5",
                outcome="Over 1.5",
                rationale=f"Goal tempo edge: {avg_o15:.0%} O1.5 rate, {avg_gpg:.2f} goals/gm.",
            )
        return None  # Skip low-tempo coin flips

    if (h.goals_last_5 + a.goals_last_5) >= 10:
        return Selection(
            fixture=fixture,
            market="Over/Under",
            specifier="total=1.5",
            outcome="Over 1.5",
            rationale="Balanced ranks with solid combined goal output.",
        )

    return None


def _extract_first_json_object(raw_text: str) -> Optional[str]:
    start = raw_text.find("{")
    if start == -1:
        return None
    try:
        _, end = json.JSONDecoder().raw_decode(raw_text, start)
        return raw_text[start:end]
    except json.JSONDecodeError:
        return None


def _merge_team_absences(team: TeamMetrics, scout_items: list[ScoutPlayerOut]) -> None:
    existing = {p.name.lower().strip() for p in team.absences}
    for item in scout_items:
        clean_name = item.name.strip()
        if not clean_name or clean_name.lower() in existing:
            continue
        team.absences.append(
            PlayerAbsence(
                name=clean_name,
                position=item.position,
                status=item.status,
                reason="AI Scout web grounding",
                minutes_share=0.75,
                goal_involvement_share=(
                    item.goal_involvement_share if item.position in ("FWD", "MID") else 0.0
                ),
                replacement_quality=0.55,
            )
        )
        existing.add(clean_name.lower())
        if item.status in ("OUT", "SUSPENDED"):
            if item.position in ("GK", "DEF"):
                team.missing_key_spine = True
            elif item.goal_involvement_share >= 0.10:
                team.attacking_injuries = max(team.attacking_injuries, 1)


class AIScout:
    def __init__(
        self, api_key: Optional[str] = None, model: Optional[str] = None
    ) -> None:
        load_dotenv(override=False)  # Preserves system Windows env vars if already set
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None
        self._quota_exhausted = False

    def enrich_fixture(self, fixture: Fixture) -> tuple[Fixture, str]:
        """Uses Gemini + Google Search to synthesize qualitative flags and supplement absences."""
        if self.client is None:
            return fixture, "Skipped AI Scout (GEMINI_API_KEY not set)."
        if self._quota_exhausted:
            return fixture, "Quota 429 (paused for rest of run — using FotMob/Manual only)"

        match_date = fixture.kickoff.strftime("%Y-%m-%d")
        known_h = [f"{p.name} ({p.status})" for p in fixture.home.absences]
        known_a = [f"{p.name} ({p.status})" for p in fixture.away.absences]
        known_context = ""
        if known_h or known_a:
            known_context = (
                f"Already confirmed unavailable — {fixture.home.name}: {known_h or 'none'}; "
                f"{fixture.away.name}: {known_a or 'none'}. Only add OTHER confirmed key absences.\n"
            )

        prompt = (
            f"Search live football team news, suspensions, and injuries for {fixture.home.name} vs "
            f"{fixture.away.name} in {fixture.league} on {match_date}.\n"
            f"{known_context}"
            "Return ONLY a valid JSON object matching:\n"
            "{\n"
            '  "scout": {\n'
            '    "is_local_derby": bool,\n'
            '    "favorite_played_away_europe_72h": bool,\n'
            '    "favorite_has_big_match_within_3d": bool,\n'
            '    "underdog_new_manager_14d": bool,\n'
            '    "severe_weather_or_turf": bool\n'
            "  },\n"
            '  "home_missing_key_spine": bool,\n'
            '  "away_missing_key_spine": bool,\n'
            '  "home_attacking_injuries": int,\n'
            '  "away_attacking_injuries": int,\n'
            '  "home_absences": [{"name": str, "position": "GK|DEF|MID|FWD", "status": "OUT|SUSPENDED|DOUBTFUL", "goal_involvement_share": float}],\n'
            '  "away_absences": [{"name": str, "position": "GK|DEF|MID|FWD", "status": "OUT|SUSPENDED|DOUBTFUL", "goal_involvement_share": float}],\n'
            '  "summary": "One concise sentence under 140 chars."\n'
            "}"
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.1,
                ),
            )

            raw_text = response.text or ""
            json_blob = _extract_first_json_object(raw_text)
            if not json_blob:
                return fixture, "AI Scout returned non-JSON text; kept defaults."

            parsed = ScoutOutput.model_validate_json(json_blob)
            if fixture.is_derby:
                parsed.scout.is_local_derby = True
            fixture.scout = parsed.scout
            if parsed.scout.is_local_derby:
                fixture.is_derby = True

            fixture.home.missing_key_spine = (
                fixture.home.missing_key_spine or parsed.home_missing_key_spine
            )
            fixture.away.missing_key_spine = (
                fixture.away.missing_key_spine or parsed.away_missing_key_spine
            )
            fixture.home.attacking_injuries = max(
                fixture.home.attacking_injuries, parsed.home_attacking_injuries
            )
            fixture.away.attacking_injuries = max(
                fixture.away.attacking_injuries, parsed.away_attacking_injuries
            )

            _merge_team_absences(fixture.home, parsed.home_absences)
            _merge_team_absences(fixture.away, parsed.away_absences)

            return fixture, parsed.summary
        except Exception as exc:
            err_msg = str(exc)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                self._quota_exhausted = True
                return fixture, "Quota 429 (free-tier limit reached — using FotMob/Manual only)"
            return fixture, f"AI Scout fallback ({err_msg[:120]})"