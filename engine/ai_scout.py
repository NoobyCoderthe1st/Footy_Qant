import os
import re
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from models.domain import Fixture, ScoutFlags, Selection


class ScoutOutput(BaseModel):
    scout: ScoutFlags = Field(default_factory=ScoutFlags)
    home_missing_key_spine: bool = False
    away_missing_key_spine: bool = False
    home_attacking_injuries: int = Field(ge=0, default=0)
    away_attacking_injuries: int = Field(ge=0, default=0)
    summary: str = "No major qualitative red flags found."


def _form_points(last_5: list[str]) -> int:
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


class AIScout:
    def __init__(
        self, api_key: Optional[str] = None, model: Optional[str] = None
    ) -> None:
        load_dotenv(override=False)  # Preserves system Windows env vars if already set
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None

    def enrich_fixture(self, fixture: Fixture) -> tuple[Fixture, str]:
        """Uses Gemini + Google Search to populate ScoutFlags and key injury metrics."""
        if self.client is None:
            return fixture, "Skipped AI Scout (GEMINI_API_KEY not set)."

        match_date = fixture.kickoff.strftime("%Y-%m-%d")
        prompt = (
            f"Search live football news for {fixture.home.name} vs {fixture.away.name} "
            f"in {fixture.league} on {match_date}. Return ONLY a valid JSON object matching:\n"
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
            '  "summary": "One concise sentence under 140 chars."\n'
            "}"
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                ),
            )
            raw_text = response.text or ""
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if not match:
                return fixture, "AI Scout returned non-JSON text; kept defaults."

            parsed = ScoutOutput.model_validate_json(match.group(0))
            fixture.scout = parsed.scout
            fixture.home.missing_key_spine = parsed.home_missing_key_spine
            fixture.away.missing_key_spine = parsed.away_missing_key_spine
            fixture.home.attacking_injuries = parsed.home_attacking_injuries
            fixture.away.attacking_injuries = parsed.away_attacking_injuries
            return fixture, parsed.summary
        except Exception as exc:
            return fixture, f"AI Scout fallback ({exc})."