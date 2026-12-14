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


def propose_selection(fixture: Fixture) -> Optional[Selection]:
    """Deterministically proposes an initial market/outcome from table rank and H2H."""
    if fixture.is_relegation_six_pointer:
        return None

    rank_gap = fixture.away.rank - fixture.home.rank  # Positive = Home ranked higher

    if rank_gap >= 10 and fixture.league_tier == 1 and fixture.h2h_draw_rate < 0.35:
        return Selection(
            fixture=fixture,
            market="1X2 - 2UP",
            outcome="Home",
            rationale=f"Rank {fixture.home.rank} vs {fixture.away.rank} home mismatch.",
        )
    if rank_gap <= -10 and fixture.league_tier == 1 and fixture.h2h_draw_rate < 0.35:
        return Selection(
            fixture=fixture,
            market="1X2 - 2UP",
            outcome="Away",
            rationale=f"Rank {fixture.away.rank} vs {fixture.home.rank} away mismatch.",
        )
    if rank_gap >= 5:
        return Selection(
            fixture=fixture,
            market="Double Chance",
            outcome="Home or Draw",
            rationale=f"Home rank edge ({fixture.home.rank} vs {fixture.away.rank}).",
        )
    if rank_gap <= -5:
        return Selection(
            fixture=fixture,
            market="Double Chance",
            outcome="Draw or Away",
            rationale=f"Away rank edge ({fixture.away.rank} vs {fixture.home.rank}).",
        )

    return Selection(
        fixture=fixture,
        market="Over/Under",
        specifier="total=1.5",
        outcome="Over 1.5",
        rationale="Balanced table ranks; targeting 2+ goals.",
    )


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