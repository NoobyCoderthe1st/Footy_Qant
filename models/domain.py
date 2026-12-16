from datetime import datetime
from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, Field, computed_field, model_validator

MarketType = Literal["1X2 - 2UP", "Double Chance", "Over/Under"]
OutcomeType = Literal[
    "Home",
    "Away",
    "Home or Draw",
    "Draw or Away",
    "Home or Away",
    "Over 1.5",
    "Over 2.5",
    "Under 2.5",
]
FormChar = Literal["W", "D", "L"]


class TeamMetrics(BaseModel):
    name: str
    rank: int = Field(ge=1)
    last_5: list[FormChar] = Field(min_length=1, max_length=5)
    last_match_clean_sheet: bool = False
    goals_last_5: int = Field(ge=0, default=5)
    goals_conceded_last_5: int = Field(ge=0, default=5)
    avg_total_goals_last_5: Optional[float] = Field(default=None, ge=0.0)
    over_15_rate_last_5: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    xg_last_5: float = Field(ge=0.0, default=5.0)
    avg_shots_last_5: float = Field(ge=0.0, default=13.0)
    avg_sot_last_5: float = Field(ge=0.0, default=4.5)
    avg_possession_pct: float = Field(ge=0.0, le=100.0, default=50.0)
    dropped_pts_vs_low_blocks_last_3: int = Field(ge=0, le=3, default=0)
    is_pragmatic_low_block: bool = False
    attacking_injuries: int = Field(ge=0, default=0)
    missing_key_spine: bool = False  # Starting GK, primary CB, or sole #6
    home_attack_rate: Optional[float] = None
    home_concede_rate: Optional[float] = None
    away_attack_rate: Optional[float] = None
    away_concede_rate: Optional[float] = None

class ScoutFlags(BaseModel):
    """Qualitative signals populated by engine/ai_scout.py."""
    is_local_derby: bool = False
    favorite_played_away_europe_72h: bool = False
    favorite_has_big_match_within_3d: bool = False
    underdog_new_manager_14d: bool = False
    severe_weather_or_turf: bool = False  # Wind >= 35 km/h, heavy rain, or artificial turf


class MarketContext(BaseModel):
    opening_odds: Optional[Decimal] = Field(default=None, gt=Decimal("1.00"))
    current_odds: Optional[Decimal] = Field(default=None, gt=Decimal("1.00"))
    home_win_odds: Optional[Decimal] = Field(default=None, gt=Decimal("1.00"))
    away_win_odds: Optional[Decimal] = Field(default=None, gt=Decimal("1.00"))


class Fixture(BaseModel):
    fixture_id: str
    league: str
    league_tier: int = Field(ge=1, le=4)
    league_size: int = Field(ge=8, le=24, default=20)
    kickoff: datetime

    home: TeamMetrics
    away: TeamMetrics
    scout: ScoutFlags = Field(default_factory=ScoutFlags)

    # Head-to-head sample
    h2h_played: int = Field(ge=0, default=0)
    h2h_draws: int = Field(ge=0, default=0)
    h2h_underdog_wins_last_3: int = Field(ge=0, le=3, default=0)
    h2h_consecutive_no_draws: int = Field(ge=0, default=0)

    league_avg_home_goals: Optional[float] = None
    league_avg_away_goals: Optional[float] = None

    @computed_field
    @property
    def h2h_draw_rate(self) -> float:
        return round(self.h2h_draws / self.h2h_played, 3) if self.h2h_played else 0.0

    @computed_field
    @property
    def is_relegation_six_pointer(self) -> bool:
        cutoff = self.league_size - 3
        return self.home.rank >= cutoff and self.away.rank >= cutoff
    is_derby: bool = False

    
class Selection(BaseModel):
    fixture: Fixture
    market: MarketType
    outcome: OutcomeType
    specifier: Optional[str] = None
    market_ctx: MarketContext = Field(default_factory=MarketContext)
    rationale: str = Field(default="Clear statistical edge.")

    @model_validator(mode="after")
    def validate_specifier(self) -> "Selection":
        if self.market == "Over/Under" and not self.specifier:
            raise ValueError("Over/Under selections must include a specifier (e.g. 'total=1.5').")
        return self

    @property
    def odds(self) -> Optional[Decimal]:
        return self.market_ctx.current_odds

    def to_booker_dict(self) -> dict[str, str]:
        payload = {
            "home": self.fixture.home.name,
            "away": self.fixture.away.name,
            "market": self.market,
        }
        if self.specifier:
            payload["specifier"] = self.specifier
        payload["outcome"] = self.outcome
        return payload


class RuleResult(BaseModel):
    rule_id: str
    passed: bool
    reason: str


class EvaluationReport(BaseModel):
    selection: Selection
    results: list[RuleResult]

    @computed_field
    @property
    def is_approved(self) -> bool:
        return all(r.passed for r in self.results)

    @computed_field
    @property
    def failed_rules(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed]


class Pick(BaseModel):
    home: str = Field(min_length=2)
    away: str = Field(min_length=2)
    market: MarketType
    outcome: str = Field(min_length=1)
    specifier: Optional[str] = None
    est_odds: float = Field(default=1.20, gt=1.0)
    reasoning: str = ""
    league: Optional[str] = None
    kickoff: Optional[str] = None
    rules_checked: list[str] = Field(default_factory=list)
    event_id: Optional[str] = None

    @model_validator(mode="after")
    def require_specifier_for_totals(self) -> "Pick":
        if "Over/Under" in self.market and not self.specifier:
            raise ValueError(f"Market '{self.market}' requires a specifier (e.g. 'total=1.5').")
        return self
class Rule(BaseModel):
    id: str
    description: str = Field(min_length=5)
    active: bool = True
    source: Literal["manual", "post_mortem"] = "manual"


class Slip(BaseModel):
    id: str
    created_at: str
    picks: list[Pick] = Field(min_length=1)
    booking_code: Optional[str] = None
    audits: list[LegAudit] = Field(default_factory=list)


class LegAudit(BaseModel):
    home: str
    away: str
    market: str = ""
    outcome: str = ""
    final_score: str = "—"
    status: Literal["WON", "LOST", "VOID", "PENDING"] = "PENDING"
    rule_tag: str = ""
    notes: str = ""