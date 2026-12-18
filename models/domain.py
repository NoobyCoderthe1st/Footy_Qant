from datetime import datetime
from decimal import Decimal
from typing import Literal, Optional, TypeAlias

from pydantic import BaseModel, Field, computed_field, model_validator
from typing import Literal, Optional
from pydantic import BaseModel, Field

MarketType: TypeAlias = Literal["1X2 - 2UP", "Double Chance", "Over/Under"]
OutcomeType: TypeAlias = Literal[
    "Home",
    "Away",
    "Home or Draw",
    "Draw or Away",
    "Home or Away",
    "Over 1.5",
    "Over 2.5",
    "Under 2.5",
]
FormChar: TypeAlias = Literal["W", "D", "L"]
PlayerPosition: TypeAlias = Literal["GK", "DEF", "MID", "FWD"]
AbsenceStatus: TypeAlias = Literal["OUT", "SUSPENDED", "DOUBTFUL"]
LineupStatus: TypeAlias = Literal["UNCONFIRMED", "PREDICTED", "CONFIRMED"]


class PlayerAbsence(BaseModel):
    """Structured pre-match player absence weighted by role, output share, and deputy quality."""

    name: str = Field(min_length=1)
    position: PlayerPosition = "MID"
    status: AbsenceStatus = "OUT"
    reason: Optional[str] = None
    minutes_share: float = Field(default=0.70, ge=0.0, le=1.0)
    goal_involvement_share: float = Field(default=0.0, ge=0.0, le=1.0)
    player_rating: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    replacement_quality: float = Field(default=0.55, ge=0.0, le=1.0)

StakesLabel = Literal[
    "MUST_WIN",
    "HIGH_STAKES",
    "NORMAL",
    "DRAW_SUFFICES",
    "DEAD_RUBBER",
    "UNKNOWN",
]
TieFormat = Literal["LEAGUE", "CUP_SINGLE", "TWO_LEG_FIRST", "TWO_LEG_SECOND", "FRIENDLY"]


class TeamMatchContext(BaseModel):
    games_last_14d: Optional[int] = Field(default=None, ge=0)
    games_last_7d: Optional[int] = Field(default=None, ge=0)
    next_match_days: Optional[int] = Field(default=None, ge=0)
    next_match_higher_priority: bool = False
    next_match_label: str = ""
    stakes: StakesLabel = "UNKNOWN"
    games_remaining: Optional[int] = Field(default=None, ge=0)
    points_to_target: Optional[int] = None
    rotation_risk: float = Field(default=0.0, ge=0.0, le=1.0)
    regular_starters_dropped: Optional[int] = Field(default=None, ge=0, le=11)
    unexplained_drops: Optional[int] = Field(default=None, ge=0, le=11)
    history_matches_checked: int = Field(default=0, ge=0)
    new_manager_games: Optional[int] = Field(default=None, ge=0)
    long_travel_flag: bool = False

    
class FixtureContext(BaseModel):
    tie_format: TieFormat = "LEAGUE"
    aggregate_diff_home: Optional[int] = None  # home agg minus away agg entering 2nd leg
    mutual_draw_benefit: bool = False
    weather_or_pitch_risk: bool = False
    context_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    home: TeamMatchContext = Field(default_factory=TeamMatchContext)
    away: TeamMatchContext = Field(default_factory=TeamMatchContext)
    evidence_notes: list[str] = Field(default_factory=list)  # strictly from AIScout/manual
    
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
    lineup_xi: list[str] = Field(default_factory=list)
    xg_for_pg: Optional[float] = None
    xg_against_pg: Optional[float] = None
    
    # Legacy aggregate counters (kept in sync with structured absences)
    attacking_injuries: int = Field(ge=0, default=0)
    missing_key_spine: bool = False  # Starting GK, primary CB, or sole #6

    # Venue-split rates
    home_attack_rate: Optional[float] = None
    home_concede_rate: Optional[float] = None
    away_attack_rate: Optional[float] = None
    away_concede_rate: Optional[float] = None

    # Frontier availability & lineup continuity telemetry
    absences: list[PlayerAbsence] = Field(default_factory=list)
    lineup_status: LineupStatus = "UNCONFIRMED"
    confirmed_starters_count: Optional[int] = Field(default=None, ge=0, le=11)
    rest_days: Optional[int] = Field(default=None, ge=0)
    rotation_risk: bool = False

    @model_validator(mode="after")
    def sync_availability_aggregates(self) -> "TeamMetrics":
        if self.absences:
            definite = [p for p in self.absences if p.status in ("OUT", "SUSPENDED")]
            att_out = sum(
                1
                for p in definite
                if p.position in ("FWD", "MID") and p.goal_involvement_share >= 0.10
            )
            if self.attacking_injuries == 0 and att_out > 0:
                self.attacking_injuries = att_out

            spine_out = any(
                p.position in ("GK", "DEF") and p.minutes_share >= 0.50 for p in definite
            )
            if spine_out:
                self.missing_key_spine = True

        if self.confirmed_starters_count is not None and self.confirmed_starters_count <= 7:
            self.rotation_risk = True

        return self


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
    draw_odds: Optional[Decimal] = Field(default=None, gt=Decimal("1.00"))
    away_win_odds: Optional[Decimal] = Field(default=None, gt=Decimal("1.00"))
    opposite_odds: Optional[Decimal] = Field(default=None, gt=Decimal("1.00"))


class Fixture(BaseModel):
    fixture_id: str
    league: str
    league_tier: int = Field(ge=1, le=4)
    league_size: int = Field(ge=8, le=36, default=20)
    data_quality: Literal["verified", "partial", "missing"] = "verified"
    kickoff: datetime
    is_derby: bool = False
    context: FixtureContext = Field(default_factory=FixtureContext)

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
        if self.league_size > 24:
            return False
        cutoff = self.league_size - 3
        return self.home.rank >= cutoff and self.away.rank >= cutoff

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
    model_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    market_fair_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    opening_odds: Optional[float] = Field(default=None, gt=1.0)
    closing_odds: Optional[float] = Field(default=None, gt=1.0)
    closing_fair_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    disagreement_flag: bool = False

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


class LegAudit(BaseModel):
    home: str
    away: str
    market: str = ""
    outcome: str = ""
    final_score: str = "—"
    status: Literal["WON", "LOST", "VOID", "PENDING"] = "PENDING"
    rule_tag: str = ""
    notes: str = ""
    model_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    market_fair_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    closing_odds: Optional[float] = Field(default=None, gt=1.0)
    closing_fair_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class Slip(BaseModel):
    id: str
    created_at: str
    picks: list[Pick] = Field(min_length=1)
    booking_code: Optional[str] = None
    audits: list[LegAudit] = Field(default_factory=list)