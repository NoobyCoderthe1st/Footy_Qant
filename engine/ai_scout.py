import hashlib
import json
import os
import random
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable, Optional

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
from utils.team_registry import canonical_pair_key

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "ai_scout"
_RETRY_IN_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(
    r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE
)
_LIMIT_ZERO_RE = re.compile(r"\blimit[\"']?\s*[:=]\s*0\b", re.IGNORECASE)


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


def _apply_scout_output(fixture: Fixture, parsed: ScoutOutput) -> Fixture:
    scout_copy = parsed.scout.model_copy(deep=True)
    if fixture.is_derby:
        scout_copy.is_local_derby = True
    fixture.scout = scout_copy
    if scout_copy.is_local_derby:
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
    return fixture


def _parse_retry_after_sec(err_msg: str) -> Optional[float]:
    for pat in (_RETRY_IN_RE, _RETRY_DELAY_RE):
        m = pat.search(err_msg)
        if m:
            try:
                val = float(m.group(1))
                return val if val >= 0.0 else None
            except ValueError:
                continue
    return None


def _is_non_retryable_quota_error(err_msg: str, retry_after: Optional[float]) -> bool:
    low = err_msg.lower()
    if _LIMIT_ZERO_RE.search(err_msg):
        return True
    if any(
        tok in low
        for tok in (
            "perday",
            "per day",
            "per_day",
            "requestsperday",
            "daily quota",
            "not available",
            "payment required",
            "402",
            "prepay",
            "billing",
        )
    ):
        return True
    if "grounding" in low and ("quota" in low or "limit" in low or "429" in low):
        return True
    if retry_after is not None and retry_after > 60.0:
        return True
    return False


def _is_retryable_error(err_msg: str) -> bool:
    low = err_msg.lower()
    return any(
        tok in low
        for tok in (
            "429",
            "resource_exhausted",
            "408",
            "500",
            "502",
            "503",
            "504",
            "unavailable",
            "deadline_exceeded",
            "timeout",
        )
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _slug(text: str, max_len: int = 20) -> str:
    return (re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "team")[:max_len]


def _build_client(api_key: str) -> genai.Client:
    # Disable SDK-level blind retries so AIScout controls fail-fast vs backoff timing.
    if hasattr(types, "HttpOptions") and hasattr(types, "HttpRetryOptions"):
        try:
            http_opts = types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1)
            )
            return genai.Client(api_key=api_key, http_options=http_opts)
        except (TypeError, ValueError):
            pass
    return genai.Client(api_key=api_key)


class AIScout:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        cache_ttl_hours: Optional[float] = None,
        max_retries: int = 2,
        initial_backoff_sec: float = 2.0,
        max_retry_wait_sec: float = 20.0,
        min_interval_sec: Optional[float] = None,
        client: Optional[Any] = None,
        clock_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        load_dotenv(override=False)  # Preserves system Windows env vars if already set
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.cache_ttl_sec = (
            float(cache_ttl_hours)
            if cache_ttl_hours is not None
            else float(os.getenv("AISCOUT_CACHE_TTL_HOURS", "6.0"))
        ) * 3600.0
        self.max_retries = max(0, int(max_retries))
        self.initial_backoff_sec = max(0.1, float(initial_backoff_sec))
        self.max_retry_wait_sec = max(1.0, float(max_retry_wait_sec))
        self.min_interval_sec = (
            float(min_interval_sec)
            if min_interval_sec is not None
            else float(os.getenv("GEMINI_MIN_INTERVAL_SEC", "4.0"))
        )
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._last_call_ts: Optional[float] = None
        self._quota_exhausted = False
        self._quota_reason = ""

        if client is not None:
            self.client = client
        elif self.api_key:
            self.client = _build_client(self.api_key)
        else:
            self.client = None

    @property
    def _cooldown_path(self) -> Path:
        return self.cache_dir / "_cooldown.json"

    def _cache_path(self, fixture: Fixture, match_date: str) -> Path:
        h_key, a_key = canonical_pair_key(fixture.home.name, fixture.away.name)
        raw_key = f"{self.model}|{fixture.league.strip().lower()}|{h_key}|{a_key}|{match_date}"
        digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{_slug(h_key)}_{_slug(a_key)}_{match_date}_{digest}.json"

    def _read_cache(self, path: Path) -> Optional[tuple[ScoutOutput, float]]:
        if self.cache_ttl_sec <= 0 or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            cached_at = float(payload["cached_at"])
            age_sec = self._clock() - cached_at
            if age_sec < 0 or age_sec > self.cache_ttl_sec:
                return None
            parsed = ScoutOutput.model_validate(payload["output"])
            return parsed, age_sec
        except Exception:
            return None

    def _write_cache(self, path: Path, parsed: ScoutOutput) -> None:
        if self.cache_ttl_sec <= 0:
            return
        try:
            _atomic_write_json(
                path,
                {
                    "cached_at": self._clock(),
                    "model": self.model,
                    "output": parsed.model_dump(),
                },
            )
        except Exception:
            pass

    def _read_cooldown(self) -> Optional[tuple[float, str]]:
        if not self._cooldown_path.exists():
            return None
        try:
            payload = json.loads(self._cooldown_path.read_text(encoding="utf-8"))
            if payload.get("model") != self.model:
                return None
            remaining = float(payload["retry_after_ts"]) - self._clock()
            if remaining <= 0:
                self._cooldown_path.unlink(missing_ok=True)
                return None
            return remaining, str(payload.get("reason") or "Quota 429 cooldown")
        except Exception:
            return None

    def _write_cooldown(self, duration_sec: float, reason: str) -> None:
        try:
            _atomic_write_json(
                self._cooldown_path,
                {
                    "model": self.model,
                    "retry_after_ts": self._clock() + max(1.0, duration_sec),
                    "reason": reason,
                },
            )
        except Exception:
            pass

    def _clear_cooldown(self) -> None:
        try:
            self._cooldown_path.unlink(missing_ok=True)
        except Exception:
            pass

    def _respect_min_interval(self) -> None:
        if self._last_call_ts is None or self.min_interval_sec <= 0:
            return
        elapsed = self._clock() - self._last_call_ts
        if elapsed < self.min_interval_sec:
            self._sleep(self.min_interval_sec - elapsed)

    def enrich_fixture(
        self, fixture: Fixture, force_refresh: bool = False
    ) -> tuple[Fixture, str]:
        """Uses cached or live Gemini + Google Search grounding to enrich flags and absences."""
        match_date = fixture.kickoff.strftime("%Y-%m-%d")
        cache_path = self._cache_path(fixture, match_date)

        # 1. Serve valid disk cache even if API key is missing or quota is paused
        if not force_refresh:
            cached = self._read_cache(cache_path)
            if cached is not None:
                parsed, age_sec = cached
                _apply_scout_output(fixture, parsed)
                return fixture, f"[cached {int(age_sec // 60)}m] {parsed.summary}"

        if self.client is None:
            return fixture, "Skipped AI Scout (GEMINI_API_KEY not set)."

        if force_refresh:
            self._quota_exhausted = False
            self._quota_reason = ""
            self._clear_cooldown()
        else:
            if self._quota_exhausted:
                return fixture, self._quota_reason or (
                    "Quota 429 (paused for rest of run — using FotMob/Manual only)"
                )
            cd = self._read_cooldown()
            if cd is not None:
                remaining, reason = cd
                self._quota_exhausted = True
                mins = max(1, int(round(remaining / 60.0)))
                self._quota_reason = f"{reason} (~{mins}m cooldown — using FotMob/Manual only)"
                return fixture, self._quota_reason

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

        last_err = ""
        for attempt in range(self.max_retries + 1):
            self._respect_min_interval()
            self._last_call_ts = self._clock()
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
                _apply_scout_output(fixture, parsed)
                self._write_cache(cache_path, parsed)
                self._clear_cooldown()
                return fixture, parsed.summary

            except Exception as exc:
                last_err = str(exc)
                retry_after = _parse_retry_after_sec(last_err)

                # Fail fast on daily cap / limit: 0 / grounding unavailable on free tier
                if _is_non_retryable_quota_error(last_err, retry_after):
                    cooldown_sec = min(max(retry_after or 21600.0, 3600.0), 43200.0)
                    reason = (
                        "Quota 429 (daily/grounding limit — Google Search grounding requires a Paid Tier "
                        "API key on gemini-3.5-flash-lite)"
                        if ("grounding" in last_err.lower() or _LIMIT_ZERO_RE.search(last_err))
                        else "Quota 429 (daily limit reached)"
                    )
                    self._quota_exhausted = True
                    self._quota_reason = f"{reason} — using FotMob/Manual only"
                    self._write_cooldown(cooldown_sec, reason)
                    return fixture, self._quota_reason

                if not _is_retryable_error(last_err):
                    return fixture, f"AI Scout fallback ({last_err[:120]})"

                if attempt >= self.max_retries:
                    if "429" in last_err or "RESOURCE_EXHAUSTED" in last_err:
                        cooldown_sec = max(retry_after or 60.0, 60.0)
                        reason = "Quota 429 (rate limit persisted after retries)"
                        self._quota_exhausted = True
                        self._quota_reason = f"{reason} — using FotMob/Manual only"
                        self._write_cooldown(cooldown_sec, reason)
                        return fixture, self._quota_reason
                    return fixture, f"AI Scout fallback ({last_err[:120]})"

                if retry_after is not None:
                    wait_sec = min(retry_after + 0.5, self.max_retry_wait_sec)
                else:
                    exp_wait = self.initial_backoff_sec * (2 ** attempt)
                    wait_sec = min(exp_wait + random.uniform(0.0, 0.75), self.max_retry_wait_sec)
                self._sleep(wait_sec)

        return fixture, f"AI Scout fallback ({last_err[:120]})"