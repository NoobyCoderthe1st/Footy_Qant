import time
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from booker.client import fetch_match_quotes
from data.availability_client import FotMobAvailabilityClient
from data.context_client import MatchContextClient
from data.espn_fixture_client import ESPNFixtureClient
from data.fetcher import FootballDataFetcher
from data.fotmob_lineup_client import FotMobLineupClient
from engine.match_analyzer import MarketQuote, MatchAnalysis, analyze_match
from engine.mega_slip_builder import LegCandidate
from engine.quant_model import _is_youth_or_reserve_fixture
from models.domain import Fixture
from utils.team_registry import canonical_pair_key, team_similarity

from engine.pipeline import (
    enrich_fixture,
    is_duplicate_fixture,
    should_skip_fixture as _should_skip_fixture,
    to_utc as _to_utc,
)


@dataclass
class WeekendScanResult:
    dates: list[str]
    discovered_count: int
    shortlisted_count: int
    quoted_count: int
    unquoted_count: int
    analyses: list[MatchAnalysis] = field(default_factory=list)
    leg_pool: list[LegCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def scan_weekend_slate(
    dates: list[str],
    max_shortlist: int = 80,
    delay_sec: float = 0.45,
    model_weight: float = 0.30,
    enrich_availability: bool = True,
    enrich_context: bool = False,
    skip_youth_women_friendlies: bool = True,
    include_push_markets: bool = False,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    now_utc: Optional[datetime] = None,
    # Dependency injection hooks for offline tests
    fetcher: Optional[Any] = None,
    espn_client: Optional[Any] = None,
    avail_client: Optional[Any] = None,
    context_client: Optional[Any] = None,
    quote_fn: Optional[Callable[[Fixture], list[MarketQuote]]] = None,
    injected_clients: bool = False,
    api_football_client: Optional[Any] = None,
) -> WeekendScanResult:
    """
    Two-stage scanner for large weekend slates:
    1. Discover upcoming fixtures across football-data.org + ESPN and deduplicate.
    2. Enrich the shortlist (FotMob availability + Football.com multi-market quotes)
       and export LegCandidate objects for build_mega_slip().
    """
    ref_now = _to_utc(now_utc or datetime.now(timezone.utc))
    clean_dates = [d.strip()[:10] for d in dates if d and d.strip()]
    warnings: list[str] = []

    from data.fotmob_xg_client import FotMobXGClient

    xg_client = FotMobXGClient() if not injected_clients else None

    if not injected_clients:
        if fetcher is None:
            try:
                fetcher = FootballDataFetcher()
            except Exception as exc:
                warnings.append(f"football-data.org init skipped: {exc}")
        if espn_client is None:
            espn_client = ESPNFixtureClient()
        if enrich_availability and avail_client is None:
            avail_client = FotMobAvailabilityClient(fotmob_client=FotMobLineupClient())
        if enrich_context and context_client is None:
            context_client = MatchContextClient()
        if quote_fn is None:
            quote_fn = lambda fx: fetch_match_quotes(fx.home.name, fx.away.name)

    # --- Stage 1: Broad discovery + fuzzy dedup (even-split per-date cap with rollover) ---
    discovered: list[tuple[str, Fixture]] = []
    seen_by_date: dict[str, list[tuple[str, str]]] = {}
    num_dates = len(clean_dates)

    def _try_add(d_str: str, fx: Fixture) -> bool:
        date_iso = _to_utc(fx.kickoff).date().isoformat()
        day_seen = seen_by_date.setdefault(date_iso, [])
        if is_duplicate_fixture(fx.home.name, fx.away.name, day_seen):
            return False
        day_seen.append((fx.home.name, fx.away.name))
        discovered.append((d_str, fx))
        return True

    for d_idx, d_str in enumerate(clean_dates):
        remaining_total = max_shortlist - len(discovered)
        if remaining_total <= 0:
            break
        remaining_dates = num_dates - d_idx
        day_cap = max(1, (remaining_total + remaining_dates - 1) // remaining_dates)
        day_added = 0

        # Primary: football-data.org (12 top competitions)
        if fetcher is not None:
            try:
                raw_matches = fetcher.fetch_raw_fixtures(d_str)
                for raw in raw_matches:
                    if day_added >= day_cap or len(discovered) >= max_shortlist:
                        break
                    if raw.get("status") not in ("SCHEDULED", "TIMED"):
                        continue
                    utc_raw = raw.get("utcDate")
                    if not isinstance(utc_raw, str):
                        continue
                    try:
                        ko_dt = datetime.fromisoformat(utc_raw.replace("Z", "+00:00"))
                    except ValueError:
                        continue
                    if _to_utc(ko_dt) <= ref_now:
                        continue
                    try:
                        fx = fetcher.build_fixture(raw, d_str)
                    except Exception as exc:
                        warnings.append(f"v4 build_fixture ({d_str}): {exc}")
                        continue
                    if fx is None:
                        continue
                    if skip_youth_women_friendlies and _should_skip_fixture(fx):
                        continue
                    if _try_add(d_str, fx):
                        day_added += 1
            except Exception as exc:
                warnings.append(f"football-data.org ({d_str}): {exc}")

        # Secondary: ESPN Soccer API
        if espn_client is not None and day_added < day_cap and len(discovered) < max_shortlist:
            try:
                remaining_for_day = min(day_cap - day_added, max_shortlist - len(discovered))
                espn_fxs = espn_client.fetch_daily_fixtures(
                    d_str, max_fixtures=remaining_for_day
                )
                for fx in espn_fxs:
                    if day_added >= day_cap or len(discovered) >= max_shortlist:
                        break
                    if _to_utc(fx.kickoff) <= ref_now:
                        continue
                    if skip_youth_women_friendlies and _should_skip_fixture(fx):
                        continue
                    if _try_add(d_str, fx):
                        day_added += 1
            except Exception as exc:
                warnings.append(f"ESPN ({d_str}): {exc}")

        # Tertiary (optional): API-Football v3 global discovery plug-in
        if (
            api_football_client is not None
            and getattr(api_football_client, "enabled", False)
            and day_added < day_cap
            and len(discovered) < max_shortlist
        ):
            try:
                remaining_for_day = min(day_cap - day_added, max_shortlist - len(discovered))
                af_fxs = api_football_client.fetch_daily_fixtures(
                    d_str,
                    max_fixtures=remaining_for_day,
                    skip_youth_women_friendlies=skip_youth_women_friendlies,
                )
                for fx in af_fxs:
                    if day_added >= day_cap or len(discovered) >= max_shortlist:
                        break
                    if _to_utc(fx.kickoff) <= ref_now:
                        continue
                    if _try_add(d_str, fx):
                        day_added += 1
            except Exception as exc:
                warnings.append(f"API-Football ({d_str}): {exc}")

    # --- Stage 2: Deep enrichment + multi-market Football.com quotes ---
    analyses: list[MatchAnalysis] = []
    leg_pool: list[LegCandidate] = []
    quoted_count = 0
    unquoted_count = 0
    total = len(discovered)

    for idx, (d_str, fx) in enumerate(discovered):
        label = f"{fx.home.name} vs {fx.away.name}"
        if callable(progress_callback):
            progress_callback(idx, max(1, total), label)

        enr = enrich_fixture(
            fx,
            d_str,
            avail_client=avail_client if enrich_availability else None,
            xg_client=xg_client,
            context_client=context_client if enrich_context else None,
            fetch_recent_rosters=False,
        )
        fx = enr.fixture
        warnings.extend(enr.warnings)
        if (
            enrich_availability
            and avail_client is not None
            and fx.home.lineup_status == "UNCONFIRMED"
            and fx.away.lineup_status == "UNCONFIRMED"
            and enr.fotmob_status
            and enr.fotmob_status not in ("Skipped", "OK")
        ):
            warnings.append(f"avail {label}: {enr.fotmob_status}")


        quotes: list[MarketQuote] = []
        if quote_fn is not None:
            if idx > 0 and delay_sec > 0:
                time.sleep(delay_sec)
            try:
                quotes = quote_fn(fx)
            except Exception as exc:
                unquoted_count += 1
                warnings.append(f"odds {label}: {exc}")
                continue

        if not quotes:
            unquoted_count += 1
            continue

        quoted_count += 1
        analysis = analyze_match(fx, quotes=quotes, model_weight=model_weight)
        analyses.append(analysis)
        leg_pool.extend(
            analysis.to_leg_candidates(
                include_push_markets=include_push_markets,
                require_odds=True,
            )
        )

    if callable(progress_callback):
        progress_callback(total, max(1, total), "Done")

    return WeekendScanResult(
        dates=clean_dates,
        discovered_count=len(discovered),
        shortlisted_count=len(discovered),
        quoted_count=quoted_count,
        unquoted_count=unquoted_count,
        analyses=analyses,
        leg_pool=leg_pool,
        warnings=warnings,
    )