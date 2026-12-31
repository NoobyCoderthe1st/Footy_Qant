from typing import Optional

from data.aiscore_lineup_client import AiScoreLineupClient
from data.fotmob_lineup_client import FotMobLineupClient, FotMobLineupResult
from models.domain import Fixture


class LineupRouter:
    """
    Primary: AiScore (broader league coverage).
    Secondary: FotMob (reliable __NEXT_DATA__ + season minutes / >45d recency decay).
    """

    def __init__(self) -> None:
        self.aiscore = AiScoreLineupClient()
        self.fotmob = FotMobLineupClient()
        self.last_source: Optional[str] = None
        self.last_error: Optional[str] = None

    def fetch_fixture_lineup(
        self,
        fixture: Fixture,
        date_str: str,
        force_refresh: bool = False,
    ) -> Optional[FotMobLineupResult]:
        # 1. Try AiScore first
        ai_res = self.aiscore.fetch_fixture_lineup(
            fixture, date_str, force_refresh=force_refresh
        )
        if ai_res is not None and (
            ai_res.home_status in ("CONFIRMED", "PREDICTED")
            or ai_res.away_status in ("CONFIRMED", "PREDICTED")
            or ai_res.home_absences
            or ai_res.away_absences
        ):
            self.last_source = "aiscore"
            self.last_error = None
            return ai_res

        # 2. Fall back to FotMob if AiScore 403s, misses the match, or is unconfirmed
        fm_res = self.fotmob.fetch_fixture_lineup(
            fixture, date_str, force_refresh=force_refresh
        )
        if fm_res is not None:
            self.last_source = "fotmob"
            self.last_error = None
            return fm_res

        self.last_source = None
        self.last_error = (
            f"AiScore: {self.aiscore.last_error or 'miss'} | "
            f"FotMob: {self.fotmob.last_error or 'miss'}"
        )
        return None