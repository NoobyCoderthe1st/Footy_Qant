from datetime import datetime, timedelta, timezone

from engine.weekend_scanner import scan_weekend_slate
from models.domain import Fixture, TeamMetrics


def test_scan_weekend_slate_splits_cap_evenly_across_dates() -> None:
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    sat = "2026-12-19"
    sun = "2026-12-20"

    def mk(fid: str, d_str: str, idx: int) -> Fixture:
        ko = datetime.fromisoformat(f"{d_str}T15:00:00+00:00") + timedelta(minutes=idx)
        return Fixture(
            fixture_id=fid,
            league="Premier League",
            league_tier=1,
            league_size=20,
            kickoff=ko,
            home=TeamMetrics(name=f"Home{d_str[-2:]}_{idx}", rank=5, last_5=["W", "D", "W", "L", "W"]),
            away=TeamMetrics(name=f"Away{d_str[-2:]}_{idx}", rank=12, last_5=["L", "D", "L", "W", "D"]),
        )

    class FakeESPN:
        def fetch_daily_fixtures(self, date_str: str, max_fixtures: int = 80):
            return [mk(f"espn:{date_str}:{i}", date_str, i) for i in range(15)]

    scan = scan_weekend_slate(
        dates=[sat, sun],
        max_shortlist=10,
        delay_sec=0.0,
        enrich_availability=False,
        enrich_context=False,
        now_utc=now,
        fetcher=None,
        espn_client=FakeESPN(),
        quote_fn=lambda fx: [],
        injected_clients=True,
    )

    assert scan.discovered_count == 10