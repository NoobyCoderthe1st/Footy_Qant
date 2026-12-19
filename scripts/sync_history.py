from datetime import date, timedelta

from data.fetcher import FootballDataFetcher
from data.storage import upsert_historical_result


def sync_recent_results(days_back: int = 90) -> int:
    """Backfills FINISHED matches from football-data.org into SQLite historical_results."""
    fetcher = FootballDataFetcher()
    end = date.today()
    start = end - timedelta(days=days_back)
    saved = 0
    curr = start

    while curr <= end:
        chunk_end = min(end, curr + timedelta(days=9))
        matches = fetcher.fetch_finished_matches_by_date_range(
            curr.isoformat(),
            chunk_end.isoformat(),
            force_refresh=False,
        )
        for raw in matches:
            score = (raw.get("score") or {}).get("fullTime") or {}
            hg, ag = score.get("home"), score.get("away")
            if hg is None or ag is None:
                continue
            league = (raw.get("competition") or {}).get("name") or "Unknown"
            home = (raw.get("homeTeam") or {}).get("shortName") or (raw.get("homeTeam") or {}).get("name") or ""
            away = (raw.get("awayTeam") or {}).get("shortName") or (raw.get("awayTeam") or {}).get("name") or ""
            kickoff = raw.get("utcDate") or ""
            if home and away and kickoff:
                upsert_historical_result(league, home, away, kickoff, int(hg), int(ag), source="fd_v4")
                saved += 1
        curr = chunk_end + timedelta(days=1)

    return saved


if __name__ == "__main__":
    count = sync_recent_results(days_back=90)
    print(f"Synced {count} finished match(es) into historical_results.")