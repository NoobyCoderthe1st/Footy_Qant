from datetime import datetime, timedelta, timezone
from pathlib import Path

from data import storage
from engine import post_mortem
from engine.backtester import run_walk_forward_backtest


def test_build_date_chunks_splits_distant_dates_within_v4_limit() -> None:
    d1 = datetime(2026, 12, 1, tzinfo=timezone.utc).date()
    d2 = datetime(2026, 12, 4, tzinfo=timezone.utc).date()
    d3 = datetime(2026, 12, 18, tzinfo=timezone.utc).date()
    chunks = post_mortem._build_date_chunks([d1, d2, d3], max_span_days=8)
    assert chunks == [
        ("2026-11-30", "2026-12-05"),
        ("2026-12-17", "2026-12-19"),
    ]


def test_settle_pending_snapshots_batches_v4_handles_fallbacks_and_guards_aet(
    tmp_path: Path, monkeypatch
) -> None:
    db_file = tmp_path / "settle_auto.db"
    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)

    ko_v4 = (now - timedelta(hours=16)).isoformat()         # 2026-12-18T20:00Z
    ko_sr = (now - timedelta(hours=18)).isoformat()         # stored event_id
    ko_espn = (now - timedelta(hours=20)).isoformat()       # ESPN final
    ko_aet = (now - timedelta(hours=22)).isoformat()        # ESPN AET -> needs_review
    ko_void = (now - timedelta(hours=24)).isoformat()       # ESPN postponed -> void_skipped
    ko_future = (now + timedelta(hours=4)).isoformat()      # not_finished_yet
    ko_already = (now - timedelta(days=10)).isoformat()     # already settled across midnight

    # Multiple snapshots for same match (must settle once and preserve event_id)
    storage.record_pick_snapshot(
        {
            "home": "US Lecce",
            "away": "FC Internazionale Milano",
            "kickoff": ko_v4,
            "snapshot_at": (now - timedelta(hours=19)).isoformat(),
            "snapshot_kind": "SCREENED",
            "market": "1X2 - 2UP",
            "outcome": "Away",
            "odds": 1.28,
            "model_prob": 0.80,
            "market_fair_prob": 0.76,
        },
        db_path=db_file,
    )
    storage.record_pick_snapshot(
        {
            "home": "US Lecce",
            "away": "FC Internazionale Milano",
            "kickoff": ko_v4,
            "snapshot_at": (now - timedelta(hours=17)).isoformat(),
            "snapshot_kind": "SCREENED",
            "market": "Double Chance",
            "outcome": "Draw or Away",
            "odds": 1.08,
            "model_prob": 0.93,
            "market_fair_prob": 0.90,
        },
        db_path=db_file,
    )
    storage.record_pick_snapshot(
        {
            "home": "Al Riyadh",
            "away": "Al Ittihad",
            "kickoff": ko_sr,
            "snapshot_at": (now - timedelta(hours=20)).isoformat(),
            "snapshot_kind": "SCREENED",
            "event_id": "sr:match:555",
            "market": "Double Chance",
            "outcome": "Draw or Away",
            "odds": 1.25,
            "model_prob": 0.85,
            "market_fair_prob": 0.80,
        },
        db_path=db_file,
    )
    storage.record_pick_snapshot(
        {
            "home": "Kasimpasa",
            "away": "Fenerbahce",
            "kickoff": ko_espn,
            "snapshot_at": (now - timedelta(hours=22)).isoformat(),
            "snapshot_kind": "SCREENED",
            "market": "Over/Under",
            "outcome": "Over 1.5",
            "specifier": "total=1.5",
            "odds": 1.22,
            "model_prob": 0.82,
            "market_fair_prob": 0.79,
        },
        db_path=db_file,
    )
    storage.record_pick_snapshot(
        {
            "home": "Cup Home",
            "away": "Cup Away",
            "kickoff": ko_aet,
            "snapshot_at": (now - timedelta(hours=24)).isoformat(),
            "snapshot_kind": "SCREENED",
            "market": "1X2 - 2UP",
            "outcome": "Home",
            "odds": 1.70,
            "model_prob": 0.62,
            "market_fair_prob": 0.58,
        },
        db_path=db_file,
    )
    storage.record_pick_snapshot(
        {
            "home": "Snow FC",
            "away": "Rain Utd",
            "kickoff": ko_void,
            "snapshot_at": (now - timedelta(hours=26)).isoformat(),
            "snapshot_kind": "SCREENED",
            "market": "Double Chance",
            "outcome": "Home or Draw",
            "odds": 1.30,
        },
        db_path=db_file,
    )
    storage.record_pick_snapshot(
        {
            "home": "Arsenal",
            "away": "Burnley",
            "kickoff": ko_future,
            "snapshot_at": now.isoformat(),
            "snapshot_kind": "SCREENED",
            "market": "Double Chance",
            "outcome": "Home or Draw",
            "odds": 1.18,
        },
        db_path=db_file,
    )
    storage.record_pick_snapshot(
        {
            "home": "Done Home",
            "away": "Done Away",
            "kickoff": ko_already,
            "snapshot_at": (now - timedelta(days=10, hours=2)).isoformat(),
            "snapshot_kind": "SCREENED",
            "market": "Double Chance",
            "outcome": "Home or Draw",
            "odds": 1.25,
        },
        db_path=db_file,
    )
    # Already settled with kickoff shifted by +1 day (midnight boundary)
    storage.record_settlement(
        "Done Home",
        "Done Away",
        "1-0",
        kickoff=(now - timedelta(days=9)).isoformat(),
        db_path=db_file,
    )

    class FakeFetcher:
        def __init__(self) -> None:
            self.calls = 0

        def fetch_finished_matches_by_date_range(self, d_from: str, d_to: str, force_refresh: bool = True):
            self.calls += 1
            return [
                {
                    "id": 99,
                    "utcDate": ko_v4,
                    "homeTeam": {"shortName": "Lecce", "name": "US Lecce"},
                    "awayTeam": {"shortName": "Inter", "name": "FC Internazionale Milano"},
                    "score": {"duration": "REGULAR", "fullTime": {"home": 0, "away": 2}},
                }
            ]

    class FakeSR:
        def fetch_match_result(self, event_id: str, date_str: str, force_refresh: bool = True):
            if event_id == "sr:match:555":
                return (1, 3, "ENDED")
            return None

    def fake_espn(home: str, away: str, date_str: str, espn_cache, force_refresh: bool = True):
        if home == "Kasimpasa":
            return {"home_score": 1, "away_score": 2, "state": "FINAL", "note": "ESPN #401"}
        if home == "Cup Home":
            return {
                "home_score": 2,
                "away_score": 1,
                "state": "FINAL",
                "note": "ESPN #402 — verify 90m regulation score (FT-AET)",
            }
        if home == "Snow FC":
            return {"home_score": None, "away_score": None, "state": "VOID", "note": "ESPN #403 (POSTPONED)"}
        return None

    fake_fetcher = FakeFetcher()
    monkeypatch.setattr(post_mortem, "fetch_espn_final_score", fake_espn)

    res = post_mortem.settle_pending_snapshots(
        db_path=db_file,
        fetcher=fake_fetcher,
        sr_client=FakeSR(),
        allow_sr_search=False,
        now_utc=now,
    )
    assert fake_fetcher.calls == 1
    assert res["already_settled"] == 1
    assert res["not_finished_yet"] == 1
    assert res["candidates"] == 5
    assert res["settled"] == 3
    assert res["by_source"] == {"auto_fd_v4": 1, "auto_sportradar": 1, "auto_espn": 1}
    assert res["still_pending"] == 0
    assert len(res["void_skipped"]) == 1 and "Snow FC" in res["void_skipped"][0]
    assert len(res["needs_review"]) == 1 and "Cup Home" in res["needs_review"][0]

    # Verify backtester immediately sees all 4 newly settled decision rows (2 Lecce + 1 Riyadh + 1 Kasimpasa)
    rep = run_walk_forward_backtest(db_path=db_file, snapshot_kind="SCREENED", min_train_size=10)
    assert rep.settled_count == 5  # 4 above + 1 Done Home
    assert rep.unsettled_count == 3  # Cup Home, Snow FC, Arsenal (future)