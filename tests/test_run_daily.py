from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from booker.odds_auditor import AuditedLeg
from data import storage
from engine.rules import evaluate_selection
from models.domain import Fixture, MarketContext, Selection, TeamMetrics
from scripts.run_daily import run_daily_cycle


def _make_fx(fid: str, home: str, away: str, kickoff: datetime) -> Fixture:
    return Fixture(
        fixture_id=fid,
        league="Serie A",
        league_tier=1,
        league_size=20,
        kickoff=kickoff,
        home=TeamMetrics(
            name=home,
            rank=2,
            last_5=["W", "W", "D", "W", "W"],
            home_attack_rate=2.2,
            home_concede_rate=0.7,
            lineup_status="CONFIRMED",
        ),
        away=TeamMetrics(
            name=away,
            rank=17,
            last_5=["L", "D", "L", "L", "W"],
            away_attack_rate=0.8,
            away_concede_rate=2.0,
            lineup_status="CONFIRMED",
        ),
    )


def test_run_daily_window_filters_before_cap_isolates_errors_and_logs_closing_line(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "daily.db"
    now = datetime(2026, 12, 18, 17, 30, tzinfo=timezone.utc)
    ko_soon = now + timedelta(minutes=50)   # inside 1.5h window & 90m closing window
    ko_later = now + timedelta(hours=5)     # outside 1.5h window
    ko_past = now - timedelta(minutes=30)   # already kicked off

    fx_soon = _make_fx("fd:1", "Frosinone", "Lazio", ko_soon)
    fx_err = _make_fx("espn:2", "Broken FC", "Other FC", now + timedelta(minutes=70))
    fx_later = _make_fx("fd:3", "Lecce", "Inter", ko_later)
    fx_past = _make_fx("fd:4", "Started FC", "Done FC", ko_past)

    class FakeFetcher:
        def fetch_raw_fixtures(self, date_str: str):
            return [
                {"status": "TIMED", "utcDate": ko_later.isoformat(), "id": 3},
                {"status": "TIMED", "utcDate": ko_past.isoformat(), "id": 4},
                {"status": "TIMED", "utcDate": ko_soon.isoformat(), "id": 1},
            ]

        def build_fixture(self, raw: dict, date_str: str):
            return {1: fx_soon, 3: fx_later, 4: fx_past}.get(raw["id"])

    class FakeESPN:
        def fetch_daily_fixtures(self, date_str: str, max_fixtures: int = 20):
            return [fx_err]

    class FakeAvail:
        def enrich_fixture_availability(self, fx: Fixture, date_str: str) -> Fixture:
            if fx.fixture_id == "espn:2":
                raise RuntimeError("transient timeout")
            return fx

    def fake_propose(fx: Fixture):
        return Selection(
            fixture=fx,
            market="Double Chance",
            outcome="Home or Draw",
            odds=Decimal("1.24"),
            market_ctx=MarketContext(
                current_odds=Decimal("1.24"),
                home_win_odds=Decimal("1.50"),
                draw_odds=Decimal("4.20"),
                away_win_odds=Decimal("6.50"),
            ),
        )

    def fake_audit(cands: list[Selection], delay: float = 0.5):
        approved = []
        rejected = []
        for s in cands:
            rep = evaluate_selection(s)
            if s.fixture.fixture_id == "fd:1":
                approved.append(AuditedLeg(report=rep, order_payload={"eventId": "sr:match:1"}))
            else:
                rejected.append(AuditedLeg(report=rep, order_payload=None, lookup_error="not listed"))
        return approved, rejected

    res = run_daily_cycle(
        date_str="2026-12-18",
        max_fixtures=2,
        window_hours=1.5,
        db_path=db_file,
        now_utc=now,
        fetcher=FakeFetcher(),
        espn_client=FakeESPN(),
        avail_client=FakeAvail(),
        propose_fn=fake_propose,
        audit_fn=fake_audit,
        injected_clients=True,
    )

    # Window filter ran before cap: fx_soon kept, fx_later & fx_past dropped, fx_err didn't crash run
    assert res["v4_fixtures"] == 1
    assert res["espn_fixtures"] == 1
    assert res["candidates"] == 2
    assert res["approved"] == 1
    assert res["rejected"] == 1
    assert res["snapshots_saved"] == 2
    assert any("transient timeout" in w for w in res["warnings"])

    snaps = storage.list_pick_snapshots(snapshot_kind="SCREENED", db_path=db_file)
    assert len(snaps) == 2
    cl = storage.get_closing_line(
        "Frosinone", "Lazio", "Double Chance", "Home or Draw", kickoff=ko_soon.isoformat(), db_path=db_file
    )
    assert cl is not None and cl["closing_odds"] == 1.24


def test_run_daily_skip_screen_settles_existing_snapshot(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "settle_only.db"
    now = datetime(2026, 12, 19, 9, 0, tzinfo=timezone.utc)
    ko = now - timedelta(hours=12)

    storage.record_pick_snapshot(
        {
            "home": "Frosinone",
            "away": "Lazio",
            "kickoff": ko.isoformat(),
            "snapshot_at": (ko - timedelta(minutes=30)).isoformat(),
            "snapshot_kind": "SCREENED",
            "market": "Double Chance",
            "outcome": "Draw or Away",
            "odds": 1.32,
            "model_prob": 0.78,
            "market_fair_prob": 0.74,
        },
        db_path=db_file,
    )

    class FakeFetcher:
        def fetch_finished_matches_by_date_range(self, d_from: str, d_to: str, force_refresh: bool = True):
            return [
                {
                    "id": 77,
                    "utcDate": ko.isoformat(),
                    "homeTeam": {"shortName": "Frosinone", "name": "Frosinone Calcio"},
                    "awayTeam": {"shortName": "Lazio", "name": "S.S. Lazio"},
                    "score": {"duration": "REGULAR", "fullTime": {"home": 1, "away": 2}},
                }
            ]

    res = run_daily_cycle(
        date_str="2026-12-19",
        skip_screen=True,
        do_settle=True,
        db_path=db_file,
        now_utc=now,
        fetcher=FakeFetcher(),
        injected_clients=True,
    )
    assert res["screened_fixtures"] == 0
    assert res["settled"] == 1
    assert res["screened_settled"] == 1