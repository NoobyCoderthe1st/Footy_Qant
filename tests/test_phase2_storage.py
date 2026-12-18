import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from booker.odds_auditor import AuditedLeg
from data import storage
from engine import slip_builder
from engine.rules import evaluate_selection
from models.domain import (
    Fixture,
    MarketContext,
    Pick,
    Selection,
    Slip,
    TeamMetrics,
)


def _sample_selection(kickoff: datetime) -> Selection:
    fx = Fixture(
        fixture_id="espn:12345",
        league="Premier League",
        league_tier=1,
        league_size=20,
        kickoff=kickoff,
        home=TeamMetrics(
            name="Arsenal",
            rank=2,
            last_5=["W", "W", "D", "W", "W"],
            home_attack_rate=2.2,
            home_concede_rate=0.7,
            lineup_status="PREDICTED",
        ),
        away=TeamMetrics(
            name="Burnley",
            rank=18,
            last_5=["L", "D", "L", "L", "W"],
            away_attack_rate=0.8,
            away_concede_rate=2.0,
            lineup_status="UNCONFIRMED",
        ),
    )
    return Selection(
        fixture=fx,
        market="Double Chance",
        outcome="Home or Draw",
        odds=Decimal("1.25"),
        market_ctx=MarketContext(
            current_odds=Decimal("1.25"),
            opening_odds=Decimal("1.28"),
            home_win_odds=Decimal("1.50"),
            draw_odds=Decimal("4.20"),
            away_win_odds=Decimal("6.50"),
        ),
    )


def test_sqlite_crud_roundtrip_and_custom_json_compat(tmp_path: Path) -> None:
    db_file = tmp_path / "quant.db"
    slip = Slip(
        id="slip_001",
        created_at="2026-12-18T10:00:00+00:00",
        booking_code="ABC123",
        picks=[
            Pick(
                home="Arsenal",
                away="Burnley",
                market="Double Chance",
                outcome="Home or Draw",
                est_odds=1.25,
                model_prob=0.86,
            )
        ],
    )
    storage.append_slip(slip, filepath=db_file)
    loaded = storage.load_slips(filepath=db_file)
    assert len(loaded) == 1
    assert loaded[0].booking_code == "ABC123"
    assert storage.find_slip_by_id("slip_001", filepath=db_file) is not None

    updated = slip.model_copy(update={"booking_code": "XYZ999"})
    assert storage.update_slip_by_id("slip_001", updated, filepath=db_file) is True
    assert storage.find_slip_by_id("slip_001", filepath=db_file).booking_code == "XYZ999"

    assert storage.delete_slip_by_id("slip_001", filepath=db_file) is True
    assert storage.load_slips(filepath=db_file) == []

    # Custom JSON path stays on JSON backend
    custom_json = tmp_path / "custom.json"
    storage.append_slip(slip, filepath=custom_json)
    assert custom_json.exists()
    assert len(storage.load_slips(filepath=custom_json)) == 1


def test_one_time_json_migration_does_not_resurrect_deleted_slips(
    tmp_path: Path, monkeypatch
) -> None:
    legacy_json = tmp_path / "slips_history.json"
    db_file = tmp_path / "footy_quant.db"
    legacy_slip = Slip(
        id="legacy_1",
        created_at="2026-12-17T09:00:00+00:00",
        booking_code="OLD01",
        picks=[
            Pick(
                home="Ajax",
                away="Getafe",
                market="Double Chance",
                outcome="Home or Draw",
                est_odds=1.30,
            )
        ],
    )
    legacy_json.write_text(json.dumps([legacy_slip.model_dump()]), encoding="utf-8")

    monkeypatch.setattr(storage, "DEFAULT_SLIPS_PATH", legacy_json)
    monkeypatch.setenv("FOOTY_DB_PATH", str(db_file))

    first_load = storage.load_slips()
    assert [s.id for s in first_load] == ["legacy_1"]
    assert storage.get_storage_stats()["json_migrated_at"] is not None

    assert storage.delete_slip_by_id("legacy_1") is True
    assert storage.load_slips() == []


def test_snapshots_are_append_only_and_closing_lines_protect_integrity(tmp_path: Path) -> None:
    db_file = tmp_path / "snap.db"
    ko_iso = "2026-12-18T20:00:00+00:00"

    id1 = storage.record_pick_snapshot(
        {
            "home": "Arsenal",
            "away": "Burnley",
            "kickoff": ko_iso,
            "market": "Double Chance",
            "outcome": "Home or Draw",
            "snapshot_kind": "SCREENED",
            "odds": 1.25,
            "model_prob": 0.86,
            "lineup_home": "PREDICTED",
        },
        db_path=db_file,
    )
    id2 = storage.record_pick_snapshot(
        {
            "home": "Arsenal",
            "away": "Burnley",
            "kickoff": ko_iso,
            "market": "Double Chance",
            "outcome": "Home or Draw",
            "snapshot_kind": "SCREENED",
            "odds": 1.22,
            "model_prob": 0.87,
            "lineup_home": "CONFIRMED",
        },
        db_path=db_file,
    )
    assert id2 > id1
    assert len(storage.list_pick_snapshots(db_path=db_file)) == 2

    # True pre-kickoff quote succeeds
    assert (
        storage.record_closing_line(
            "Arsenal", "Burnley", "Double Chance", "Home or Draw",
            closing_odds=1.22, closing_fair_prob=0.84,
            kickoff=ko_iso, captured_at="2026-12-18T19:50:00+00:00",
            source="football_com_live", db_path=db_file,
        )
        is True
    )
    # Post-kickoff auto scrape must not overwrite
    assert (
        storage.record_closing_line(
            "Arsenal", "Burnley", "Double Chance", "Home or Draw",
            closing_odds=1.90, closing_fair_prob=0.50,
            kickoff=ko_iso, captured_at="2026-12-18T20:20:00+00:00",
            source="football_com_live", db_path=db_file,
        )
        is False
    )
    # Manual override wins and auto scrape cannot clobber it
    assert (
        storage.record_closing_line(
            "Arsenal", "Burnley", "Double Chance", "Home or Draw",
            closing_odds=1.24, closing_fair_prob=0.83,
            kickoff=ko_iso, captured_at="2026-12-18T19:55:00+00:00",
            source="manual", force=True, db_path=db_file,
        )
        is True
    )
    assert (
        storage.record_closing_line(
            "Arsenal", "Burnley", "Double Chance", "Home or Draw",
            closing_odds=1.20, closing_fair_prob=0.85,
            kickoff=ko_iso, captured_at="2026-12-18T19:58:00+00:00",
            source="football_com_live", db_path=db_file,
        )
        is False
    )
    stored = storage.get_closing_line(
        "Arsenal", "Burnley", "Double Chance", "Home or Draw", kickoff=ko_iso, db_path=db_file
    )
    assert stored is not None and stored["closing_odds"] == 1.24 and stored["source"] == "manual"


def test_book_audited_legs_filters_missing_payloads_and_logs_snapshot(
    tmp_path: Path, monkeypatch
) -> None:
    db_file = tmp_path / "book.db"
    ko = datetime.now(timezone.utc) + timedelta(hours=3)
    sel = _sample_selection(ko)
    report = evaluate_selection(sel)

    good_leg = AuditedLeg(
        report=report,
        order_payload={"eventId": "sr:match:777", "marketId": "10", "outcomeId": "9"},
    )
    missing_payload_leg = AuditedLeg(report=report, order_payload=None, lookup_error="not found")

    monkeypatch.setattr(slip_builder, "create_booking_code", lambda payloads: "CODE777")
    code = slip_builder.book_audited_legs(
        [good_leg, missing_payload_leg], save_history=True, db_path=db_file
    )
    assert code == "CODE777"

    slips = storage.load_slips(filepath=db_file)
    assert len(slips) == 1
    assert len(slips[0].picks) == 1
    p = slips[0].picks[0]
    assert p.event_id == "sr:match:777"
    assert p.opening_odds == 1.28
    assert p.model_prob is not None and p.market_fair_prob is not None

    snaps = storage.list_pick_snapshots(snapshot_kind="BOOKED", db_path=db_file)
    assert len(snaps) == 1
    assert snaps[0]["slip_id"] == slips[0].id
    assert snaps[0]["mkt_method"] == "power_1x2_derived"


def test_refresh_closing_lines_skips_started_matches_and_updates_pending(
    tmp_path: Path, monkeypatch
) -> None:
    db_file = tmp_path / "clv.db"
    future_ko = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
    past_ko = (datetime.now(timezone.utc) - timedelta(minutes=45)).isoformat()

    slip = Slip(
        id="slip_clv",
        created_at=datetime.now(timezone.utc).isoformat(),
        picks=[
            Pick(
                home="Arsenal",
                away="Burnley",
                market="Double Chance",
                outcome="Home or Draw",
                est_odds=1.28,
                kickoff=future_ko,
                event_id="sr:match:100",
            ),
            Pick(
                home="Old A",
                away="Old B",
                market="Double Chance",
                outcome="Home or Draw",
                est_odds=1.30,
                kickoff=past_ko,
                event_id="sr:match:200",
            ),
        ],
    )
    storage.append_slip(slip, filepath=db_file)

    sample_markets = [
        {
            "id": "1",
            "desc": "1X2",
            "specifier": None,
            "outcomes": [
                {"id": "1", "desc": "Home", "odds": "1.45"},
                {"id": "2", "desc": "Draw", "odds": "4.30"},
                {"id": "3", "desc": "Away", "odds": "7.20"},
            ],
        },
        {
            "id": "10",
            "desc": "Double Chance",
            "specifier": None,
            "outcomes": [
                {"id": "9", "desc": "Home or Draw", "odds": "1.18"},
            ],
        },
    ]
    monkeypatch.setattr(slip_builder, "fetch_event_markets", lambda eid: sample_markets)

    updated, errs = slip_builder.refresh_closing_lines_for_slips(
        [slip], delay=0.0, db_path=db_file
    )
    assert updated == 1 and errs == []

    reloaded = storage.find_slip_by_id("slip_clv", filepath=db_file)
    assert reloaded is not None
    assert reloaded.picks[0].closing_odds == 1.18
    assert reloaded.picks[0].closing_fair_prob is not None
    assert reloaded.picks[1].closing_odds is None
    assert len(storage.list_pick_snapshots(snapshot_kind="CLOSING", db_path=db_file)) == 1


def test_settlement_and_export_backup(tmp_path: Path) -> None:
    db_file = tmp_path / "settle.db"
    assert storage.record_settlement("Arsenal", "Burnley", "2-1", kickoff="2026-12-18T20:00Z", db_path=db_file)
    assert not storage.record_settlement("Arsenal", "Burnley", "TBD", kickoff="2026-12-18T20:00Z", db_path=db_file)

    backup = json.loads(storage.export_db_snapshot_json(db_path=db_file))
    assert len(backup["settlements"]) == 1
    assert backup["settlements"][0]["home_goals"] == 2
    assert backup["settlements"][0]["away_goals"] == 1