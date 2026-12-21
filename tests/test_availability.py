from datetime import datetime, timezone

from data.availability_client import AvailabilityClient
from engine.quant_model import analyze_match_flow
from models.domain import Fixture, TeamMetrics


def test_espn_summary_injuries_and_confirmed_xi() -> None:
    client = AvailabilityClient()
    sample_summary = {
        "header": {"league": {"slug": "uefa.wchampions"}},
        "injuries": [
            {
                "team": {"id": "101"},
                "injuries": [
                    {
                        "status": "Out",
                        "details": {"type": "Knee Injury"},
                        "athlete": {
                            "displayName": "Lena Oberdorf",
                            "position": {"abbreviation": "MID"},
                        },
                    }
                ],
            },
            {
                "team": {"id": "202"},
                "injuries": [
                    {
                        "status": "Suspended",
                        "details": {"type": "Red Card Suspension"},
                        "athlete": {
                            "displayName": "Aitana Bonmati",
                            "position": {"abbreviation": "MID"},
                        },
                    }
                ],
            },
        ],
        "rosters": [
            {
                "homeAway": "home",
                "team": {"id": "101"},
                "roster": [{"starter": True} for _ in range(11)] + [{"starter": False}],
            },
            {
                "homeAway": "away",
                "team": {"id": "202"},
                "roster": [],
            },
        ],
    }

    h_abs, h_status, h_count, a_abs, a_status, a_count = client.parse_espn_summary(
        sample_summary,
        home_id="101",
        away_id="202",
        league_slug="uefa.wchampions",
        date_str="2026-12-16",
    )

    assert len(h_abs) == 1
    assert h_abs[0].name == "Lena Oberdorf"
    assert h_abs[0].position == "MID"
    assert h_abs[0].status == "OUT"
    assert h_status == "CONFIRMED"
    assert h_count == 11

    assert len(a_abs) == 1
    assert a_abs[0].name == "Aitana Bonmati"
    assert a_abs[0].status == "SUSPENDED"
    assert a_status == "UNCONFIRMED"
    assert a_count is None

    fx = Fixture(
        fixture_id="sr:match:99999",
        league="UEFA Champions League Women",
        league_tier=1,
        league_size=16,
        kickoff=datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc),
        home=TeamMetrics(
            name="Bayern Munich",
            rank=3,
            last_5=["W", "W", "D", "W", "L"],
            absences=h_abs,
            lineup_status=h_status,
            confirmed_starters_count=h_count,
        ),
        away=TeamMetrics(
            name="Barcelona",
            rank=1,
            last_5=["W", "W", "W", "W", "W"],
            absences=a_abs,
            lineup_status=a_status,
            confirmed_starters_count=a_count,
        ),
    )

    flow = analyze_match_flow(fx)
    assert "Lena Oberdorf" not in flow.script_rationale

    # Verified starter should still surface in script_rationale
    h_abs[0] = h_abs[0].model_copy(update={"minutes_share": 0.80, "goal_involvement_share": 0.20})
    fx_starter = fx.model_copy(update={"home": fx.home.model_copy(update={"absences": h_abs})})
    flow_starter = analyze_match_flow(fx_starter)
    assert "Lena Oberdorf (OUT" in flow_starter.script_rationale


def test_espn_fixture_id_uses_summary_fast_path(monkeypatch) -> None:
    from data import availability_client

    client = AvailabilityClient()
    called_resolve = False

    def _fail_if_called(home: str, away: str, date_str: str):
        nonlocal called_resolve
        called_resolve = True
        raise AssertionError("resolve_espn_event should not be called for espn: fixtures")

    sample_summary = {
        "header": {"league": {"slug": "uefa.europa.conf"}},
        "rosters": [
            {"homeAway": "home", "team": {"id": "139"}, "roster": []},
            {"homeAway": "away", "team": {"id": "2922"}, "roster": []},
        ],
        "injuries": [
            {
                "team": {"id": "139"},
                "injuries": [
                    {
                        "status": "Out",
                        "details": {"type": "Hamstring"},
                        "athlete": {
                            "displayName": "Brian Brobbey",
                            "position": {"abbreviation": "FWD"},
                        },
                    }
                ],
            }
        ],
    }

    monkeypatch.setattr(client, "resolve_espn_event", _fail_if_called)
    monkeypatch.setattr(
        client,
        "fetch_espn_summary",
        lambda eid, slug, d_str, force_refresh=False: sample_summary,
    )
    monkeypatch.setattr(
        availability_client,
        "set_cached",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        client,
        "_fetch_espn_team_injuries",
        lambda tid, slug, d_str: [],
    )

    fx = Fixture(
        fixture_id="espn:401915731",
        league="UEFA Conference League",
        league_tier=1,
        league_size=24,
        kickoff=datetime(2026, 12, 17, 20, 0, tzinfo=timezone.utc),
        home=TeamMetrics(name="Ajax Amsterdam", rank=5, last_5=["W", "D", "W", "W", "L"]),
        away=TeamMetrics(name="Getafe", rank=18, last_5=["L", "D", "L", "W", "L"]),
    )

    updated = client.enrich_fixture_availability(fx, "2026-12-17")
    assert called_resolve is False
    assert len(updated.home.absences) == 1
    assert updated.home.absences[0].name == "Brian Brobbey"
    assert client.last_status == "ESPN #401915731: 1 out (UNCONFIRMED/UNCONFIRMED)"