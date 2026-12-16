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
    assert "Lena Oberdorf (OUT" in flow.script_rationale
    assert "Aitana Bonmati (SUSPENDED" in flow.script_rationale