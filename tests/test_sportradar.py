from typing import Any
from engine.post_mortem import grade_pick_from_score
from models.domain import Pick
from engine.post_mortem import score_slip
from models.domain import Pick, Slip

from booker.sportradar_client import SportradarGismoClient


def test_sportradar_gismo_builds_fixture_from_match_and_livetable(monkeypatch: Any) -> None:
    client = SportradarGismoClient(token="dummy_token")

    fake_match_info = {
        "match": {
            "_id": 73463768,
            "_seasonid": 145056,
            "_dt": {"uts": 1797357600},
            "localderby": True,
            "teams": {
                "home": {"_id": 5511182, "uid": 43568, "name": "Wadi Degla"},
                "away": {"_id": 16268976, "uid": 758264, "name": "Ceramica Cleopatra"},
            },
        },
        "tournament": {"name": "Premier League"},
        "realcategory": {"name": "Egypt"},
    }

    fake_livetable = {
        "tables": [
            {
                "totalrows": 20,
                "tablerows": [
                    {
                        "pos": 15,
                        "total": 10,
                        "winTotal": 1,
                        "drawTotal": 6,
                        "lossTotal": 3,
                        "goalsForTotal": 10,
                        "goalsAgainstTotal": 12,
                        "team": {"_id": 5511182, "uid": 43568, "name": "Wadi Degla"},
                    },
                    {
                        "pos": 4,
                        "total": 10,
                        "winTotal": 6,
                        "drawTotal": 1,
                        "lossTotal": 3,
                        "goalsForTotal": 15,
                        "goalsAgainstTotal": 9,
                        "team": {"_id": 16268976, "uid": 758264, "name": "Ceramica Cleopatra"},
                    },
                ],
            }
        ]
    }

    monkeypatch.setattr(client, "fetch_match_info", lambda mid, d: fake_match_info)
    monkeypatch.setattr(client, "fetch_season_livetable", lambda sid, d: fake_livetable)
    monkeypatch.setattr(client, "fetch_form_map", lambda sid, d: {})
    monkeypatch.setattr(client, "fetch_h2h_metrics", lambda mid, h, a, u, d: (3, 2, 1, 0))

    fixture = client.build_fixture_from_event_id("sr:match:73463768", "2026-12-15")
    assert fixture is not None
    assert fixture.league == "Egypt - Premier League"
    assert fixture.league_size == 20
    assert fixture.is_derby is True
    assert fixture.home.rank == 15
    assert fixture.away.rank == 4
    assert fixture.home.avg_total_goals_last_5 == 2.2
    assert fixture.away.avg_total_goals_last_5 == 2.4
    assert fixture.h2h_played == 3
    assert fixture.h2h_draws == 2


def test_sportradar_score_slip_grades_secondary_league(monkeypatch: Any) -> None:
    client = SportradarGismoClient(token="dummy_token")

    monkeypatch.setattr(
        client,
        "fetch_match_info",
        lambda mid, d, force_refresh=False: {
            "match": {
                "matchstatus": "ended",
                "status": {"shortName": "FT"},
                "result": {"home": 1, "away": 2},
            }
        },
    )

    class DummyFetcher:
        def fetch_finished_matches_by_date_range(
            self, date_from: str, date_to: str, force_refresh: bool = True
        ) -> list[dict[str, Any]]:
            return []

    monkeypatch.setattr(
        "engine.post_mortem.resolve_event_id",
        lambda h, a: "sr:match:73463768",
    )

    slip = Slip(
        id="slip_test_sr",
        created_at="2026-12-15T12:00:00+00:00",
        picks=[
            Pick(
                home="Wadi Degla SC",
                away="Ceramica Cleopatra",
                market="Double Chance",
                outcome="Draw or Away",
            )
        ],
    )

    graded = score_slip(slip, DummyFetcher(), force_refresh=True, sr_client=client)  # type: ignore[arg-type]
    assert len(graded.audits) == 1
    assert graded.audits[0].final_score == "1-2"
    assert graded.audits[0].status == "WON"