from datetime import datetime, timezone

from data.availability_client import AvailabilityClient
from data.fotmob_lineup_client import (
    FotMobLineupResult,
    _extract_match_index,
    _parse_lineup_payload,
)
from models.domain import Fixture, PlayerAbsence, TeamMetrics


def _sample_fixture(ko: datetime) -> Fixture:
    return Fixture(
        fixture_id="espn:999",
        league="Premier League",
        league_tier=1,
        league_size=20,
        kickoff=ko,
        home=TeamMetrics(name="Brentford", rank=9, last_5=["W", "D", "W", "L", "W"]),
        away=TeamMetrics(name="Newcastle United", rank=6, last_5=["W", "W", "D", "W", "L"]),
    )


def test_parse_predicted_lineup_and_unavailable_list() -> None:
    eleven = [{"name": f"Player {i}", "positionStringShort": "CM"} for i in range(11)]
    next_data = {
        "props": {
            "pageProps": {
                "header": {"status": {"started": False}},
                "content": {
                    "lineup": {
                        "matchId": "3dgf4m",
                        "lineupType": "predicted",
                        "homeTeam": {
                            "name": "Brentford",
                            "formation": "4-2-3-1",
                            "starters": eleven,
                            "unavailable": [
                                {
                                    "name": "Igor Thiago",
                                    "positionStringShort": "ST",
                                    "unavailability": {"type": "injury", "expectedReturn": "Jan 2027"},
                                }
                            ],
                        },
                        "awayTeam": {
                            "name": "Newcastle United",
                            "formation": "4-3-3",
                            "starters": eleven,
                            "unavailable": [
                                {
                                    "name": "Joelinton",
                                    "positionStringShort": "CM",
                                    "unavailability": {"type": "suspension"},
                                }
                            ],
                        },
                    }
                },
            }
        }
    }
    res = _parse_lineup_payload(
        next_data,
        "Brentford",
        "Newcastle United",
        url="https://www.fotmob.com/matches/brentford-vs-newcastle-united/3dgf4m",
        kickoff=datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc),
        now_utc=datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc),
    )
    assert res is not None
    assert res.home_status == "PREDICTED"
    assert res.away_status == "PREDICTED"
    assert res.home_formation == "4-2-3-1"
    assert len(res.home_starters) == 11
    assert res.home_absences[0].position == "FWD"
    assert res.home_absences[0].status == "OUT"
    assert res.away_absences[0].status == "SUSPENDED"


def test_standard_lineup_type_waits_until_t95_before_confirming() -> None:
    eleven = [{"name": f"P{i}"} for i in range(11)]
    payload = {
        "props": {
            "pageProps": {
                "header": {"status": {"started": False}},
                "content": {
                    "lineup": {
                        "matchId": "m1",
                        "lineupType": "standard",
                        "homeTeam": {"name": "Brentford", "starters": eleven, "unavailable": []},
                        "awayTeam": {"name": "Newcastle United", "starters": eleven, "unavailable": []},
                    }
                },
            }
        }
    }
    ko = datetime(2026, 12, 19, 15, 0, tzinfo=timezone.utc)
    early = _parse_lineup_payload(
        payload, "Brentford", "Newcastle United", "https://www.fotmob.com/matches/x/m1",
        kickoff=ko, now_utc=datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc),
    )
    late = _parse_lineup_payload(
        payload, "Brentford", "Newcastle United", "https://www.fotmob.com/matches/x/m1",
        kickoff=ko, now_utc=datetime(2026, 12, 19, 14, 15, tzinfo=timezone.utc),
    )
    assert early is not None and early.home_status == "PREDICTED"
    assert late is not None and late.home_status == "CONFIRMED"


def test_extract_match_index_filters_dates() -> None:
    node = {
        "matches": [
            {
                "id": "1",
                "pageUrl": "/matches/a-vs-b/1#999",
                "home": {"name": "Brentford"},
                "away": {"name": "Newcastle United"},
                "status": {"utcTime": "2026-12-18T20:00:00Z"},
            },
            {
                "id": "2",
                "pageUrl": "/matches/a-vs-b/2",
                "home": {"name": "Brentford"},
                "away": {"name": "Newcastle United"},
                "status": {"utcTime": "2026-12-28T20:00:00Z"},
            },
        ]
    }
    items = _extract_match_index(node, "2026-12-18")
    assert len(items) == 1
    assert items[0]["url"] == "https://www.fotmob.com/matches/a-vs-b/1"


def test_overlay_merges_absences_without_downgrading_confirmed(monkeypatch) -> None:
    class FakeFM:
        last_error = None

        def fetch_fixture_lineup(self, fixture: Fixture, date_str: str):
            return FotMobLineupResult(
                match_id="3dgf4m",
                url="https://www.fotmob.com/matches/brentford-vs-newcastle-united/3dgf4m",
                lineup_type="predicted",
                home_status="PREDICTED",
                away_status="PREDICTED",
                home_formation="4-2-3-1",
                away_formation="4-3-3",
                home_absences=[
                    PlayerAbsence(name="Igor Thiago", position="FWD", status="OUT"),
                    PlayerAbsence(name="Fabio Carvalho", position="MID", status="DOUBTFUL"),
                ],
                away_absences=[],
            )

    summary = {
        "header": {"league": {"slug": "eng.1"}},
        "rosters": [
            {"homeAway": "home", "team": {"id": "1"}, "roster": [{"starter": True}] * 11},
            {"homeAway": "away", "team": {"id": "2"}, "roster": []},
        ],
        "injuries": [
            {
                "team": {"id": "1"},
                "injuries": [
                    {
                        "status": "Out",
                        "athlete": {"displayName": "Igor Thiago", "position": {"abbreviation": "FWD"}},
                    }
                ],
            }
        ],
    }

    client = AvailabilityClient(fotmob_client=FakeFM())
    monkeypatch.setattr(client, "fetch_espn_summary", lambda *args, **kwargs: summary)
    monkeypatch.setattr(client, "_fetch_espn_team_injuries", lambda *args, **kwargs: [])

    ko = datetime(2026, 12, 18, 20, 0, tzinfo=timezone.utc)
    updated = client.enrich_fixture_availability(_sample_fixture(ko), "2026-12-18")
    assert updated.home.lineup_status == "CONFIRMED"
    assert updated.home.confirmed_starters_count == 11
    assert updated.away.lineup_status == "PREDICTED"
    assert updated.away.confirmed_starters_count is None
    assert [p.name for p in updated.home.absences] == ["Igor Thiago", "Fabio Carvalho"]
    assert "FotMob #3dgf4m" in client.last_status


def test_clean_search_term_handles_accents_and_numbers() -> None:
    from data.fotmob_lineup_client import _clean_search_term

    assert _clean_search_term("FC Bayern München") == "Bayern Munchen"
    assert _clean_search_term("Telstar 1963") == "Telstar"
    assert _clean_search_term("Kasımpaşa SK") == "Kasimpasa"
    assert _clean_search_term("Fenerbahçe") == "Fenerbahce"


def test_search_match_url_resolves_match_id_and_filters_date(monkeypatch) -> None:
    from data.fotmob_lineup_client import FotMobLineupClient

    client = FotMobLineupClient()

    class FakeResp:
        status_code = 200

        def json(self):
            return {
                "matchSuggest": [
                    {
                        "options": [
                            {
                                "payload": {
                                    "id": "old_1",
                                    "homeName": "Frosinone",
                                    "awayName": "Lazio",
                                    "matchDate": "2026-05-01T17:30:00Z",
                                }
                            },
                            {
                                "payload": {
                                    "id": "5749794",
                                    "homeName": "Frosinone",
                                    "awayName": "Lazio",
                                    "matchDate": "2026-12-18T17:30:00Z",
                                }
                            },
                        ]
                    }
                ]
            }

    monkeypatch.setattr(client.session, "get", lambda *args, **kwargs: FakeResp())
    ko = datetime(2026, 12, 18, 17, 30, tzinfo=timezone.utc)
    fx = Fixture(
        fixture_id="fd:1",
        league="Serie A",
        league_tier=1,
        league_size=20,
        kickoff=ko,
        home=TeamMetrics(name="Frosinone Calcio", rank=6, last_5=["W", "D", "W", "L", "L"]),
        away=TeamMetrics(name="SS Lazio", rank=1, last_5=["W", "D", "W", "W", "D"]),
    )
    hit = client._search_match_url(fx, "2026-12-18")
    assert hit is not None
    assert hit["match_id"] == "5749794"
    assert hit["url"] == "https://www.fotmob.com/match/5749794"

def test_search_terms_strip_calcio_and_alias_internazionale() -> None:
    from data.fotmob_lineup_client import _build_search_terms, _clean_search_term

    assert _clean_search_term("Frosinone Calcio") == "Frosinone"
    assert _build_search_terms("Frosinone Calcio", "SS Lazio")[0] == "Frosinone Lazio"
    assert "Lecce Inter" in _build_search_terms("US Lecce", "FC Internazionale Milano")
    assert "Antwerp Leuven" in _build_search_terms("Royal Antwerp FC", "OH Leuven")


def test_unavailable_without_position_uses_conservative_weights_and_captures_rating() -> None:
    from data.fotmob_lineup_client import _parse_unavailable_list

    items = [
        {
            "name": "Omar Fayed",
            "unavailability": {"type": "injury", "expectedReturn": "Doubtful"},
            "performance": {"seasonRating": 6.17},
        },
        {
            "name": "Long Term Reserve",
            "unavailability": {"type": "injury"},
            "performance": {"seasonRating": None},
        },
        {
            "name": "Known Forward",
            "positionStringShort": "ST",
            "unavailability": {"type": "injury"},
        },
    ]
    parsed = _parse_unavailable_list(items)
    assert parsed[0].status == "DOUBTFUL"
    assert parsed[0].player_rating == 6.17
    assert parsed[0].goal_involvement_share == 0.05
    assert parsed[1].goal_involvement_share == 0.01
    assert parsed[2].position == "FWD"
    assert parsed[2].goal_involvement_share == 0.18


def test_last_starting_11_stays_unconfirmed_and_day_to_day_is_doubtful() -> None:
    from data.fotmob_lineup_client import _map_fotmob_status, _parse_lineup_payload

    assert _map_fotmob_status("injury", "injury (ret: Day to day)") == "DOUBTFUL"

    eleven = [{"name": f"P{i}"} for i in range(11)]
    payload = {
        "props": {
            "pageProps": {
                "header": {"status": {"started": False}},
                "content": {
                    "lineup": {
                        "matchId": "5904840",
                        "lineupType": "lastStarting11",
                        "homeTeam": {
                            "name": "Kasimpasa",
                            "formation": "4-2-3-1",
                            "starters": eleven,
                            "unavailable": [
                                {"name": "Kerem Demirbay", "unavailability": {"type": "suspension"}}
                            ],
                        },
                        "awayTeam": {
                            "name": "Fenerbahce",
                            "formation": "4-2-3-1",
                            "starters": eleven,
                            "unavailable": [],
                        },
                    }
                },
            }
        }
    }
    res = _parse_lineup_payload(
        payload,
        "Kasimpasa",
        "Fenerbahce",
        "https://www.fotmob.com/match/5904840",
        kickoff=datetime(2026, 12, 18, 17, 0, tzinfo=timezone.utc),
        now_utc=datetime(2026, 12, 18, 15, 40, tzinfo=timezone.utc),
    )
    assert res is not None
    assert res.home_status == "UNCONFIRMED"
    assert res.away_status == "UNCONFIRMED"
    assert res.home_starters == []
    assert len(res.home_absences) == 1
    assert res.home_absences[0].status == "SUSPENDED"