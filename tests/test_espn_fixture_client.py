from datetime import datetime, timezone

from data.espn_fixture_client import ESPNFixtureClient, _extract_standings_tables, _parse_last_five


def test_extract_standings_tables_walks_children_tree() -> None:
    payload = {
        "name": "UEFA Conference League",
        "children": [
            {
                "standings": {
                    "entries": [
                        {
                            "team": {"id": "174", "displayName": "AS Monaco"},
                            "stats": [
                                {"name": "gamesPlayed", "value": 5.0},
                                {"name": "pointsFor", "value": 12.0},
                                {"name": "pointsAgainst", "value": 5.0},
                                {"name": "rank", "value": 1.0},
                            ],
                        }
                    ]
                }
            }
        ],
    }
    tables = _extract_standings_tables(payload)
    assert len(tables) == 1
    assert tables[0][0]["team"]["displayName"] == "AS Monaco"


def test_parse_last_five_handles_away_at_vs_and_rest_days() -> None:
    summary = {
        "lastFiveGames": [
            {
                "team": {"id": "139", "displayName": "Ajax Amsterdam"},
                "events": [
                    {
                        "id": "401875535",
                        "atVs": "@",
                        "gameDate": "2026-12-13T13:30Z",
                        "homeTeamId": "142",
                        "awayTeamId": "139",
                        "homeTeamScore": "1",
                        "awayTeamScore": "1",
                        "gameResult": "D",
                    },
                    {
                        "id": "401875500",
                        "atVs": "vs",
                        "gameDate": "2026-12-06T15:00Z",
                        "homeTeamId": "139",
                        "awayTeamId": "140",
                        "homeTeamScore": "2",
                        "awayTeamScore": "0",
                        "gameResult": "W",
                    },
                ],
            }
        ]
    }
    kickoff = datetime(2026, 12, 17, 20, 0, tzinfo=timezone.utc)
    form, cs, gf5, ga5, avg_tg, o15, rest = _parse_last_five(
        summary, "139", "Ajax Amsterdam", kickoff, {}
    )
    assert form == ["D", "W"]
    assert cs is False
    assert gf5 == 8  # (1+2)/2 * 5 -> 7.5 rounds to 8
    assert ga5 == 2  # (1+0)/2 * 5 -> 2.5 rounds to 2 (banker's rounding)
    assert avg_tg == 2.0
    assert o15 == 1.0
    assert rest == 4