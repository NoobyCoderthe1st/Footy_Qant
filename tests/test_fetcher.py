from typing import Any

import pytest

import data.fetcher as fetcher_mod
from data.fetcher import FootballDataFetcher


def test_football_data_v4_build_fixture_mapping(monkeypatch: Any) -> None:
    fetcher = FootballDataFetcher(api_key="dummy_token")

    fake_table = {
        10: {"position": 2, "form": "L,W,W,W,W", "playedGames": 15, "goalsFor": 30},
        20: {"position": 15, "form": "W,L,L,D,L", "playedGames": 15, "goalsFor": 12},
    }
    fake_h2h = [
        {
            "utcDate": "2026-04-10T18:00:00Z",
            "homeTeam": {"id": 20},
            "awayTeam": {"id": 10},
            "score": {"fullTime": {"home": 2, "away": 1}},
        },
        {
            "utcDate": "2025-11-05T18:00:00Z",
            "homeTeam": {"id": 10},
            "awayTeam": {"id": 20},
            "score": {"fullTime": {"home": 1, "away": 1}},
        },
    ]

    monkeypatch.setattr(fetcher, "fetch_standings", lambda code, d: fake_table)
    monkeypatch.setattr(fetcher, "fetch_h2h", lambda mid, d: fake_h2h)
    monkeypatch.setattr(fetcher, "fetch_finished_matches", lambda code, d: [])

    raw_match = {
        "id": 999123,
        "utcDate": "2026-12-14T20:00:00Z",
        "competition": {"code": "SA", "name": "Serie A", "type": "LEAGUE"},
        "homeTeam": {"id": 10, "name": "Juventus FC", "shortName": "Juventus"},
        "awayTeam": {"id": 20, "name": "AC Monza", "shortName": "Monza"},
    }

    fixture = fetcher.build_fixture(raw_match, "2026-12-14")
    assert fixture is not None
    assert fixture.league == "Serie A"
    assert fixture.home.name == "Juventus"
    assert fixture.home.last_5 == ["W", "W", "W", "W", "L"]
    assert fixture.h2h_underdog_wins_last_3 == 1


def test_finished_matches_populate_real_last_5_and_clean_sheet() -> None:
    finished = [
        {
            "utcDate": "2026-12-08T19:00:00Z",
            "homeTeam": {"id": 10},
            "awayTeam": {"id": 99},
            "score": {"fullTime": {"home": 2, "away": 0}},
        },
        {
            "utcDate": "2026-12-01T19:00:00Z",
            "homeTeam": {"id": 88},
            "awayTeam": {"id": 10},
            "score": {"fullTime": {"home": 1, "away": 1}},
        },
        {
            "utcDate": "2026-11-24T19:00:00Z",
            "homeTeam": {"id": 10},
            "awayTeam": {"id": 77},
            "score": {"fullTime": {"home": 0, "away": 2}},
        },
    ]
    form, goals_5, clean_sheet = FootballDataFetcher._compute_recent_metrics(finished, 10)
    assert form == ["W", "D", "L"]
    assert goals_5 == 3
    assert clean_sheet is True


def test_cup_matches_are_skipped_without_standings_call() -> None:
    fetcher = FootballDataFetcher(api_key="dummy_token")
    cup_match = {
        "id": 12345,
        "utcDate": "2026-12-14T20:00:00Z",
        "competition": {"code": "FAC", "name": "FA Cup", "type": "CUP"},
        "homeTeam": {"id": 1, "name": "Arsenal"},
        "awayTeam": {"id": 2, "name": "Chelsea"},
    }
    assert fetcher.build_fixture(cup_match, "2026-12-14") is None


def test_header_throttling_sleeps_only_before_next_call(monkeypatch: Any) -> None:
    fetcher = FootballDataFetcher(api_key="dummy_token")
    slept: list[float] = []

    monkeypatch.setattr(fetcher_mod.time, "sleep", lambda s: slept.append(s))

    fetcher._record_rate_headers(
        {
            "X-Authenticated-Client": "Oghenetega",
            "X-RequestsAvailable": "0",
            "X-RequestCounter-Reset": "12",
        }
    )
    assert slept == []

    fetcher._wait_if_throttled()
    assert len(slept) == 1
    assert 11.0 <= slept[0] <= 13.0


def test_anonymous_client_header_raises() -> None:
    fetcher = FootballDataFetcher(api_key="bad_token")
    with pytest.raises(RuntimeError, match="anonymous"):
        fetcher._record_rate_headers({"X-Authenticated-Client": "anonymous"})