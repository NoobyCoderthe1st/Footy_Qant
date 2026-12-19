from typing import Any

import pytest
import requests

from data.sharp_odds_client import SharpOddsClient, power_devig


class _DummyResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_power_devig_sums_to_one_and_handles_invalid_inputs() -> None:
    probs_3way = power_devig([1.42, 5.05, 7.90])
    assert len(probs_3way) == 3
    assert sum(probs_3way) == pytest.approx(1.0, abs=1e-6)
    # Favorite stays highest probability, underdog lowest
    assert probs_3way[0] > probs_3way[1] > probs_3way[2]

    probs_2way = power_devig([1.85, 2.02])
    assert len(probs_2way) == 2
    assert sum(probs_2way) == pytest.approx(1.0, abs=1e-6)

    assert power_devig([]) == []
    assert power_devig([1.0, 2.5]) == []
    assert power_devig([0.95, 2.1]) == []


def test_fetch_league_parses_h2h_and_totals(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_payload = [
        {
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "commence_time": "2026-12-19T17:30:00Z",
            "bookmakers": [
                {
                    "key": "some_soft_book",
                    "markets": [],
                },
                {
                    "key": "pinnacle",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Arsenal", "price": 1.80},
                                {"name": "Draw", "price": 3.80},
                                {"name": "Chelsea", "price": 4.50},
                            ],
                        },
                        {
                            "key": "totals",
                            "outcomes": [
                                {"name": "Over", "point": 2.5, "price": 1.85},
                                {"name": "Under", "point": 2.5, "price": 2.02},
                                {"name": "Over", "point": 1.5, "price": 1.25},
                                {"name": "Under", "point": 1.5, "price": 4.10},
                            ],
                        },
                    ],
                },
            ],
        }
    ]

    captured_params: dict[str, Any] = {}

    def _fake_get(url: str, params: dict[str, Any], timeout: int) -> _DummyResponse:
        captured_params.update(params)
        return _DummyResponse(200, sample_payload)

    monkeypatch.setattr("data.sharp_odds_client.requests.get", _fake_get)

    client = SharpOddsClient(api_key="test-key")
    rows = client.fetch_league_1x2_sharp("Premier League")

    assert captured_params["markets"] == "h2h,totals"
    assert captured_params["bookmakers"] == "pinnacle"
    assert len(rows) == 1

    ev = rows[0]
    assert ev["home"] == "Arsenal"
    assert ev["away"] == "Chelsea"
    assert ev["fair_home"] + ev["fair_draw"] + ev["fair_away"] == pytest.approx(1.0, abs=1e-3)

    assert "1.5" in ev["totals"]
    assert "2.5" in ev["totals"]
    t25 = ev["totals"]["2.5"]
    assert t25["over_odds"] == 1.85
    assert t25["under_odds"] == 2.02
    assert t25["fair_over"] + t25["fair_under"] == pytest.approx(1.0, abs=1e-3)


def test_fetch_league_handles_dns_and_bad_status_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_dns(*args: Any, **kwargs: Any) -> Any:
        raise requests.ConnectionError("NameResolutionError: getaddrinfo failed")

    monkeypatch.setattr("data.sharp_odds_client.requests.get", _raise_dns)
    client = SharpOddsClient(api_key="test-key")
    assert client.fetch_league_1x2_sharp("Premier League") == []

    monkeypatch.setattr(
        "data.sharp_odds_client.requests.get",
        lambda *args, **kwargs: _DummyResponse(429, {"message": "rate limit"}),
    )
    assert client.fetch_league_1x2_sharp("Premier League") == []

    # Disabled client or unmapped league returns [] without calling requests
    disabled = SharpOddsClient(api_key="")
    assert disabled.enabled is False
    assert disabled.fetch_league_1x2_sharp("Premier League") == []
    assert client.fetch_league_1x2_sharp("Unknown Sunday League") == []