from datetime import datetime, timezone

from data.context_client import (
    MatchContextClient,
    _compute_congestion,
    _compute_domestic_stakes,
    _compute_uefa_stakes,
    _player_in_pool,
    format_context_badge,
)
from models.domain import Fixture, PlayerAbsence, TeamMetrics


def test_congestion_counts_windows_and_ignores_future_events() -> None:
    kickoff = datetime(2026, 12, 18, 20, 0, tzinfo=timezone.utc)
    events = [
        {"id": "99", "gameDate": "2026-12-20T15:00Z"},  # future, must ignore
        {"id": "1", "gameDate": "2026-12-15T20:00Z"},   # 3d ago
        {"id": "2", "gameDate": "2026-12-11T20:00Z"},   # 7d ago
        {"id": "3", "gameDate": "2026-12-06T15:00Z"},   # 12.2d ago
        {"id": "4", "gameDate": "2026-11-30T15:00Z"},   # 18.2d ago
    ]
    g14, g7, rest, prior = _compute_congestion(events, kickoff)
    assert g14 == 3
    assert g7 == 2
    assert rest == 3
    assert [e["id"] for e in prior] == ["1", "2", "3", "4"]


def test_player_matching_handles_accents_initials_and_ambiguity() -> None:
    xi = ["Brian Brobbey", "João Silva", "José Silva", "Pedri"]
    assert _player_in_pool("B. Brobbey", xi) is True
    assert _player_in_pool("Pedri", xi) is True
    # Ambiguous initial + surname must not false-match
    assert _player_in_pool("J. Silva", xi) is False


def test_uefa_36_team_stakes_and_mutual_draw_benefit() -> None:
    rows = []
    for idx in range(1, 37):
        if idx <= 22:
            pts = 12
        elif idx in (23, 24):
            pts = 9
        elif idx == 25:
            pts = 6
        else:
            pts = 3
        rows.append(
            {
                "team": {"id": str(idx), "displayName": f"Team {idx}"},
                "stats": [
                    {"name": "rank", "value": float(idx)},
                    {"name": "gamesPlayed", "value": 5.0},
                    {"name": "points", "value": float(pts)},
                ],
            }
        )

    hs, hrem, _, as_, arem, _, mutual = _compute_uefa_stakes(
        rows, "23", "Team 23", "24", "Team 24", "uefa.europa.conf"
    )
    assert hrem == 1 and arem == 1
    assert hs == "MUST_WIN" and as_ == "MUST_WIN"
    assert mutual is True

    dead_s, _, _, _, _, _, _ = _compute_uefa_stakes(
        rows, "36", "Team 36", "1", "Team 1", "uefa.europa.conf"
    )
    assert dead_s == "DEAD_RUBBER"


def test_domestic_stakes_respects_late_season_gate_and_split_leagues() -> None:
    rows_early = [
        {
            "team": {"id": str(i), "displayName": f"Club {i}"},
            "stats": [
                {"name": "rank", "value": float(i)},
                {"name": "gamesPlayed", "value": 20.0},
                {"name": "points", "value": float(50 - i)},
            ],
        }
        for i in range(1, 21)
    ]
    st_early, rem_early, _ = _compute_domestic_stakes(rows_early, "10", "Club 10", "eng.1")
    assert st_early == "NORMAL"
    assert rem_early == 18

    # Split-format league safely returns UNKNOWN
    st_split, _, _ = _compute_domestic_stakes(rows_early, "10", "Club 10", "bel.1")
    assert st_split == "UNKNOWN"

    rows_late = [
        {
            "team": {"id": str(i), "displayName": f"Club {i}"},
            "stats": [
                {"name": "rank", "value": float(i)},
                {"name": "gamesPlayed", "value": 36.0},
                {"name": "points", "value": float(80 - i * 2)},
            ],
        }
        for i in range(1, 21)
    ]
    # Club 20 has 40 pts; safe rank 17 has 46 pts; rem=2 -> max 46 (still mathematically alive)
    st_releg, rem_late, _ = _compute_domestic_stakes(rows_late, "18", "Club 18", "eng.1")
    assert rem_late == 2
    assert st_releg == "MUST_WIN"


def test_rotation_diff_and_sandwich_flag_populate_context(monkeypatch) -> None:
    client = MatchContextClient()
    regulars = [f"Starter {i}" for i in range(11)]
    # Drop 4 regulars: Starter 0 is injured; Starters 1, 2, 3 are unexplained rotation
    current_home_xi = ["Sub A", "Sub B", "Sub C", "Sub D"] + regulars[4:]

    hist_summaries = {
        f"h{i}": {
            "rosters": [
                {
                    "homeAway": "home",
                    "team": {"id": "10", "displayName": "Frosinone"},
                    "roster": [{"starter": True, "athlete": {"displayName": n}} for n in regulars],
                }
            ]
        }
        for i in range(1, 4)
    }

    main_summary = {
        "header": {"league": {"slug": "ita.1", "name": "Italian Serie A"}},
        "lastFiveGames": [
            {
                "team": {"id": "10", "displayName": "Frosinone"},
                "events": [
                    {"id": "h1", "gameDate": "2026-12-15T20:00Z"},
                    {"id": "h2", "gameDate": "2026-12-12T15:00Z"},
                    {"id": "h3", "gameDate": "2026-12-07T15:00Z"},
                ],
            }
        ],
    }

    monkeypatch.setattr(
        client,
        "_fetch_summary",
        lambda eid, slug, d: main_summary if eid == "100" else hist_summaries.get(eid, {}),
    )
    monkeypatch.setattr(client, "_get_standings_tables", lambda slug, d: [])
    monkeypatch.setattr(
        client,
        "_get_forward_index",
        lambda day_str, cache_date_str: (
            [
                {
                    "event_id": "200",
                    "team_id": "10",
                    "team_name": "Frosinone",
                    "date": "2026-12-21T20:00Z",
                    "league_slug": "uefa.champions",
                    "league_name": "UEFA Champions League",
                }
            ]
            if day_str == "2026-12-21"
            else []
        ),
    )

    fx = Fixture(
        fixture_id="espn:100",
        league="Italian Serie A",
        league_tier=1,
        league_size=20,
        kickoff=datetime(2026, 12, 18, 17, 30, tzinfo=timezone.utc),
        home=TeamMetrics(
            name="Frosinone",
            rank=6,
            last_5=["W", "D", "W", "L", "L"],
            lineup_status="PREDICTED",
            lineup_xi=current_home_xi,
            absences=[PlayerAbsence(name="Starter 0", position="FWD", status="OUT")],
        ),
        away=TeamMetrics(
            name="Lazio",
            rank=1,
            last_5=["W", "D", "W", "W", "D"],
            lineup_status="UNCONFIRMED",
        ),
    )

    enriched = client.enrich_fixture_context(fx, "2026-12-18", fetch_recent_rosters=True)
    hc = enriched.context.home
    assert hc.games_last_14d == 3
    assert hc.next_match_days == 3
    assert hc.next_match_higher_priority is True
    assert hc.regular_starters_dropped == 4
    assert hc.unexplained_drops == 3
    assert hc.rotation_risk >= 0.60
    assert enriched.home.rest_days == 3
    badge = format_context_badge(enriched.context)
    assert "4drp(3u)" in badge and "nxt:3d!" in badge