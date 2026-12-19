from datetime import datetime, timedelta, timezone

from engine.ratings_engine import HistoricalMatch, fit_dixon_coles_league


def test_fit_dixon_coles_recovers_team_strength_and_home_edge() -> None:
    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    teams = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
    # True strength hierarchy: Alpha strongest, Zeta weakest
    strength = {
        "Alpha": 0.70,
        "Beta": 0.35,
        "Gamma": 0.10,
        "Delta": -0.10,
        "Epsilon": -0.35,
        "Zeta": -0.70,
    }

    matches: list[HistoricalMatch] = []
    day_offset = 0
    for round_idx in range(3):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                day_offset += 1
                diff = strength[h] - strength[a]
                hg = max(0, round(1.55 + diff * 1.1))
                ag = max(0, round(1.15 - diff * 0.9))
                matches.append(
                    HistoricalMatch(
                        league="Test League",
                        home=h,
                        away=a,
                        home_goals=hg,
                        away_goals=ag,
                        match_date=now - timedelta(days=day_offset),
                    )
                )

    ratings = fit_dixon_coles_league(
        matches,
        league="Test League",
        reference_date=now,
        min_matches=30,
    )
    assert ratings is not None
    assert ratings.n_matches == len(matches)
    assert ratings.gamma > 0.0  # Positive home-field advantage
    assert ratings.attack["alpha"] > ratings.attack["zeta"]
    assert ratings.defense["alpha"] < ratings.defense["zeta"]  # Lower log-concede = stronger defense

    lam_h, lam_a = ratings.predict_lambdas("Alpha", "Zeta") or (0.0, 0.0)
    assert lam_h > lam_a + 1.0
    assert 0.25 <= lam_h <= 4.50
    assert 0.20 <= lam_a <= 4.00


def test_fit_dixon_coles_returns_none_below_min_matches() -> None:
    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    few = [
        HistoricalMatch("Test", "A", "B", 2, 1, now - timedelta(days=1)),
        HistoricalMatch("Test", "B", "A", 1, 1, now - timedelta(days=2)),
    ]
    assert fit_dixon_coles_league(few, min_matches=30) is None