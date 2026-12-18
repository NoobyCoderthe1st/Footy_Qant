import pytest

from engine.mega_slip_builder import LegCandidate, build_mega_slip


def _make_dual_market_pool(n_matches: int = 30, vig_ret: float = 0.95) -> list[LegCandidate]:
    pool: list[LegCandidate] = []
    for i in range(n_matches):
        mk = f"m:{i}"
        pool.append(
            LegCandidate(
                match_key=mk,
                home=f"Home{i}",
                away=f"Away{i}",
                league="Premier League",
                kickoff="2026-12-19T15:00:00Z",
                market="Double Chance",
                outcome="Home or Draw",
                odds=1.25,
                model_prob=vig_ret / 1.25,
                market_fair_prob=vig_ret / 1.25,
            )
        )
        pool.append(
            LegCandidate(
                match_key=mk,
                home=f"Home{i}",
                away=f"Away{i}",
                league="Premier League",
                kickoff="2026-12-19T15:00:00Z",
                market="1X2",
                outcome="Home",
                odds=1.90,
                model_prob=vig_ret / 1.90,
                market_fair_prob=vig_ret / 1.90,
            )
        )
    return pool


def test_max_hit_prob_beats_safest_legs_at_100x_under_equal_vig() -> None:
    pool = _make_dual_market_pool(n_matches=30, vig_ret=0.95)
    opt = build_mega_slip(pool, target_odds=100.0, mode="max_hit_prob")
    safe = build_mega_slip(pool, target_odds=100.0, mode="safest_legs")

    assert opt.target_met and safe.target_met
    # Strictly at most one leg per match
    assert len({c.match_key for c in opt.legs}) == len(opt.legs)
    assert len(opt.legs) < len(safe.legs)
    assert opt.combined_prob > safe.combined_prob
    # Trim pass should avoid big overshoot (1.90^7 * 1.25 = 111.73x instead of 1.90^8 = 169.84x)
    assert 100.0 <= opt.total_odds <= 120.0


def test_caps_max_legs_at_50_and_reports_shortfall() -> None:
    pool = _make_dual_market_pool(n_matches=10, vig_ret=0.95)
    res = build_mega_slip(pool, target_odds=1000.0, max_legs=60)
    assert not res.target_met
    assert len(res.legs) == 10
    assert any("50 selections" in w for w in res.warnings)
    assert any("topped out" in w for w in res.warnings)


def test_max_ev_prefers_positive_ev_legs_over_negative_ev() -> None:
    pool = [
        LegCandidate(
            match_key=f"ev:{i}",
            home=f"H{i}",
            away=f"A{i}",
            league="Serie A",
            kickoff="2026-12-19T17:00:00Z",
            market="Over/Under",
            outcome="Over 2.5",
            odds=2.00,
            model_prob=0.53,  # +6% EV
            market_fair_prob=0.47,
        )
        for i in range(10)
    ] + [
        LegCandidate(
            match_key=f"bad:{i}",
            home=f"BH{i}",
            away=f"BA{i}",
            league="Serie A",
            kickoff="2026-12-19T17:00:00Z",
            market="Double Chance",
            outcome="Home or Draw",
            odds=1.20,
            model_prob=0.79,  # -5.2% EV
            market_fair_prob=0.79,
        )
        for i in range(10)
    ]
    res = build_mega_slip(pool, target_odds=100.0, mode="max_ev")
    assert res.target_met
    assert all(c.ev > 0 for c in res.legs)
    assert res.expected_return > 1.0


def test_respects_disagreement_and_uncertainty_filters() -> None:
    pool = _make_dual_market_pool(n_matches=5, vig_ret=0.95)
    pool[1] = LegCandidate(**{**pool[1].__dict__, "disagreement_flag": True})
    res = build_mega_slip(pool, target_odds=10.0, exclude_disagreements=True)
    assert all(not c.disagreement_flag for c in res.legs)