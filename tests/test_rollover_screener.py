from data.forebet_client import parse_forebet_match_html
from engine.quant_model import classify_low_block_profile, evaluate_tactical_matchup
from engine.rollover_screener import RolloverCandidate, select_best_rollover_slip


SAMPLE_FOREBET_HTML = """
<div class="os_goals_section2_heading os_flex_sb">
  in last 16 matches Scored a goal in last 10 matches
</div>
<div class="os_goals_section1_child os_flex_sb">Scored 31</div>
<div class="os_goals_section1_child os_flex_sb">Conceded 20</div>
<div class="os_goals_section1_child os_flex_sb">Scored 6</div>
<div class="os_goals_section1_child os_flex_sb">Conceded 16</div>
<div class="os_shots_stats_section os_flex_sb">Total shots 166 10.38</div>
<p class="os_shots_percent_value">39% ON target</p>
<div class="os_shots_stats_section os_flex_sb">Total shots 101 10.1</div>
<p class="os_shots_percent_value">30% ON target</p>
<div class="os_passes_section os_flex_sb">Ball Possession 52%</div>
<div class="os_passes_section os_flex_sb">Ball Possession 46%</div>
"""


def test_parse_forebet_match_html():
    home, away = parse_forebet_match_html(SAMPLE_FOREBET_HTML)

    assert home.played == 16
    assert home.scored_total == 31
    assert home.conceded_total == 20
    assert home.gf_per_game == 1.94
    assert home.ga_per_game == 1.25
    assert home.total_shots == 166
    assert home.shots_per_game == 10.38
    assert home.on_target_pct == 39.0
    assert home.possession_pct == 52.0

    assert away.played == 10
    assert away.scored_total == 6
    assert away.conceded_total == 16
    assert away.gf_per_game == 0.6
    assert away.ga_per_game == 1.6
    assert away.possession_pct == 46.0


def test_classify_low_block_profile():
    assert classify_low_block_profile(52.0, 1.94, 1.25) == "PROACTIVE"
    assert classify_low_block_profile(39.0, 0.70, 1.80) == "FAILED_LOW_BLOCK"
    assert classify_low_block_profile(38.0, 0.90, 0.95) == "EFFECTIVE_LOW_BLOCK"
    assert classify_low_block_profile(46.0, 0.60, 1.60) == "NEUTRAL"
    # Fallback when possession is missing
    assert classify_low_block_profile(None, 1.80, 1.10) == "PROACTIVE"
    assert classify_low_block_profile(None, 0.60, 1.60) == "FAILED_LOW_BLOCK"


def test_evaluate_tactical_matchup():
    siege = evaluate_tactical_matchup("PROACTIVE", "FAILED_LOW_BLOCK", 1.8, 0.6)
    assert siege["script"] == "HOME_SIEGE"
    assert "HOME_WIN" in siege["allowed_markets"]
    assert "BTTS_YES" in siege["avoid_markets"]

    midblock = evaluate_tactical_matchup("PROACTIVE", "NEUTRAL", 1.6, 0.6)
    assert midblock["script"] == "HOME_PRESSURE_VS_LEAKY_MIDBLOCK"
    assert "BTTS_YES" in midblock["avoid_markets"]

    stalemate = evaluate_tactical_matchup("PROACTIVE", "EFFECTIVE_LOW_BLOCK", 0.9, 0.8)
    assert stalemate["script"] == "STALEMATE_RISK"
    assert "HOME_WIN" in stalemate["avoid_markets"]

    no_edge = evaluate_tactical_matchup("NEUTRAL", "NEUTRAL", 1.2, 1.2)
    assert no_edge["script"] == "NO_EDGE"


def test_select_best_rollover_slip_hits_target_window():
    cands = [
        RolloverCandidate("1", "Team A", "Team B", "Rw1", "", "1", 0.67, 1.18, -0.178, 0.62),
        RolloverCandidate("2", "Team C", "Team D", "Cg1", "", "2", 0.57, 1.80, +0.014, 0.60),
        RolloverCandidate("3", "Team E", "Team F", "Scl", "", "1", 0.66, 1.12, -0.233, 0.61),
    ]
    legs, total_odds = select_best_rollover_slip(cands, target_odds=2.15, min_odds=1.85, max_odds=2.65)
    assert len(legs) == 2
    assert 1.85 <= total_odds <= 2.65
    assert {c.match_id for c in legs} == {"1", "2"}


def test_select_best_rollover_slip_empty_when_unpriced():
    cands = [
        RolloverCandidate("1", "Team A", "Team B", "CD1", "", "1", 0.55, None, None, 0.49),
    ]
    legs, total_odds = select_best_rollover_slip(cands, target_odds=2.15)
    assert legs == []
    assert total_odds == 1.0


def test_cached_forebet_stats_hits_cache_and_clears(monkeypatch):
    from types import SimpleNamespace
    import engine.rollover_screener as rs

    rs.clear_forebet_stats_cache()
    calls = {"eval": 0, "load": 0}

    def fake_eval(limit=25000):
        calls["eval"] += 1
        return SimpleNamespace(by_league=[])

    def fake_load(limit=25000):
        calls["load"] += 1
        return []

    monkeypatch.setattr(rs, "evaluate_forebet_benchmarks", fake_eval)
    monkeypatch.setattr(rs, "load_forebet_benchmarks", fake_load)

    # First call populates the cache
    rs._cached_forebet_stats("2026-12-31")
    assert calls == {"eval": 1, "load": 1}

    # Second call for the same date should hit the cache (no extra DB calls)
    rs._cached_forebet_stats("2026-12-31")
    assert calls == {"eval": 1, "load": 1}

    # Clearing the cache should force a fresh read on the next call
    rs.clear_forebet_stats_cache()
    rs._cached_forebet_stats("2026-12-31")
    assert calls == {"eval": 2, "load": 2}