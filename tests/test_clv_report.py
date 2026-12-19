from pathlib import Path

import pytest

from data.storage import record_closing_line, record_settlement
from scripts.clv_report import _load_clv_pairs, _market_bucket, print_clv_report


def _seed_sample_db(db_file: Path) -> None:
    ko = "2026-12-19T15:00:00+00:00"

    # 1. 1X2 - 2UP (Football.com) matched against 1X2 (Pinnacle)
    record_closing_line(
        home="Arsenal",
        away="Chelsea",
        market="1X2 - 2UP",
        outcome="Home",
        closing_odds=2.10,
        closing_fair_prob=0.47,
        kickoff=ko,
        source="football_com_live",
        db_path=db_file,
    )
    record_closing_line(
        home="Arsenal",
        away="Chelsea",
        market="1X2",
        outcome="Home",
        closing_odds=2.05,
        closing_fair_prob=0.50,  # True CLV = (2.10 * 0.50) - 1 = +5.0%
        kickoff=ko,
        source="pinnacle_sharp",
        db_path=db_file,
    )
    record_settlement(
        home="Arsenal",
        away="Chelsea",
        final_score="2-1",
        kickoff=ko,
        db_path=db_file,
    )

    # 2. Double Chance matched on exact market/outcome
    record_closing_line(
        home="Liverpool",
        away="Everton",
        market="Double Chance",
        outcome="Home or Draw",
        closing_odds=1.22,
        closing_fair_prob=0.80,
        kickoff=ko,
        source="football_com_live",
        db_path=db_file,
    )
    record_closing_line(
        home="Liverpool",
        away="Everton",
        market="Double Chance",
        outcome="Home or Draw",
        closing_odds=1.25,
        closing_fair_prob=0.80,  # True CLV = (1.22 * 0.80) - 1 = -2.4%
        kickoff=ko,
        source="pinnacle_sharp",
        db_path=db_file,
    )

    # 3. Over/Under matched with specifier
    record_closing_line(
        home="Bayern Munich",
        away="Dortmund",
        market="Over/Under",
        outcome="Over 2.5",
        specifier="total=2.5",
        closing_odds=1.80,
        closing_fair_prob=0.54,
        kickoff=ko,
        source="football_com_live",
        db_path=db_file,
    )
    record_closing_line(
        home="Bayern Munich",
        away="Dortmund",
        market="Over/Under",
        outcome="Over 2.5",
        specifier="total=2.5",
        closing_odds=1.78,
        closing_fair_prob=0.56,  # True CLV = (1.80 * 0.56) - 1 = +0.8%
        kickoff=ko,
        source="pinnacle_sharp",
        db_path=db_file,
    )

    # 4. Unmatched single-source row (must not appear in report)
    record_closing_line(
        home="PSG",
        away="Lyon",
        market="Over/Under",
        outcome="Over 1.5",
        specifier="total=1.5",
        closing_odds=1.18,
        closing_fair_prob=0.82,
        kickoff=ko,
        source="football_com_live",
        db_path=db_file,
    )


def test_market_bucket_grouping() -> None:
    assert _market_bucket("1X2") == "1X2 / 2UP"
    assert _market_bucket("1X2 - 2UP") == "1X2 / 2UP"
    assert _market_bucket("Double Chance") == "Double Chance"
    assert _market_bucket("Over/Under") == "Over/Under"


def test_load_clv_pairs_normalizes_2up_and_matches_markets(tmp_path: Path) -> None:
    db_file = tmp_path / "clv.db"
    _seed_sample_db(db_file)

    pairs = _load_clv_pairs(db_path=db_file)
    assert len(pairs) == 3

    by_bucket = {r["market_bucket"]: r for r in pairs}
    assert set(by_bucket.keys()) == {"1X2 / 2UP", "Double Chance", "Over/Under"}

    # 1X2 - 2UP retains display label, matches Pinnacle 1X2, includes final score
    one_x_two = by_bucket["1X2 / 2UP"]
    assert one_x_two["market"] == "1X2 - 2UP"
    assert one_x_two["final_score"] == "2-1"
    assert one_x_two["true_clv"] == pytest.approx(0.05, abs=1e-4)

    # Double Chance
    dc = by_bucket["Double Chance"]
    assert dc["final_score"] == "-"
    assert dc["true_clv"] == pytest.approx(-0.024, abs=1e-4)

    # Over/Under
    ou = by_bucket["Over/Under"]
    assert ou["specifier"] == "total=2.5"
    assert ou["true_clv"] == pytest.approx(0.008, abs=1e-4)

    # Filtering by '1X2' should include '1X2 - 2UP'
    filtered = _load_clv_pairs(db_path=db_file, market_filter="1X2")
    assert len(filtered) == 1
    assert filtered[0]["market"] == "1X2 - 2UP"


def test_print_clv_report_outputs_market_breakdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_file = tmp_path / "clv.db"
    _seed_sample_db(db_file)

    print_clv_report(db_path=db_file)
    out = capsys.readouterr().out

    assert "True CLV Benchmark Report" in out
    assert "Overall: 3 matched line(s)" in out
    assert "Beat Pinnacle: 2/3 (66.7%)" in out
    assert "--- Breakdown by Market ---" in out
    assert "1X2 / 2UP" in out
    assert "Double Chance" in out
    assert "Over/Under" in out