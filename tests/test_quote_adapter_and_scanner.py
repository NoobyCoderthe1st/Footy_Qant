from datetime import datetime, timedelta, timezone

from booker.client import extract_market_quotes
from engine.match_analyzer import MarketQuote
from engine.mega_slip_builder import build_mega_slip
from engine.weekend_scanner import scan_weekend_slate
from models.domain import Fixture, TeamMetrics


def test_extract_market_quotes_parses_all_markets_and_skips_inactive() -> None:
    markets = [
        {
            "id": 1,
            "desc": "1X2",
            "specifier": None,
            "outcomes": [
                {"id": 1, "desc": "Home", "odds": "1.65", "isActive": 1},
                {"id": 2, "desc": "Draw", "odds": "4.00", "isActive": 1},
                {"id": 3, "desc": "Away", "odds": "5.20", "isActive": 1},
            ],
        },
        {
            "id": 10,
            "desc": "Double Chance",
            "specifier": None,
            "outcomes": [
                {"id": 9, "desc": "1X", "odds": "1.18", "isActive": 1},
                {"id": 10, "desc": "12", "odds": "1.25", "isActive": 1},
            ],
        },
        {
            "id": 11,
            "desc": "Draw No Bet",
            "specifier": None,
            "outcomes": [
                {"id": 4, "desc": "Home", "odds": "1.28", "isActive": 1},
                {"id": 5, "desc": "Away", "odds": "3.60", "isActive": 1},
            ],
        },
        {
            "id": 18,
            "desc": "Over/Under",
            "specifier": "total=2.50",
            "outcomes": [
                {"id": 12, "desc": "Over 2.5", "odds": "1.90", "isActive": 1},
                {"id": 13, "desc": "Under 2.5", "odds": "1.95", "isActive": 1},
            ],
        },
        {
            # Non-supported line should be ignored
            "id": 19,
            "desc": "Over/Under",
            "specifier": "total=4.50",
            "outcomes": [
                {"id": 14, "desc": "Over 4.5", "odds": "4.50", "isActive": 1},
                {"id": 15, "desc": "Under 4.5", "odds": "1.18", "isActive": 1},
            ],
        },
        {
            "id": 29,
            "desc": "GG/NG",
            "specifier": None,
            "outcomes": [
                {"id": 74, "desc": "GG", "odds": "1.80", "isActive": 1},
                {"id": 76, "desc": "NG", "odds": "2.00", "isActive": 0},  # inactive
            ],
        },
    ]

    quotes = extract_market_quotes("sr:match:123", markets)
    by_key = {(q.market, q.outcome): q for q in quotes}

    assert by_key[("1X2", "Home")].odds == 1.65
    assert by_key[("Double Chance", "Home or Draw")].opposite_odds is None
    assert by_key[("Draw No Bet", "Home")].opposite_odds == 3.60
    assert by_key[("Over/Under", "Over 2.5")].opposite_odds == 1.95
    assert by_key[("Over/Under", "Over 2.5")].order_payload == {
        "eventId": "sr:match:123",
        "marketId": "18",
        "specifier": "total=2.50",
        "outcomeId": "12",
    }
    assert ("Over/Under", "Over 4.5") not in by_key
    assert ("BTTS", "Yes") in by_key
    assert ("BTTS", "No") not in by_key


def test_weekend_scanner_dedups_skips_youth_and_feeds_mega_slip() -> None:
    now = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
    ko = now + timedelta(hours=5)

    def mk(fid: str, h: str, a: str, lg: str = "Premier League", start: datetime = ko) -> Fixture:
        return Fixture(
            fixture_id=fid,
            league=lg,
            league_tier=1,
            league_size=20,
            kickoff=start,
            home=TeamMetrics(
                name=h,
                rank=3,
                last_5=["W", "W", "D", "W", "W"],
                home_attack_rate=2.0,
                home_concede_rate=0.9,
            ),
            away=TeamMetrics(
                name=a,
                rank=15,
                last_5=["L", "D", "L", "W", "L"],
                away_attack_rate=1.0,
                away_concede_rate=1.8,
            ),
        )

    fxs_v4 = {i: mk(f"fd:{i}", f"HomeClub{i}", f"AwayClub{i}") for i in range(12)}
    fx_dup = mk("espn:dup", "HomeClub0", "AwayClub0")
    fx_women = mk("espn:w", "Arsenal Women", "Chelsea Women")
    fx_u21 = mk("espn:u21", "Leeds U21", "Everton U21")
    fx_friendly = mk("espn:fr", "Club Alpha", "Club Beta", lg="Club Friendly")
    fx_past = mk("espn:p", "Past Home", "Past Away", start=now - timedelta(minutes=20))

    class FakeFetcher:
        def fetch_raw_fixtures(self, date_str: str):
            return [{"status": "TIMED", "utcDate": ko.isoformat(), "id": i} for i in range(12)]

        def build_fixture(self, raw: dict, date_str: str):
            return fxs_v4[raw["id"]]

    class FakeESPN:
        def fetch_daily_fixtures(self, date_str: str, max_fixtures: int = 80):
            return [fx_dup, fx_women, fx_u21, fx_friendly, fx_past]

    def fake_quotes(fx: Fixture):
        return [
            MarketQuote("1X2", "Home", 1.85),
            MarketQuote("1X2", "Draw", 3.60),
            MarketQuote("1X2", "Away", 4.30),
            MarketQuote("Over/Under", "Over 2.5", 1.90),
            MarketQuote("Over/Under", "Under 2.5", 1.95),
        ]

    scan = scan_weekend_slate(
        dates=["2026-12-19"],
        max_shortlist=30,
        delay_sec=0.0,
        enrich_availability=False,
        enrich_context=False,
        now_utc=now,
        fetcher=FakeFetcher(),
        espn_client=FakeESPN(),
        quote_fn=fake_quotes,
        injected_clients=True,
    )

    assert scan.discovered_count == 12
    assert scan.quoted_count == 12
    assert scan.unquoted_count == 0

    slip = build_mega_slip(scan.leg_pool, target_odds=100.0, mode="max_hit_prob", min_leg_odds=1.20)
    assert slip.target_met
    assert len({c.match_key for c in slip.legs}) == len(slip.legs)