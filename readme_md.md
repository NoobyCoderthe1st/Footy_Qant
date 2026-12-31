# ⚽ footy_app — Automated Football Betting & Odds-Auditing Pipeline

An end-to-end Python sports-betting automation, quantitative analysis, and live odds-auditing system. `footy_app` ingests fixture and market data from multiple APIs, evaluates matches through a deterministic rules and devigging engine, audits live sportsbook prices, and generates one-click Football.com booking codes.

---

## 📸 Dashboard Preview

> *Add your local Streamlit screenshot to `docs/dashboard.png` before pushing to GitHub.*

![Streamlit Dashboard Preview](docs/dashboard.png)

---

## 🏗️ Architecture Overview

```text
[1. Data Ingestion] ──▶ [2. Rules & Quant Engine] ──▶ [3. Live Odds Audit] ──▶ [4. Booking Code Gen]
  • football-data.org     • Pydantic v2 Models          • curl_cffi (Chrome)     • /orders/share POST
  • Sportradar Gismo      • 24-Rule Engine              • Event/Market Mapping   • Slip Consolidation
  • ESPN Lineups          • Power-Method Devigging      • CLV Snapshots          • One-Click Share Code
```

### 1. Data Ingestion
* **`football-data.org` (v4):** Pulls fixtures, standings, and head-to-head stats with automatic rate-limit throttling driven by `X-RequestsAvailable` and `X-RequestCounter-Reset` response headers, backed by daily local caching.
* **Sportradar Gismo & ESPN:** Fetches deep match metadata (`match_info`, `season_livetable`) and pre-match lineup updates.
* **Persistence:** Stores historical fixtures, picks, and odds snapshots in SQLite for backtesting and closing-line value (CLV) tracking.

### 2. Rules & Quant Engine
* **Type-Safe Domain Models:** Built with **Pydantic v2** to enforce strict schemas across ingestion, pricing, and execution layers.
* **24-Rule Deterministic Filter:** Screens fixtures for form, motivation, schedule congestion, and market-specific edges (1X2-2UP early payouts, Double Chance, Over/Under specifiers like `total=1.5` and `total=2.5`).
* **Power-Method Devigging:** Strips bookmaker overround to compute `market_fair_prob` and isolate genuine positive-EV edges.

### 3. Live Odds Audit
* **Anti-Bot & TLS Impersonation:** Uses `curl_cffi` (`impersonate="chrome"`) with exponential retry/backoff to reliably query internal sportsbook XHR endpoints.
* **Entity Resolution & Safety Guards:** Normalizes team names via regex and `SequenceMatcher` similarity thresholds while explicitly filtering out simulated reality leagues (`srl`), virtuals, youth (`u21`/`u19`), and women's fixtures to prevent mis-mapped bets.
* **Closing-Line Value (CLV):** Logs pre-kickoff odds snapshots to benchmark model accuracy against closing market prices.

### 4. Booking Code Generation
* **Reverse-Engineered Football.com Flow:**
  1. Resolves fixture names to internal `eventId` via `/api/ng/search`.
  2. Extracts exact `marketId`, `specifier`, and `outcomeId` from `/factsCenter/event`.
  3. Submits consolidated selections to `/orders/share` to return a live, ready-to-load `shareCode`.

---

## 📄 Sample `picks.json`

```json
{
  "generated_at": "2026-03-14T11:30:00Z",
  "booking_code": "BC9X4K2L",
  "total_odds": 2.84,
  "picks": [
    {
      "fixture_id": 498211,
      "league": "Premier League",
      "home_team": "Arsenal",
      "away_team": "Brighton",
      "kickoff_utc": "2026-03-14T15:00:00Z",
      "market": "1X2 - 2UP",
      "selection": "Home",
      "specifier": null,
      "bookmaker_odds": 1.62,
      "market_fair_prob": 0.648,
      "edge_pct": 4.98,
      "rules_passed": 22,
      "sportsbook_ref": {
        "event_id": "sr:match:50849122",
        "market_id": "1",
        "outcome_id": "1"
      }
    },
    {
      "fixture_id": 498215,
      "league": "Bundesliga",
      "home_team": "Bayer Leverkusen",
      "away_team": "VfB Stuttgart",
      "kickoff_utc": "2026-03-14T17:30:00Z",
      "market": "Over/Under",
      "selection": "Over 2.5",
      "specifier": "total=2.5",
      "bookmaker_odds": 1.75,
      "market_fair_prob": 0.601,
      "edge_pct": 5.18,
      "rules_passed": 21,
      "sportsbook_ref": {
        "event_id": "sr:match:50912044",
        "market_id": "18",
        "outcome_id": "12"
      }
    }
  ]
}
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/<your-username>/footy_app.git
cd footy_app
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment
Create a `.env` file in the project root (excluded from version control):
```env
FOOTBALL_DATA_API_KEY=your_api_key_here
```

### 3. Run the Dashboard
```bash
streamlit run app.py
```

### 4. Run Tests
```bash
pytest -v
```

---

## ⚠️ Disclaimer
This project is built for software engineering, data-pipeline, and quantitative modeling demonstration purposes. Always verify local regulations and practice responsible bankroll management.