1) footy_qant: Football Betting Analysis and Odds-Auditing Pipeline

A Python sports-betting automation and quantitative analysis app. It collects fixtures and market data from multiple sources, models match probabilities, screens selections against a rules engine, audits live Football.com prices and generates booking codes.

---------------------------------------------------------------

2) Dashboard Preview

<img width="1366" height="2267" alt="screencapture-localhost-8501-2026-12-21-13_24_10" src="https://github.com/user-attachments/assets/20cd865f-c3bf-4a3b-8fdc-714477a4fa23" />


---------------------------------------------------------------

3) Architecture Overview

```text
[1. Data Ingestion] ──▶ [2. Rules & Quant Engine] ──▶ [3. Live Odds Audit] ──▶ [4. Booking Code]
  • football-data.org     • Poisson / Dixon-Coles       • curl_cffi (Chrome)     • /orders/share POST
  • Sportradar, ESPN      • 24-rule engine              • Event/market mapping   • Slip consolidation
  • FotMob, odds APIs     • Margin removal              • CLV snapshots          • Share code
```

### 1. Data Ingestion
* **football-data.org (v4):** Fixtures, standings and head-to-head data, with throttling driven by the rate-limit response headers and local caching.
* **Sportradar, ESPN and FotMob:** Match metadata, fixtures, lineups, absences and xG.
* **API-Football and The Odds API:** Optional extra fixtures and sharp-market odds.
* **Persistence:** SQLite storage for results, pick snapshots, closing lines and settlements.

### 2. Rules & Quant Engine
* **Typed domain models:** Pydantic v2 schemas for fixtures, selections, picks and slips.
* **Match model:** Poisson and Dixon-Coles score probabilities, adjusted for form, availability and match context.
* **24 rules:** Match-level filters (form, derbies, European hangover, relegation clashes) plus slip-level exposure limits.
* **Margin removal:** Multiplicative, power and Shin methods to estimate fair probabilities.

### 3. Live Odds Audit
* **TLS impersonation:** `curl_cffi` with `impersonate="chrome"`, retries with backoff and a DNS-over-HTTPS fallback.
* **Entity resolution:** Team-name normalisation and similarity matching, filtering out simulated (`srl`), esports, youth and women's variants to avoid mis-mapped bets.
* **Closing line value (CLV):** Odds snapshots to compare picks against closing prices.

### 4. Booking Code Generation
1. Resolves team names to a Football.com `eventId` through its search endpoints.
2. Reads market, specifier and outcome IDs from `/factsCenter/event`.
3. Submits the selections to `/orders/share` and returns the share code.

These are unofficial endpoints and may change without notice.

---------------------------------------------------------------

4) Project Structure

| Folder | Contents |
| --- | --- |
| `booker/` | Football.com and Sportradar clients, odds audit, booking |
| `data/` | Data source clients, caching, storage |
| `engine/` | Models, rules, slip building, backtesting, settlement |
| `models/` | Pydantic domain models |
| `scripts/` | Daily run, result sync, reports |
| `utils/` | Team registry and calibration |
| `tests/` | Pytest suite |

---------------------------------------------------------------

5) Sample `picks.json`

```json
[
  {
    "home": "G Osaka",
    "away": "Kashiwa",
    "market": "Double Chance",
    "outcome": "Draw or Away"
  },
  {
    "home": "Munich",
    "away": "Barcelona",
    "market": "Over/Under",
    "specifier": "total=2.5",
    "outcome": "Over 2.5"
  }
]
```

Generate a booking code from a picks file (use upcoming fixtures):

```bash
python -m booker.client picks.json
```

---------------------------------------------------------------

6) Quick Start

### 1. Clone and install
Requires Python 3.10 or newer.

```bash
git clone https://github.com/noobycoderthe1st/footy_qant.git
cd footy_qant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install scipy pytest         # ratings model and tests
```

### 2. Configure environment
Create a `.env` file in the project root and keep it out of version control. Fill in the sources you use.

```env
FOOTBALL_DATA_KEY=
API_FOOTBALL_KEY=
ODDS_API_KEY=
GEMINI_API_KEY=
SPORTRADAR_TOKEN=
```

### 3. Run the dashboard
```bash
streamlit run app.py
```

### 4. Run the daily pipeline
```bash
python scripts/run_daily.py
python scripts/run_daily.py --settle --skip-screen
```

### 5. Run tests
```bash
python -m pytest -v
```

---

## ⚠️ Disclaimer
Built to demonstrate software engineering, data pipelines and quantitative modelling. Model output does not guarantee results. Bet responsibly (18+).
