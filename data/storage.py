import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from models.domain import Rule, Slip
from utils.team_registry import canonical_pair_key

DEFAULT_RULES_PATH = Path("data/rules.json")
DEFAULT_SLIPS_PATH = Path("data/slips_history.json")
DEFAULT_DB_PATH = Path("data/footy_quant.db")

_SCORE_RE = re.compile(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$")

_SNAPSHOT_COLS: tuple[str, ...] = (
    "slip_id",
    "snapshot_at",
    "snapshot_kind",
    "fixture_id",
    "event_id",
    "match_key",
    "kickoff",
    "league",
    "home",
    "away",
    "market",
    "outcome",
    "specifier",
    "odds",
    "opposite_odds",
    "home_win_odds",
    "draw_odds",
    "away_win_odds",
    "model_prob",
    "market_fair_prob",
    "mkt_method",
    "blended_prob",
    "blended_ev",
    "gap",
    "disagreement_flag",
    "uncertainty_score",
    "lineup_home",
    "lineup_away",
    "rotation_risk_home",
    "rotation_risk_away",
    "stakes_home",
    "stakes_away",
    "mutual_draw_benefit",
    "lambda_home",
    "lambda_away",
    "script",
    "rules_json",
    "context_json",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_utc(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _norm_spec(specifier: Optional[str]) -> str:
    return str(specifier or "").strip().lower()


def build_match_key(home: str, away: str, kickoff: Optional[str] = None) -> str:
    """Canonical UTC-date match key shared across feeds, snapshots, closing lines, and settlements."""
    h, a = canonical_pair_key(home, away)
    dt = _parse_utc(kickoff)
    if dt is not None:
        return f"{h}__{a}__{dt.date().isoformat()}"
    raw = str(kickoff or "").strip()
    if len(raw) >= 10 and raw[4:5] == "-":
        return f"{h}__{a}__{raw[:10]}"
    return f"{h}__{a}"


def get_db_path(db_path: Optional[Path] = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_override = os.getenv("FOOTY_DB_PATH", "").strip()
    return Path(env_override) if env_override else DEFAULT_DB_PATH


def _is_sqlite_path(filepath: Path) -> bool:
    return filepath.suffix.lower() in {".db", ".sqlite", ".sqlite3"}


def _resolve_backend(filepath: Optional[Path]) -> tuple[str, Path, bool]:
    """Routes None, DEFAULT_SLIPS_PATH, and *.db/*.sqlite paths to SQLite; preserves custom *.json paths."""
    if filepath is None:
        return "sqlite", get_db_path(), True
    if _is_sqlite_path(filepath):
        return "sqlite", filepath, False
    if filepath == DEFAULT_SLIPS_PATH:
        return "sqlite", get_db_path(), True
    return "json", filepath, False


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: Optional[Path] = None, auto_migrate: bool = True) -> Path:
    """Creates SQLite schema idempotently and migrates legacy slips_history.json once."""
    target = get_db_path(db_path)
    should_migrate = auto_migrate and (target == get_db_path())

    with closing(_connect(target)) as conn:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS slips (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    booking_code TEXT,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_slips_created
                    ON slips (created_at);

                CREATE TABLE IF NOT EXISTS pick_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slip_id TEXT,
                    snapshot_at TEXT NOT NULL,
                    snapshot_kind TEXT NOT NULL,
                    fixture_id TEXT,
                    event_id TEXT,
                    match_key TEXT NOT NULL,
                    kickoff TEXT,
                    league TEXT,
                    home TEXT NOT NULL,
                    away TEXT NOT NULL,
                    market TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    specifier TEXT,
                    odds REAL,
                    opposite_odds REAL,
                    home_win_odds REAL,
                    draw_odds REAL,
                    away_win_odds REAL,
                    model_prob REAL,
                    market_fair_prob REAL,
                    mkt_method TEXT,
                    blended_prob REAL,
                    blended_ev REAL,
                    gap REAL,
                    disagreement_flag INTEGER NOT NULL DEFAULT 0,
                    uncertainty_score REAL,
                    lineup_home TEXT,
                    lineup_away TEXT,
                    rotation_risk_home REAL,
                    rotation_risk_away REAL,
                    stakes_home TEXT,
                    stakes_away TEXT,
                    mutual_draw_benefit INTEGER NOT NULL DEFAULT 0,
                    lambda_home REAL,
                    lambda_away REAL,
                    script TEXT,
                    rules_json TEXT,
                    context_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_snapshots_match_kind
                    ON pick_snapshots (match_key, market, outcome, snapshot_kind, snapshot_at);
                CREATE INDEX IF NOT EXISTS idx_snapshots_kickoff_kind
                    ON pick_snapshots (kickoff, snapshot_kind);

                CREATE TABLE IF NOT EXISTS closing_lines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_key TEXT NOT NULL,
                    event_id TEXT,
                    kickoff TEXT,
                    home TEXT NOT NULL,
                    away TEXT NOT NULL,
                    market TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    specifier TEXT NOT NULL DEFAULT '',
                    closing_odds REAL,
                    closing_fair_prob REAL,
                    mkt_method TEXT,
                    home_win_odds REAL,
                    draw_odds REAL,
                    away_win_odds REAL,
                    opposite_odds REAL,
                    captured_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    UNIQUE(match_key, market, outcome, specifier, source)
                );

                CREATE TABLE IF NOT EXISTS settlements (
                    match_key TEXT PRIMARY KEY,
                    home TEXT NOT NULL,
                    away TEXT NOT NULL,
                    kickoff TEXT,
                    final_score TEXT NOT NULL,
                    home_goals INTEGER,
                    away_goals INTEGER,
                    settled_at TEXT NOT NULL,
                    source TEXT
                );

                CREATE TABLE IF NOT EXISTS historical_results (
                    match_key TEXT PRIMARY KEY,
                    league TEXT NOT NULL,
                    home TEXT NOT NULL,
                    away TEXT NOT NULL,
                    kickoff TEXT NOT NULL,
                    home_goals INTEGER NOT NULL,
                    away_goals INTEGER NOT NULL,
                    home_xg REAL,
                    away_xg REAL,
                    source TEXT DEFAULT 'fd_v4'
                    );

                CREATE TABLE IF NOT EXISTS forebet_benchmarks (
                    match_id TEXT PRIMARY KEY,
                    match_date TEXT NOT NULL,
                    kickoff_raw TEXT,
                    league_tag TEXT,
                    home TEXT NOT NULL,
                    away TEXT NOT NULL,
                    match_key TEXT NOT NULL,
                    prob_1 REAL,
                    prob_x REAL,
                    prob_2 REAL,
                    odds_1 REAL,
                    odds_x REAL,
                    odds_2 REAL,
                    predicted_pick TEXT,
                    predicted_score TEXT,
                    avg_goals REAL,
                    actual_score TEXT,
                    ht_score TEXT,
                    match_url TEXT,
                    fetched_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_forebet_date
                    ON forebet_benchmarks (match_date);
                CREATE INDEX IF NOT EXISTS idx_forebet_match_key
                    ON forebet_benchmarks (match_key);
                """
            )
            
            cl_row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='closing_lines'"
            ).fetchone()
            cl_sql = (cl_row["sql"] or "") if cl_row else ""
            if "UNIQUE(match_key, market, outcome, specifier, source)" not in cl_sql:
                conn.executescript(
                    """
                    CREATE TABLE closing_lines_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        match_key TEXT NOT NULL,
                        event_id TEXT,
                        kickoff TEXT,
                        home TEXT NOT NULL,
                        away TEXT NOT NULL,
                        market TEXT NOT NULL,
                        outcome TEXT NOT NULL,
                        specifier TEXT NOT NULL DEFAULT '',
                        closing_odds REAL,
                        closing_fair_prob REAL,
                        mkt_method TEXT,
                        home_win_odds REAL,
                        draw_odds REAL,
                        away_win_odds REAL,
                        opposite_odds REAL,
                        captured_at TEXT NOT NULL,
                        source TEXT NOT NULL,
                        UNIQUE(match_key, market, outcome, specifier, source)
                    );

                    INSERT OR IGNORE INTO closing_lines_new (
                        id, match_key, event_id, kickoff, home, away, market, outcome, specifier,
                        closing_odds, closing_fair_prob, mkt_method,
                        home_win_odds, draw_odds, away_win_odds, opposite_odds,
                        captured_at, source
                    )
                    SELECT
                        id, match_key, event_id, kickoff, home, away, market, outcome, specifier,
                        closing_odds, closing_fair_prob, mkt_method,
                        home_win_odds, draw_odds, away_win_odds, opposite_odds,
                        captured_at, source
                    FROM closing_lines;

                    DROP TABLE closing_lines;
                    ALTER TABLE closing_lines_new RENAME TO closing_lines;
                    """
                )

            conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', '1')"
            )

            if should_migrate:
                migrated = conn.execute(
                    "SELECT value FROM meta WHERE key = 'json_migrated_at'"
                ).fetchone()
                if migrated is None and DEFAULT_SLIPS_PATH.exists():
                    try:
                        raw_items = json.loads(DEFAULT_SLIPS_PATH.read_text(encoding="utf-8"))
                        if isinstance(raw_items, list):
                            now = _now_iso()
                            for item in raw_items:
                                slip = Slip.model_validate(item)
                                conn.execute(
                                    """
                                    INSERT OR IGNORE INTO slips (id, created_at, booking_code, payload_json, updated_at)
                                    VALUES (?, ?, ?, ?, ?)
                                    """,
                                    (
                                        slip.id,
                                        slip.created_at,
                                        slip.booking_code,
                                        json.dumps(slip.model_dump()),
                                        now,
                                    ),
                                )
                        conn.execute(
                            "INSERT OR REPLACE INTO meta (key, value) VALUES ('json_migrated_at', ?)",
                            (_now_iso(),),
                        )
                        conn.execute("DELETE FROM meta WHERE key = 'json_migration_error'")
                    except Exception as exc:
                        conn.execute(
                            "INSERT OR REPLACE INTO meta (key, value) VALUES ('json_migration_error', ?)",
                            (str(exc)[:300],),
                        )
    return target


# --- Rules (JSON config) ---
def load_rules(filepath: Path = DEFAULT_RULES_PATH) -> list[Rule]:
    """Loads active and inactive rules from JSON. Returns [] if file does not exist."""
    if not filepath.exists():
        return []
    raw_items = json.loads(filepath.read_text(encoding="utf-8"))
    return [Rule.model_validate(item) for item in raw_items]


def save_rules(rules: list[Rule], filepath: Path = DEFAULT_RULES_PATH) -> None:
    """Serializes a list of Rule models to JSON, creating parent folders if needed."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    payload = [rule.model_dump() for rule in rules]
    filepath.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --- Slips (SQLite default, JSON fallback for explicit custom *.json paths) ---
def load_slips(filepath: Optional[Path] = None) -> list[Slip]:
    backend, target, auto_migrate = _resolve_backend(filepath)
    if backend == "json":
        if not target.exists():
            return []
        raw_items = json.loads(target.read_text(encoding="utf-8"))
        return [Slip.model_validate(item) for item in raw_items]

    init_db(target, auto_migrate=auto_migrate)
    with closing(_connect(target)) as conn:
        rows = conn.execute(
            "SELECT payload_json FROM slips ORDER BY created_at ASC, rowid ASC"
        ).fetchall()
    return [Slip.model_validate(json.loads(r["payload_json"])) for r in rows]


def save_slips(slips: list[Slip], filepath: Optional[Path] = None) -> None:
    backend, target, auto_migrate = _resolve_backend(filepath)
    if backend == "json":
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [slip.model_dump() for slip in slips]
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return

    init_db(target, auto_migrate=auto_migrate)
    now = _now_iso()
    with closing(_connect(target)) as conn:
        with conn:
            conn.execute("DELETE FROM slips")
            for slip in slips:
                conn.execute(
                    """
                    INSERT INTO slips (id, created_at, booking_code, payload_json, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        slip.id,
                        slip.created_at,
                        slip.booking_code,
                        json.dumps(slip.model_dump()),
                        now,
                    ),
                )


def append_slip(slip: Slip, filepath: Optional[Path] = None) -> None:
    backend, target, auto_migrate = _resolve_backend(filepath)
    if backend == "json":
        slips = load_slips(target)
        slips.append(slip)
        save_slips(slips, target)
        return

    init_db(target, auto_migrate=auto_migrate)
    with closing(_connect(target)) as conn:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO slips (id, created_at, booking_code, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    slip.id,
                    slip.created_at,
                    slip.booking_code,
                    json.dumps(slip.model_dump()),
                    _now_iso(),
                ),
            )


def find_slip_by_id(slip_id: str, filepath: Optional[Path] = None) -> Optional[Slip]:
    backend, target, auto_migrate = _resolve_backend(filepath)
    if backend == "json":
        for slip in load_slips(target):
            if slip.id == slip_id:
                return slip
        return None

    init_db(target, auto_migrate=auto_migrate)
    with closing(_connect(target)) as conn:
        row = conn.execute(
            "SELECT payload_json FROM slips WHERE id = ?", (slip_id,)
        ).fetchone()
    return Slip.model_validate(json.loads(row["payload_json"])) if row else None


def delete_slip_by_id(slip_id: str, filepath: Optional[Path] = None) -> bool:
    backend, target, auto_migrate = _resolve_backend(filepath)
    if backend == "json":
        slips = load_slips(target)
        remaining = [slip for slip in slips if slip.id != slip_id]
        if len(remaining) == len(slips):
            return False
        save_slips(remaining, target)
        return True

    init_db(target, auto_migrate=auto_migrate)
    with closing(_connect(target)) as conn:
        with conn:
            cur = conn.execute("DELETE FROM slips WHERE id = ?", (slip_id,))
    return cur.rowcount > 0


def update_slip_by_id(
    slip_id: str, updated_slip: Slip, filepath: Optional[Path] = None
) -> bool:
    backend, target, auto_migrate = _resolve_backend(filepath)
    if backend == "json":
        slips = load_slips(target)
        for i, slip in enumerate(slips):
            if slip.id == slip_id:
                slips[i] = updated_slip
                save_slips(slips, target)
                return True
        return False

    init_db(target, auto_migrate=auto_migrate)
    with closing(_connect(target)) as conn:
        with conn:
            cur = conn.execute(
                """
                UPDATE slips
                SET created_at = ?, booking_code = ?, payload_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    updated_slip.created_at,
                    updated_slip.booking_code,
                    json.dumps(updated_slip.model_dump()),
                    _now_iso(),
                    slip_id,
                ),
            )
    return cur.rowcount > 0


# --- Immutable snapshots, closing lines, and settlements ---
def record_pick_snapshot(
    snapshot: dict[str, Any],
    db_path: Optional[Path] = None,
) -> int:
    """Appends an immutable pre-kickoff / booked / closing snapshot row and returns its id."""
    target = init_db(db_path, auto_migrate=(db_path is None))
    home = str(snapshot["home"])
    away = str(snapshot["away"])
    kickoff = snapshot.get("kickoff")
    match_key = str(snapshot.get("match_key") or build_match_key(home, away, kickoff))

    rules_val = snapshot.get("rules_json")
    if isinstance(rules_val, (list, dict)):
        rules_json = json.dumps(rules_val)
    else:
        rules_json = rules_val

    ctx_val = snapshot.get("context_json")
    if isinstance(ctx_val, (list, dict)):
        context_json = json.dumps(ctx_val)
    else:
        context_json = ctx_val

    row_map: dict[str, Any] = {
        "slip_id": snapshot.get("slip_id"),
        "snapshot_at": str(snapshot.get("snapshot_at") or _now_iso()),
        "snapshot_kind": str(snapshot.get("snapshot_kind") or "SCREENED").upper(),
        "fixture_id": snapshot.get("fixture_id"),
        "event_id": snapshot.get("event_id"),
        "match_key": match_key,
        "kickoff": kickoff,
        "league": snapshot.get("league"),
        "home": home,
        "away": away,
        "market": str(snapshot["market"]),
        "outcome": str(snapshot["outcome"]),
        "specifier": snapshot.get("specifier"),
        "odds": snapshot.get("odds"),
        "opposite_odds": snapshot.get("opposite_odds"),
        "home_win_odds": snapshot.get("home_win_odds"),
        "draw_odds": snapshot.get("draw_odds"),
        "away_win_odds": snapshot.get("away_win_odds"),
        "model_prob": snapshot.get("model_prob"),
        "market_fair_prob": snapshot.get("market_fair_prob"),
        "mkt_method": snapshot.get("mkt_method"),
        "blended_prob": snapshot.get("blended_prob"),
        "blended_ev": snapshot.get("blended_ev"),
        "gap": snapshot.get("gap"),
        "disagreement_flag": 1 if snapshot.get("disagreement_flag") else 0,
        "uncertainty_score": snapshot.get("uncertainty_score"),
        "lineup_home": snapshot.get("lineup_home"),
        "lineup_away": snapshot.get("lineup_away"),
        "rotation_risk_home": snapshot.get("rotation_risk_home"),
        "rotation_risk_away": snapshot.get("rotation_risk_away"),
        "stakes_home": snapshot.get("stakes_home"),
        "stakes_away": snapshot.get("stakes_away"),
        "mutual_draw_benefit": 1 if snapshot.get("mutual_draw_benefit") else 0,
        "lambda_home": snapshot.get("lambda_home"),
        "lambda_away": snapshot.get("lambda_away"),
        "script": snapshot.get("script"),
        "rules_json": rules_json,
        "context_json": context_json,
    }
    cols_sql = ", ".join(_SNAPSHOT_COLS)
    placeholders = ", ".join("?" for _ in _SNAPSHOT_COLS)
    values = tuple(row_map[c] for c in _SNAPSHOT_COLS)

    with closing(_connect(target)) as conn:
        with conn:
            cur = conn.execute(
                f"INSERT INTO pick_snapshots ({cols_sql}) VALUES ({placeholders})",
                values,
            )
            return int(cur.lastrowid)


def list_pick_snapshots(
    limit: int = 200,
    snapshot_kind: Optional[str] = None,
    match_key: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    target = init_db(db_path, auto_migrate=(db_path is None))
    clauses: list[str] = []
    params: list[Any] = []
    if snapshot_kind:
        clauses.append("snapshot_kind = ?")
        params.append(snapshot_kind.upper())
    if match_key:
        clauses.append("match_key = ?")
        params.append(match_key)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, int(limit)))

    with closing(_connect(target)) as conn:
        rows = conn.execute(
            f"SELECT * FROM pick_snapshots {where_sql} ORDER BY id DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    return [dict(r) for r in rows]


def record_closing_line(
    home: str,
    away: str,
    market: str,
    outcome: str,
    closing_odds: Optional[float],
    closing_fair_prob: Optional[float],
    kickoff: Optional[str] = None,
    specifier: Optional[str] = None,
    event_id: Optional[str] = None,
    mkt_method: Optional[str] = None,
    home_win_odds: Optional[float] = None,
    draw_odds: Optional[float] = None,
    away_win_odds: Optional[float] = None,
    opposite_odds: Optional[float] = None,
    captured_at: Optional[str] = None,
    source: str = "football_com_live",
    force: bool = False,
    db_path: Optional[Path] = None,
) -> bool:
    """
    Stores the latest pre-kickoff closing quote per (match_key, market, outcome, specifier).
    Returns False if skipped to protect a manual entry or earlier true pre-kickoff quote.
    """
    if closing_odds is None and closing_fair_prob is None:
        return False

    target = init_db(db_path, auto_migrate=(db_path is None))
    m_key = build_match_key(home, away, kickoff)
    spec_key = _norm_spec(specifier)
    cap_iso = captured_at or _now_iso()
    cap_dt = _parse_utc(cap_iso)
    ko_dt = _parse_utc(kickoff)

    with closing(_connect(target)) as conn:
        manual_row = conn.execute(
            """
            SELECT 1 FROM closing_lines
            WHERE match_key = ? AND market = ? AND outcome = ? AND specifier = ? AND source = 'manual'
            """,
            (m_key, market, outcome, spec_key),
        ).fetchone()
        if manual_row is not None and source != "manual" and not force:
            return False

        existing = conn.execute(
            """
            SELECT source, captured_at FROM closing_lines
            WHERE match_key = ? AND market = ? AND outcome = ? AND specifier = ? AND source = ?
            """,
            (m_key, market, outcome, spec_key, source),
        ).fetchone()

        if existing is not None and not force:
            if existing["source"] == "manual" and source != "manual":
                return False
            if ko_dt is not None and cap_dt is not None:
                if (cap_dt - ko_dt).total_seconds() > 300:
                    return False

        with conn:
            conn.execute(
                """
                INSERT INTO closing_lines (
                    match_key, event_id, kickoff, home, away, market, outcome, specifier,
                    closing_odds, closing_fair_prob, mkt_method,
                    home_win_odds, draw_odds, away_win_odds, opposite_odds,
                    captured_at, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_key, market, outcome, specifier, source) DO UPDATE SET
                    event_id = COALESCE(excluded.event_id, closing_lines.event_id),
                    kickoff = COALESCE(excluded.kickoff, closing_lines.kickoff),
                    closing_odds = excluded.closing_odds,
                    closing_fair_prob = excluded.closing_fair_prob,
                    mkt_method = excluded.mkt_method,
                    home_win_odds = excluded.home_win_odds,
                    draw_odds = excluded.draw_odds,
                    away_win_odds = excluded.away_win_odds,
                    opposite_odds = excluded.opposite_odds,
                    captured_at = excluded.captured_at,
                    source = excluded.source
                """,
                (
                    m_key,
                    event_id,
                    kickoff,
                    home,
                    away,
                    market,
                    outcome,
                    spec_key,
                    closing_odds,
                    closing_fair_prob,
                    mkt_method,
                    home_win_odds,
                    draw_odds,
                    away_win_odds,
                    opposite_odds,
                    cap_iso,
                    source,
                ),
            )
    return True


def get_closing_line(
    home: str,
    away: str,
    market: str,
    outcome: str,
    kickoff: Optional[str] = None,
    specifier: Optional[str] = None,
    source: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Optional[dict[str, Any]]:
    target = init_db(db_path, auto_migrate=(db_path is None))
    m_key = build_match_key(home, away, kickoff)
    spec_key = _norm_spec(specifier)
    with closing(_connect(target)) as conn:
        if source:
            row = conn.execute(
                """
                SELECT * FROM closing_lines
                WHERE match_key = ? AND market = ? AND outcome = ? AND specifier = ? AND source = ?
                """,
                (m_key, market, outcome, spec_key, source),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT * FROM closing_lines
                WHERE match_key = ? AND market = ? AND outcome = ? AND specifier = ?
                ORDER BY captured_at DESC
                LIMIT 1
                """,
                (m_key, market, outcome, spec_key),
            ).fetchone()
    return dict(row) if row else None


def record_settlement(
    home: str,
    away: str,
    final_score: str,
    kickoff: Optional[str] = None,
    source: str = "post_mortem",
    db_path: Optional[Path] = None,
) -> bool:
    """Stores a parsed final score for ground-truth grading of screened & booked snapshots."""
    match = _SCORE_RE.match(str(final_score or ""))
    if not match:
        return False
    h_goals, a_goals = int(match.group(1)), int(match.group(2))
    target = init_db(db_path, auto_migrate=(db_path is None))
    m_key = build_match_key(home, away, kickoff)

    with closing(_connect(target)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO settlements (
                    match_key, home, away, kickoff, final_score, home_goals, away_goals, settled_at, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_key) DO UPDATE SET
                    final_score = excluded.final_score,
                    home_goals = excluded.home_goals,
                    away_goals = excluded.away_goals,
                    settled_at = excluded.settled_at,
                    source = excluded.source
                """,
                (
                    m_key,
                    home,
                    away,
                    kickoff,
                    f"{h_goals}-{a_goals}",
                    h_goals,
                    a_goals,
                    _now_iso(),
                    source,
                ),
            )
    return True


_HIST_SCHEMA = """
CREATE TABLE IF NOT EXISTS historical_results (
    match_key TEXT PRIMARY KEY,
    league TEXT NOT NULL,
    home TEXT NOT NULL,
    away TEXT NOT NULL,
    kickoff TEXT NOT NULL,
    home_goals INTEGER NOT NULL,
    away_goals INTEGER NOT NULL,
    home_xg REAL,
    away_xg REAL,
    source TEXT DEFAULT 'fd_v4'
)
"""


def upsert_historical_result(
    league: str,
    home: str,
    away: str,
    kickoff: str,
    home_goals: int,
    away_goals: int,
    home_xg: Optional[float] = None,
    away_xg: Optional[float] = None,
    source: str = "fd_v4",
    db_path: Optional[Path] = None,
) -> None:
    h_k, a_k = canonical_pair_key(home, away)
    match_key = f"{h_k}__{a_k}__{kickoff[:10]}"
    target = db_path or DEFAULT_DB_PATH
    with _connect(target) as con:
        con.execute(_HIST_SCHEMA)
        con.execute(
            """
            INSERT INTO historical_results
                (match_key, league, home, away, kickoff, home_goals, away_goals, home_xg, away_xg, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(match_key) DO UPDATE SET
                home_goals = excluded.home_goals,
                away_goals = excluded.away_goals,
                home_xg = COALESCE(excluded.home_xg, historical_results.home_xg),
                away_xg = COALESCE(excluded.away_xg, historical_results.away_xg),
                league = excluded.league
            """,
            (match_key, league, home, away, kickoff, int(home_goals), int(away_goals), home_xg, away_xg, source),
        )


def load_historical_results(
    league: Optional[str] = None,
    limit: int = 2000,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    target = db_path or DEFAULT_DB_PATH
    with _connect(target) as con:
        con.execute(_HIST_SCHEMA)
        con.row_factory = sqlite3.Row
        if league:
            rows = con.execute(
                "SELECT * FROM historical_results WHERE lower(league) = lower(?) ORDER BY kickoff DESC LIMIT ?",
                (league, limit),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM historical_results ORDER BY kickoff DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def save_forebet_rows(
    rows: list[Any],
    match_date: str,
    db_path: Optional[Path] = None,
) -> int:
    """Upserts Forebet benchmark rows into SQLite. Returns count written."""
    if not rows:
        return 0
    target = init_db(db_path, auto_migrate=(db_path is None))
    now_iso = _now_iso()
    written = 0

    with closing(_connect(target)) as conn:
        with conn:
            for r in rows:
                match_id = str(getattr(r, "match_id", "") or "").strip()
                if not match_id:
                    continue
                home = str(r.home)
                away = str(r.away)
                m_key = build_match_key(home, away, match_date)
                conn.execute(
                    """
                    INSERT INTO forebet_benchmarks (
                        match_id, match_date, kickoff_raw, league_tag, home, away, match_key,
                        prob_1, prob_x, prob_2, odds_1, odds_x, odds_2,
                        predicted_pick, predicted_score, avg_goals,
                        actual_score, ht_score, match_url, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(match_id) DO UPDATE SET
                        actual_score = COALESCE(NULLIF(excluded.actual_score, ''), forebet_benchmarks.actual_score),
                        ht_score = COALESCE(NULLIF(excluded.ht_score, ''), forebet_benchmarks.ht_score),
                        odds_1 = COALESCE(excluded.odds_1, forebet_benchmarks.odds_1),
                        odds_x = COALESCE(excluded.odds_x, forebet_benchmarks.odds_x),
                        odds_2 = COALESCE(excluded.odds_2, forebet_benchmarks.odds_2),
                        fetched_at = excluded.fetched_at
                    """,
                    (
                        match_id,
                        match_date,
                        getattr(r, "kickoff_raw", ""),
                        getattr(r, "league_tag", ""),
                        home,
                        away,
                        m_key,
                        getattr(r, "prob_1", None),
                        getattr(r, "prob_x", None),
                        getattr(r, "prob_2", None),
                        getattr(r, "odds_1", None),
                        getattr(r, "odds_x", None),
                        getattr(r, "odds_2", None),
                        getattr(r, "predicted_pick", ""),
                        getattr(r, "predicted_score", ""),
                        getattr(r, "avg_goals", None),
                        getattr(r, "actual_score", ""),
                        getattr(r, "ht_score", ""),
                        getattr(r, "match_url", ""),
                        now_iso,
                    ),
                )
                written += 1
    return written


def load_forebet_benchmarks(
    match_date: Optional[str] = None,
    league_tag: Optional[str] = None,
    limit: int = 500,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    target = init_db(db_path, auto_migrate=(db_path is None))
    clauses: list[str] = []
    params: list[Any] = []
    if match_date:
        clauses.append("match_date = ?")
        params.append(match_date)
    if league_tag:
        clauses.append("lower(league_tag) = lower(?)")
        params.append(league_tag)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, int(limit)))

    with closing(_connect(target)) as conn:
        rows = conn.execute(
            f"SELECT * FROM forebet_benchmarks {where_sql} ORDER BY match_date DESC, fetched_at DESC LIMIT ?",
            tuple(params),
        ).fetchall()
    return [dict(r) for r in rows]


def get_storage_stats(db_path: Optional[Path] = None) -> dict[str, Any]:
    target = init_db(db_path, auto_migrate=(db_path is None))
    with closing(_connect(target)) as conn:
        slips_n = conn.execute("SELECT COUNT(*) FROM slips").fetchone()[0]
        snaps_n = conn.execute("SELECT COUNT(*) FROM pick_snapshots").fetchone()[0]
        screened_n = conn.execute(
            "SELECT COUNT(*) FROM pick_snapshots WHERE snapshot_kind = 'SCREENED'"
        ).fetchone()[0]
        booked_n = conn.execute(
            "SELECT COUNT(*) FROM pick_snapshots WHERE snapshot_kind = 'BOOKED'"
        ).fetchone()[0]
        closing_n = conn.execute("SELECT COUNT(*) FROM closing_lines").fetchone()[0]
        settled_n = conn.execute("SELECT COUNT(*) FROM settlements").fetchone()[0]
        mig_row = conn.execute(
            "SELECT value FROM meta WHERE key = 'json_migrated_at'"
        ).fetchone()
        err_row = conn.execute(
            "SELECT value FROM meta WHERE key = 'json_migration_error'"
        ).fetchone()

    return {
        "db_path": str(target),
        "slips": int(slips_n),
        "pick_snapshots": int(snaps_n),
        "screened_snapshots": int(screened_n),
        "booked_snapshots": int(booked_n),
        "closing_lines": int(closing_n),
        "settlements": int(settled_n),
        "json_migrated_at": mig_row["value"] if mig_row else None,
        "json_migration_error": err_row["value"] if err_row else None,
    }


def export_db_snapshot_json(db_path: Optional[Path] = None) -> str:
    """Exports all SQLite tables into a single portable JSON string for backup/download."""
    target = init_db(db_path, auto_migrate=(db_path is None))
    with closing(_connect(target)) as conn:
        slips = [
            json.loads(r["payload_json"])
            for r in conn.execute(
                "SELECT payload_json FROM slips ORDER BY created_at ASC, rowid ASC"
            ).fetchall()
        ]
        snapshots = [
            dict(r)
            for r in conn.execute("SELECT * FROM pick_snapshots ORDER BY id ASC").fetchall()
        ]
        closing_lines = [
            dict(r)
            for r in conn.execute("SELECT * FROM closing_lines ORDER BY id ASC").fetchall()
        ]
        settlements = [
            dict(r)
            for r in conn.execute("SELECT * FROM settlements ORDER BY match_key ASC").fetchall()
        ]

    return json.dumps(
        {
            "exported_at": _now_iso(),
            "db_path": str(target),
            "slips": slips,
            "pick_snapshots": snapshots,
            "closing_lines": closing_lines,
            "settlements": settlements,
        },
        indent=2,
    )


def _ensure_forebet_ou_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS forebet_ou_benchmarks (
            match_id TEXT NOT NULL,
            match_date TEXT NOT NULL,
            league_tag TEXT,
            home TEXT,
            away TEXT,
            kickoff_raw TEXT,
            prob_under_25 REAL,
            prob_over_25 REAL,
            pred TEXT,
            avg_goals REAL,
            odds REAL,
            odds_under_25 REAL,
            odds_over_25 REAL,
            ft_score TEXT,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (match_id, match_date)
        )
        """
    )


def save_forebet_ou_rows(
    rows: list[Any],
    match_date: str,
    db_path: Optional[Path] = None,
) -> int:
    if not rows:
        return 0
    target = init_db(db_path, auto_migrate=(db_path is None))
    with closing(_connect(target)) as conn:
        _ensure_forebet_ou_table(conn)
        with conn:
            conn.executemany(
                """
                INSERT INTO forebet_ou_benchmarks (
                    match_id, match_date, league_tag, home, away, kickoff_raw,
                    prob_under_25, prob_over_25, pred, avg_goals,
                    odds, odds_under_25, odds_over_25, ft_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id, match_date) DO UPDATE SET
                    league_tag=excluded.league_tag,
                    prob_under_25=excluded.prob_under_25,
                    prob_over_25=excluded.prob_over_25,
                    pred=excluded.pred,
                    avg_goals=excluded.avg_goals,
                    odds=excluded.odds,
                    odds_under_25=excluded.odds_under_25,
                    odds_over_25=excluded.odds_over_25,
                    ft_score=COALESCE(excluded.ft_score, forebet_ou_benchmarks.ft_score),
                    updated_at=CURRENT_TIMESTAMP
                """,
                [
                    (
                        r.match_id,
                        match_date,
                        r.league_tag,
                        r.home,
                        r.away,
                        r.kickoff_raw,
                        r.prob_under_25,
                        r.prob_over_25,
                        r.pred,
                        r.avg_goals,
                        r.odds,
                        r.odds_under_25,
                        r.odds_over_25,
                        r.ft_score,
                    )
                    for r in rows
                ],
            )
    return len(rows)


def load_forebet_ou_benchmarks(
    match_date: Optional[str] = None,
    limit: int = 25000,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    target = init_db(db_path, auto_migrate=(db_path is None))
    with closing(_connect(target)) as conn:
        _ensure_forebet_ou_table(conn)
        if match_date:
            cur = conn.execute(
                "SELECT * FROM forebet_ou_benchmarks WHERE match_date = ? ORDER BY kickoff_raw LIMIT ?",
                (match_date, limit),
            )
        else:
            cur = conn.execute(
                "SELECT * FROM forebet_ou_benchmarks ORDER BY match_date DESC, kickoff_raw LIMIT ?",
                (limit,),
            )
        return [dict(row) for row in cur.fetchall()]


def _ensure_tactical_checks_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tactical_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at TEXT NOT NULL,
            match_label TEXT NOT NULL,
            filename TEXT,
            home_profile TEXT,
            away_profile TEXT,
            script TEXT,
            brief_action TEXT,
            best_angle TEXT,
            flags_json TEXT,
            lambda_home REAL,
            lambda_away REAL,
            dc_p_home REAL,
            dc_p_draw REAL,
            dc_p_away REAL,
            dc_p_over25 REAL,
            dc_p_btts_yes REAL,
            actual_score TEXT,
            outcome_note TEXT,
            UNIQUE(match_label, script, brief_action)
        )
        """
    )


def save_tactical_check(record: dict[str, Any]) -> bool:
    """Inserts or updates a tactical check in data/footy_quant.db."""
    import json

    db_path = "data/footy_quant.db"
    with sqlite3.connect(db_path) as conn:
        _ensure_tactical_checks_table(conn)
        conn.execute(
            """
            INSERT OR REPLACE INTO tactical_checks (
                logged_at, match_label, filename,
                home_profile, away_profile, script,
                brief_action, best_angle, flags_json,
                lambda_home, lambda_away,
                dc_p_home, dc_p_draw, dc_p_away,
                dc_p_over25, dc_p_btts_yes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                record.get("match_label", ""),
                record.get("filename", ""),
                record.get("home_profile", ""),
                record.get("away_profile", ""),
                record.get("script", ""),
                record.get("brief_action", ""),
                record.get("best_angle", ""),
                json.dumps(record.get("flags") or []),
                record.get("lambda_home"),
                record.get("lambda_away"),
                record.get("dc_p_home"),
                record.get("dc_p_draw"),
                record.get("dc_p_away"),
                record.get("dc_p_over25"),
                record.get("dc_p_btts_yes"),
            ),
        )
    return True


def load_tactical_checks(limit: int = 200) -> list[dict[str, Any]]:
    """Loads recently logged tactical checks for review/backtesting."""
    db_path = "data/footy_quant.db"
    with sqlite3.connect(db_path) as conn:
        _ensure_tactical_checks_table(conn)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM tactical_checks ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
        