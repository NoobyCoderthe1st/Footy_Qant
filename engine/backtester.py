import os
import argparse
import json
import math
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from data.storage import init_db
from utils.team_registry import canonical_pair_key

SnapshotKindFilter = Literal["SCREENED", "BOOKED", "ALL"]
ReadinessLabel = Literal["INSUFFICIENT_DATA", "PRELIMINARY", "ACTIONABLE"]

_SCORE_LINE_RE = re.compile(r"(\d+(?:\.\d+)?)")
_SPEC_TOTAL_RE = re.compile(r"total\s*=\s*(\d+(?:\.\d+)?)", re.I)

_DEFAULT_RHO = -0.11
_SCORE_GRID_MAX = 10
_PROB_EPS = 1e-6


@dataclass
class GradedSnapshot:
    snapshot_id: int
    match_key: str
    fixture_id: str
    snapshot_kind: str
    snapshot_at: str
    kickoff: str
    kickoff_date: str
    league: str
    home: str
    away: str
    market: str
    outcome: str
    specifier: str
    home_goals: int
    away_goals: int
    won: int  # 1 = won, 0 = lost
    odds: Optional[float]
    model_prob: Optional[float]
    market_fair_prob: Optional[float]
    blended_prob: Optional[float]
    home_win_odds: Optional[float]
    draw_odds: Optional[float]
    away_win_odds: Optional[float]
    lambda_home: Optional[float]
    lambda_away: Optional[float]
    closing_odds: Optional[float]
    closing_fair_prob: Optional[float]
    clv_pct: Optional[float]
    clv_is_fair: bool
    disagreement_flag: bool
    uncertainty_score: Optional[float]
    lineup_home: str
    lineup_away: str
    rotation_risk_home: Optional[float]
    rotation_risk_away: Optional[float]
    stakes_home: str
    stakes_away: str
    script: str
    rules_passed: list[str] = field(default_factory=list)
    wf_blended_prob: Optional[float] = None
    wf_scaled_prob: Optional[float] = None
    wf_blend_weight: Optional[float] = None
    wf_temp_alpha: Optional[float] = None
    wf_rho: Optional[float] = None


@dataclass
class BacktestReport:
    readiness: ReadinessLabel
    snapshot_kind_filter: SnapshotKindFilter
    raw_snapshots: int
    deduped_pre_ko: int
    dropped_post_ko: int
    unsettled_count: int
    void_or_unsupported_count: int
    settled_count: int
    screened_settled: int
    booked_settled: int
    selection_bias_warning: str
    win_rate_pct: Optional[float]
    flat_profit_units: float
    flat_roi_pct: Optional[float]
    max_drawdown_units: float
    clv_count: int
    clv_fair_count: int
    clv_avg_pct: Optional[float]
    # Paired apples-to-apples scores over rows with BOTH model_prob and market_fair_prob
    paired_count: int
    model_brier: Optional[float]
    market_brier: Optional[float]
    brier_diff_vs_market: Optional[float]
    model_log_loss: Optional[float]
    market_log_loss: Optional[float]
    log_loss_diff_vs_market: Optional[float]
    # 3-way 1X2 RPS comparison (requires lambda_h/lambda_a + 1X2 odds)
    rps_count: int
    model_rps: Optional[float]
    market_rps: Optional[float]
    rps_diff_vs_market: Optional[float]
    # Out-of-sample expanding walk-forward results
    wf_oos_count: int
    wf_raw_brier: Optional[float]
    wf_mkt_brier: Optional[float]
    wf_blend_brier: Optional[float]
    wf_scaled_brier: Optional[float]
    wf_raw_log_loss: Optional[float]
    wf_mkt_log_loss: Optional[float]
    wf_blend_log_loss: Optional[float]
    wf_scaled_log_loss: Optional[float]
    # Latest full-sample regularized parameter estimates (diagnostic only until ACTIONABLE)
    fitted_blend_weight: Optional[float]
    fitted_temp_alpha: Optional[float]
    fitted_rho: Optional[float]
    folds: list[dict[str, Any]] = field(default_factory=list)
    reliability_buckets: list[dict[str, Any]] = field(default_factory=list)
    by_market: list[dict[str, Any]] = field(default_factory=list)
    by_script: list[dict[str, Any]] = field(default_factory=list)
    by_alarm: list[dict[str, Any]] = field(default_factory=list)
    by_lineup: list[dict[str, Any]] = field(default_factory=list)
    by_rule: list[dict[str, Any]] = field(default_factory=list)
    lambda_bias: list[dict[str, Any]] = field(default_factory=list)
    graded_rows: list[GradedSnapshot] = field(default_factory=list)


def _parse_utc(raw: Any) -> Optional[datetime]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _norm_spec(specifier: Any) -> str:
    return str(specifier or "").strip().lower()


def _safe_prob(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        p = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        return None
    return p


def _safe_odds(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        o = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(o) or o <= 1.0:
        return None
    return o


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clip_prob(p: float) -> float:
    return max(_PROB_EPS, min(1.0 - _PROB_EPS, p))


def _logit(p: float) -> float:
    c = _clip_prob(p)
    return math.log(c / (1.0 - c))


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0 - _PROB_EPS
    if x <= -30.0:
        return _PROB_EPS
    return 1.0 / (1.0 + math.exp(-x))


def _brier(p: float, y: int) -> float:
    return (p - y) ** 2


def _log_loss(p: float, y: int) -> float:
    c = _clip_prob(p)
    return -(y * math.log(c) + (1 - y) * math.log(1.0 - c))


def _rps_3way(p_home: float, p_draw: float, p_away: float, h_goals: int, a_goals: int) -> float:
    _ = p_away
    o_home = 1.0 if h_goals > a_goals else 0.0
    o_draw = 1.0 if h_goals == a_goals else 0.0
    c1 = (p_home - o_home) ** 2
    c2 = ((p_home + p_draw) - (o_home + o_draw)) ** 2
    return 0.5 * (c1 + c2)


def _power_devig_3way(
    o_h: Optional[float], o_d: Optional[float], o_a: Optional[float]
) -> Optional[tuple[float, float, float]]:
    if o_h is None or o_d is None or o_a is None:
        return None
    if o_h <= 1.0 or o_d <= 1.0 or o_a <= 1.0:
        return None
    qs = (1.0 / o_h, 1.0 / o_d, 1.0 / o_a)
    total_q = sum(qs)
    if total_q <= 1.0:
        return (qs[0] / total_q, qs[1] / total_q, qs[2] / total_q)

    lo, hi = 1.0, 10.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if sum(q**mid for q in qs) > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    ps = (qs[0] ** k, qs[1] ** k, qs[2] ** k)
    s = sum(ps)
    return (ps[0] / s, ps[1] / s, ps[2] / s)


def _poisson_pmf(k: int, lam: float) -> float:
    return (lam**k) * math.exp(-lam) / math.factorial(k)


def _precompute_poisson_base(lam_h: float, lam_a: float) -> dict[str, float]:
    """Precomputes unadjusted Poisson masses so evaluating any Dixon-Coles rho is O(1)."""
    p_h_list = [_poisson_pmf(i, lam_h) for i in range(_SCORE_GRID_MAX)]
    p_a_list = [_poisson_pmf(j, lam_a) for j in range(_SCORE_GRID_MAX)]
    home_b = draw_b = away_b = norm_b = 0.0
    for x, px in enumerate(p_h_list):
        for y, py in enumerate(p_a_list):
            p = px * py
            norm_b += p
            if x > y:
                home_b += p
            elif x == y:
                draw_b += p
            else:
                away_b += p
    return {
        "lam_h": lam_h,
        "lam_a": lam_a,
        "home_b": home_b,
        "draw_b": draw_b,
        "away_b": away_b,
        "norm_b": norm_b,
        "c00": p_h_list[0] * p_a_list[0],
        "c01": p_h_list[0] * p_a_list[1],
        "c10": p_h_list[1] * p_a_list[0],
        "c11": p_h_list[1] * p_a_list[1],
    }


def _dc_1x2_from_base(base: dict[str, float], rho: float) -> tuple[float, float, float]:
    lam_h = base["lam_h"]
    lam_a = base["lam_a"]
    t00 = max(0.01, 1.0 - lam_h * lam_a * rho)
    t01 = max(0.01, 1.0 + lam_h * rho)
    t10 = max(0.01, 1.0 + lam_a * rho)
    t11 = max(0.01, 1.0 - rho)

    d00 = base["c00"] * (t00 - 1.0)
    d01 = base["c01"] * (t01 - 1.0)
    d10 = base["c10"] * (t10 - 1.0)
    d11 = base["c11"] * (t11 - 1.0)

    norm = base["norm_b"] + d00 + d01 + d10 + d11
    if norm <= 0.0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    return (
        (base["home_b"] + d10) / norm,
        (base["draw_b"] + d00 + d11) / norm,
        (base["away_b"] + d01) / norm,
    )


def grade_outcome_from_goals(
    market: str,
    outcome: str,
    specifier: Optional[str],
    home_goals: int,
    away_goals: int,
) -> Optional[int]:
    """
    Grades a selection from full-time goals: 1 = WON, 0 = LOST, None = VOID/unsupported.
    Note: 1X2 - 2UP settled from FT goals conservatively omits early-payout flips.
    """
    m = market.strip().lower()
    o = outcome.strip().lower()
    s = _norm_spec(specifier)
    total = home_goals + away_goals

    if "1x2" in m:
        if o in {"home", "1"}:
            return 1 if home_goals > away_goals else 0
        if o in {"draw", "x"}:
            return 1 if home_goals == away_goals else 0
        if o in {"away", "2"}:
            return 1 if away_goals > home_goals else 0
        return None

    if "double chance" in m or m == "dc":
        if o in {"home or draw", "1x"}:
            return 1 if home_goals >= away_goals else 0
        if o in {"draw or away", "x2"}:
            return 1 if away_goals >= home_goals else 0
        if o in {"home or away", "12"}:
            return 1 if home_goals != away_goals else 0
        return None

    if "over/under" in m or m == "ou":
        m_spec = _SPEC_TOTAL_RE.search(s)
        m_out = _SCORE_LINE_RE.search(o)
        line_str = m_spec.group(1) if m_spec else (m_out.group(1) if m_out else None)
        if not line_str:
            return None
        line = float(line_str)
        if abs(total - line) < 1e-9:
            return None  # integer push = VOID
        if "over" in o:
            return 1 if total > line else 0
        if "under" in o:
            return 1 if total < line else 0
        return None

    if "btts" in m or "both teams" in m:
        both = home_goals >= 1 and away_goals >= 1
        if o in {"yes", "gg"}:
            return 1 if both else 0
        if o in {"no", "ng"}:
            return 1 if not both else 0
        return None

    return None


def _fit_blend_weight(
    pairs: list[tuple[float, float, int]],
    prior: float = 0.25,
    reg_strength: float = 6.0,
) -> float:
    """Fits convex log-loss blend weight w in [0, 1] with mild MAP pull toward prior."""
    if not pairs:
        return prior
    best_w = prior
    best_obj = float("inf")
    for step in range(51):
        w = step * 0.02
        nll = sum(_log_loss(w * pm + (1.0 - w) * pmkt, y) for pm, pmkt, y in pairs)
        obj = nll + reg_strength * ((w - prior) ** 2)
        if obj < best_obj:
            best_obj = obj
            best_w = w
    return round(best_w, 2)


def _fit_temperature_alpha(
    model_pairs: list[tuple[float, int]],
    prior: float = 1.0,
    reg_strength: float = 1.5,
) -> float:
    """Fits 1D logit shrinkage alpha in [0.25, 1.50] minimizing regularized log loss."""
    if not model_pairs:
        return prior
    logits = [(_logit(pm), y) for pm, y in model_pairs]
    best_a = prior
    best_obj = float("inf")
    for step in range(26):
        alpha = 0.25 + step * 0.05
        nll = sum(_log_loss(_sigmoid(alpha * lg), y) for lg, y in logits)
        obj = nll + reg_strength * ((alpha - prior) ** 2)
        if obj < best_obj:
            best_obj = obj
            best_a = alpha
    return round(best_a, 2)


def _fit_dixon_coles_rho(
    dc_rows: list[tuple[dict[str, float], int, int]],
    prior: float = _DEFAULT_RHO,
    reg_strength: float = 2.0,
) -> float:
    """Fits Dixon-Coles rho in [-0.25, 0.05] minimizing regularized 3-way 1X2 log loss."""
    if not dc_rows:
        return prior
    best_rho = prior
    best_obj = float("inf")
    for step in range(16):
        rho = -0.25 + step * 0.02
        nll = 0.0
        for base, hg, ag in dc_rows:
            ph, pd, pa = _dc_1x2_from_base(base, rho)
            p_actual = ph if hg > ag else (pd if hg == ag else pa)
            nll -= math.log(_clip_prob(p_actual))
        obj = nll + reg_strength * ((rho - prior) ** 2)
        if obj < best_obj:
            best_obj = obj
            best_rho = rho
    return round(best_rho, 2)


def _max_drawdown(profits: list[float]) -> float:
    equity = peak = max_dd = 0.0
    for pnl in profits:
        equity += pnl
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd
    return round(max_dd, 2)


def _summarize_slice(rows: list[GradedSnapshot]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    wins = sum(r.won for r in rows)
    pnl_rows = [r for r in rows if r.odds is not None]
    profits = [(r.odds - 1.0) if r.won == 1 else -1.0 for r in pnl_rows if r.odds is not None]
    flat_pnl = sum(profits)
    roi = (flat_pnl / len(profits) * 100.0) if profits else None

    paired = [r for r in rows if r.model_prob is not None and r.market_fair_prob is not None]
    m_brier = (
        round(sum(_brier(r.model_prob, r.won) for r in paired if r.model_prob is not None) / len(paired), 4)
        if paired
        else None
    )
    mkt_brier = (
        round(
            sum(_brier(r.market_fair_prob, r.won) for r in paired if r.market_fair_prob is not None) / len(paired),
            4,
        )
        if paired
        else None
    )
    clv_vals = [r.clv_pct for r in rows if r.clv_pct is not None]
    return {
        "N": n,
        "Won": wins,
        "Hit %": round(wins / n * 100.0, 1),
        "Model Brier": m_brier,
        "Mkt Brier": mkt_brier,
        "ROI %": round(roi, 2) if roi is not None else None,
        "Profit (u)": round(flat_pnl, 2) if profits else None,
        "Avg CLV %": round(sum(clv_vals) / len(clv_vals), 2) if clv_vals else None,
    }


def _build_reliability_buckets(rows: list[GradedSnapshot]) -> list[dict[str, Any]]:
    bins: dict[int, list[GradedSnapshot]] = defaultdict(list)
    for r in rows:
        if r.model_prob is None:
            continue
        idx = min(9, max(0, int(r.model_prob * 10)))
        bins[idx].append(r)

    out: list[dict[str, Any]] = []
    for idx in sorted(bins):
        grp = bins[idx]
        avg_pred = sum(r.model_prob for r in grp if r.model_prob is not None) / len(grp)
        actual_rate = sum(r.won for r in grp) / len(grp)
        out.append(
            {
                "Bucket": f"{idx * 10}–{(idx + 1) * 10}%",
                "N": len(grp),
                "Avg Pred %": round(avg_pred * 100.0, 1),
                "Actual Hit %": round(actual_rate * 100.0, 1),
                "Calib Gap %": round((actual_rate - avg_pred) * 100.0, 1),
            }
        )
    return out


def _compute_lambda_bias(rows: list[GradedSnapshot]) -> list[dict[str, Any]]:
    """Deduplicates to one row per match_key to measure Est. xG vs actual goals cleanly."""
    by_match: dict[str, GradedSnapshot] = {}
    for r in rows:
        if r.lambda_home is None or r.lambda_away is None:
            continue
        prev = by_match.get(r.match_key)
        if prev is None or r.snapshot_at > prev.snapshot_at:
            by_match[r.match_key] = r

    matches = list(by_match.values())
    if not matches:
        return []

    def _row(label: str, grp: list[GradedSnapshot]) -> dict[str, Any]:
        n = len(grp)
        lh = sum(g.lambda_home for g in grp if g.lambda_home is not None) / n
        la = sum(g.lambda_away for g in grp if g.lambda_away is not None) / n
        ah = sum(g.home_goals for g in grp) / n
        aa = sum(g.away_goals for g in grp) / n
        return {
            "Segment": label,
            "Matches": n,
            "Avg Lam H": round(lh, 2),
            "Avg Act H": round(ah, 2),
            "Bias H": round(ah - lh, 2),
            "Avg Lam A": round(la, 2),
            "Avg Act A": round(aa, 2),
            "Bias A": round(aa - la, 2),
            "Total Bias": round((ah + aa) - (lh + la), 2),
        }

    out = [_row("ALL MATCHES", matches)]
    espn_grp = [g for g in matches if str(g.fixture_id).startswith("espn:")]
    other_grp = [g for g in matches if not str(g.fixture_id).startswith("espn:")]
    if espn_grp:
        out.append(_row("Feed: ESPN", espn_grp))
    if other_grp:
        out.append(_row("Feed: v4 / Sportradar", other_grp))

    by_script: dict[str, list[GradedSnapshot]] = defaultdict(list)
    for g in matches:
        by_script[g.script or "UNKNOWN"].append(g)
    for sc in sorted(by_script):
        out.append(_row(f"Script: {sc}", by_script[sc]))

    rot_grp = [
        g
        for g in matches
        if max(g.rotation_risk_home or 0.0, g.rotation_risk_away or 0.0) >= 0.45
    ]
    if rot_grp:
        out.append(_row("Context: Rot Risk >=45%", rot_grp))

    dead_grp = [g for g in matches if g.stakes_home == "DEAD_RUBBER" or g.stakes_away == "DEAD_RUBBER"]
    if dead_grp:
        out.append(_row("Context: Dead Rubber", dead_grp))

    return out


def _lookup_settlement(
    match_key: str,
    home: str,
    away: str,
    ko_dt: Optional[datetime],
    exact_map: dict[str, dict[str, Any]],
    pair_map: dict[tuple[str, str], list[tuple[Optional[datetime], dict[str, Any]]]],
) -> Optional[dict[str, Any]]:
    hit = exact_map.get(match_key)
    if hit is not None:
        return hit
    if ko_dt is None:
        return None
    pair = canonical_pair_key(home, away)
    cands = [
        row
        for s_dt, row in pair_map.get(pair, [])
        if s_dt is not None and abs((s_dt.date() - ko_dt.date()).days) <= 1
    ]
    return cands[0] if len(cands) == 1 else None


def _lookup_closing(
    match_key: str,
    home: str,
    away: str,
    market: str,
    outcome: str,
    spec_norm: str,
    ko_dt: Optional[datetime],
    exact_map: dict[tuple[str, str, str, str], dict[str, Any]],
    pair_map: dict[tuple[str, str, str, str, str], list[tuple[Optional[datetime], dict[str, Any]]]],
) -> Optional[dict[str, Any]]:
    hit = exact_map.get((match_key, market, outcome, spec_norm))
    if hit is not None:
        return hit
    if ko_dt is None:
        return None
    h, a = canonical_pair_key(home, away)
    cands = [
        row
        for c_dt, row in pair_map.get((h, a, market, outcome, spec_norm), [])
        if c_dt is not None and abs((c_dt.date() - ko_dt.date()).days) <= 1
    ]
    return cands[0] if len(cands) == 1 else None


def _load_tables(
    db_path: Optional[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    target = init_db(db_path, auto_migrate=(db_path is None))
    with closing(sqlite3.connect(str(target), timeout=15.0)) as conn:
        conn.row_factory = sqlite3.Row
        snaps = [dict(r) for r in conn.execute("SELECT * FROM pick_snapshots ORDER BY id ASC").fetchall()]
        closing_rows = [dict(r) for r in conn.execute("SELECT * FROM closing_lines").fetchall()]
        settled_rows = [dict(r) for r in conn.execute("SELECT * FROM settlements").fetchall()]
    return snaps, closing_rows, settled_rows


def run_walk_forward_backtest(
    db_path: Optional[Path] = None,
    snapshot_kind: SnapshotKindFilter = "ALL",
    min_train_size: int = 30,
) -> BacktestReport:
    """
    Replays SQLite pick_snapshots + settlements chronologically with expanding-window
    walk-forward calibration and zero lookahead leakage.
    """
    raw_snaps, closing_rows, settled_rows = _load_tables(db_path)

    # Index settlements
    settle_exact: dict[str, dict[str, Any]] = {}
    settle_by_pair: dict[tuple[str, str], list[tuple[Optional[datetime], dict[str, Any]]]] = defaultdict(list)
    for row in settled_rows:
        if row.get("home_goals") is None or row.get("away_goals") is None:
            continue
        settle_exact[str(row["match_key"])] = row
        settle_by_pair[canonical_pair_key(row["home"], row["away"])].append(
            (_parse_utc(row.get("kickoff")), row)
        )

    # Index closing lines
    close_exact: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    close_by_pair: dict[tuple[str, str, str, str, str], list[tuple[Optional[datetime], dict[str, Any]]]] = defaultdict(list)
    for row in closing_rows:
        spec_n = _norm_spec(row.get("specifier"))
        mk = str(row["match_key"])
        mkt = str(row["market"])
        out = str(row["outcome"])
        close_exact[(mk, mkt, out, spec_n)] = row
        h, a = canonical_pair_key(row["home"], row["away"])
        close_by_pair[(h, a, mkt, out, spec_n)].append((_parse_utc(row.get("kickoff")), row))

    # Filter & deduplicate decision snapshots (exclude CLOSING quotes)
    allowed_kinds = {"SCREENED", "BOOKED"} if snapshot_kind == "ALL" else {snapshot_kind}
    eligible_count = 0
    dropped_post_ko = 0
    dedup: dict[tuple[str, str, str, str], tuple[datetime, int, dict[str, Any]]] = {}

    for row in raw_snaps:
        kind = str(row.get("snapshot_kind") or "").upper()
        if kind not in allowed_kinds:
            continue
        eligible_count += 1

        snap_dt = _parse_utc(row.get("snapshot_at"))
        ko_dt = _parse_utc(row.get("kickoff"))
        if snap_dt is not None and ko_dt is not None and snap_dt > ko_dt:
            dropped_post_ko += 1
            continue

        key = (
            str(row["match_key"]),
            str(row["market"]),
            str(row["outcome"]),
            _norm_spec(row.get("specifier")),
        )
        sort_dt = snap_dt or datetime.min.replace(tzinfo=timezone.utc)
        rec_id = int(row.get("id") or 0)
        prev = dedup.get(key)
        if prev is None or (sort_dt, rec_id) > (prev[0], prev[1]):
            dedup[key] = (sort_dt, rec_id, row)

    # Sort chronologically by kickoff for walk-forward replay
    ordered_snaps = sorted(
        (v[2] for v in dedup.values()),
        key=lambda r: (
            str(r.get("kickoff") or r.get("snapshot_at") or ""),
            str(r.get("snapshot_at") or ""),
            int(r.get("id") or 0),
        ),
    )

    unsettled = 0
    void_or_unsupp = 0
    graded: list[GradedSnapshot] = []

    for row in ordered_snaps:
        ko_dt = _parse_utc(row.get("kickoff"))
        st_row = _lookup_settlement(
            str(row["match_key"]),
            str(row["home"]),
            str(row["away"]),
            ko_dt,
            settle_exact,
            settle_by_pair,
        )
        if st_row is None:
            unsettled += 1
            continue

        hg = int(st_row["home_goals"])
        ag = int(st_row["away_goals"])
        spec_n = _norm_spec(row.get("specifier"))
        won = grade_outcome_from_goals(str(row["market"]), str(row["outcome"]), spec_n, hg, ag)
        if won is None:
            void_or_unsupp += 1
            continue

        odds_val = _safe_odds(row.get("odds"))
        c_row = _lookup_closing(
            str(row["match_key"]),
            str(row["home"]),
            str(row["away"]),
            str(row["market"]),
            str(row["outcome"]),
            spec_n,
            ko_dt,
            close_exact,
            close_by_pair,
        )
        c_odds = _safe_odds(c_row.get("closing_odds")) if c_row else None
        c_fair = _safe_prob(c_row.get("closing_fair_prob")) if c_row else None

        clv_pct: Optional[float] = None
        clv_is_fair = False
        if odds_val is not None:
            if c_fair is not None:
                clv_pct = round((odds_val * c_fair - 1.0) * 100.0, 2)
                clv_is_fair = True
            elif c_odds is not None:
                clv_pct = round(((odds_val / c_odds) - 1.0) * 100.0, 2)

        rules_passed: list[str] = []
        raw_rules = row.get("rules_json")
        if isinstance(raw_rules, str) and raw_rules.strip():
            try:
                parsed_r = json.loads(raw_rules)
                if isinstance(parsed_r, list):
                    rules_passed = [str(x) for x in parsed_r]
            except Exception:
                rules_passed = []

        ko_str = str(row.get("kickoff") or st_row.get("kickoff") or row.get("snapshot_at") or "")
        ko_date = (
            ko_dt.date().isoformat()
            if ko_dt is not None
            else (ko_str[:10] if len(ko_str) >= 10 else "unknown")
        )

        graded.append(
            GradedSnapshot(
                snapshot_id=int(row.get("id") or 0),
                match_key=str(row["match_key"]),
                fixture_id=str(row.get("fixture_id") or ""),
                snapshot_kind=str(row.get("snapshot_kind") or "").upper(),
                snapshot_at=str(row.get("snapshot_at") or ""),
                kickoff=ko_str,
                kickoff_date=ko_date,
                league=str(row.get("league") or ""),
                home=str(row["home"]),
                away=str(row["away"]),
                market=str(row["market"]),
                outcome=str(row["outcome"]),
                specifier=spec_n,
                home_goals=hg,
                away_goals=ag,
                won=won,
                odds=odds_val,
                model_prob=_safe_prob(row.get("model_prob")),
                market_fair_prob=_safe_prob(row.get("market_fair_prob")),
                blended_prob=_safe_prob(row.get("blended_prob")),
                home_win_odds=_safe_odds(row.get("home_win_odds")),
                draw_odds=_safe_odds(row.get("draw_odds")),
                away_win_odds=_safe_odds(row.get("away_win_odds")),
                lambda_home=_safe_float(row.get("lambda_home")),
                lambda_away=_safe_float(row.get("lambda_away")),
                closing_odds=c_odds,
                closing_fair_prob=c_fair,
                clv_pct=clv_pct,
                clv_is_fair=clv_is_fair,
                disagreement_flag=bool(row.get("disagreement_flag")),
                uncertainty_score=_safe_float(row.get("uncertainty_score")),
                lineup_home=str(row.get("lineup_home") or "UNCONFIRMED"),
                lineup_away=str(row.get("lineup_away") or "UNCONFIRMED"),
                rotation_risk_home=_safe_float(row.get("rotation_risk_home")),
                rotation_risk_away=_safe_float(row.get("rotation_risk_away")),
                stakes_home=str(row.get("stakes_home") or "UNKNOWN"),
                stakes_away=str(row.get("stakes_away") or "UNKNOWN"),
                script=str(row.get("script") or "UNKNOWN"),
                rules_passed=rules_passed,
            )
        )

    settled_n = len(graded)
    screened_n = sum(1 for r in graded if r.snapshot_kind == "SCREENED")
    booked_n = sum(1 for r in graded if r.snapshot_kind == "BOOKED")

    if settled_n < 30:
        readiness: ReadinessLabel = "INSUFFICIENT_DATA"
    elif settled_n < 150:
        readiness = "PRELIMINARY"
    else:
        readiness = "ACTIONABLE"

    bias_warn = ""
    if booked_n > 0 and snapshot_kind != "SCREENED":
        bias_warn = (
            f"Includes {booked_n} BOOKED row(s). Filter to SCREENED once collected "
            "to evaluate rules without booking-selection bias."
        )

    # Flat-stake ROI & drawdown
    pnl_rows = [r for r in graded if r.odds is not None]
    profits = [(r.odds - 1.0) if r.won == 1 else -1.0 for r in pnl_rows if r.odds is not None]
    flat_profit = round(sum(profits), 2)
    flat_roi = round(flat_profit / len(profits) * 100.0, 2) if profits else None
    max_dd = _max_drawdown(profits)
    win_rate = round(sum(r.won for r in graded) / settled_n * 100.0, 1) if settled_n else None

    # CLV summary
    clv_vals = [r.clv_pct for r in graded if r.clv_pct is not None]
    clv_fair_n = sum(1 for r in graded if r.clv_pct is not None and r.clv_is_fair)
    clv_avg = round(sum(clv_vals) / len(clv_vals), 2) if clv_vals else None

    # Paired Brier & Log Loss
    paired = [r for r in graded if r.model_prob is not None and r.market_fair_prob is not None]
    if paired:
        m_brier = round(sum(_brier(r.model_prob, r.won) for r in paired if r.model_prob is not None) / len(paired), 4)
        mkt_brier = round(
            sum(_brier(r.market_fair_prob, r.won) for r in paired if r.market_fair_prob is not None) / len(paired),
            4,
        )
        m_ll = round(sum(_log_loss(r.model_prob, r.won) for r in paired if r.model_prob is not None) / len(paired), 4)
        mkt_ll = round(
            sum(_log_loss(r.market_fair_prob, r.won) for r in paired if r.market_fair_prob is not None) / len(paired),
            4,
        )
        b_diff = round(m_brier - mkt_brier, 4)
        ll_diff = round(m_ll - mkt_ll, 4)
    else:
        m_brier = mkt_brier = m_ll = mkt_ll = b_diff = ll_diff = None

    # 3-way 1X2 RPS comparison (deduped by match_key)
    rps_seen: set[str] = set()
    rps_model_vals: list[float] = []
    rps_mkt_vals: list[float] = []
    dc_fit_rows: list[tuple[dict[str, float], int, int, Optional[datetime]]] = []
    for r in graded:
        if r.match_key in rps_seen or r.lambda_home is None or r.lambda_away is None:
            continue
        rps_seen.add(r.match_key)
        base = _precompute_poisson_base(r.lambda_home, r.lambda_away)
        dc_fit_rows.append((base, r.home_goals, r.away_goals, _parse_utc(r.kickoff)))
        mkt_3 = _power_devig_3way(r.home_win_odds, r.draw_odds, r.away_win_odds)
        if mkt_3 is not None:
            ph, pd, pa = _dc_1x2_from_base(base, _DEFAULT_RHO)
            rps_model_vals.append(_rps_3way(ph, pd, pa, r.home_goals, r.away_goals))
            rps_mkt_vals.append(_rps_3way(mkt_3[0], mkt_3[1], mkt_3[2], r.home_goals, r.away_goals))

    if rps_model_vals:
        m_rps = round(sum(rps_model_vals) / len(rps_model_vals), 4)
        mkt_rps = round(sum(rps_mkt_vals) / len(rps_mkt_vals), 4)
        rps_diff = round(m_rps - mkt_rps, 4)
    else:
        m_rps = mkt_rps = rps_diff = None

    # Expanding-window walk-forward by UTC kickoff date (train match finished >= 2h before test starts)
    by_day: dict[str, list[GradedSnapshot]] = defaultdict(list)
    for r in graded:
        by_day[r.kickoff_date].append(r)

    folds: list[dict[str, Any]] = []
    oos_paired: list[GradedSnapshot] = []
    min_tr = max(5, int(min_train_size))
    seen_history: list[GradedSnapshot] = []

    for day in sorted(by_day):
        test_batch = by_day[day]
        batch_start = min(
            (_parse_utc(r.kickoff) for r in test_batch if _parse_utc(r.kickoff) is not None),
            default=None,
        )

        train_rows: list[GradedSnapshot] = []
        for h in seen_history:
            if h.kickoff_date >= day:
                continue
            h_ko = _parse_utc(h.kickoff)
            if batch_start is not None and h_ko is not None:
                if (batch_start - h_ko).total_seconds() < 7200:
                    continue
            train_rows.append(h)

        train_paired = [
            (r.model_prob, r.market_fair_prob, r.won)
            for r in train_rows
            if r.model_prob is not None and r.market_fair_prob is not None
        ]
        train_model = [
            (r.model_prob, r.won) for r in train_rows if r.model_prob is not None
        ]
        train_dc_seen: set[str] = set()
        train_dc: list[tuple[dict[str, float], int, int]] = []
        for r in train_rows:
            if r.match_key not in train_dc_seen and r.lambda_home is not None and r.lambda_away is not None:
                train_dc_seen.add(r.match_key)
                train_dc.append((_precompute_poisson_base(r.lambda_home, r.lambda_away), r.home_goals, r.away_goals))

        if len(train_paired) >= min_tr:
            w_star = _fit_blend_weight(train_paired)
            alpha_star = _fit_temperature_alpha(train_model)
            rho_star = _fit_dixon_coles_rho(train_dc) if len(train_dc) >= 15 else _DEFAULT_RHO

            fold_raw_ll: list[float] = []
            fold_blend_ll: list[float] = []
            fold_n = 0
            for r in test_batch:
                if r.model_prob is None:
                    continue
                r.wf_blend_weight = w_star
                r.wf_temp_alpha = alpha_star
                r.wf_rho = rho_star
                r.wf_scaled_prob = round(_sigmoid(alpha_star * _logit(r.model_prob)), 4)
                if r.market_fair_prob is not None:
                    r.wf_blended_prob = round(w_star * r.model_prob + (1.0 - w_star) * r.market_fair_prob, 4)
                    oos_paired.append(r)
                    fold_raw_ll.append(_log_loss(r.model_prob, r.won))
                    fold_blend_ll.append(_log_loss(r.wf_blended_prob, r.won))
                    fold_n += 1

            if fold_n:
                raw_avg = sum(fold_raw_ll) / fold_n
                bl_avg = sum(fold_blend_ll) / fold_n
                folds.append(
                    {
                        "Date": day,
                        "Train N": len(train_paired),
                        "Test N": fold_n,
                        "w* Model": w_star,
                        "Temp alpha*": alpha_star,
                        "rho*": rho_star,
                        "OOS Raw LL": round(raw_avg, 4),
                        "OOS Blend LL": round(bl_avg, 4),
                        "Delta LL": round(bl_avg - raw_avg, 4),
                    }
                )

        seen_history.extend(test_batch)

    if oos_paired:
        wf_n = len(oos_paired)
        wf_raw_b = round(sum(_brier(r.model_prob, r.won) for r in oos_paired if r.model_prob is not None) / wf_n, 4)
        wf_mkt_b = round(
            sum(_brier(r.market_fair_prob, r.won) for r in oos_paired if r.market_fair_prob is not None) / wf_n,
            4,
        )
        wf_bl_b = round(
            sum(_brier(r.wf_blended_prob, r.won) for r in oos_paired if r.wf_blended_prob is not None) / wf_n,
            4,
        )
        wf_sc_b = round(
            sum(_brier(r.wf_scaled_prob, r.won) for r in oos_paired if r.wf_scaled_prob is not None) / wf_n,
            4,
        )
        wf_raw_ll = round(
            sum(_log_loss(r.model_prob, r.won) for r in oos_paired if r.model_prob is not None) / wf_n,
            4,
        )
        wf_mkt_ll = round(
            sum(_log_loss(r.market_fair_prob, r.won) for r in oos_paired if r.market_fair_prob is not None) / wf_n,
            4,
        )
        wf_bl_ll = round(
            sum(_log_loss(r.wf_blended_prob, r.won) for r in oos_paired if r.wf_blended_prob is not None) / wf_n,
            4,
        )
        wf_sc_ll = round(
            sum(_log_loss(r.wf_scaled_prob, r.won) for r in oos_paired if r.wf_scaled_prob is not None) / wf_n,
            4,
        )
    else:
        wf_n = 0
        wf_raw_b = wf_mkt_b = wf_bl_b = wf_sc_b = None
        wf_raw_ll = wf_mkt_ll = wf_bl_ll = wf_sc_ll = None

    # Full-sample regularized diagnostic fit
    full_paired = [
        (r.model_prob, r.market_fair_prob, r.won)
        for r in graded
        if r.model_prob is not None and r.market_fair_prob is not None
    ]
    full_model = [(r.model_prob, r.won) for r in graded if r.model_prob is not None]
    fit_w = _fit_blend_weight(full_paired) if len(full_paired) >= 10 else None
    fit_alpha = _fit_temperature_alpha(full_model) if len(full_model) >= 10 else None
    fit_rho = (
        _fit_dixon_coles_rho([(b, hg, ag) for b, hg, ag, _ in dc_fit_rows])
        if len(dc_fit_rows) >= 15
        else None
    )

    # Diagnostic slices
    def _group_rows(key_fn) -> list[dict[str, Any]]:
        buckets: dict[str, list[GradedSnapshot]] = defaultdict(list)
        for r in graded:
            buckets[key_fn(r)].append(r)
        return [{"Group": k, **_summarize_slice(buckets[k])} for k in sorted(buckets)]

    by_market = _group_rows(lambda r: r.market)
    by_script = _group_rows(lambda r: r.script or "UNKNOWN")
    by_alarm = _group_rows(lambda r: "ALARM (>=10% gap)" if r.disagreement_flag else "ALIGNED (<10% gap)")
    by_lineup = _group_rows(
        lambda r: (
            "CONFIRMED/CONFIRMED"
            if r.lineup_home == "CONFIRMED" and r.lineup_away == "CONFIRMED"
            else (
                "PREDICTED (no unconf)"
                if r.lineup_home != "UNCONFIRMED" and r.lineup_away != "UNCONFIRMED"
                else "HAS UNCONFIRMED"
            )
        )
    )

    rule_buckets: dict[str, list[GradedSnapshot]] = defaultdict(list)
    for r in graded:
        for rule_id in r.rules_passed:
            rule_buckets[rule_id].append(r)
    by_rule = sorted(
        [{"Rule": k, **_summarize_slice(v)} for k, v in rule_buckets.items()],
        key=lambda d: (-(d.get("N") or 0), d["Rule"]),
    )

    return BacktestReport(
        readiness=readiness,
        snapshot_kind_filter=snapshot_kind,
        raw_snapshots=eligible_count,
        deduped_pre_ko=len(ordered_snaps),
        dropped_post_ko=dropped_post_ko,
        unsettled_count=unsettled,
        void_or_unsupported_count=void_or_unsupp,
        settled_count=settled_n,
        screened_settled=screened_n,
        booked_settled=booked_n,
        selection_bias_warning=bias_warn,
        win_rate_pct=win_rate,
        flat_profit_units=flat_profit,
        flat_roi_pct=flat_roi,
        max_drawdown_units=max_dd,
        clv_count=len(clv_vals),
        clv_fair_count=clv_fair_n,
        clv_avg_pct=clv_avg,
        paired_count=len(paired),
        model_brier=m_brier,
        market_brier=mkt_brier,
        brier_diff_vs_market=b_diff,
        model_log_loss=m_ll,
        market_log_loss=mkt_ll,
        log_loss_diff_vs_market=ll_diff,
        rps_count=len(rps_model_vals),
        model_rps=m_rps,
        market_rps=mkt_rps,
        rps_diff_vs_market=rps_diff,
        wf_oos_count=wf_n,
        wf_raw_brier=wf_raw_b,
        wf_mkt_brier=wf_mkt_b,
        wf_blend_brier=wf_bl_b,
        wf_scaled_brier=wf_sc_b,
        wf_raw_log_loss=wf_raw_ll,
        wf_mkt_log_loss=wf_mkt_ll,
        wf_blend_log_loss=wf_bl_ll,
        wf_scaled_log_loss=wf_sc_ll,
        fitted_blend_weight=fit_w,
        fitted_temp_alpha=fit_alpha,
        fitted_rho=fit_rho,
        folds=folds,
        reliability_buckets=_build_reliability_buckets(graded),
        by_market=by_market,
        by_script=by_script,
        by_alarm=by_alarm,
        by_lineup=by_lineup,
        by_rule=by_rule,
        lambda_bias=_compute_lambda_bias(graded),
        graded_rows=graded,
    )


def graded_rows_to_csv(rows: list[GradedSnapshot]) -> str:
    if not rows:
        return ""
    import csv
    import io

    buf = io.StringIO()
    first = asdict(rows[0])
    fieldnames = list(first.keys())
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        d = asdict(r)
        d["rules_passed"] = "|".join(d["rules_passed"])
        writer.writerow(d)
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Footy Quant walk-forward backtester")
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite DB path (defaults to data/footy_quant.db)",
    )
    parser.add_argument("--kind", choices=["SCREENED", "BOOKED", "ALL"], default="ALL")
    parser.add_argument("--min-train", type=int, default=30)
    parser.add_argument(
        "--settle",
        action="store_true",
        help="Auto-fetch final scores for unsettled SCREENED/BOOKED snapshots before backtesting",
    )
    parser.add_argument(
        "--min-hours",
        type=float,
        default=2.0,
        help="Only attempt settlement for matches whose kickoff was at least this many hours ago",
    )
    args = parser.parse_args()

    if args.settle:
        import os

        from booker.sportradar_client import SportradarGismoClient
        from data.fetcher import FootballDataFetcher
        from engine.post_mortem import settle_pending_snapshots

        fetcher = None
        try:
            fetcher = FootballDataFetcher()
        except Exception as exc:
            print(f"football-data.org unavailable ({exc}); using ESPN/Sportradar fallbacks.")
        sr_client = SportradarGismoClient()
        res = settle_pending_snapshots(
            db_path=args.db,
            fetcher=fetcher,
            sr_client=sr_client,
            force_refresh=True,
            min_hours_after_ko=args.min_hours,
            allow_sr_search=os.getenv("ENABLE_SPORTRADAR_DISCOVERY", "").lower() == "true",
        )
        print(
            f"Auto-Settle    : settled={res['settled']} / candidates={res['candidates']} "
            f"| sources={res['by_source']} | still_pending={res['still_pending']} "
            f"| not_yet_due={res['not_finished_yet']}"
        )
        if res["void_skipped"]:
            print(f"Void/Skipped   : {', '.join(res['void_skipped'])}")
        if res["needs_review"]:
            print(f"Needs 90m Chk  : {', '.join(res['needs_review'])}")
        if res["errors"]:
            print(f"Settle Errors  : {' | '.join(res['errors'][:5])}")

    rep = run_walk_forward_backtest(
        db_path=args.db,
        snapshot_kind=args.kind,
        min_train_size=args.min_train,
    )
    print(f"Readiness      : {rep.readiness} (settled={rep.settled_count}, screened={rep.screened_settled}, booked={rep.booked_settled})")
    print(f"Dropped PostKO : {rep.dropped_post_ko} | Unsettled: {rep.unsettled_count} | Void/Unsupp: {rep.void_or_unsupported_count}")
    if rep.selection_bias_warning:
        print(f"WARNING        : {rep.selection_bias_warning}")
    print(f"Hit Rate / ROI : {rep.win_rate_pct}% | Flat ROI={rep.flat_roi_pct}% | P&L={rep.flat_profit_units:+.2f}u | MaxDD={rep.max_drawdown_units:.2f}u")
    print(f"Paired Brier   : model={rep.model_brier} vs mkt={rep.market_brier} (diff={rep.brier_diff_vs_market}, N={rep.paired_count})")
    print(f"Paired LogLoss : model={rep.model_log_loss} vs mkt={rep.market_log_loss} (diff={rep.log_loss_diff_vs_market})")
    print(f"3-Way RPS      : model={rep.model_rps} vs mkt={rep.market_rps} (diff={rep.rps_diff_vs_market}, N={rep.rps_count})")
    print(f"CLV            : avg={rep.clv_avg_pct}% (N={rep.clv_count}, fair={rep.clv_fair_count})")
    print(f"Walk-Forward   : OOS N={rep.wf_oos_count} | raw={rep.wf_raw_brier} | mkt={rep.wf_mkt_brier} | blend={rep.wf_blend_brier} | scaled={rep.wf_scaled_brier}")
    print(f"Full Fit (diag): w*={rep.fitted_blend_weight} | alpha*={rep.fitted_temp_alpha} | rho*={rep.fitted_rho}")

    
if __name__ == "__main__":
    main()