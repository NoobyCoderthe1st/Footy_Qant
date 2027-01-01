import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

from data.storage import load_forebet_benchmarks

_SCORE_RE = re.compile(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$")


@dataclass
class ForebetEvalSummary:
    total_rows: int
    scored_rows: int
    hit_rate_1x2: Optional[float]
    brier_1x2: Optional[float]
    log_loss_1x2: Optional[float]
    exact_score_hits: int
    by_league: list[dict[str, Any]]


def _parse_score(raw: str) -> Optional[tuple[int, int]]:
    m = _SCORE_RE.match(str(raw or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _actual_outcome_1x2(h: int, a: int) -> str:
    if h > a:
        return "1"
    if h == a:
        return "X"
    return "2"


def evaluate_forebet_benchmarks(
    league_tag: Optional[str] = None,
    limit: int = 2000,
) -> ForebetEvalSummary:
    rows = load_forebet_benchmarks(league_tag=league_tag, limit=limit)
    scored = 0
    hits_1x2 = 0
    exact_hits = 0
    brier_sum = 0.0
    logloss_sum = 0.0

    league_buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "hits": 0, "brier": 0.0, "logloss": 0.0}
    )

    eps = 1e-6
    for r in rows:
        actual = _parse_score(r.get("actual_score") or "")
        p1, px, p2 = r.get("prob_1"), r.get("prob_x"), r.get("prob_2")
        if actual is None or p1 is None or px is None or p2 is None:
            continue

        p1_f, px_f, p2_f = float(p1), float(px), float(p2)
        # Normalize just in case rounding makes sum != 1.0
        total_p = p1_f + px_f + p2_f
        if total_p <= 0:
            continue
        probs = {
            "1": p1_f / total_p,
            "X": px_f / total_p,
            "2": p2_f / total_p,
        }

        h, a = actual
        outcome = _actual_outcome_1x2(h, a)
        scored += 1

        pick = str(r.get("predicted_pick") or "").strip().upper()
        if pick == outcome:
            hits_1x2 += 1

        pred_sc = _parse_score(r.get("predicted_score") or "")
        if pred_sc == actual:
            exact_hits += 1

        # Multi-class 1X2 Brier Score (lower is better; 0.667 ≈ uniform 1/3)
        brier = sum((probs[k] - (1.0 if k == outcome else 0.0)) ** 2 for k in ("1", "X", "2"))
        p_true = max(eps, min(1.0 - eps, probs[outcome]))
        logloss = -math.log(p_true)

        brier_sum += brier
        logloss_sum += logloss

        lg = str(r.get("league_tag") or "UNK")
        b = league_buckets[lg]
        b["n"] += 1
        if pick == outcome:
            b["hits"] += 1
        b["brier"] += brier
        b["logloss"] += logloss

    by_league = [
        {
            "league_tag": lg,
            "n": b["n"],
            "hit_rate_pct": round((b["hits"] / b["n"]) * 100.0, 1),
            "brier_1x2": round(b["brier"] / b["n"], 4),
            "log_loss_1x2": round(b["logloss"] / b["n"], 4),
        }
        for lg, b in sorted(league_buckets.items(), key=lambda x: -x[1]["n"])
    ]

    return ForebetEvalSummary(
        total_rows=len(rows),
        scored_rows=scored,
        hit_rate_1x2=round((hits_1x2 / scored) * 100.0, 1) if scored else None,
        brier_1x2=round(brier_sum / scored, 4) if scored else None,
        log_loss_1x2=round(logloss_sum / scored, 4) if scored else None,
        exact_score_hits=exact_hits,
        by_league=by_league,
    )

def evaluate_forebet_ou_benchmarks(limit: int = 25000) -> dict[str, Any]:
    """Computes overall and per-league binary Brier score & hit rate for O/U 2.5."""
    from data.storage import load_forebet_ou_benchmarks

    rows = load_forebet_ou_benchmarks(limit=limit)
    by_lg: dict[str, list[tuple[float, int, int]]] = defaultdict(list)

    for r in rows:
        parsed = _parse_score(r.get("ft_score") or "")
        p_over = r.get("prob_over_25")
        if parsed is None or p_over is None:
            continue
        try:
            p_o = float(p_over)
        except (TypeError, ValueError):
            continue

        hg, ag = parsed
        y_over = 1 if (hg + ag) >= 3 else 0
        pred_over = 1 if str(r.get("pred", "")).lower().startswith("over") else 0
        hit = 1 if pred_over == y_over else 0
        lg = str(r.get("league_tag") or "UNK")
        by_lg[lg].append((p_o, y_over, hit))

    by_league = []
    all_pts = []
    for lg, pts in by_lg.items():
        all_pts.extend(pts)
        n = len(pts)
        brier = sum((p - y) ** 2 for p, y, _ in pts) / n
        hit_rate = sum(h for _, _, h in pts) / n * 100.0
        by_league.append(
            {
                "league_tag": lg,
                "n": n,
                "hit_rate_pct": round(hit_rate, 1),
                "brier_ou25": round(brier, 4),
            }
        )

    by_league.sort(key=lambda x: x["brier_ou25"])
    overall_brier = (
        round(sum((p - y) ** 2 for p, y, _ in all_pts) / len(all_pts), 4)
        if all_pts
        else None
    )
    overall_hit = (
        round(sum(h for _, _, h in all_pts) / len(all_pts) * 100.0, 1)
        if all_pts
        else None
    )
    return {
        "n_scored": len(all_pts),
        "brier_ou25": overall_brier,
        "hit_rate_pct": overall_hit,
        "by_league": by_league,
    }