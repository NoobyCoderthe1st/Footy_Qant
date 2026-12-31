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
        if actual is None or None in (p1, px, p2):
            continue

        # Normalize just in case rounding makes sum != 1.0
        total_p = float(p1) + float(px) + float(p2)
        if total_p <= 0:
            continue
        probs = {
            "1": float(p1) / total_p,
            "X": float(px) / total_p,
            "2": float(p2) / total_p,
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