import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Optional

from utils.team_registry import normalize_team_name


@dataclass(frozen=True)
class HistoricalMatch:
    league: str
    home: str
    away: str
    home_goals: int
    away_goals: int
    match_date: datetime
    home_xg: Optional[float] = None
    away_xg: Optional[float] = None


@dataclass
class LeagueRatings:
    league: str
    mu: float  # baseline log scoring rate
    gamma: float  # home-field advantage (log scale)
    rho: float  # Dixon-Coles low-score correlation
    attack: dict[str, float] = field(default_factory=dict)
    defense: dict[str, float] = field(default_factory=dict)
    n_matches: int = 0

    def predict_lambdas(self, home: str, away: str) -> Optional[tuple[float, float]]:
        h = normalize_team_name(home)
        a = normalize_team_name(away)
        if h not in self.attack or a not in self.attack:
            return None
        lam_h = math.exp(self.mu + self.gamma + self.attack[h] + self.defense[a])
        lam_a = math.exp(self.mu + self.attack[a] + self.defense[h])
        # Guard against extreme outliers on tiny samples
        return (
            round(min(max(lam_h, 0.25), 4.50), 3),
            round(min(max(lam_a, 0.20), 4.00), 3),
        )


def _dc_tau(h: int, a: int, lam_h: float, lam_a: float, rho: float) -> float:
    if h == 0 and a == 0:
        return max(1e-6, 1.0 - lam_h * lam_a * rho)
    if h == 0 and a == 1:
        return max(1e-6, 1.0 + lam_h * rho)
    if h == 1 and a == 0:
        return max(1e-6, 1.0 + lam_a * rho)
    if h == 1 and a == 1:
        return max(1e-6, 1.0 - rho)
    return 1.0


def fit_dixon_coles_league(
    matches: Iterable[HistoricalMatch],
    league: str = "",
    *,
    reference_date: Optional[datetime] = None,
    xi: float = 0.0065,  # ~107-day half-life
    l2_penalty: float = 0.35,  # shrinkage toward league mean
    xg_weight: float = 0.50,  # 0.0 = pure goals, 1.0 = pure xG (when available)
    min_matches: int = 30,
) -> Optional[LeagueRatings]:
    """
    Fits a time-decayed, L2-regularized Dixon-Coles MLE model for a single league.
    Returns None if fewer than `min_matches` are provided or scipy is unavailable.
    """
    rows = list(matches)
    if len(rows) < min_matches:
        return None

    try:
        import numpy as np
        from scipy.optimize import minimize
    except ImportError:
        return None

    ref_dt = reference_date or datetime.now(timezone.utc)
    if ref_dt.tzinfo is None:
        ref_dt = ref_dt.replace(tzinfo=timezone.utc)

    teams_set: set[str] = set()
    parsed = []
    w_xg = min(max(float(xg_weight), 0.0), 1.0)
    for m in rows:
        h = normalize_team_name(m.home)
        a = normalize_team_name(m.away)
        if not h or not a or h == a:
            continue
        mdt = m.match_date if m.match_date.tzinfo else m.match_date.replace(tzinfo=timezone.utc)
        days_ago = max(0.0, (ref_dt - mdt).total_seconds() / 86400.0)
        weight = math.exp(-xi * days_ago)

        hg = float(m.home_goals)
        ag = float(m.away_goals)
        if m.home_xg is not None and m.away_xg is not None and m.home_xg >= 0 and m.away_xg >= 0:
            hg_eff = (1.0 - w_xg) * hg + w_xg * float(m.home_xg)
            ag_eff = (1.0 - w_xg) * ag + w_xg * float(m.away_xg)
        else:
            hg_eff, ag_eff = hg, ag

        teams_set.add(h)
        teams_set.add(a)
        parsed.append((h, a, hg_eff, ag_eff, int(m.home_goals), int(m.away_goals), weight))

    teams = sorted(teams_set)
    n_t = len(teams)
    if n_t < 4 or len(parsed) < min_matches:
        return None

    idx = {t: i for i, t in enumerate(teams)}
    h_idx = np.array([idx[p[0]] for p in parsed], dtype=np.int32)
    a_idx = np.array([idx[p[1]] for p in parsed], dtype=np.int32)
    hg_arr = np.array([p[2] for p in parsed], dtype=np.float64)
    ag_arr = np.array([p[3] for p in parsed], dtype=np.float64)
    hg_int = np.array([p[4] for p in parsed], dtype=np.int32)
    ag_int = np.array([p[5] for p in parsed], dtype=np.int32)
    w_arr = np.array([p[6] for p in parsed], dtype=np.float64)

    # Parameter vector: [mu, gamma, rho, att_0..att_{n-1}, def_0..def_{n-1}]
    x0 = np.zeros(3 + 2 * n_t, dtype=np.float64)
    x0[0] = math.log(max(0.5, float(np.mean(ag_arr))))
    x0[1] = 0.22
    x0[2] = -0.05

    def neg_log_likelihood(params: "np.ndarray") -> float:
        mu, gamma, rho = float(params[0]), float(params[1]), float(params[2])
        att = params[3 : 3 + n_t]
        dfn = params[3 + n_t : 3 + 2 * n_t]

        log_lh = mu + gamma + att[h_idx] + dfn[a_idx]
        log_la = mu + att[a_idx] + dfn[h_idx]
        lh = np.exp(np.clip(log_lh, -4.0, 2.5))
        la = np.exp(np.clip(log_la, -4.0, 2.5))

        ll = w_arr * (hg_arr * log_lh - lh + ag_arr * log_la - la)
        nll = -float(np.sum(ll))

        # Dixon-Coles low-score adjustment on observed integer goals
        if abs(rho) > 1e-6:
            dc_sum = 0.0
            for k in range(len(parsed)):
                hi, ai = int(hg_int[k]), int(ag_int[k])
                if hi <= 1 and ai <= 1:
                    dc_sum += w_arr[k] * math.log(_dc_tau(hi, ai, float(lh[k]), float(la[k]), rho))
            nll -= dc_sum

        # L2 shrinkage toward league average + soft sum-to-zero identifiability
        nll += l2_penalty * (float(np.sum(att * att)) + float(np.sum(dfn * dfn)))
        nll += 5.0 * (float(np.sum(att)) ** 2 + float(np.sum(dfn)) ** 2)
        return nll

    bounds = [(-1.5, 1.5), (-0.5, 0.8), (-0.25, 0.25)] + [(-1.5, 1.5)] * (2 * n_t)
    res = minimize(neg_log_likelihood, x0, method="L-BFGS-B", bounds=bounds)

    mu = float(res.x[0])
    gamma = float(res.x[1])
    rho = float(res.x[2])
    att_raw = res.x[3 : 3 + n_t]
    def_raw = res.x[3 + n_t : 3 + 2 * n_t]
    # Exact zero-centering
    att_c = att_raw - float(np.mean(att_raw))
    def_c = def_raw - float(np.mean(def_raw))

    return LeagueRatings(
        league=league or (rows[0].league if rows else ""),
        mu=round(mu, 4),
        gamma=round(gamma, 4),
        rho=round(rho, 4),
        attack={t: round(float(att_c[i]), 4) for i, t in enumerate(teams)},
        defense={t: round(float(def_c[i]), 4) for i, t in enumerate(teams)},
        n_matches=len(parsed),
    )

_RATINGS_CACHE: dict[str, Optional[LeagueRatings]] = {}


def clear_ratings_cache() -> None:
    _RATINGS_CACHE.clear()


def load_league_ratings(
    league: str,
    *,
    min_matches: int = 30,
    xi: float = 0.0065,
    l2_penalty: float = 0.35,
    use_cache: bool = True,
) -> Optional[LeagueRatings]:
    """
    Loads finished matches for `league` from SQLite historical_results,
    fits a time-decayed L2-regularized Dixon-Coles MLE model, and caches it.
    """
    key = league.strip().lower()
    if not key:
        return None
    if use_cache and key in _RATINGS_CACHE:
        return _RATINGS_CACHE[key]

    from data.storage import load_historical_results

    rows = load_historical_results(league=league, limit=1500)
    if len(rows) < min_matches:
        if use_cache:
            _RATINGS_CACHE[key] = None
        return None

    matches: list[HistoricalMatch] = []
    for r in rows:
        ko_raw = str(r.get("kickoff") or "").strip()
        if not ko_raw:
            continue
        try:
            ko_dt = datetime.fromisoformat(ko_raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        matches.append(
            HistoricalMatch(
                league=str(r.get("league") or league),
                home=str(r["home"]),
                away=str(r["away"]),
                home_goals=int(r["home_goals"]),
                away_goals=int(r["away_goals"]),
                match_date=ko_dt,
                home_xg=r.get("home_xg"),
                away_xg=r.get("away_xg"),
            )
        )

    ratings = fit_dixon_coles_league(
        matches,
        league=league,
        xi=xi,
        l2_penalty=l2_penalty,
        min_matches=min_matches,
    )
    if use_cache:
        _RATINGS_CACHE[key] = ratings
    return ratings


