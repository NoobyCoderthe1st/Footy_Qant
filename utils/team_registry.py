import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

_CHAR_TRANSLATIONS = str.maketrans(
    {
        "ø": "o",
        "Ø": "O",
        "æ": "ae",
        "Æ": "AE",
        "ß": "ss",
        "ł": "l",
        "Ł": "L",
        "đ": "d",
        "Đ": "D",
        "ð": "d",
        "Ð": "D",
        "þ": "th",
        "Þ": "TH",
        "ı": "i",
    }
)

# Strip only legal/club suffixes & prefixes — keep distinguishing nouns like
# "united", "city", "town", "rovers", "real", "atletico", "sporting", "inter".
_NOISE_TOKENS = re.compile(
    r"\b(fc|cf|sc|afc|bfc|sfc|fk|sk|bk|if|ik|aif|ff|gf|cd|ca|ud|sd|rc|rcd|as|us|ss|ac|vfl|vfb|tsv|fsv|sv|sbv|kv|krc|club|de|la|the|and)\b",
    re.IGNORECASE,
)

# Asymmetric reserve/youth/gender tokens that must never cross-match.
_SQUAD_MARKERS = frozenset(
    {"women", "fem", "femenino", "frauen", "u19", "u20", "u21", "u23", "reserves", "reserve", "jong", "ii", "b"}
)

# Pairs of tokens that indicate distinct clubs even when sharing a city/prefix.
_CONFLICT_PAIRS: tuple[tuple[str, str], ...] = (
    ("united", "city"),
    ("united", "rovers"),
    ("united", "wednesday"),
    ("united", "county"),
    ("city", "rovers"),
    ("city", "town"),
    ("city", "county"),
    ("real", "atletico"),
    ("inter", "ac"),
    ("gamba", "cerezo"),
)

# Built-in cross-feed aliases (keys should already be lowercase & deaccented).
DEFAULT_TEAM_ALIASES: dict[str, str] = {
    "g osaka": "gamba osaka",
    "gamba osaka": "gamba osaka",
    "c osaka": "cerezo osaka",
    "cerezo osaka": "cerezo osaka",
    "kashiwa": "kashiwa reysol",
    "kashiwa reysol": "kashiwa reysol",
    "munich": "bayern munich",
    "bayern": "bayern munich",
    "bayern munich": "bayern munich",
    "bayern munchen": "bayern munich",
    "kobenhavn": "copenhagen",
    "fc kobenhavn": "copenhagen",
    "copenhagen": "copenhagen",
    "fc copenhagen": "copenhagen",
    "psg": "paris saint germain",
    "paris sg": "paris saint germain",
    "paris saint germain": "paris saint germain",
    "man united": "manchester united",
    "manchester united": "manchester united",
    "man city": "manchester city",
    "manchester city": "manchester city",
    "inter": "inter milan",
    "inter milan": "inter milan",
    "internazionale": "inter milan",
    "milan": "ac milan",
    "ac milan": "ac milan",
    "wolves": "wolverhampton wanderers",
    "wolverhampton": "wolverhampton wanderers",
    "spurs": "tottenham hotspur",
    "tottenham": "tottenham hotspur",
    "brighton": "brighton hove albion",
    "brighton hove albion": "brighton hove albion",
    "ajax": "ajax amsterdam",
    "ajax amsterdam": "ajax amsterdam",
    "atl madrid": "atletico madrid",
    "atletico madrid": "atletico madrid",
    "u craiova": "universitatea craiova",
    "universitatea craiova": "universitatea craiova",
    "nuremberg": "nurnberg",
    "1 nuremberg": "1 nurnberg",
    "hsv": "hamburger sv",
    "hamburg": "hamburger sv",
    "hamburg sv": "hamburger sv",
    "hamburger": "hamburger sv",
    "hamburger sv": "hamburger sv",
    "qpr": "queens park rangers",
    "queens park rangers": "queens park rangers",
    "az": "az alkmaar",
    "az alkmaar": "az alkmaar",
    "barca": "barcelona",
    "barcelona": "barcelona",
    "fc barcelona": "barcelona",
    "koln": "koln",
    "1 koln": "koln",
    "fc koln": "koln",
    "cologne": "koln",
    "1 cologne": "koln",
    "fc cologne": "koln",
    "m gladbach": "borussia monchengladbach",
    "mgladbach": "borussia monchengladbach",
    "gladbach": "borussia monchengladbach",
    "monchengladbach": "borussia monchengladbach",
    "borussia monchengladbach": "borussia monchengladbach",
    "schalke": "schalke 04",
    "schalke 04": "schalke 04",
    "nec": "nec nijmegen",
    "nec nijmegen": "nec nijmegen",
    "den haag": "ado den haag",
    "ado den haag": "ado den haag",
    "psv": "psv eindhoven",
    "psv eindhoven": "psv eindhoven",
    "zwolle": "pec zwolle",
    "pec zwolle": "pec zwolle",
}

_USER_ALIASES_CACHE: Optional[dict[str, str]] = None


def is_duplicate_fixture(
    home: str,
    away: str,
    seen_pairs: list[tuple[str, str]],
    min_sim: float = 0.55,
    avg_sim_floor: float = 0.65,
) -> bool:
    """Returns True if (home, away) matches an already-seen fixture by alias key or fuzzy similarity."""
    pair = canonical_pair_key(home, away)
    if pair in seen_pairs:
        return True
    for s_home, s_away in seen_pairs:
        h_sim = team_similarity(home, s_home)
        a_sim = team_similarity(away, s_away)
        if h_sim >= min_sim and a_sim >= min_sim and (h_sim + a_sim) / 2.0 >= avg_sim_floor:
            return True
    return False

    
def _load_aliases() -> dict[str, str]:
    global _USER_ALIASES_CACHE
    if _USER_ALIASES_CACHE is not None:
        return _USER_ALIASES_CACHE

    merged = dict(DEFAULT_TEAM_ALIASES)
    alias_path = Path(__file__).resolve().parent.parent / "data" / "team_aliases.json"
    if alias_path.exists():
        try:
            raw = json.loads(alias_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                        merged[k.lower().strip()] = v.lower().strip()
        except Exception:
            pass
    _USER_ALIASES_CACHE = merged
    return merged


def _basic_clean(name: str) -> str:
    translit = name.translate(_CHAR_TRANSLATIONS)
    deaccented = "".join(
        ch for ch in unicodedata.normalize("NFKD", translit) if not unicodedata.combining(ch)
    )
    text = deaccented.lower().strip()
    # Collapse dotted acronyms like "F.C." -> "fc", "A.F.C." -> "afc"
    text = re.sub(r"\b([a-z])\.([a-z])\.([a-z])\.?(?=\s|$)", r"\1\2\3", text)
    text = re.sub(r"\b([a-z])\.([a-z])\.?(?=\s|$)", r"\1\2", text)
    text = re.sub(r"\butd\b", "united", text)
    text = re.sub(r"\bw\b$", "women", text)
    text = re.sub(r"\(\s*w\s*\)", " women ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def normalize_team_name(name: str, preserve_gender: bool = True) -> str:
    """Canonicalizes team strings across football-data.org, Sportradar, ESPN, and Football.com."""
    raw = _basic_clean(name)
    if not raw:
        return ""

    aliases = _load_aliases()
    if raw in aliases:
        return aliases[raw]

    # Strip German leading ordinal "1." (e.g. "1 fc koln", "1 fsv mainz 05")
    raw_no_ord = re.sub(r"^1\s+(?=(?:fc|fsv|sv|sc|tsv|vfl|vfb)\b)", "", raw)
    stripped = " ".join(_NOISE_TOKENS.sub(" ", raw_no_ord).split())
    if not preserve_gender:
        stripped = " ".join(
            t for t in stripped.split() if t not in {"women", "fem", "femenino", "frauen"}
        )

    if stripped in aliases:
        return aliases[stripped]
    return stripped or raw


def _has_club_conflict(raw_a: str, raw_b: str, norm_a: str, norm_b: str) -> bool:
    rt_a, rt_b = set(raw_a.split()), set(raw_b.split())
    nt_a, nt_b = set(norm_a.split()), set(norm_b.split())

    all_a = rt_a | nt_a
    all_b = rt_b | nt_b
    for left, right in _CONFLICT_PAIRS:
        if (left in all_a and right in all_b) or (right in all_a and left in all_b):
            return True

    # Guard youth / reserve / women's teams from cross-matching senior men's sides
    if (nt_a & _SQUAD_MARKERS) != (nt_b & _SQUAD_MARKERS):
        return True

    # Guard numeric club tokens (e.g. "1860 munich" vs "bayern munich", "ajax 2" vs "ajax").
    # Allow an optional 4-digit founding year (1800-2099) or 2-digit year suffix (00-09, 50-99)
    # only when it appears on one side and all non-numeric tokens match exactly.
    nums_a = {t for t in nt_a if t.isdigit()}
    nums_b = {t for t in nt_b if t.isdigit()}
    if nums_a != nums_b:
        diff = nums_a ^ nums_b
        only_one_side = not (nums_a and nums_b)
        non_nums_equal = (nt_a - nums_a) == (nt_b - nums_b)
        all_founding_years = all(
            (len(t) == 4 and 1800 <= int(t) <= 2099)
            or (len(t) == 2 and (t.startswith("0") or int(t) >= 50))
            for t in diff
        )
        if not (only_one_side and non_nums_equal and all_founding_years):
            return True

    return False


def team_similarity(name_a: str, name_b: str) -> float:
    """Returns a [0.0, 1.0] club similarity score with conflict & squad-marker guards."""
    raw_a = _basic_clean(name_a)
    raw_b = _basic_clean(name_b)
    a = normalize_team_name(name_a)
    b = normalize_team_name(name_b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if _has_club_conflict(raw_a, raw_b, a, b):
        return 0.20

    toks_a = a.split()
    toks_b = b.split()

    # Handle initial-abbreviated prefixes like "c osaka" <-> "cerezo osaka"
    if len(toks_a) >= 2 and len(toks_b) >= 2 and toks_a[-1] == toks_b[-1]:
        if len(toks_a[0]) == 1 or len(toks_b[0]) == 1:
            if toks_a[0][0] == toks_b[0][0]:
                return 0.92
            return 0.25

    # Allow clean subset matches like "kashiwa" <-> "kashiwa reysol" when no conflicts exist
    set_a, set_b = set(toks_a), set(toks_b)
    shorter, longer = (set_a, set_b) if len(set_a) <= len(set_b) else (set_b, set_a)
    if shorter and shorter.issubset(longer) and (len(shorter) >= 2 or len(next(iter(shorter))) >= 5):
        return 0.90

    return SequenceMatcher(None, a, b).ratio()


def canonical_pair_key(home: str, away: str) -> tuple[str, str]:
    """Deduplication key shared across feeds for the same match."""
    return normalize_team_name(home), normalize_team_name(away)