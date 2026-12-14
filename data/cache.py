import json
from pathlib import Path
from typing import Any, Optional

CACHE_ROOT = Path("cache")


def _cache_path(date_str: str, key: str) -> Path:
    day_dir = CACHE_ROOT / date_str
    day_dir.mkdir(parents=True, exist_ok=True)
    safe_key = key.replace("/", "_").replace(":", "_")
    return day_dir / f"{safe_key}.json"


def get_cached(date_str: str, key: str) -> Optional[Any]:
    path = _cache_path(date_str, key)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return None


def set_cached(date_str: str, key: str, data: Any) -> None:
    path = _cache_path(date_str, key)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)