import json
import sys
from pathlib import Path
from typing import Any, Optional

from curl_cffi import requests

HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.football.com/ng/",
    "Origin": "https://www.football.com",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
}


def search_event_id(query: str) -> Optional[dict[str, Any]]:
    """Searches Football.com's sports catalog for a matching football event."""
    url = "https://www.football.com/api/ng/factsCenter/event/search"
    resp = requests.get(
        url,
        params={"keyword": query, "sportId": "sr:sport:1"},
        headers=HEADERS,
        impersonate="chrome",
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    data = resp.json()
    events = (
        data.get("bizObj", {}).get("events")
        or data.get("data", {}).get("events")
        or []
    )
    return events[0] if events else None


def probe_event(event_id: str) -> dict[str, Any]:
    """Queries Football.com's factsCenter endpoints for a given sr:match ID."""
    endpoints = {
        "insight_widget": (
            "https://www.football.com/api/ng/factsCenter/insight/widget/event",
            {"eventId": event_id, "sortType": "DEFAULT"},
        ),
        "event_detail": (
            "https://www.football.com/api/ng/factsCenter/event",
            {"eventId": event_id, "productId": "3"},
        ),
    }

    results: dict[str, Any] = {"eventId": event_id}
    for label, (url, params) in endpoints.items():
        resp = requests.get(
            url,
            params=params,
            headers=HEADERS,
            impersonate="chrome",
            timeout=15,
        )
        try:
            body: Any = resp.json()
        except Exception:
            body = resp.text[:500]
        results[label] = {"status": resp.status_code, "payload": body}
    return results


if __name__ == "__main__":
    arg = " ".join(sys.argv[1:]).strip() or "Beitar Jerusalem"
    if arg.startswith("sr:match:"):
        target_id = arg
    else:
        found = search_event_id(arg)
        if not found:
            print(f"No event found for '{arg}'. Pass an explicit 'sr:match:...' ID.")
            sys.exit(1)
        target_id = found["eventId"]
        print(
            f"Matched: {found.get('homeTeamName')} vs {found.get('awayTeamName')} "
            f"({target_id})"
        )

    dumped = probe_event(target_id)
    out_path = Path("cache") / "facts_probe.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dumped, indent=2), encoding="utf-8")

    for name, info in dumped.items():
        if name == "eventId":
            continue
        payload = info["payload"]
        top_keys = list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__
        print(f"[{name}] HTTP {info['status']} | Top keys: {top_keys}")
    print(f"Full response saved to {out_path}")