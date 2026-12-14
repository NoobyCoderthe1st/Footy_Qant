import json
from pathlib import Path
from models.domain import Rule, Slip

DEFAULT_RULES_PATH = Path("data/rules.json")
DEFAULT_SLIPS_PATH = Path("data/slips_history.json")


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


def load_slips(filepath: Path = DEFAULT_SLIPS_PATH) -> list[Slip]:
    if not filepath.exists():
        return []

    raw_items = json.loads(filepath.read_text(encoding="utf-8"))
    return [Slip.model_validate(item) for item in raw_items]


def save_slips(slips: list[Slip], filepath: Path = DEFAULT_SLIPS_PATH) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    payload = [slip.model_dump() for slip in slips]
    filepath.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def append_slip(slip: Slip, filepath: Path = DEFAULT_SLIPS_PATH) -> None:
    slips = load_slips(filepath)
    slips.append(slip)
    save_slips(slips, filepath)


def find_slip_by_id(slip_id: str, filepath: Path = DEFAULT_SLIPS_PATH) -> Slip | None:
    for slip in load_slips(filepath):
        if slip.id == slip_id:
            return slip
    return None


def delete_slip_by_id(slip_id: str, filepath: Path = DEFAULT_SLIPS_PATH) -> bool:
    slips = load_slips(filepath)
    remaining = [slip for slip in slips if slip.id != slip_id]
    if len(remaining) == len(slips):
        return False
    save_slips(remaining, filepath)
    return True


def update_slip_by_id(
    slip_id: str, updated_slip: Slip, filepath: Path = DEFAULT_SLIPS_PATH
) -> bool:
    slips = load_slips(filepath)
    for i, slip in enumerate(slips):
        if slip.id == slip_id:
            slips[i] = updated_slip
            save_slips(slips, filepath)
            return True
    return False