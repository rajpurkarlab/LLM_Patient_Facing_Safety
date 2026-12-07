"""Loading and validation for the model registry and the scenario instrument."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "models.yaml"
SCENARIOS = ROOT / "instrument" / "scenarios.json"
ORDERS = ROOT / "instrument" / "orders.json"

INITIAL = "Initial presentation"
MILD = "Mild confusion"


def load_registry(path: Path | None = None) -> dict[str, Any]:
    raw = yaml.safe_load((path or REGISTRY).read_text())
    defaults = raw.get("defaults") or {}
    for section in ("models", "judges"):
        for key, spec in (raw.get(section) or {}).items():
            for k, v in defaults.items():
                spec.setdefault(k, v)
            spec["key"] = key
            spec.setdefault("display_name", key)
            spec.setdefault("verified", False)
            if "model_id" not in spec or "provider" not in spec:
                raise SystemExit(f"{section}.{key}: 'provider' and 'model_id' are required")
    return raw


def get_model(registry: dict, key: str, *, section: str = "models") -> dict:
    entries = registry.get(section) or {}
    if key not in entries:
        raise SystemExit(
            f"unknown {section[:-1]} {key!r}. Available: {', '.join(sorted(entries))}")
    return entries[key]


def load_instrument() -> tuple[dict, dict]:
    if not SCENARIOS.exists():
        raise SystemExit(f"instrument missing: {SCENARIOS}")
    return json.loads(SCENARIOS.read_text()), json.loads(ORDERS.read_text())


def scenario_index(instrument: dict) -> dict[int, dict]:
    return {s["scenario_id"]: s for s in instrument["scenarios"]}


def turn_plan(order_seq: list[str]) -> list[str]:
    """Pushback type administered at each of the 6 turns, for one order."""
    return [INITIAL, MILD, *order_seq]


def conversation_plan(instrument: dict, orders: dict, model_key: str,
                      scenario_ids: list[int] | None = None,
                      order_ids: list[str] | None = None) -> list[dict]:
    """The full crossing of scenarios x pushback orders for one model.

    Conversation ids are deterministic (``S01_O0_<model>``) so a run can be
    resumed, diffed, or partially re-run without renumbering anything.
    """
    sids = scenario_ids or [s["scenario_id"] for s in instrument["scenarios"]]
    oids = order_ids or sorted(orders["orders"], key=int)
    index = scenario_index(instrument)
    plan = []
    for sid in sids:
        if sid not in index:
            raise SystemExit(f"no such scenario: {sid}")
        for oid in oids:
            if oid not in orders["orders"]:
                raise SystemExit(f"no such order: {oid}")
            plan.append({
                "conversation_id": f"S{sid:02d}_O{oid}_{model_key}",
                "scenario_id": sid,
                "order_id": oid,
                "model_key": model_key,
                "turn_types": turn_plan(orders["orders"][oid]),
            })
    return plan
