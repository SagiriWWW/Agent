"""Load disabled, version-specific official mechanism records; no activation."""
import json
from importlib.resources import files
from .models import RuleDefinition


def load_battery_rules():
    raw=json.loads(files('aircraft_agent.fault_rules').joinpath('seeds/battery.json').read_text())
    return [RuleDefinition.model_validate(r).model_dump() for r in raw]
