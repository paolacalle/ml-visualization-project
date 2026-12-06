import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from validator import ExtractionValidator
from config_loader import load_configs


configs = load_configs(ROOT / "config")

with (ROOT / "schemas" / "extraction.json").open() as f:
    schema = json.load(f)

validator = ExtractionValidator(
    configs=configs,
    schema=schema,
)

assert callable(validator.parse_response)
assert callable(validator.validate_schema)
assert callable(validator.validate)

print("Validator initialized successfully.")