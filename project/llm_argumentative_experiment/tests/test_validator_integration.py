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

op_text = """
College education should not be free because it
would increase government spending and place an
unfair burden on taxpayers.
""".strip()

reply_text = """
I understand your concern about the financial
burden on taxpayers.

However, reducing student debt could increase
consumer spending and economic growth.

My sister was unable to attend college because
she could not afford tuition.

Rather than viewing education solely as a
government expense, consider it a long-term
investment in human capital.
""".strip()

fixture_dir = (
    ROOT
    / "experiments"
    / "connection_test"
)

output_dir = (
    ROOT
    / "experiments"
    / "validation_test"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)

fixture_paths = sorted(fixture_dir.glob("*.json"))

if not fixture_paths:
    raise FileNotFoundError(
        f"No JSON responses found in {fixture_dir}"
    )

for fixture_path in fixture_paths:

    print(f"\nTesting {fixture_path.name}")

    with fixture_path.open("r", encoding="utf-8") as f:
        response = json.load(f)

    extraction, report = validator.validate(
        response=response,
        op_text=op_text,
        reply_text=reply_text,
    )

    print("Valid:", report.is_valid)
    print("Errors:", len(report.errors))
    print("Warnings:", len(report.warnings))

    print(
        json.dumps(
            report.statistics,
            indent=2,
        )
    )

    for error in report.errors:
        print(
            f"ERROR [{error.code}] "
            f"{error.path}: {error.message}"
        )

    for warning in report.warnings:
        print(
            f"WARNING [{warning.code}] "
            f"{warning.path}: {warning.message}"
        )

    output_path = output_dir / (
        f"{fixture_path.stem}_validation.json"
    )

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            report.to_dict(),
            f,
            indent=2,
            ensure_ascii=False,
        )