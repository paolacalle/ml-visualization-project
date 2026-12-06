import sys
import json

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from config_loader import load_configs
from config_validator import validate_configs
from validator import ExtractionValidator

from graph_features import (
    compute_graph_features,
    compute_graph_features_with_evidence,
)

configs = load_configs(ROOT / "config")

validate_configs(configs)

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


expected_results = {

    "qwen_v2.json": {
        "claim_count": 2,
        "premise_count": 2,
        "multi_step_reasoning": 0,
        "direct_rebuttal": 1,
        "concession": 1,
        "op_claim_reference": 1,
    },

    "gpt_V3-improve-reasoning.json": {
        "claim_count": 2,
        "premise_count": 1,
        "multi_step_reasoning": 1,
        "direct_rebuttal": 0,
        "concession": 1,
        "op_claim_reference": 0,
    },
}


fixture_dir = (
    ROOT
    / "experiments"
    / "connection_test"
)

output_dir = (
    ROOT
    / "experiments"
    / "graph_feature_test"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)

for filename, expected in expected_results.items():

    print(f"\nTesting {filename}")

    with (fixture_dir / filename).open() as f:
        response = json.load(f)

    extraction, report = validator.validate(
        response=response,
        op_text=op_text,
        reply_text=reply_text,
    )

    assert report.is_valid, report.to_dict()

    assert extraction is not None

    graph_features = compute_graph_features(
        extraction=extraction,
        configs=configs,
    )

    assert graph_features == expected, (
        f"Expected {expected}, got {graph_features}"
    )

    detailed_features = (
        compute_graph_features_with_evidence(
            extraction=extraction,
            configs=configs,
        )
    )

    assert {
        name: result["value"]
        for name, result in detailed_features.items()
    } == expected

    print(json.dumps(graph_features, indent=2))

    output_path = output_dir / (
        f"{Path(filename).stem}_graph_features.json"
    )

    with output_path.open("w") as f:

        json.dump(
            detailed_features,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("Graph feature integration test passed.")