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

########################################
# TEST SPAN MATCHING
########################################

from validator import match_span


# Test 1: Exact match
result = match_span(
    "economic growth",
    "Education supports economic growth.",
)

assert result.status == "exact"
assert result.start == 19
assert result.text == "economic growth"


# Test 2: Whitespace recovery
result = match_span(
    "economic growth",
    "Education supports economic\ngrowth.",
)

assert result.status == "recovered"
assert result.text == "economic\ngrowth"


# Test 3: Ambiguous match
result = match_span(
    "education",
    "education improves access to education",
)

assert result.status == "ambiguous"
assert result.candidate_count == 2


# Test 4: Invented text
result = match_span(
    "government spending",
    "Education supports economic growth.",
)

assert result.status == "unmatched"


# Test 5: Empty extraction
result = match_span(
    "",
    "Education supports economic growth.",
)

assert result.status == "unmatched"

print("All span-matching tests passed.")


########################################
# TEST VALIDATION OF RELATIONSHIPS
########################################

from validator import ValidationReport


nodes = [
    {
        "local_id": "O1",
        "source": "op",
        "text": "Education should not be free.",
        "roles": ["claim"],
    },
    {
        "local_id": "R1",
        "source": "reply",
        "text": "Education is an investment.",
        "roles": ["claim"],
    },
]


def make_edge(
    source,
    target,
    relationship="supports",
):
    return {
        "source": source,
        "target": target,
        "type": relationship,
        "inferred": False,
    }


def check_relationships(edges):

    report = ValidationReport()

    validator.validate_relationships(
        extraction={
            "nodes": nodes,
            "edges": edges,
        },
        report=report,
    )

    return report

# Test 1: Valid relationship
report = check_relationships([
    make_edge("R1", "O1", "attacks")
])

assert report.is_valid


# Test 2: Invalid source
report = check_relationships([
    make_edge("R9", "O1")
])

assert not report.is_valid
assert any(
    e.code == "UNKNOWN_EDGE_SOURCE"
    for e in report.errors
)


# Test 3: Invalid target
report = check_relationships([
    make_edge("R1", "O9")
])

assert not report.is_valid
assert any(
    e.code == "UNKNOWN_EDGE_TARGET"
    for e in report.errors
)


# Test 4: Self-loop
report = check_relationships([
    make_edge("R1", "R1")
])

assert not report.is_valid
assert any(
    e.code == "SELF_LOOP"
    for e in report.errors
)


# Test 5: Duplicate edge
report = check_relationships([
    make_edge("R1", "O1", "attacks"),
    make_edge("R1", "O1", "attacks"),
])

assert not report.is_valid
assert any(
    e.code == "DUPLICATE_EDGE"
    for e in report.errors
)


# Test 6: Invalid direction
report = check_relationships([
    make_edge("O1", "R1")
])

assert not report.is_valid
assert any(
    e.code == "INVALID_EDGE_DIRECTION"
    for e in report.errors
)


# Test 7: Redundant reference
report = check_relationships([
    make_edge("R1", "O1", "references"),
    make_edge("R1", "O1", "attacks"),
])

assert not report.is_valid
assert any(
    e.code == "REDUNDANT_REFERENCE"
    for e in report.errors
)


# Test 8: Empty graph is allowed
report = check_relationships([])

assert report.is_valid


# Test 9: Multiple specific relationships are allowed
report = check_relationships([
    make_edge("R1", "O1", "attacks"),
    make_edge("R1", "O1", "qualifies"),
])

assert report.is_valid


print("All relationship validation tests passed.")


#########################################
# TEST VALIDATION OF FEATURES
#########################################

op_text = "Education should not be free."

reply_text = (
    "Reducing student debt could increase "
    "consumer spending."
)


def make_feature(
    value,
    status="valid",
    evidence=None,
):
    return {
        "value": value,
        "status": status,
        "evidence": (
            evidence if evidence is not None else []
        ),
    }


def make_evidence(text, source="reply"):

    return {
        "source": source,
        "text": text,
    }


def check_feature(feature):

    report = ValidationReport()

    validator.validate_features(
        extraction={
            "features": {
                "causal_reasoning": feature,
            }
        },
        op_text=op_text,
        reply_text=reply_text,
        report=report,
    )

    return report

# Test 1: Positive feature with grounded evidence
report = check_feature(
    make_feature(
        value=1,
        evidence=[
            make_evidence(reply_text)
        ],
    )
)

assert report.is_valid


# Test 2: Zero feature without evidence
report = check_feature(
    make_feature(value=0)
)

assert report.is_valid


# Test 3: Uncertain feature with null value
report = check_feature(
    make_feature(
        value=None,
        status="uncertain",
    )
)

assert report.is_valid


# Test 4: Not applicable feature
report = check_feature(
    make_feature(
        value=None,
        status="not_applicable",
    )
)

assert report.is_valid

# Test 5: Valid feature with null value
report = check_feature(
    make_feature(
        value=None,
        status="valid",
    )
)

assert not report.is_valid

assert any(
    e.code == "VALID_FEATURE_WITH_NULL"
    for e in report.errors
)


# Test 6: Uncertain feature with numerical value
report = check_feature(
    make_feature(
        value=1,
        status="uncertain",
    )
)

assert not report.is_valid

assert any(
    e.code == "INVALID_STATUS_VALUE"
    for e in report.errors
)


# Test 7: Positive feature without evidence
report = check_feature(
    make_feature(value=1)
)

assert not report.is_valid

assert any(
    e.code == "MISSING_REPLY_EVIDENCE"
    for e in report.errors
)


# Test 8: Positive feature with OP-only evidence
report = check_feature(
    make_feature(
        value=1,
        evidence=[
            make_evidence(
                op_text,
                source="op",
            )
        ],
    )
)

assert not report.is_valid

assert any(
    e.code == "MISSING_REPLY_EVIDENCE"
    for e in report.errors
)


# Test 9: Fabricated evidence
report = check_feature(
    make_feature(
        value=1,
        evidence=[
            make_evidence(
                "Education increases GDP by 10%."
            )
        ],
    )
)

assert not report.is_valid

assert any(
    e.code == "UNMATCHED_SPAN"
    for e in report.errors
)

# Test 10: All-zero features trigger a warning
report = check_feature(
    make_feature(value=0)
)

assert report.is_valid

assert any(
    w.code == "ALL_FEATURES_ZERO"
    for w in report.warnings
)

print("All semantic feature validation tests passed.")

##########################################
# TEST SPAN PERSISTENCE AND SERIALIZATION
##########################################

report = ValidationReport()

result = validator.validate_span(
    text="economic growth",
    source_text="Education supports economic\ngrowth.",
    path="nodes[0].text",
    report=report,
)

assert report.is_valid

assert result.status == "recovered"

assert "nodes[0].text" in report.spans

saved_span = report.spans["nodes[0].text"]

assert saved_span["status"] == "recovered"

assert saved_span["text"] == "economic\ngrowth"

assert saved_span["extracted_text"] == "economic growth"

assert saved_span["start"] == 19

assert saved_span["end"] == 34

assert report.statistics["recovered_span_count"] == 1

# Confirm that the original offsets are correct
source = "Education supports economic\ngrowth."

assert source[
    saved_span["start"]:saved_span["end"]
] == saved_span["text"]

# Test serialization
serialized = json.dumps(report.to_dict())

deserialized = json.loads(serialized)

assert deserialized["is_valid"]

assert "nodes[0].text" in deserialized["spans"]

print("All span persistence and serialization tests passed.")