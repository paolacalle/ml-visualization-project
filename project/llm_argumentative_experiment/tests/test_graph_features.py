import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from graph_features import (
    ArgumentGraph,
    compute_graph_features,
)

from config_loader import load_configs
from config_validator import validate_configs

configs = load_configs(ROOT / "config")

validate_configs(configs)


extraction = {
    "nodes": [
        {
            "local_id": "O1",
            "source": "op",
            "text": "Education should not be free.",
            "roles": ["claim"],
        },
        {
            "local_id": "R1",
            "source": "reply",
            "text": "Education increases opportunity.",
            "roles": ["claim", "premise"],
        },
        {
            "local_id": "R2",
            "source": "reply",
            "text": "Opportunity improves employment.",
            "roles": ["premise"],
        },
        {
            "local_id": "R3",
            "source": "reply",
            "text": "Employment benefits the economy.",
            "roles": ["claim"],
        },
    ],
    "edges": [
        {
            "source": "R1",
            "target": "R2",
            "type": "supports",
            "inferred": False,
        },
        {
            "source": "R2",
            "target": "R3",
            "type": "supports",
            "inferred": False,
        },
        {
            "source": "R3",
            "target": "O1",
            "type": "attacks",
            "inferred": True,
        },
    ],
}


# all graph features should be computed correctly

features = compute_graph_features(
    extraction=extraction,
    configs=configs,
)

expected = {
    "claim_count": 2,
    "premise_count": 2,
    "multi_step_reasoning": 1,
    "direct_rebuttal": 1,
    "concession": 0,
    "op_claim_reference": 1,
}

assert features == expected, (
    f"Expected {expected}, got {features}"
)

print("All graph feature computations passed.")


# test empty graph

empty_graph = {
    "nodes": [],
    "edges": [],
}

features = compute_graph_features(
    extraction=empty_graph,
    configs=configs,
)

assert len(features) == 6

assert all(
    value == 0
    for value in features.values()
)

print("Empty graph test passed.")

# Test that cycles do not count as chains

cycle_graph = {
    "nodes": extraction["nodes"][:3],
    "edges": [
        {
            "source": "R1",
            "target": "R2",
            "type": "supports",
            "inferred": False,
        },
        {
            "source": "R2",
            "target": "R1",
            "type": "supports",
            "inferred": False,
        },
    ],
}

graph = ArgumentGraph(cycle_graph)

assert graph.support_chain_exists() == 0

print("Cycle handling test passed.")

# Test that parallel supports do not count as chains

parallel_graph = {
    "nodes": extraction["nodes"],
    "edges": [
        {
            "source": "R1",
            "target": "R3",
            "type": "supports",
            "inferred": False,
        },
        {
            "source": "R2",
            "target": "R3",
            "type": "supports",
            "inferred": False,
        },
    ],
}

graph = ArgumentGraph(parallel_graph)

assert graph.support_chain_exists() == 0

print("Parallel support test passed.")


configured_features = {
    name
    for name, definition in (
        configs["features"]["features"].items()
    )
    if definition["extraction"] == "graph"
}

computed_features = compute_graph_features(
    extraction=extraction,
    configs=configs,
)

assert set(computed_features) == configured_features

assert len(computed_features) == 6

print("Configured feature coverage test passed.")

graph = ArgumentGraph(extraction)

try:
    graph.compute({
        "operation": "unsupported_operation"
    })

except ValueError:
    pass

else:
    raise AssertionError(
        "Unsupported operation should raise ValueError."
    )

print("Unsupported operation test passed.")

for name, value in computed_features.items():

    definition = (
        configs["features"]["features"][name]
    )

    assert type(value) is int

    if definition["type"] == "binary":

        assert value in {0, 1}

    elif definition["type"] == "count":

        assert value >= 0

    else:
        raise AssertionError(
            f"Unexpected graph feature type: {name}"
        )

print("Graph feature value validation passed.")


from graph_features import (
    compute_graph_features_with_evidence
)


detailed_features = (
    compute_graph_features_with_evidence(
        extraction=extraction,
        configs=configs,
    )
)

print("Detailed features with evidence:", detailed_features)

# Test 1: Numerical compatibility
assert {
    name: result["value"]
    for name, result in detailed_features.items()
} == expected

print("Numerical compatibility test passed.")


# Test 2: Claim evidence
assert (
    detailed_features["claim_count"]
    ["evidence"]["node_ids"]
    == ["R1", "R3"]
)

print("Claim evidence test passed.")


# Test 3: Premise evidence
assert (
    detailed_features["premise_count"]
    ["evidence"]["node_ids"]
    == ["R1", "R2"]
)

print("Premise evidence test passed.")


# Test 4: Support chain evidence
chain = detailed_features[
    "multi_step_reasoning"
]["evidence"]

assert chain["node_ids"] == [
    "R1", "R2", "R3"
]

assert len(chain["edges"]) == 2

assert chain["edges"][0]["source"] == "R1"
assert chain["edges"][0]["target"] == "R2"

assert chain["edges"][1]["source"] == "R2"
assert chain["edges"][1]["target"] == "R3"

print("Support chain evidence test passed.")


# Test 5: Rebuttal evidence
rebuttal = detailed_features[
    "direct_rebuttal"
]["evidence"]

assert len(rebuttal["edges"]) == 1

assert rebuttal["edges"][0]["type"] == "attacks"

print("Rebuttal evidence test passed.")


# Test 6: Absent feature
concession = detailed_features["concession"]

assert concession["value"] == 0

assert concession["evidence"]["node_ids"] == []

assert concession["evidence"]["edges"] == []

print("Absent feature evidence test passed.")