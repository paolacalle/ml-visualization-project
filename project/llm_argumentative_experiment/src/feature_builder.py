from copy import deepcopy

from graph_features import (
    compute_graph_features_with_evidence,
)


def build_features(
    extraction: dict,
    configs: dict,
) -> dict[str, dict]:

    feature_definitions = (
        configs["features"]["features"]
    )

    llm_features = extraction["features"]

    graph_features = (
        compute_graph_features_with_evidence(
            extraction=extraction,
            configs=configs,
        )
    )

    results = {}

    for name, definition in feature_definitions.items():

        extraction_method = definition["extraction"]

        if extraction_method == "llm":

            result = deepcopy(llm_features[name])

        elif extraction_method == "graph":

            result = deepcopy(graph_features[name])

        else:

            raise ValueError(
                f"Unsupported extraction method: "
                f"{extraction_method}"
            )

        results[name] = {
            "type": definition["type"],
            "extraction": extraction_method,
            **result,
        }

    return results

def build_feature_vector(
    features: dict[str, dict],
) -> dict[str, int | None]:

    return {
        name: (
            feature["value"]
            if feature["status"] == "valid"
            else None
        )
        for name, feature in features.items()
    }