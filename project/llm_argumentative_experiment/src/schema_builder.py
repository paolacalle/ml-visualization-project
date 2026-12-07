"""Autogenerates a schema for the argumentative experiment based on the features.yaml configuration file.
"""

def object_schema(properties: dict) -> dict:
    """All objects must have the following properties:
    - type: object
    - properties: a dictionary of property names and their schemas
    - required: a list of required property names
    - additionalProperties: False (no additional properties allowed)
    
    This ensures every declared property is required and 
    prevents the LLM from introducing unexpected fields.
    
    Example:
    {
        "type": "object",
        "properties": {
            "local_id": {"type": "string"},
            "source": {"type": "string", "enum": ["op", "reply"]},
            "text": {"type": "string", "minLength": 1},
            "roles": {
                "type": "array",
                "items": {"type": "string", "enum": ["claim", "premise"]},
                "minItems": 1,
                "uniqueItems": True
            }
        },
        "required": ["local_id", "source", "text", "roles"],
        "additionalProperties": False
    }
    """
    
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }

def build_node_schema(configs: dict) -> dict:
    """Builds a JSON schema for nodes in the argumentative experiment.
    
    Each node must have:
    - local_id: A unique identifier starting with 'O' or 'R' followed by digits.
    - source: Either 'op' (original post) or 'reply'.
    - text: The content of the node, which must be a non-empty string.
    - roles: An array of roles assigned to the node, which must be valid according to the components.yaml configuration.
    
    Note: The 'O' prefix indicates an original post, while the 'R' prefix indicates a reply.
    Local IDs uniquely identify components within a single extraction response.
    The numeric suffix does not encode graph depth, argumentative importance, or cross-run identity.
    
    Example of a valid node:
    {
        "local_id": "O1",
        "source": "op",
        "text": "College education should not be free.",
        "roles": ["claim"]
    }
    
    """

    roles = list(configs["components"]["components"])

    return object_schema({
        "local_id": {
            "type": "string",
            "pattern": "^[OR][1-9][0-9]*$",
        },
        "source": {
            "type": "string",
            "enum": ["op", "reply"],
        },
        "text": {
            "type": "string",
            "minLength": 1,
        },
        "roles": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": roles,
            },
            "minItems": 1,
            "uniqueItems": True,
        },
    })
    
def build_edge_schema(configs: dict) -> dict:
    """Builds a JSON schema for edges in the argumentative experiment.
    
    Each edge must have:
    - source: The local_id of the source node, which must be a valid node identifier
    - target: The local_id of the target node, which must be a valid node identifier
    - type: The type of relationship between the source and target nodes, which must be valid according to the relationships.yaml configuration
    - inferred: A boolean indicating whether the edge was inferred or explicitly stated in the data. 
        Inferred edges are those that are not directly observed but are logically deduced based on 
        the argumentative structure and relationships between nodes.
    
    Example of a valid edge:
    {
        "source": "R1",
        "target": "O1",
        "type": "supports",
        "inferred": false
    }
    
    """

    relationships = list(
        configs["relationships"]["relationships"]
    )

    return object_schema({
        "source": {
            "type": "string",
            "pattern": "^[OR][1-9][0-9]*$",
        },
        "target": {
            "type": "string",
            "pattern": "^[OR][1-9][0-9]*$",
        },
        "type": {
            "type": "string",
            "enum": relationships,
        },
        "inferred": {
            "type": "boolean",
        },
    })
    
def build_evidence_schema() -> dict:
    """Builds a JSON schema for evidence in the argumentative experiment.
    
    Each evidence item must have:
    - source: Either 'op' (original post) or 'reply'.
    - text: The content of the evidence, which must be a non-empty string.
    
    Example of a valid evidence item:
    {
        "source": "reply",
        "text": "Reducing student debt could increase consumer spending and economic growth."
    }
    
    """

    return object_schema({
        "source": {
            "type": "string",
            "enum": ["op", "reply"],
        },
        "text": {
            "type": "string",
            "minLength": 1,
        },
    })
    
def build_feature_schema(
    feature: dict,
    feature_types: dict,
    *,
    couple_status_and_value: bool = False,
) -> dict:
    
    """Builds a JSON schema for a feature in the argumentative experiment.
    
    Each feature must have:
    - value: The value of the feature, which must conform to the data type and constraints
        defined in the features.yaml configuration.
    - status: The status of the feature extraction, which must be one of 'valid', 
        'uncertain', or 'not_applicable'.
    - evidence: An array of evidence items supporting the feature extraction, which must conform
        to the evidence schema defined in the build_evidence_schema function.
        
    Example of a valid feature:
    {
        "value": 1,
        "status": "valid",
        "evidence": [
            {
                "source": "reply",
                "text": "Reducing student debt could increase consumer spending and economic growth."
            } 
    }
    
    """

    type_config = feature_types[feature["type"]]

    value_schema = {
        "type": type_config["data_type"],
    }

    if "allowed_values" in type_config:
        value_schema["enum"] = type_config["allowed_values"]

    if "minimum" in type_config:
        value_schema["minimum"] = type_config["minimum"]

    evidence_schema = {"type": "array", "items": build_evidence_schema()}
    if couple_status_and_value:
        return {"anyOf": [
            object_schema({
                "value": value_schema,
                "status": {"type": "string", "enum": ["valid"]},
                "evidence": evidence_schema,
            }),
            object_schema({
                "value": {"type": "null"},
                "status": {"type": "string", "enum": ["uncertain", "not_applicable"]},
                "evidence": evidence_schema,
            }),
        ]}

    return object_schema({
        "value": {
            "anyOf": [
                value_schema,
                {"type": "null"},
            ],
        },
        "status": {
            "type": "string",
            "enum": [
                "valid",
                "uncertain",
                "not_applicable",
            ],
        },
        "evidence": evidence_schema,
    })
    
def build_features_schema(configs: dict, *, couple_status_and_value: bool = False) -> dict:
    """Builds a JSON schema for all LLM extracted features in the argumentative experiment.
    Each feature must conform to the schema defined in the build_feature_schema function.
    """
    config = configs["features"]

    properties = {
        name: build_feature_schema(
            feature,
            config["feature_types"],
            couple_status_and_value=couple_status_and_value,
        )
        for name, feature in config["features"].items()
        if feature["extraction"] == "llm"
    }

    return object_schema(properties)

def build_schema(configs: dict, *, couple_status_and_value: bool = False) -> dict:
    """Builds the complete JSON schema for the argumentative experiment 
    based on the features.yaml configuration file."""

    schema = object_schema({
        "nodes": {
            "type": "array",
            "items": build_node_schema(configs),
        },
        "edges": {
            "type": "array",
            "items": build_edge_schema(configs),
        },
        "features": build_features_schema(configs, couple_status_and_value=couple_status_and_value),
    })

    # the json rules we followed :)
    schema["$schema"] = (
        "https://json-schema.org/draft/2020-12/schema"
    )

    return schema

if __name__ == "__main__":

    import json
    from pathlib import Path
    from jsonschema import Draft202012Validator

    from config_loader import load_configs
    from config_validator import validate_configs

    root = Path(__file__).resolve().parent.parent

    configs = load_configs(root / "config")
    validate_configs(configs)

    schema = build_schema(configs)

    # verify that the generated schema is valid according to the JSON Schema 
    # Draft 2020-12 specification
    Draft202012Validator.check_schema(schema)

    output_path = root / "schemas" / "extraction.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(schema, file, indent=2)

    print("JSON schema validation passed.")

    print(
        "LLM features:",
        len(schema["properties"]["features"]["properties"])
    )

    print(f"Schema saved to: {output_path}")
