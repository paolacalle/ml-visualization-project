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
    The index of the node is determined by the level of the node in the argumentative structure,
    with the first node being index 1.
    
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