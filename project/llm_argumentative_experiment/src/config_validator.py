"""Configuration validator for experiment settings.

1. Features: Each feature must have a valid type, extraction method, and definition. Graph-based features require additional computation parameters.
2. Graph Computations: Each graph-based feature must have a valid operation and valid references to components and relationships. Operation-specific parameters are also validated.
3. Models: All enabled models must have a non-empty model ID.
4. Experiment: The experiment configuration must have at least one selected model, no duplicate references,
    and all selected models must be enabled. Each phase must have a positive number of runs and sample pairs.

"""

class ConfigValidationError(ValueError):
    """Raised when an experiment configuration is invalid."""
    pass

def require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigValidationError(message)
    
###############################################################################
#### ALL CONFIG VALIDATION FUNCTIONS ARE BELOW THIS LINE ######################
###############################################################################
    
def validate_features(configs: dict) -> None:
    """Validate the features configuration
    
    Each feature must have
    - a valid type (binary, count, ordinal)
    - a valid extraction method (llm, graph)
    - a non-empty definition
    """
    config = configs["features"]

    features = config["features"]
    valid_types = set(config["feature_types"])
    valid_methods = set(config["extraction_methods"])

    for name, feature in features.items():

        require(
            feature.get("type") in valid_types,
            f"{name}: Invalid feature type."
        )

        require(
            feature.get("extraction") in valid_methods,
            f"{name}: Invalid extraction method."
        )

        require(
            bool(feature.get("definition")),
            f"{name}: Missing feature definition."
        )

        if feature["extraction"] == "graph":
            require(
                "computation" in feature,
                f"{name}: Missing graph computation."
            )

        if feature["type"] == "ordinal":
            require(
                "scoring_rubric" in feature,
                f"{name}: Missing scoring rubric."
            )

            require(
                set(feature["scoring_rubric"]) == {0, 1, 2},
                f"{name}: Expected rubric scores 0, 1, 2."
            )

###############################################################################          
#### VALIDATE THE GRAPH COMPUTATION CONFIGURATION FOR GRAPH-BASED FEATURES ####
# count_nodes: Count the number of nodes in the graph
# edge_exists: Check if a specific edge exists between two nodes
# support_chain_exists: Check if a support chain exists between two nodes
############################################################################### 

SUPPORTED_OPERATIONS = {
    "count_nodes",
    "edge_exists",
    "support_chain_exists",
}

VALID_SOURCES = {"op", "reply"}

def validate_graph_computations(configs: dict) -> None:
    """Validate the graph computation configuration for graph-based features.
    Each graph-based feature must have a valid operation and valid references to components and relationships.
    """
    
    components = set(configs["components"]["components"])
    relationships = set(
        configs["relationships"]["relationships"]
    )

    features = configs["features"]["features"]

    for name, feature in features.items():

        if feature["extraction"] != "graph":
            continue

        computation = feature["computation"]
        operation = computation.get("operation")

        require(
            operation in SUPPORTED_OPERATIONS,
            f"{name}: Unsupported operation {operation!r}."
        )

        # valid component role references
        for field in ("role", "source_role", "target_role"):

            if field in computation:
                require(
                    computation[field] in components,
                    f"{name}: Unknown component role "
                    f"{computation[field]!r}."
                )

        # valid relationship references.
        for relationship in computation.get("relationships", []):

            require(
                relationship in relationships,
                f"{name}: Unknown relationship "
                f"{relationship!r}."
            )

        # valid component sources.
        for field in ("source", "target", "node_source"):

            if field in computation:
                require(
                    computation[field] in VALID_SOURCES,
                    f"{name}: Invalid {field}."
                )
                
############################################################################### 
#### VALIDATE OPERATION-SPECIFIC PARAMETERS FOR GRAPH-BASED FEATURES ##########
############################################################################### 

REQUIRED_OPERATION_FIELDS = {
    "count_nodes": {
        "source",
        "role",
    },
    "edge_exists": {
        "source",
        "target",
        "relationships",
    },
    "support_chain_exists": {
        "node_source",
        "relationships",
        "minimum_edges",
        "simple_path",
    },
}

def validate_operation_parameters(configs: dict) -> None:
    """Validate operation-specific parameters for graph-based features.
    Based on the operation type, check for required fields and validate their values.
    
    Types:
    - count_nodes: Requires 'source' and 'role'.
    - edge_exists: Requires 'source', 'target', and 'relationships'.
    - support_chain_exists: Requires 'node_source', 'relationships', 'minimum_edges', and 'simple_path'.
    """
    for name, feature in configs["features"]["features"].items():

        if feature["extraction"] != "graph":
            continue

        computation = feature["computation"]
        operation = computation["operation"]

        required = REQUIRED_OPERATION_FIELDS[operation]
        missing = required - set(computation)

        require(
            not missing,
            f"{name}: Missing computation fields: {missing}."
        )

        if "relationships" in computation:
            require(
                isinstance(computation["relationships"], list)
                and bool(computation["relationships"]),
                f"{name}: Expected nonempty relationship list."
            )

        if operation == "support_chain_exists":

            minimum = computation["minimum_edges"]

            require(
                type(minimum) is int and minimum >= 2,
                f"{name}: minimum_edges must be >= 2."
            )

            require(
                type(computation["simple_path"]) is bool,
                f"{name}: simple_path must be boolean."
            )
            
############################################################################### 
#### VALIDATE MODELS & EXPERIMENT CONFIGURATIONS ##############################
############################################################################### 

def validate_models(configs: dict) -> None:
    """All enabled models must have a non-empty model ID."""
    models = configs["models"]["models"]
    defaults = configs["models"].get("defaults", {})
    if "provider_only" in defaults:
        providers = defaults["provider_only"]
        require(
            isinstance(providers, list)
            and bool(providers)
            and all(isinstance(slug, str) and slug.strip() for slug in providers),
            "provider_only must contain one or more provider slugs.",
        )

    for name, model in models.items():

        if model.get("enabled", False):
            require(
                isinstance(model.get("model_id"), str)
                and bool(model["model_id"].strip()),
                f"{name}: Enabled model requires a model ID."
            )


def validate_experiment(configs: dict) -> None:
    """A valid experiment configuration must have:
    - At least one model selected for extraction.
    - No duplicate model references.
    - All selected models must be enabled.
    - Each phase must have a positive number of runs per model.
    - Each phase must have a positive number of sample pairs or 'all'.
    """
    experiment = configs["experiment"]
    models = configs["models"]["models"]

    selected_models = experiment["extraction"]["models"]

    require(
        bool(selected_models),
        "No models selected for extraction."
    )

    require(
        len(selected_models) == len(set(selected_models)),
        "Duplicate experiment model references."
    )

    # validate that all selected models are enabled
    for name in selected_models:

        require(
            name in models,
            f"Unknown experiment model: {name}."
        )

        require(
            models[name].get("enabled", False),
            f"Experiment model is disabled: {name}."
        )

    # validate that each phase has a positive number of runs and sample pairs
    for name, phase in experiment["phases"].items():

        runs = phase["runs_per_model"]
        samples = phase["sample_pairs"]

        if isinstance(runs, dict):
            require(set(runs) == set(selected_models), f"{name}: Specify runs for every selected model.")
            counts = runs.values()
        else:
            counts = (runs,)
        require(all(type(count) is int and count > 0 for count in counts),
                f"{name}: Invalid number of runs.")

        require(
            samples == "all"
            or (type(samples) is int and samples > 0),
            f"{name}: Invalid sample size."
        )
        
def validate_configs(configs: dict) -> None:
    """Validate all experiment configurations."""
    
    validate_features(configs)
    validate_graph_computations(configs)
    validate_operation_parameters(configs)
    validate_models(configs)
    validate_experiment(configs)
