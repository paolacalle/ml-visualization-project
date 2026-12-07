"""Configuration loader for YAML files.
- loads all required experiment configurations found in the `config` directory
- ensures that all YAML files are valid and contain no duplicate keys
- generates a deterministic hash of the loaded configurations for reproducibility

The configuration files are expected to be in the following format:
1. components.yaml: Defines the components of the argumentative structure.
2. relationships.yaml: Defines the relationships between components.
3. features.yaml: Defines the features to be extracted from the argumentative structure.
4. models.yaml: Defines the models to be used for extraction.
5. experiment.yaml: Defines the experimental setup, including dataset splits and sampling strategies.
"""
import yaml
from pathlib import Path
import hashlib
import json

CONFIG_FILES = (
    "components",
    "relationships",
    "features",
    "models",
    "experiment",
)

class UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects duplicate keys."""
    pass

def construct_mapping(loader, node):
    mapping = {}

    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)

        if key in mapping:
            # if dup, then raise a err
            raise ValueError(
                f"Duplicate YAML key: {key!r} "
                f"at line {key_node.start_mark.line + 1}"
            )

        mapping[key] = loader.construct_object(value_node)

    return mapping

### ENSURES WE RAISE AN ERROR IF THERE ARE DUPLICATE KEYS IN THE YAML FILES ###
UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    construct_mapping,
)

def load_yaml(path: Path) -> dict:
    """Load a YAML configuration file."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.load(
            file,
            Loader=UniqueKeyLoader,
        )

    if not isinstance(config, dict):
        raise ValueError(
            f"Expected a YAML mapping in {path}"
        )

    return config

def load_configs(config_dir: Path) -> dict:
    """Load all required experiment configurations."""

    return {
        name: load_yaml(config_dir / f"{name}.yaml")
        for name in CONFIG_FILES
    }
    
def config_hash(configs: dict) -> str:
    """Generate a deterministic configuration hash."""

    serialized = json.dumps(
        configs,
        sort_keys=True,
        ensure_ascii=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()
    
    
if __name__ == "__main__":

    from config_validator import validate_configs

    config_dir = (
        Path(__file__).resolve().parent.parent
        / "config"
    )

    configs = load_configs(config_dir)

    for name in configs:
        print(f"Successfully loaded: {name}.yaml")

    validate_configs(configs)

    print("Configuration validation passed.")
    print(f"Configuration hash: {config_hash(configs)}")

