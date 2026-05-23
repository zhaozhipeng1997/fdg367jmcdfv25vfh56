"""Config utilities: load YAML config with environment variable expansion."""

import os
import re
import yaml


def _expand_env(value):
    """Recursively expand ${VAR} patterns in strings within a nested structure."""
    if isinstance(value, str):
        # Expand ${VAR} patterns using os.path.expandvars
        return os.path.expandvars(value)
    elif isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def load_config(config_path):
    """Load a YAML config file, expanding environment variables in all values.

    Usage:
        config = load_config("utils/generation_config.yaml")
        model_path = config["paths"]["model_paths"]["llava_7b"]
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return _expand_env(config)
