"""Load config/config.yaml (and optionally other YAML files) into attribute-style objects."""
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent


class Config(dict):
    """dict that also allows attribute access: cfg.model.num_classes"""

    def __getattr__(self, name):
        try:
            value = self[name]
        except KeyError as e:
            raise AttributeError(name) from e
        return Config(value) if isinstance(value, dict) else value

    __setattr__ = dict.__setitem__


def load_config(path=None) -> Config:
    path = Path(path) if path else CONFIG_DIR / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return Config(yaml.safe_load(f) or {})
