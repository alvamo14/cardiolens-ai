"""Carga de configuración YAML."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")

Config = dict[str, Any]


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Lee el fichero YAML de configuración."""
    with open(path, encoding="utf-8") as f:
        cfg: Config = yaml.safe_load(f)
    return cfg


def parse_config_arg(description: str) -> Config:
    """Parser común a todos los entrypoints: `--config path.yaml`."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    return load_config(args.config)
