"""Shared utility helpers: config loading and logging setup."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_project_root() -> Path:
    """Return the absolute path to the project root."""
    return PROJECT_ROOT


def resolve_path(relative_path: str) -> Path:
    """Resolve a path relative to the project root into an absolute path."""
    return PROJECT_ROOT / relative_path


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load the project YAML config file."""
    path = resolve_path(config_path)
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_logger(name: str) -> logging.Logger:
    """Return a configured module-level logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    return logger
