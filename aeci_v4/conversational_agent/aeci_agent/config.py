"""Configuration loader: config/default.yaml, overridden by config/local.yaml and by an explicit dict."""
from __future__ import annotations

import copy
import os
from typing import Any

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Settings(dict):
    """dict with attribute access for sections: cfg.audio['capture_sr'] or cfg['audio']['capture_sr']."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as e:
            raise AttributeError(item) from e

    def path(self, value: str) -> str:
        """Resolve ~ and project-relative paths."""
        value = os.path.expanduser(value)
        return value if os.path.isabs(value) else os.path.join(PROJECT_ROOT, value)


def load_settings(overrides: dict | None = None) -> Settings:
    with open(os.path.join(CONFIG_DIR, "default.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    local = os.path.join(CONFIG_DIR, "local.yaml")
    # tests set AECI_IGNORE_LOCAL_CONFIG=1 so a personal local.yaml (bridge on, drive mode...) cannot change results
    if os.path.exists(local) and os.environ.get("AECI_IGNORE_LOCAL_CONFIG") != "1":
        with open(local, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    return Settings(cfg)
