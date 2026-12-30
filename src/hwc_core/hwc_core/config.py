"""Configuration loading, deep-merge, hashing and validation. No absolute paths."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import jsonschema
import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def load_experiment(exp_path: Path, root: Path) -> dict:
    """Merge included configs, the mode file, then the experiment file itself."""
    exp = load_yaml(exp_path)
    cfg: dict = {}
    for inc in exp.get("include", []):
        cfg = deep_merge(cfg, load_yaml(root / inc))
    mode = exp.get("mode", "synthetic")
    cfg = deep_merge(cfg, load_yaml(root / "configs" / "modes" / f"{mode}.yaml"))
    cfg = deep_merge(cfg, {k: v for k, v in exp.items() if k != "include"})
    return cfg


def load_scenario(name: str, root: Path) -> dict:
    sc = load_yaml(root / "configs" / "scenarios" / f"{name}.yaml")
    schema = json.loads((root / "schemas" / "scenario.schema.json").read_text())
    jsonschema.validate(sc, schema)
    return sc


def load_degradation(name: str, root: Path) -> dict:
    return load_yaml(root / "configs" / "degradation" / f"{name}.yaml")


def require(cfg: dict, dotted: str) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"missing required config key: {dotted}")
        cur = cur[part]
    return cur
