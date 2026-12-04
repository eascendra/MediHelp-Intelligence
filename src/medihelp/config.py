"""Central YAML configuration loading (with ``extends`` inheritance and dotted overrides)."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "demo.yaml"

DATA_SUBDIRS = ("raw", "observed", "ground_truth", "consolidated", "longitudinal", "metadata")


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into ``base`` (dicts merge, everything else replaces)."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load a YAML config, resolving ``extends`` chains relative to the file location."""
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.is_absolute() and not path.exists():
        candidate = CONFIG_DIR / path
        if candidate.exists():
            path = candidate
    raw = _read_yaml(path)
    parent = raw.pop("extends", None)
    if parent:
        parent_path = (path.parent / parent).resolve()
        cfg = deep_merge(load_config(parent_path), raw)
    else:
        cfg = raw
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    cfg.setdefault("_meta", {})["config_path"] = str(path)
    return cfg


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Apply ``{"scale.n_patients": 100, ...}`` style overrides (or nested dicts)."""
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        if isinstance(value, dict) and "." not in key:
            cfg[key] = deep_merge(cfg.get(key, {}), value)
            continue
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return cfg


def config_hash(cfg: dict) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    payload = json.dumps(clean, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def resolve_output_dir(cfg: dict) -> Path:
    out = Path(cfg["project"]["output_dir"])
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    return out


def data_paths(output_dir: str | Path) -> dict[str, Path]:
    root = Path(output_dir)
    return {name: root / name for name in DATA_SUBDIRS} | {"root": root}


def parse_value(text: str) -> Any:
    """Parse CLI override values using YAML semantics (numbers, bools, lists)."""
    return yaml.safe_load(text)
