"""YAML config loading with dotted-key CLI overrides (e.g. tracker.name=strongsort)."""
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """Load the default config, merge a user config on top, then apply `key.sub=value` overrides."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    if path:
        cfg = _merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        node = cfg
        *parents, leaf = dotted.split(".")
        for key in parents:
            if not isinstance(node.get(key), dict):
                raise KeyError(f"Unknown config section {key!r} in {dotted!r}")
            node = node[key]
        node[leaf] = yaml.safe_load(raw)
    return cfg
