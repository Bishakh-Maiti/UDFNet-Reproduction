"""YAML config loading with ``base:`` inheritance, local dataset paths and ``--set a.b.c=value`` overrides.

Resolution order (later wins):
  1. the config file, merged on top of its ``base:`` file (if any);
  2. machine-specific dataset file locations from the git-ignored ``configs/local_paths.yaml``
     (or the file named by the ``UDFNET_LOCAL_PATHS`` environment variable), section ``<dataset.name>``;
  3. ``--set dotted.key=value`` command-line overrides.

Tracked configs contain every non-machine-specific setting (MAT-file variable keys, LiDAR channel, cache paths) and
leave file-system locations as ``null``. See ``configs/local_paths.example.yaml``.
"""
import copy
import os

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LOCAL_PATHS = os.path.join(REPO_ROOT, "configs", "local_paths.yaml")


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("base"))
        cfg = _deep_merge(_load_raw(base_path), cfg)
    return cfg


def local_paths_file():
    return os.environ.get("UDFNET_LOCAL_PATHS", DEFAULT_LOCAL_PATHS)


def apply_local_paths(cfg, local_file=None):
    """Fill ``dataset.paths`` from the local paths file. Only keys already declared in the tracked config are
    accepted (catches typos). Returns the path of the file used, or None if it does not exist."""
    local_file = local_file or local_paths_file()
    if not os.path.isfile(local_file):
        return None
    with open(local_file, "r", encoding="utf-8") as f:
        local = yaml.safe_load(f) or {}
    ds = cfg.get("dataset", {})
    section = local.get(ds.get("name"), {}) or {}
    declared = ds.setdefault("paths", {})
    unknown = sorted(set(section) - set(declared))
    if unknown:
        raise KeyError(f"{local_file}: unknown path keys for dataset {ds.get('name')!r}: {unknown}")
    declared.update(section)
    return local_file


def missing_paths(cfg):
    """Dataset path entries that are still unset (``null``) after loading."""
    return sorted(k for k, v in cfg.get("dataset", {}).get("paths", {}).items() if v is None)


def load_config(path, overrides=None, local_file=None):
    """Load a config (see module docstring for the resolution order).

    ``overrides`` is a list of ``"dotted.key=value"`` strings; values are parsed as YAML scalars/lists.
    Missing local paths are not an error here (e.g. parameter verification needs no data); data loaders call
    ``missing_paths`` and fail with a clear message.
    """
    path = os.path.abspath(path)
    cfg = _load_raw(path)
    used = apply_local_paths(cfg, local_file)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    cfg["_config_path"] = path
    cfg["_local_paths_file"] = used
    return cfg


def resolve_repo_path(p):
    """Resolve a path relative to the repository root (absolute paths are returned unchanged)."""
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)
