"""Shared, cached dataset bundles for real-data tests (skipped when local dataset paths are not configured)."""
import functools
import os

import pytest

from utils.config import load_config, missing_paths, REPO_ROOT


def config_for(name, protocol_config=None):
    return load_config(os.path.join(REPO_ROOT, "configs", (protocol_config or name) + ".yaml"))


def data_available(name):
    cfg = config_for(name)
    if missing_paths(cfg):
        return False
    p = cfg["dataset"]["paths"]
    files = [v for k, v in p.items() if k in ("hsi", "radar", "labels", "train_labels", "test_labels", "mft_dir")]
    return all(os.path.exists(f) for f in files)


def requires_data(*names):
    ok = all(data_available(n) for n in names)
    return pytest.mark.skipif(not ok, reason=f"local dataset paths for {names} not configured")


@functools.lru_cache(maxsize=None)
def bundle_for(name, protocol_config=None):
    from datasets import build_datasets
    return build_datasets(config_for(name, protocol_config), log=lambda *a: None)
