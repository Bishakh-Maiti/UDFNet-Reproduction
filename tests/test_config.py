"""Config loading: tracked configs are machine-independent; local paths and --set overrides merge correctly."""
import glob
import os

import pytest
import yaml

from utils.config import load_config, missing_paths, REPO_ROOT

TRACKED = ["trento", "augsburg", "berlin"]
FILE_KEYS = {"trento": ["hsi", "radar", "labels", "mft_dir"],
             "augsburg": ["hsi", "radar", "train_labels", "test_labels"],
             "berlin": ["hsi", "radar", "train_labels", "test_labels"]}


def _cfg_path(name):
    return os.path.join(REPO_ROOT, "configs", f"{name}.yaml")


def test_tracked_configs_have_no_absolute_paths():
    for f in glob.glob(os.path.join(REPO_ROOT, "configs", "*.yaml")):
        if os.path.basename(f) == "local_paths.yaml":
            continue                                   # the git-ignored local file
        text = open(f, encoding="utf-8").read()
        assert "C:/" not in text and "C:\\" not in text and "/Users/" not in text, f


@pytest.mark.parametrize("name", TRACKED)
def test_tracked_file_paths_are_null_without_local_file(name, tmp_path):
    cfg = load_config(_cfg_path(name), local_file=str(tmp_path / "does_not_exist.yaml"))
    assert missing_paths(cfg) == sorted(FILE_KEYS[name])
    assert cfg["_local_paths_file"] is None


@pytest.mark.parametrize("name", TRACKED)
def test_local_paths_fill_only_file_locations(name, tmp_path):
    local = tmp_path / "local.yaml"
    local.write_text(yaml.safe_dump({name: {k: f"/data/{k}" for k in FILE_KEYS[name]}}))
    base = load_config(_cfg_path(name), local_file=str(tmp_path / "none.yaml"))
    cfg = load_config(_cfg_path(name), local_file=str(local))
    assert missing_paths(cfg) == []
    for k in FILE_KEYS[name]:
        assert cfg["dataset"]["paths"][k] == f"/data/{k}"
    # everything except the file locations is unchanged
    strip = lambda c: {k: v for k, v in c.items() if not k.startswith("_")}  # noqa: E731
    base_s, cfg_s = strip(base), strip(cfg)
    for k in FILE_KEYS[name]:
        base_s["dataset"]["paths"][k] = cfg_s["dataset"]["paths"][k]
    assert base_s == cfg_s


def test_unknown_local_key_rejected(tmp_path):
    local = tmp_path / "local.yaml"
    local.write_text(yaml.safe_dump({"trento": {"hsii": "/typo.mat"}}))
    with pytest.raises(KeyError):
        load_config(_cfg_path("trento"), local_file=str(local))


def test_cli_override_wins_over_local(tmp_path):
    local = tmp_path / "local.yaml"
    local.write_text(yaml.safe_dump({"augsburg": {"hsi": "/local.mat"}}))
    cfg = load_config(_cfg_path("augsburg"), overrides=["dataset.paths.hsi=/cli.mat", "train.max_epochs=1"],
                      local_file=str(local))
    assert cfg["dataset"]["paths"]["hsi"] == "/cli.mat"
    assert cfg["train"]["max_epochs"] == 1


def test_repo_protocol_inherits_trento(tmp_path):
    cfg = load_config(os.path.join(REPO_ROOT, "configs", "trento_repo_protocol.yaml"),
                      local_file=str(tmp_path / "none.yaml"))
    assert cfg["experiment"]["protocol"] == "released_code_intended"
    assert cfg["dataset"]["name"] == "trento" and cfg["dataset"]["hsi_bands"] == 63


def test_example_file_covers_every_declared_file_key():
    ex = yaml.safe_load(open(os.path.join(REPO_ROOT, "configs", "local_paths.example.yaml"), encoding="utf-8"))
    for name in TRACKED:
        assert sorted(ex[name]) == sorted(FILE_KEYS[name])
