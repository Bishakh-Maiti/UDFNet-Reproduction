"""Read-only access to the original UDFNet repository, used ONLY for equivalence testing.

The original repository is never modified: modules are imported from their file paths with bytecode writing
disabled, so no ``__pycache__`` directory is created inside it. Only ``models/ClassifierNet.py`` and
``utils/crl_utils.py`` are imported -- both import nothing but torch/numpy (no argparse side effects).
"""
import importlib.util
import os
import sys

from .config import REPO_ROOT

DEFAULT_ORIGINAL = os.path.normpath(os.path.join(REPO_ROOT, "..", "UDFNet-Original"))


def original_repo_path():
    return os.environ.get("UDFNET_ORIGINAL_REPO", DEFAULT_ORIGINAL)


def available():
    root = original_repo_path()
    return os.path.isfile(os.path.join(root, "models", "ClassifierNet.py"))


def load_original_module(relpath, name):
    """Import ``<original>/<relpath>`` under module name ``name`` without writing bytecode."""
    path = os.path.join(original_repo_path(), relpath)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
    return mod


def extract_functions(relpath, names, namespace):
    """Compile ONLY the named top-level ``def`` statements of an original file into ``namespace``.

    Used for ``main.py``, which cannot be imported because ``args_parser.args_parser()`` parses ``sys.argv`` at
    import time. Nothing else in the file is executed. Returns the dict of extracted functions.
    """
    import ast
    path = os.path.join(original_repo_path(), relpath)
    with open(path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = set(names) - {n.name for n in wanted}
    if missing:
        raise KeyError(f"functions not found in {relpath}: {sorted(missing)}")
    module = ast.Module(body=wanted, type_ignores=[])
    exec(compile(module, path, "exec"), namespace)
    return {n: namespace[n] for n in names}


def original_classifiernet():
    return load_original_module(os.path.join("models", "ClassifierNet.py"), "udfnet_original_classifiernet")


def original_crl_utils():
    return load_original_module(os.path.join("utils", "crl_utils.py"), "udfnet_original_crl_utils")
