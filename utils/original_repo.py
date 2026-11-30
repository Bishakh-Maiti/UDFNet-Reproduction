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


def extract_definitions(relpath, names, namespace):
    """Like ``extract_functions`` but also accepts top-level ``class`` definitions (e.g. ``main.CustomDataset``).
    Only the named ``def``/``class`` statements are compiled; nothing else in the file runs."""
    import ast
    path = os.path.join(original_repo_path(), relpath)
    with open(path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    wanted = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    missing = set(names) - {n.name for n in wanted}
    if missing:
        raise KeyError(f"definitions not found in {relpath}: {sorted(missing)}")
    exec(compile(ast.Module(body=wanted, type_ignores=[]), path, "exec"), namespace)
    return {n: namespace[n] for n in names}


def extract_function_occurrence(relpath, name, occurrence, namespace):
    """Compile the ``occurrence``-th (0-based) top-level ``def name`` of an original file into ``namespace`` and
    return it. Needed for ``data_loader.py``, which defines ``splitTrainTestSet`` twice (lines 49 and 236); the
    module binds the second, so the first (per-class counts) can only be obtained this way. Nothing else runs."""
    import ast
    path = os.path.join(original_repo_path(), relpath)
    with open(path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=path)
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if occurrence >= len(defs):
        raise KeyError(f"{relpath}: only {len(defs)} definition(s) of {name!r}")
    exec(compile(ast.Module(body=[defs[occurrence]], type_ignores=[]), path, "exec"), namespace)
    fn = namespace[name]
    fn.__original_lineno__ = defs[occurrence].lineno
    return fn


def original_classifiernet():
    return load_original_module(os.path.join("models", "ClassifierNet.py"), "udfnet_original_classifiernet")


def original_crl_utils():
    return load_original_module(os.path.join("utils", "crl_utils.py"), "udfnet_original_crl_utils")
