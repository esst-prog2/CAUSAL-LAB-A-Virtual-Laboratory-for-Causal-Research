"""Causal Lab installs and imports as one package, causal_lab (user: "fais le paquet", 2026-12-31).

The modules import each other as causal_lab.estimators, causal_lab.utils and
so on. A top-level `import utils` would still work when the app runs, because
Streamlit puts causal_lab/ on the path, but it would load a second copy of the
module and fail once the package is installed; these tests forbid it.
"""
import re
import subprocess
import sys
import tomllib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import causal_lab
from causal_lab.utils import reproducibility

PKG = Path(__file__).resolve().parent.parent
REPO = PKG.parent
SUBPACKAGES = sorted(p.name for p in PKG.iterdir() if (p / "__init__.py").is_file())
TOP_LEVEL = re.compile(rf"^[ \t]*(?:from|import)[ \t]+({'|'.join(SUBPACKAGES + ['tests'])})(?=[ \t.,\r\n])", re.M)  # a module, not a path like utils/x.py
PYPROJECT = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def test_subpackages_are_the_expected_ones():
    assert SUBPACKAGES == ["causal_engine", "code_generator", "data_connectors", "estimators", "report_engine",
                           "robustness_engine", "simulation_engine", "theory_engine", "ui", "utils"]


def test_no_module_imports_a_subpackage_by_its_top_level_name():
    files = [p for p in list(PKG.rglob("*.py")) + list((REPO / "spike").rglob("*.py")) if "__pycache__" not in p.parts]
    bad = [f"{p.relative_to(REPO)}:{t[:m.start()].count(chr(10)) + 1}"
           for p in files for t in [p.read_text(encoding="utf-8")] for m in TOP_LEVEL.finditer(t)]
    assert not bad, bad


def test_one_version_everywhere():
    assert causal_lab.__version__ == reproducibility.APP_VERSION == PYPROJECT["project"]["version"]


def test_dependencies_repeat_requirements_txt():
    reqs = [line.strip() for line in (PKG / "requirements.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    project = PYPROJECT["project"]
    assert project["dependencies"] == [r for r in reqs if not r.startswith("streamlit")]
    assert project["optional-dependencies"]["app"] == [r for r in reqs if r.startswith("streamlit")]
    assert project["license"] == {"text": "MIT"}


def test_package_data_covers_every_file_the_code_reads():
    globs = PYPROJECT["tool"]["setuptools"]["package-data"]["causal_lab"]
    covered = {p for g in globs for p in PKG.glob(g)}
    needed = {p for d in ("locales", "data") for p in (PKG / d).rglob("*") if p.is_file()}
    assert needed <= covered, sorted(str(p.relative_to(PKG)) for p in needed - covered)


def test_the_library_imports_without_streamlit():
    # Everything but the interface (ui, utils.deployment) works with the
    # dependencies of a plain `pip install`, which leave Streamlit out.
    code = (
        "import importlib, pkgutil, sys\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "class Block:\n"
        "    def find_spec(self, name, *a):\n"
        "        if name.split('.')[0] == 'streamlit': raise ImportError('streamlit')\n"
        "sys.meta_path.insert(0, Block())\n"
        "import causal_lab\n"
        "for pkg in [p for p in " + repr(SUBPACKAGES) + " if p != 'ui']:\n"
        "    p = importlib.import_module('causal_lab.' + pkg)\n"
        "    for m in pkgutil.iter_modules(p.__path__):\n"
        "        if (pkg, m.name) != ('utils', 'deployment'):\n"
        "            importlib.import_module(f'causal_lab.{pkg}.{m.name}')\n"
        "assert 'streamlit' not in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
