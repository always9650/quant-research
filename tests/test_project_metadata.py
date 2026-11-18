"""pyproject.toml must describe what the platform actually needs.

1. `[project].version` equals `PLATFORM_VERSION` (one version number, bumped together).
2. Every third-party package imported anywhere under `modules/`, `tests/` or `main.py`
   (including function-level lazy imports) is declared in `[project].dependencies`
   or the `dev` dependency group. Packages that arrive only as transitive dependencies
   are not enough: an upstream release can drop them without notice.

Import names are mapped to distribution names with the installed environment
(`importlib.metadata.packages_distributions()`), so run after `uv sync`.
"""
import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # tests/ 位於 repo 根下一層
SCANNED = ("modules", "tests", "main.py")
# Local top-level names that are not distributions: repo packages and helper modules
# imported from inside tests/.
LOCAL_DIRS = (REPO_ROOT, REPO_ROOT / "tests")


def _pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _normalize(dist: str) -> str:
    return re.sub(r"[-_.]+", "-", dist).lower()


def _requirement_name(req: str) -> str:
    return _normalize(re.split(r"[\s<>=!~;\[]", req.strip(), maxsplit=1)[0])


def _declared() -> set[str]:
    data = _pyproject()
    reqs = list(data["project"]["dependencies"]) + list(data["dependency-groups"]["dev"])
    return {_requirement_name(r) for r in reqs}


def _local_names() -> set[str]:
    names: set[str] = set()
    for d in LOCAL_DIRS:
        names |= {p.name for p in d.iterdir() if p.is_dir()}
        names |= {p.stem for p in d.glob("*.py")}
    return names


def _python_files() -> list[Path]:
    files: list[Path] = []
    for entry in SCANNED:
        path = REPO_ROOT / entry
        files.extend(sorted(path.rglob("*.py")) if path.is_dir() else [path])
    return files


def _imported_top_levels(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def third_party_imports() -> dict[str, set[str]]:
    """{top-level import name: {relative file paths}} for non-stdlib, non-local imports."""
    skip = set(sys.stdlib_module_names) | _local_names()
    found: dict[str, set[str]] = {}
    for path in _python_files():
        for name in _imported_top_levels(path) - skip:
            found.setdefault(name, set()).add(str(path.relative_to(REPO_ROOT)))
    return found


def test_project_version_matches_platform_version():
    platform_version = (REPO_ROOT / "PLATFORM_VERSION").read_text(encoding="utf-8").strip()
    assert _pyproject()["project"]["version"] == platform_version


def test_third_party_imports_are_declared():
    dist_map = packages_distributions()
    declared = _declared()
    problems = []
    for name, files in sorted(third_party_imports().items()):
        dists = {_normalize(d) for d in dist_map.get(name, [])}
        if not dists:
            problems.append(f"{name}: not installed (run `uv sync`), used in {sorted(files)}")
        elif not dists & declared:
            problems.append(f"{name} ({', '.join(sorted(dists))}): undeclared, used in {sorted(files)}")
    assert not problems, "\n".join(problems)


def test_scanner_sees_lazy_imports():
    # pyarrow is imported inside functions only; the scan must still report it.
    assert "pyarrow" in third_party_imports()
