"""Repository-wide architecture, specification, and ADR contract tests.

Enforces:
1. ``pyproject.toml`` dependencies and optional extras match ``SPEC.md`` and ADR 0002
   (with explicit, tight temporary baseline exceptions tracked in ``TODO.md``).
2. All tracked markdown files (including ``docs/adr/``, ``GLOSSARY.md``, ``TODO.md``,
   ``reference/``, and ``.agents/rules/vibewhl-dev.md``) have zero broken relative links,
   consistent internal FX stage counts, and complete ``SPEC.md`` module inventory coverage.
3. Non-vendor import graph stays within the ratcheted baseline for import cycles and
   upward imports from ``vibewhl.core``.
4. Every non-vendor module in ``src/vibewhl/`` that imports ``librosa`` or ``numba``
   (discovered via AST) satisfies ADR 0005 (``dawdreamer`` loaded before ``librosa``/``numba``)
   in a clean Python subprocess.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
PACKAGE_ROOT = SRC_ROOT / "vibewhl"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
SPEC_PATH = REPO_ROOT / "SPEC.md"
README_PATH = REPO_ROOT / "README.md"
TODO_PATH = REPO_ROOT / "TODO.md"
ADR_0002_PATH = REPO_ROOT / "docs" / "adr" / "0002-vendored-meltysynth-over-pypi-sf2.md"

# Temporary baseline exceptions tracked in TODO.md ("Architecture Ratchet Follow-Ups").
# Do NOT add new entries here; remove entries as contradictions are resolved.
_ADR0002_ALLOWED_CORE_DEP_EXCEPTIONS = frozenset({"pyfluidsynth"})
_SPEC_ALLOWED_MISSING_EXTRA_EXCEPTIONS = frozenset({"fast-sf2"})

# Ratcheted baseline of existing cycle-participating non-vendor modules (3 cycles, 33 modules).
_BASELINED_CYCLE_MODULES = frozenset(
    {
        "vibewhl",
        "vibewhl.core.buffer",
        "vibewhl.core.catalog",
        "vibewhl.core.dawproject",
        "vibewhl.core.export",
        "vibewhl.core.presets",
        "vibewhl.core.registry",
        "vibewhl.core.session",
        "vibewhl.core.workflow",
        "vibewhl.fx",
        "vibewhl.fx.chain",
        "vibewhl.fx.console",
        "vibewhl.fx.dynamics",
        "vibewhl.fx.effects",
        "vibewhl.fx.master",
        "vibewhl.fx.racks",
        "vibewhl.fx.reverb",
        "vibewhl.fx.routing",
        "vibewhl.fx.saturation",
        "vibewhl.fx.studio_chains",
        "vibewhl.instruments.drum_kit",
        "vibewhl.instruments.drumsynth",
        "vibewhl.instruments.faust_sfx",
        "vibewhl.instruments.faust_synths",
        "vibewhl.instruments.foley",
        "vibewhl.instruments.genres",
        "vibewhl.instruments.granular",
        "vibewhl.instruments.parameterized_synths",
        "vibewhl.instruments.sample_library",
        "vibewhl.instruments.sampler",
        "vibewhl.instruments.sfz",
        "vibewhl.instruments.soundfont",
        "vibewhl.instruments.studio",
        "vibewhl.instruments.wavetable",
    }
)
_MAX_BASELINED_CYCLES = 3

_EXPECTED_LIBROSA_NUMBA_IMPORTERS: dict[str, frozenset[str]] = {
    "vibewhl.core.dither": frozenset({"numba"}),
    "vibewhl.core.reverse_engineer": frozenset({"librosa"}),
    "vibewhl.fx.effects": frozenset({"numba"}),
    "vibewhl.fx.vocal_dsp": frozenset({"librosa"}),
    "vibewhl.instruments.sampler": frozenset({"librosa"}),
}

_EXCLUDED_WALK_DIRS = frozenset(
    {".git", ".venv", "__pycache__", "dist", "outputs", "research", "soundbanks"}
)


def _pkg_name(spec: str) -> str:
    """Normalize a PEP 508 requirement string to its lowercase distribution name."""
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", spec)
    assert match is not None, f"Could not parse package name from {spec!r}"
    return match.group(1).lower().replace("_", "-")


def _tracked_markdown_files() -> list[Path]:
    """Return all tracked markdown files in the repository."""
    proc = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return sorted(REPO_ROOT / line for line in proc.stdout.splitlines() if line.strip())

    # Fallback for source archives without .git metadata.
    found: list[Path] = []
    for path in REPO_ROOT.rglob("*.md"):
        if any(part in _EXCLUDED_WALK_DIRS for part in path.relative_to(REPO_ROOT).parts):
            continue
        found.append(path)
    return sorted(found)


def _non_vendor_python_files() -> list[Path]:
    """Return all non-vendor Python files under src/vibewhl/."""
    return sorted(
        path for path in PACKAGE_ROOT.rglob("*.py") if "_vendor" not in path.parts
    )


def _path_to_module(path: Path) -> str:
    """Convert a file path under src/ to its dotted Python module name."""
    rel = path.relative_to(SRC_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _discover_librosa_and_numba_importers() -> dict[str, frozenset[str]]:
    """Discover every non-vendor vibewhl module that imports librosa or numba via AST."""
    discovered: dict[str, set[str]] = defaultdict(set)
    for path in _non_vendor_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        mod_name = _path_to_module(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in ("librosa", "numba"):
                        discovered[mod_name].add(top)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in ("librosa", "numba"):
                    discovered[mod_name].add(top)
    return {k: frozenset(v) for k, v in sorted(discovered.items())}


def _build_ast_import_graph() -> dict[str, set[str]]:
    """Build direct intra-package import adjacency map for all non-vendor modules."""
    py_files = _non_vendor_python_files()
    mod_to_path = {_path_to_module(p): p for p in py_files}
    known_mods = set(mod_to_path)
    edges: dict[str, set[str]] = {m: set() for m in known_mods}

    for mod, path in mod_to_path.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        pkg_parts = mod.split(".") if path.name == "__init__.py" else mod.split(".")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in known_mods and alias.name != mod:
                        edges[mod].add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = pkg_parts[: len(pkg_parts) - node.level + 1]
                    target = ".".join(base + ([node.module] if node.module else []))
                else:
                    target = node.module or ""
                if target in known_mods and target != mod:
                    edges[mod].add(target)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    candidate = f"{target}.{alias.name}" if target else alias.name
                    if candidate in known_mods and candidate != mod:
                        edges[mod].add(candidate)
    return edges


def _tarjan_cycles(edges: dict[str, set[str]]) -> list[list[str]]:
    """Return all strongly connected components of size > 1."""
    state = {"index": 0}
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(node: str) -> None:
        indices[node] = lowlink[node] = state["index"]
        state["index"] += 1
        stack.append(node)
        on_stack.add(node)
        for neighbor in sorted(edges.get(node, ())):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])
        if lowlink[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1:
                sccs.append(sorted(component))

    for mod in sorted(edges):
        if mod not in indices:
            strongconnect(mod)
    return sorted(sccs)


def _strip_code_spans(markdown: str) -> str:
    """Remove fenced code blocks and inline code spans before scanning links."""
    without_fences = re.sub(r"```.*?```", "", markdown, flags=re.DOTALL)
    return re.sub(r"`[^`\n]+`", "", without_fences)


def test_pyproject_spec_and_adr0002_dependency_contract() -> None:
    """pyproject.toml dependencies and optional extras match SPEC.md and ADR 0002."""
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    spec_text = SPEC_PATH.read_text(encoding="utf-8")
    adr0002_text = ADR_0002_PATH.read_text(encoding="utf-8")
    todo_text = TODO_PATH.read_text(encoding="utf-8")

    proj_core_deps = {_pkg_name(dep) for dep in pyproject["project"]["dependencies"]}
    proj_dev_deps = {_pkg_name(dep) for dep in pyproject["dependency-groups"]["dev"]}
    proj_extras = {
        extra.lower(): {_pkg_name(dep) for dep in deps}
        for extra, deps in pyproject["project"].get("optional-dependencies", {}).items()
    }

    # Parse SPEC.md Section 2 dependency lines
    core_match = re.search(r"^- Core runtime:\s*(.+)$", spec_text, flags=re.MULTILINE)
    assert core_match is not None, "SPEC.md is missing '- Core runtime:' dependency list"
    spec_core_deps = {_pkg_name(tok) for tok in re.findall(r"`([^`]+)`", core_match.group(1))}

    dev_match = re.search(r"^- Dev group:\s*(.+)$", spec_text, flags=re.MULTILINE)
    assert dev_match is not None, "SPEC.md is missing '- Dev group:' dependency list"
    spec_dev_deps = {_pkg_name(tok) for tok in re.findall(r"`([^`]+)`", dev_match.group(1))}

    extras_section = re.search(
        r"^- Optional extras:\n((?:  - .+\n)+)",
        spec_text,
        flags=re.MULTILINE,
    )
    assert extras_section is not None, "SPEC.md is missing '- Optional extras:' list"
    spec_extras: dict[str, set[str]] = {}
    for line in extras_section.group(1).splitlines():
        extra_match = re.match(r"^\s*-\s*`([^`]+)`:\s*(.+)$", line)
        assert extra_match is not None, f"Could not parse SPEC.md optional extra line: {line!r}"
        spec_extras[extra_match.group(1).lower()] = {
            _pkg_name(tok) for tok in re.findall(r"`([^`]+)`", extra_match.group(2))
        }

    assert proj_core_deps == spec_core_deps, (
        "Core runtime dependencies in pyproject.toml and SPEC.md differ: "
        f"only_in_pyproject={sorted(proj_core_deps - spec_core_deps)}, "
        f"only_in_spec={sorted(spec_core_deps - proj_core_deps)}"
    )
    assert proj_dev_deps == spec_dev_deps, (
        "Dev dependencies in pyproject.toml and SPEC.md differ: "
        f"only_in_pyproject={sorted(proj_dev_deps - spec_dev_deps)}, "
        f"only_in_spec={sorted(spec_dev_deps - proj_dev_deps)}"
    )

    # Check optional extras alignment (allowing only tracked temporary exceptions)
    missing_extras = set(spec_extras) - set(proj_extras)
    unexpected_missing_extras = missing_extras - _SPEC_ALLOWED_MISSING_EXTRA_EXCEPTIONS
    assert not unexpected_missing_extras, (
        f"SPEC.md documents optional extras missing from pyproject.toml: {sorted(unexpected_missing_extras)}"
    )
    for extra_name in set(spec_extras) & set(proj_extras):
        assert proj_extras[extra_name] == spec_extras[extra_name], (
            f"Optional extra {extra_name!r} differs between pyproject.toml and SPEC.md"
        )

    # ADR 0002 rejected packages must never appear in core dependencies (except tracked baseline)
    assert "pyfluidsynth" in adr0002_text
    assert "fast-sf2" in adr0002_text
    adr0002_rejected = {"meltysynth", "tinysoundfont", "pyaudio", "pyfluidsynth"}
    unexpected_adr0002_deps = (proj_core_deps & adr0002_rejected) - _ADR0002_ALLOWED_CORE_DEP_EXCEPTIONS
    assert not unexpected_adr0002_deps, (
        f"pyproject.toml core dependencies violate ADR 0002: {sorted(unexpected_adr0002_deps)}"
    )

    # Ensure active temporary baseline exceptions remain tracked in TODO.md
    if (proj_core_deps & _ADR0002_ALLOWED_CORE_DEP_EXCEPTIONS) or (
        missing_extras & _SPEC_ALLOWED_MISSING_EXTRA_EXCEPTIONS
    ):
        assert "ADR 0002" in todo_text and "pyfluidsynth" in todo_text and "fast-sf2" in todo_text, (
            "Active temporary ADR 0002 dependency exceptions must remain tracked in TODO.md"
        )


def test_all_tracked_markdown_relative_links_exist() -> None:
    """Every relative markdown link across all tracked *.md files resolves to an existing path."""
    md_files = _tracked_markdown_files()
    rel_paths = {p.relative_to(REPO_ROOT).as_posix() for p in md_files}

    required_docs = {
        "README.md",
        "AGENTS.md",
        "SPEC.md",
        "GLOSSARY.md",
        "TODO.md",
        "reference/README.md",
        ".agents/rules/vibewhl-dev.md",
        ".agents/skills/vibe-producer/SKILL.md",
        "docs/adr/0002-vendored-meltysynth-over-pypi-sf2.md",
        "docs/adr/0005-dawdreamer-llvm-import-order.md",
    }
    missing_docs = required_docs - rel_paths
    assert not missing_docs, f"Expected tracked markdown documents missing: {sorted(missing_docs)}"
    assert len(md_files) >= 18, f"Expected at least 18 tracked markdown files, found {len(md_files)}"

    link_re = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")
    broken: list[str] = []
    for md_path in md_files:
        cleaned = _strip_code_spans(md_path.read_text(encoding="utf-8"))
        for match in link_re.finditer(cleaned):
            raw_target = match.group(1).strip().split()[0]
            if raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_path = raw_target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = (md_path.parent / target_path).resolve()
            if not resolved.exists():
                broken.append(
                    f"{md_path.relative_to(REPO_ROOT).as_posix()}: broken link -> {raw_target}"
                )

    assert not broken, "Broken relative markdown links found:\n" + "\n".join(broken)


def test_markdown_internal_fx_count_consistency() -> None:
    """SPEC.md and README.md report a single consistent FX stage count without contradictions."""
    pattern = re.compile(
        r"(?:(\d+)\s+(?:cataloged\s+|studio\s+)?FX\s+stages|FXChain\s+stages\s+\((\d+)\))"
    )
    counts_by_doc: dict[str, list[int]] = {}
    for doc_path in (SPEC_PATH, README_PATH):
        text = doc_path.read_text(encoding="utf-8")
        found = [int(a or b) for a, b in pattern.findall(text)]
        assert len(found) >= 2, (
            f"Expected at least 2 FX stage count mentions in {doc_path.name}, found {found}"
        )
        assert len(set(found)) == 1, (
            f"Internal FX stage count contradiction in {doc_path.name}: {found}"
        )
        counts_by_doc[doc_path.name] = found

    unique_counts = {vals[0] for vals in counts_by_doc.values()}
    assert len(unique_counts) == 1, (
        f"FX stage count mismatch between SPEC.md and README.md: {counts_by_doc}"
    )


def test_spec_module_inventory_covers_all_non_vendor_modules() -> None:
    """Every non-vendor Python module in src/vibewhl/ is inventoried in SPEC.md."""
    spec_text = SPEC_PATH.read_text(encoding="utf-8")
    layout_match = re.search(
        r"## 3\. Repository Layout.*?```text\n(.*?)```",
        spec_text,
        flags=re.DOTALL,
    )
    assert layout_match is not None, "SPEC.md is missing the Repository Layout ```text block"
    layout_text = layout_match.group(1)

    missing_modules: list[str] = []
    for path in _non_vendor_python_files():
        rel = path.relative_to(PACKAGE_ROOT)
        # Package __init__.py files are represented by their parent directory entries (except root).
        if path.name == "__init__.py" and len(rel.parts) > 1:
            continue
        if path.name not in layout_text:
            missing_modules.append(rel.as_posix())

    assert not missing_modules, (
        "Non-vendor modules missing from SPEC.md Repository Layout:\n"
        + "\n".join(f"  - src/vibewhl/{m}" for m in missing_modules)
    )


def test_import_cycles_and_core_upward_imports_ratchet() -> None:
    """Non-vendor AST import graph does not add new cycle members or new upward core imports."""
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    contracts = pyproject["tool"]["importlinter"]["contracts"]
    layers_contract = next(c for c in contracts if c["type"] == "layers")
    baselined_upward_core = {
        tuple(entry.split(" -> "))
        for entry in layers_contract.get("ignored_imports", [])
    }

    edges = _build_ast_import_graph()

    # 1. Upward imports from vibewhl.core
    new_upward_edges: list[str] = []
    for src, targets in sorted(edges.items()):
        if not (src == "vibewhl.core" or src.startswith("vibewhl.core.")):
            continue
        for dst in sorted(targets):
            is_upward = dst in {
                "vibewhl",
                "vibewhl.cli",
                "vibewhl.fx",
                "vibewhl.instruments",
            } or dst.startswith(("vibewhl.cli.", "vibewhl.fx.", "vibewhl.instruments."))
            if is_upward and (src, dst) not in baselined_upward_core:
                new_upward_edges.append(f"{src} -> {dst}")

    assert not new_upward_edges, (
        "New upward import(s) from vibewhl.core detected (not in pyproject.toml baseline):\n"
        + "\n".join(f"  - {edge}" for edge in new_upward_edges)
    )

    # 2. Import cycles (Tarjan SCCs)
    cycles = _tarjan_cycles(edges)
    cycle_members = {mod for comp in cycles for mod in comp}
    new_cycle_members = sorted(cycle_members - _BASELINED_CYCLE_MODULES)

    assert len(cycles) <= _MAX_BASELINED_CYCLES, (
        f"Import cycle count grew to {len(cycles)} (baseline max: {_MAX_BASELINED_CYCLES}): {cycles}"
    )
    assert not new_cycle_members, (
        "New module(s) entered an import cycle (not in baseline):\n"
        + "\n".join(f"  - {mod}" for mod in new_cycle_members)
    )


def test_ast_discovers_all_librosa_and_numba_importers() -> None:
    """AST discovery finds every non-vendor librosa/numba importer and verifies __init__.py."""
    discovered = _discover_librosa_and_numba_importers()
    for mod, libs in _EXPECTED_LIBROSA_NUMBA_IMPORTERS.items():
        assert mod in discovered, f"Expected librosa/numba importer {mod!r} not found by AST scan"
        assert libs <= discovered[mod], (
            f"Expected {mod!r} to import {sorted(libs)}, found {sorted(discovered[mod])}"
        )

    # Verify vibewhl/__init__.py imports dawdreamer at module top level (ADR 0005).
    init_tree = ast.parse((PACKAGE_ROOT / "__init__.py").read_text(encoding="utf-8"))
    top_level_imports = [
        alias.name
        for node in init_tree.body
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    assert "dawdreamer" in top_level_imports, (
        "ADR 0005 violation: src/vibewhl/__init__.py must import dawdreamer at top level"
    )


_DISCOVERED_IMPORTERS = list(_discover_librosa_and_numba_importers().items())


@pytest.mark.runtime
@pytest.mark.parametrize(
    ("module_name", "imported_libs"),
    _DISCOVERED_IMPORTERS,
    ids=[mod for mod, _ in _DISCOVERED_IMPORTERS],
)
def test_adr0005_dawdreamer_loaded_before_librosa_or_numba(
    module_name: str,
    imported_libs: frozenset[str],
) -> None:
    """ADR 0005: dawdreamer is loaded before librosa or numba for every discovered importer."""
    libs_tuple = tuple(sorted(imported_libs))
    code = (
        "import importlib\n"
        "import importlib.abc\n"
        "import sys\n"
        "events = []\n"
        "class OrderTracker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        top = fullname.split('.')[0]\n"
        "        if top in ('dawdreamer', 'librosa', 'numba'):\n"
        "            events.append((fullname, 'dawdreamer' in sys.modules))\n"
        "        return None\n"
        "sys.meta_path.insert(0, OrderTracker())\n"
        f"importlib.import_module({module_name!r})\n"
        "assert 'dawdreamer' in sys.modules, (\n"
        f"    'dawdreamer was not loaded when importing {module_name}'\n"
        ")\n"
        f"for lib in {libs_tuple!r}:\n"
        "    if lib not in sys.modules:\n"
        "        importlib.import_module(lib)\n"
        "    lib_events = [e for e in events if e[0].split('.')[0] == lib]\n"
        "    assert lib_events, f'Expected {lib!r} import event to be recorded'\n"
        "    assert lib_events[0][1] is True, (\n"
        f"        f'ADR 0005 violation in {module_name}: dawdreamer not loaded before {{lib}}: {{events}}'\n"
        "    )\n"
        "import vibewhl.instruments.faust_synths\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"ADR 0005 subprocess check failed for {module_name}:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
