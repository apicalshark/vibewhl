"""Repository-wide architecture, specification, and ADR contract tests.

Enforces:
1. ``pyproject.toml`` dependencies and optional extras match ``SPEC.md`` and ADR 0002 / ADR 0012
   with zero unapproved core dependency violations.
2. All tracked markdown files (including ``docs/adr/``, ``GLOSSARY.md``, ``TODO.md``,
   ``reference/``, and ``.agents/rules/vibewhl-dev.md``) have zero broken relative links
   and consistent internal FX stage counts.
3. Non-vendor import graph maintains zero import cycles and zero upward imports from
   ``vibewhl.core`` or ``vibewhl.theory`` (ADR 0010 5-layer DAG).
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
ADR_0002_PATH = REPO_ROOT / "docs" / "adr" / "0002-vendored-meltysynth-over-pypi-sf2.md"
ADR_0017_PATH = (
    REPO_ROOT / "docs" / "adr" / "0017-streaming-audio-io-and-track-freeze-caching.md"
)
DSP_STACK_REF_PATH = REPO_ROOT / "reference" / "dsp-and-fx-stack.md"

_EXPECTED_LIBROSA_NUMBA_IMPORTERS: dict[str, frozenset[str]] = {
    "vibewhl.core._denormal": frozenset({"numba"}),
    "vibewhl.core.dither": frozenset({"numba"}),
    "vibewhl.core.musical_analysis": frozenset({"librosa"}),
    "vibewhl.core.reverse_engineer": frozenset({"librosa"}),
    "vibewhl.core.stems": frozenset({"librosa"}),
    "vibewhl.core.transcription": frozenset({"librosa"}),
    "vibewhl.core.warp": frozenset({"librosa"}),
}

_LLVM_LAZY_PACKAGES: frozenset[str] = frozenset(
    {"dawdreamer", "numba", "llvmlite", "librosa"}
)

_EXCLUDED_WALK_DIRS = frozenset(
    {".git", ".venv", "__pycache__", "dist", "outputs", "research", "soundbanks"}
)


def _normalize_pep508_spec(spec: str) -> tuple[str, str]:
    """Return ``(normalized_name, normalized_version_specifier)`` from a PEP 508 string."""
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$", spec.strip())
    assert match is not None, f"Could not parse PEP 508 requirement from {spec!r}"
    name = match.group(1).lower().replace("_", "-")
    rest = match.group(2).split(";", 1)[0].strip()
    clauses = sorted(
        re.sub(r"\s+", "", clause) for clause in rest.split(",") if clause.strip()
    )
    return name, ",".join(clauses)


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
        return sorted(
            REPO_ROOT / line for line in proc.stdout.splitlines() if line.strip()
        )

    found: list[Path] = []
    for path in REPO_ROOT.rglob("*.md"):
        if any(
            part in _EXCLUDED_WALK_DIRS for part in path.relative_to(REPO_ROOT).parts
        ):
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


def _is_type_checking_if(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _iter_runtime_nodes(node: ast.AST):
    """Yield AST nodes excluding ``if TYPE_CHECKING:`` branches."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.If) and _is_type_checking_if(child):
            for else_stmt in child.orelse:
                yield else_stmt
                yield from _iter_runtime_nodes(else_stmt)
            continue
        yield child
        yield from _iter_runtime_nodes(child)


_DEPRECATED_DYNAMIC_CORE_SHIMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("vibewhl.core.catalog", "vibewhl.assembly.catalog"),
        ("vibewhl.core.dawproject", "vibewhl.assembly.dawproject"),
        ("vibewhl.core.presets", "vibewhl.assembly.presets"),
        ("vibewhl.core.registry", "vibewhl.assembly.registry"),
        ("vibewhl.core.session", "vibewhl.assembly.session"),
        ("vibewhl.core.workflow", "vibewhl.assembly.workflow"),
    }
)


def _extract_dynamic_target(node: ast.AST) -> str | None:
    """Return literal module name from importlib.import_module / __import__ / sys.modules."""
    if isinstance(node, ast.Call):
        func = node.func
        is_dyn = (
            (isinstance(func, ast.Name) and func.id in ("__import__", "import_module"))
            or (
                isinstance(func, ast.Attribute)
                and func.attr == "import_module"
                and isinstance(func.value, ast.Name)
                and func.value.id == "importlib"
            )
            or (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "modules"
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "sys"
            )
        )
        if is_dyn and node.args:
            arg0 = node.args[0]
            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                return arg0.value
    elif (
        isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Load)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "modules"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "sys"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.slice.value
    return None


def _build_ast_import_graph() -> dict[str, set[str]]:
    """Build direct intra-package runtime import adjacency map (static + dynamic)."""
    py_files = _non_vendor_python_files()
    mod_to_path = {_path_to_module(p): p for p in py_files}
    known_mods = set(mod_to_path)
    edges: dict[str, set[str]] = {m: set() for m in known_mods}

    for mod, path in mod_to_path.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        pkg_parts = (
            mod.split(".") if path.name == "__init__.py" else mod.split(".")[:-1]
        )
        for node in _iter_runtime_nodes(tree):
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
                matched_submodule = False
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    candidate = f"{target}.{alias.name}" if target else alias.name
                    if candidate in known_mods and candidate != mod:
                        edges[mod].add(candidate)
                        matched_submodule = True
                if (
                    not matched_submodule
                    and target in known_mods
                    and target != mod
                    and not (node.level > 0 and not node.module)
                ):
                    edges[mod].add(target)
            else:
                dyn_target = _extract_dynamic_target(node)
                if (
                    dyn_target is not None
                    and dyn_target in known_mods
                    and dyn_target != mod
                    and (mod, dyn_target) not in _DEPRECATED_DYNAMIC_CORE_SHIMS
                ):
                    edges[mod].add(dyn_target)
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
    """pyproject.toml dependencies and optional extras match SPEC.md and ADR 0002 / ADR 0012."""
    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    spec_text = SPEC_PATH.read_text(encoding="utf-8")
    adr0002_text = ADR_0002_PATH.read_text(encoding="utf-8")

    proj_core_specs = dict(
        _normalize_pep508_spec(dep) for dep in pyproject["project"]["dependencies"]
    )
    proj_dev_specs = dict(
        _normalize_pep508_spec(dep) for dep in pyproject["dependency-groups"]["dev"]
    )
    proj_extra_specs = {
        extra.lower(): dict(_normalize_pep508_spec(dep) for dep in deps)
        for extra, deps in pyproject["project"].get("optional-dependencies", {}).items()
    }

    core_match = re.search(
        r"^- Core runtime(?:\s*\(\d+\))?:\s*(.+)$", spec_text, flags=re.MULTILINE
    )
    assert core_match is not None, (
        "SPEC.md is missing '- Core runtime:' dependency list"
    )
    spec_core_specs = dict(
        _normalize_pep508_spec(tok)
        for tok in re.findall(r"`([^`]+)`", core_match.group(1))
    )

    dev_match = re.search(
        r"^- Dev group(?:\s*\(\d+\))?:\s*(.+)$", spec_text, flags=re.MULTILINE
    )
    assert dev_match is not None, "SPEC.md is missing '- Dev group:' dependency list"
    spec_dev_specs = dict(
        _normalize_pep508_spec(tok)
        for tok in re.findall(r"`([^`]+)`", dev_match.group(1))
    )

    extras_section = re.search(
        r"^- Optional extras:\n((?:  - .+\n)+)",
        spec_text,
        flags=re.MULTILINE,
    )
    assert extras_section is not None, "SPEC.md is missing '- Optional extras:' list"
    spec_extra_specs: dict[str, dict[str, str]] = {}
    for line in extras_section.group(1).splitlines():
        extra_match = re.match(r"^\s*-\s*`([^`]+)`:\s*(.+)$", line)
        assert extra_match is not None, (
            f"Could not parse SPEC.md optional extra line: {line!r}"
        )
        spec_extra_specs[extra_match.group(1).lower()] = dict(
            _normalize_pep508_spec(tok)
            for tok in re.findall(r"`([^`]+)`", extra_match.group(2))
            if not tok.startswith(("backend=", "--"))
        )

    assert proj_core_specs == spec_core_specs, (
        "Core runtime PEP 508 specifiers in pyproject.toml and SPEC.md differ: "
        f"pyproject={proj_core_specs}, spec={spec_core_specs}"
    )
    assert proj_dev_specs == spec_dev_specs, (
        "Dev dependency PEP 508 specifiers in pyproject.toml and SPEC.md differ: "
        f"pyproject={proj_dev_specs}, spec={spec_dev_specs}"
    )
    assert set(spec_extra_specs) == set(proj_extra_specs), (
        f"Optional extras differ between SPEC.md ({sorted(spec_extra_specs)}) "
        f"and pyproject.toml ({sorted(proj_extra_specs)})"
    )
    for extra_name in set(spec_extra_specs) & set(proj_extra_specs):
        assert proj_extra_specs[extra_name] == spec_extra_specs[extra_name], (
            f"Optional extra {extra_name!r} PEP 508 specifiers differ between "
            f"pyproject.toml ({proj_extra_specs[extra_name]}) and SPEC.md ({spec_extra_specs[extra_name]})"
        )

    # Also compare normalized PEP 508 specifiers in reference/dsp-and-fx-stack.md matrix
    dsp_ref_text = DSP_STACK_REF_PATH.read_text(encoding="utf-8")
    ref_specs: dict[str, str] = {}
    for line in dsp_ref_text.splitlines():
        if not line.startswith("| `"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 5:
            continue
        spec_match = re.search(r"`([A-Za-z0-9._-]+(?:[<>=!~][^`]*)?)`", cols[4])
        if spec_match:
            pkg, ver = _normalize_pep508_spec(spec_match.group(1))
            ref_specs[pkg] = ver
    for pkg in (
        "dawdreamer",
        "pedalboard",
        "pyloudnorm",
        "soxr",
        "soundfile",
        "librosa",
    ):
        assert pkg in ref_specs, (
            f"Package {pkg!r} missing from reference/dsp-and-fx-stack.md constraint matrix"
        )
        assert ref_specs[pkg] == proj_core_specs[pkg], (
            f"PEP 508 floor mismatch for {pkg!r}: "
            f"pyproject.toml has {proj_core_specs[pkg]!r}, "
            f"reference/dsp-and-fx-stack.md has {ref_specs[pkg]!r}"
        )

    assert "pyfluidsynth" in adr0002_text
    adr0002_rejected = {"meltysynth", "tinysoundfont", "pyaudio", "pyfluidsynth"}
    unexpected_adr0002_deps = set(proj_core_specs) & adr0002_rejected
    assert not unexpected_adr0002_deps, (
        f"pyproject.toml core dependencies violate ADR 0002 / ADR 0012: {sorted(unexpected_adr0002_deps)}"
    )


def _extract_top_level_int_constant(path: Path, name: str) -> int:
    """Extract a top-level integer literal assignment from a Python module via AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == name
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, int)
                    and not isinstance(stmt.value.value, bool)
                ):
                    return stmt.value.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == name
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, int)
            and not isinstance(stmt.value.value, bool)
        ):
            return stmt.value.value
    raise AssertionError(
        f"Could not find top-level integer constant {name!r} in {path}"
    )


def test_runtime_constant_parity_across_docs() -> None:
    """Documented runtime constants (e.g. FREEZE_CACHE_VERSION) match live code."""
    freeze_cache_version = _extract_top_level_int_constant(
        PACKAGE_ROOT / "core" / "freeze.py", "FREEZE_CACHE_VERSION"
    )

    for doc_path in (SPEC_PATH, ADR_0017_PATH):
        text = doc_path.read_text(encoding="utf-8")
        matches = re.findall(r"FREEZE_CACHE_VERSION\s*=\s*(\d+)", text)
        assert matches, f"{doc_path.name} does not document FREEZE_CACHE_VERSION"
        for raw_val in matches:
            assert int(raw_val) == freeze_cache_version, (
                f"{doc_path.name} documents FREEZE_CACHE_VERSION = {raw_val}, "
                f"expected live runtime value {freeze_cache_version}"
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
    assert not missing_docs, (
        f"Expected tracked markdown documents missing: {sorted(missing_docs)}"
    )
    assert len(md_files) >= 18, (
        f"Expected at least 18 tracked markdown files, found {len(md_files)}"
    )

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


def test_import_cycles_and_core_upward_imports_ratchet() -> None:
    """Non-vendor AST import graph maintains zero cycles and zero upward core/theory imports."""
    edges = _build_ast_import_graph()

    new_upward_edges: list[str] = []
    for src, targets in sorted(edges.items()):
        if not (src == "vibewhl.core" or src.startswith("vibewhl.core.")):
            continue
        for dst in sorted(targets):
            is_upward = dst in {
                "vibewhl",
                "vibewhl.cli",
                "vibewhl.assembly",
                "vibewhl.fx",
                "vibewhl.instruments",
            } or dst.startswith(
                (
                    "vibewhl.cli.",
                    "vibewhl.assembly.",
                    "vibewhl.fx.",
                    "vibewhl.instruments.",
                )
            )
            if is_upward:
                new_upward_edges.append(f"{src} -> {dst}")

    assert not new_upward_edges, (
        "Upward import(s) from vibewhl.core detected (violates ADR 0010):\n"
        + "\n".join(f"  - {edge}" for edge in new_upward_edges)
    )

    cycles = _tarjan_cycles(edges)
    assert not cycles, f"Import cycle(s) detected across non-vendor modules: {cycles}"


def test_ast_discovers_all_librosa_and_numba_importers() -> None:
    """AST discovery finds every non-vendor librosa/numba importer and verifies ADR 0005 guard."""
    discovered = _discover_librosa_and_numba_importers()
    for mod, libs in _EXPECTED_LIBROSA_NUMBA_IMPORTERS.items():
        assert mod in discovered, (
            f"Expected librosa/numba importer {mod!r} not found by AST scan"
        )
        assert libs <= discovered[mod], (
            f"Expected {mod!r} to import {sorted(libs)}, found {sorted(discovered[mod])}"
        )

    init_source = (PACKAGE_ROOT / "__init__.py").read_text(encoding="utf-8")
    assert "_DawdreamerLLVMImportGuard" in init_source, (
        "ADR 0005 violation: src/vibewhl/__init__.py must install _DawdreamerLLVMImportGuard"
    )
    assert "_install_llvm_import_guard()" in init_source, (
        "ADR 0005 violation: src/vibewhl/__init__.py must invoke _install_llvm_import_guard()"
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
        f"for lib in {libs_tuple!r}:\n"
        "    if lib not in sys.modules:\n"
        "        importlib.import_module(lib)\n"
        "    lib_events = [e for e in events if e[0].split('.')[0] == lib]\n"
        "    assert lib_events, f'Expected {lib!r} import event to be recorded'\n"
        "    assert lib_events[0][1] is True, (\n"
        f"        f'ADR 0005 violation in {module_name}: dawdreamer not loaded before {{lib}}: {{events}}'\n"
        "    )\n"
        "assert 'dawdreamer' in sys.modules, (\n"
        f'    "dawdreamer was not loaded when importing {module_name} / {libs_tuple}"\n'
        ")\n"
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


def _find_top_level_llvm_imports(tree: ast.Module) -> list[tuple[int, str]]:
    """Return (lineno, package) for any runtime LLVM import outside function/method bodies."""
    violations: list[tuple[int, str]] = []

    def _visit(node: ast.AST, in_function: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        if isinstance(node, ast.If) and _is_type_checking_if(node):
            for else_stmt in node.orelse:
                _visit(else_stmt, in_function)
            return
        if not in_function:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in _LLVM_LAZY_PACKAGES:
                        violations.append((node.lineno, top))
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in _LLVM_LAZY_PACKAGES:
                    violations.append((node.lineno, top))
        for child in ast.iter_child_nodes(node):
            _visit(child, in_function)

    for stmt in tree.body:
        _visit(stmt, in_function=False)
    return violations


def test_llvm_imports_are_lazy_inside_functions_or_methods() -> None:
    """ADR 0005: No non-vendor module imports dawdreamer/numba/llvmlite/librosa at module top level."""
    all_violations: list[str] = []
    for path in _non_vendor_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(SRC_ROOT).as_posix()
        for lineno, pkg in _find_top_level_llvm_imports(tree):
            all_violations.append(f"{rel}:{lineno} imports {pkg!r} at module scope")
    assert not all_violations, (
        "ADR 0005 lazy-import violations (move LLVM imports inside functions/methods):\n"
        + "\n".join(all_violations)
    )


@pytest.mark.runtime
@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        ("vibewhl", "import vibewhl"),
        ("vibewhl.core", "import vibewhl.core"),
        ("vibewhl.fx", "import vibewhl.fx"),
        ("vibewhl.fx.chain", "import vibewhl.fx.chain"),
        ("vibewhl.fx._dynamics", "import vibewhl.fx._dynamics"),
        ("vibewhl.assembly.session", "import vibewhl.assembly.session"),
        (
            "FXChain().compressor()",
            "from vibewhl.fx import FXChain; FXChain().compressor()",
        ),
        (
            "FXChain().noise_gate()",
            "from vibewhl.fx import FXChain; FXChain().noise_gate()",
        ),
    ],
)
def test_adr0005_cold_import_loads_zero_llvm_runtimes(label: str, snippet: str) -> None:
    """ADR 0005: Lightweight imports and dynamics chain setup load zero LLVM runtimes."""
    code = (
        "import sys\n"
        f"{snippet}\n"
        "loaded = sorted(\n"
        "    pkg for pkg in ('dawdreamer', 'numba', 'llvmlite', 'librosa')\n"
        "    if pkg in sys.modules\n"
        ")\n"
        f'assert not loaded, f"Unexpected eager LLVM load for {label}: {{loaded}}"\n'
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Cold-import LLVM check failed for {label}:\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


_RAW_BUILTIN_EXCEPTION_NAMES: frozenset[str] = frozenset(
    {
        "ValueError",
        "KeyError",
        "TypeError",
        "FileNotFoundError",
        "RuntimeError",
        "IndexError",
    }
)

# Per-file ratchet ceiling for raw built-in exception raises (Item #29).
# New modules and already-migrated modules are NOT listed here and MUST have 0
# raw built-in raises (use VibewhlError subclasses from vibewhl.core.errors or
# vibewhl.theory._errors instead).
_RAW_RAISE_RATCHET_BASELINE: dict[str, int] = {
    "vibewhl/assembly/_hooks.py": 1,
    "vibewhl/assembly/_session_bounce.py": 8,
    "vibewhl/assembly/_session_export.py": 6,
    "vibewhl/assembly/_session_mix_graph.py": 2,
    "vibewhl/assembly/_session_mix_helpers.py": 1,
    "vibewhl/assembly/_session_models.py": 5,
    "vibewhl/assembly/_session_modulation.py": 2,
    "vibewhl/assembly/_session_preview.py": 3,
    "vibewhl/assembly/_session_preview_window.py": 9,
    "vibewhl/assembly/_session_render.py": 1,
    "vibewhl/assembly/_session_routing.py": 6,
    "vibewhl/assembly/catalog.py": 1,
    "vibewhl/assembly/presets.py": 1,
    "vibewhl/assembly/registry.py": 3,
    "vibewhl/assembly/session.py": 1,
    "vibewhl/core/_biquad.py": 1,
    "vibewhl/core/_chain_protocol.py": 3,
    "vibewhl/core/_hooks.py": 7,
    "vibewhl/core/_m4a.py": 8,
    "vibewhl/core/automation.py": 1,
    "vibewhl/core/dither.py": 3,
    "vibewhl/core/dsp.py": 9,
    "vibewhl/core/faust_util.py": 1,
    "vibewhl/core/freeze.py": 1,
    "vibewhl/core/params.py": 1,
    "vibewhl/core/playback.py": 1,
    "vibewhl/core/presets.py": 13,
    "vibewhl/core/sms_synth.py": 2,
    "vibewhl/core/timeline.py": 2,
    "vibewhl/core/transcription.py": 12,
    "vibewhl/core/warp.py": 14,
    "vibewhl/fx/__init__.py": 1,
    "vibewhl/fx/_builders_core.py": 3,
    "vibewhl/fx/_builders_creative.py": 3,
    "vibewhl/fx/_builders_phase3.py": 2,
    "vibewhl/fx/_builders_phase3_b.py": 4,
    "vibewhl/fx/_builders_phase4.py": 3,
    "vibewhl/fx/_builders_studio.py": 2,
    "vibewhl/fx/_builders_temporal.py": 1,
    "vibewhl/fx/_descriptors.py": 14,
    "vibewhl/fx/_dynamics.py": 2,
    "vibewhl/fx/_mod_fastpath.py": 1,
    "vibewhl/fx/_preset_hooks.py": 3,
    "vibewhl/fx/_stage.py": 13,
    "vibewhl/fx/_stage_meta.py": 7,
    "vibewhl/fx/_stage_ops.py": 5,
    "vibewhl/fx/amp_cab.py": 2,
    "vibewhl/fx/creative_media.py": 7,
    "vibewhl/fx/dynamics.py": 2,
    "vibewhl/fx/linear_eq.py": 11,
    "vibewhl/fx/master.py": 5,
    "vibewhl/fx/modular.py": 1,
    "vibewhl/fx/presets.py": 14,
    "vibewhl/fx/restoration.py": 1,
    "vibewhl/fx/reverb.py": 12,
    "vibewhl/fx/saturation.py": 10,
    "vibewhl/fx/spatial.py": 2,
    "vibewhl/fx/spectral.py": 1,
    "vibewhl/fx/studio_chains.py": 2,
    "vibewhl/fx/studio_reverb.py": 1,
    "vibewhl/fx/validation.py": 12,
    "vibewhl/fx/vocal_dsp.py": 9,
    "vibewhl/instruments/_sample_index.py": 4,
    "vibewhl/instruments/_tuning.py": 3,
    "vibewhl/instruments/_voice_mod.py": 5,
    "vibewhl/instruments/_wavetable_bank.py": 2,
    "vibewhl/instruments/drum_kit.py": 12,
    "vibewhl/instruments/drum_synth.py": 3,
    "vibewhl/instruments/faust_sfx.py": 4,
    "vibewhl/instruments/faust_synths.py": 7,
    "vibewhl/instruments/foley.py": 3,
    "vibewhl/instruments/genres.py": 2,
    "vibewhl/instruments/granular.py": 3,
    "vibewhl/instruments/protocol.py": 1,
    "vibewhl/instruments/sampler.py": 8,
    "vibewhl/instruments/soundfont.py": 1,
    "vibewhl/instruments/studio.py": 5,
    "vibewhl/instruments/wavetable.py": 8,
    "vibewhl/theory/groove.py": 13,
    "vibewhl/theory/harmony.py": 13,
    "vibewhl/theory/meter.py": 13,
}


def test_raw_builtin_raise_ast_ratchet() -> None:
    """Enforce per-file AST raw-raise ratchet: zero new raw built-in raises and no stale ceilings."""
    violations: list[str] = []
    stale: list[str] = []
    seen_files: set[str] = set()
    for path in _non_vendor_python_files():
        rel = str(path.relative_to(SRC_ROOT))
        seen_files.add(rel)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        raw_count = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
                fn = node.exc.func
                if isinstance(fn, ast.Name) and fn.id in _RAW_BUILTIN_EXCEPTION_NAMES:
                    raw_count += 1
        ceiling = _RAW_RAISE_RATCHET_BASELINE.get(rel, 0)
        if raw_count > ceiling:
            violations.append(
                f"{rel}: {raw_count} raw built-in raises exceeds ratchet ceiling {ceiling}"
            )
        elif rel in _RAW_RAISE_RATCHET_BASELINE and raw_count < ceiling:
            stale.append(
                f"{rel}: actual raw built-in raises ({raw_count}) is below stale ratchet ceiling {ceiling} — lower or remove entry"
            )
    for rel in sorted(set(_RAW_RAISE_RATCHET_BASELINE) - seen_files):
        stale.append(
            f"{rel}: listed in _RAW_RAISE_RATCHET_BASELINE but file does not exist"
        )
    assert not violations, (
        "Raw built-in exception ratchet violated (use typed VibewhlError subclasses "
        "from vibewhl.core.errors / vibewhl.theory._errors):\n" + "\n".join(violations)
    )
    assert not stale, (
        "Stale _RAW_RAISE_RATCHET_BASELINE ceilings detected (tighten ceilings after migration):\n"
        + "\n".join(stale)
    )


def test_file_backed_instruments_and_fx_participate_in_asset_protocol() -> None:
    """Every file-backed instrument class defines iter_assets and cabinet_ir/convolution_reverb use asset resolution."""
    expected_instrument_classes = {
        "vibewhl/instruments/sampler.py": (
            "SampleInstrument",
            "MultiZoneSampler",
            "BeatSlicer",
        ),
        "vibewhl/instruments/sfz.py": ("SFZInstrument",),
        "vibewhl/instruments/soundfont.py": ("SoundFont",),
        "vibewhl/instruments/drum_kit.py": ("DrumKit",),
        "vibewhl/instruments/wavetable.py": ("WavetableSynth",),
        "vibewhl/instruments/spectral_synth.py": ("SpectralSynth",),
    }
    missing: list[str] = []
    for rel, class_names in expected_instrument_classes.items():
        path = SRC_ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        classes = {
            node.name: {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
            for node in tree.body
            if isinstance(node, ast.ClassDef)
        }
        for cls_name in class_names:
            if cls_name not in classes:
                missing.append(f"{rel}:{cls_name} (class not found)")
            elif "iter_assets" not in classes[cls_name]:
                missing.append(f"{rel}:{cls_name}.iter_assets")
    assert not missing, f"File-backed instruments missing iter_assets(): {missing}"

    resolver_src = (SRC_ROOT / "vibewhl/core/_asset_resolver.py").read_text(
        encoding="utf-8"
    )
    assert '"convolution_reverb"' in resolver_src
    assert '"cabinet_ir"' in resolver_src

    amp_cab_src = (SRC_ROOT / "vibewhl/fx/amp_cab.py").read_text(encoding="utf-8")
    assert "resolve_asset_path" in amp_cab_src


def _extract_module_all_and_lazy(path: Path) -> tuple[set[str], set[str]]:
    """Statically parse __all__ and _LAZY_IMPORTS keys from a module via AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    all_names: set[str] = set()
    lazy_names: set[str] = set()
    for node in tree.body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        if value is None:
            continue
        for target in targets:
            if (
                isinstance(target, ast.Name)
                and target.id == "__all__"
                and isinstance(value, (ast.List, ast.Tuple, ast.Set))
            ):
                for elt in value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        all_names.add(elt.value)
            elif (
                isinstance(target, ast.Name)
                and target.id == "_LAZY_IMPORTS"
                and isinstance(value, ast.Dict)
            ):
                for key in value.keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        lazy_names.add(key.value)
    return all_names, lazy_names


def test_typed_error_exports_parity() -> None:
    """All 11 VibewhlError classes are exported from vibewhl.core and vibewhl.core.errors."""
    expected_errors = (
        "AssetNotFoundError",
        "CorruptAudioError",
        "DSPExecutionError",
        "LookupValidationError",
        "MacroRouteDisabledError",
        "MissingDependencyError",
        "OfflineAssetError",
        "ParameterValidationError",
        "SessionValidationError",
        "TypeValidationError",
        "VibewhlError",
    )
    root_curated_errors = (
        "MissingDependencyError",
        "ParameterValidationError",
        "SessionValidationError",
        "VibewhlError",
    )
    core_errors_all, _ = _extract_module_all_and_lazy(
        PACKAGE_ROOT / "core" / "errors.py"
    )
    core_pkg_all, core_pkg_lazy = _extract_module_all_and_lazy(
        PACKAGE_ROOT / "core" / "__init__.py"
    )
    root_all, root_lazy = _extract_module_all_and_lazy(PACKAGE_ROOT / "__init__.py")

    for name in expected_errors:
        assert name in core_errors_all, f"{name} missing from core.errors.__all__"
        assert name in core_pkg_all, f"{name} missing from vibewhl.core.__all__"
        assert name in core_pkg_lazy, f"{name} missing from vibewhl.core._LAZY_IMPORTS"
    for name in root_curated_errors:
        assert name in root_all, f"{name} missing from vibewhl.__all__"
        assert name in root_lazy, f"{name} missing from vibewhl._LAZY_IMPORTS"


_STUDIO_INSTRUMENT_MODULES: tuple[str, ...] = (
    "aquanode_synths",
    "aquanode_synths_ext",
    "aquanode_physical",
    "aquanode_drums",
    "downspout_physical_drums",
    "downspout_synths",
    "swtd_physical",
    "swtd_drums",
    "swtd_synths_analog",
    "swtd_synths_poly",
    "swtd_synths_digital",
)


def test_studio_instruments_expressive_signature_parity_ast() -> None:
    """AST contract (zero vibewhl imports): all 165 studio instruments accept expressive kwargs with zero discards."""
    total = 0
    missing_kwargs: list[str] = []
    discards: list[str] = []
    for mod in _STUDIO_INSTRUMENT_MODULES:
        path = PACKAGE_ROOT / "instruments" / f"{mod}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "render":
                        total += 1
                        args = {a.arg for a in item.args.args + item.args.kwonlyargs}
                        for req in ("pitch_bends", "param_automation", "tuning"):
                            if req not in args:
                                missing_kwargs.append(
                                    f"{mod}.{node.name}: missing {req}"
                                )
                        for stmt in ast.walk(item):
                            if (
                                isinstance(stmt, ast.Assign)
                                and len(stmt.targets) == 1
                                and isinstance(stmt.targets[0], ast.Name)
                                and stmt.targets[0].id == "_"
                            ):
                                rendered = ast.unparse(stmt)
                                if (
                                    "pitch_bends" in rendered
                                    or "param_automation" in rendered
                                ):
                                    discards.append(f"{mod}.{node.name}: {rendered}")

    assert total == 165, f"Expected 165 studio instrument classes, found {total}"
    assert not missing_kwargs, (
        "Studio instruments missing expressive kwargs:\n"
        + "\n".join(missing_kwargs[:20])
    )
    assert not discards, (
        "Studio instruments discarding expressive kwargs:\n" + "\n".join(discards[:20])
    )


@pytest.mark.runtime
def test_all_165_studio_instruments_preset_roundtrip_and_path_confinement(
    tmp_path: Path,
) -> None:
    """Every studio instrument round-trips through Preset(kind='studio_instrument') and enforces path confinement."""
    import importlib
    import inspect
    import json

    from vibewhl.assembly.presets import build_instrument_from_preset
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.errors import ParameterValidationError
    from vibewhl.core.presets import Preset, preset_from_instrument
    from vibewhl.instruments.aquanode_drums import GrainFreezeSynth
    from vibewhl.instruments.aquanode_synths import _AquanodeBaseSynth

    count = 0
    for mod_name in _STUDIO_INSTRUMENT_MODULES:
        mod = importlib.import_module(f"vibewhl.instruments.{mod_name}")
        for cls_name, cls in inspect.getmembers(mod, inspect.isclass):
            if (
                issubclass(cls, _AquanodeBaseSynth)
                and cls.__module__ == mod.__name__
                and not cls_name.startswith("_")
            ):
                count += 1
                inst = cls()
                preset = preset_from_instrument(inst, name=f"test_{cls_name}")
                assert preset.kind == "studio_instrument"
                raw = json.loads(json.dumps(preset.model_dump(mode="json")))
                reloaded = build_instrument_from_preset(Preset.model_validate(raw))
                assert type(reloaded) is cls

    assert count == 165

    # Verify strict allow_external_paths=False path confinement for sample-bearing studio instruments
    import numpy as np

    wav_path = tmp_path / "ext_sample.wav"
    AudioBuffer(np.full((2, 4800), 0.1, dtype=np.float32), sample_rate=48000).save_wav(
        wav_path
    )
    gfs = GrainFreezeSynth()
    gfs._source_ref = str(wav_path)
    p = gfs.to_preset(name="ext_gfs")
    with pytest.raises((ValueError, ParameterValidationError)):
        build_instrument_from_preset(p, allow_external_paths=False)
    ok = build_instrument_from_preset(p, allowed_root=tmp_path)
    assert isinstance(ok, GrainFreezeSynth)


@pytest.mark.runtime
def test_studio_instruments_expressive_render_and_dawproject_roundtrip(
    tmp_path: Path,
) -> None:
    """Representative studio instruments across all 11 modules support expressive render, TrackTemplate, and .dawproject."""
    import numpy as np

    from vibewhl.assembly.dawproject import export_dawproject, import_dawproject
    from vibewhl.assembly.session import Session
    from vibewhl.assembly.track_template import TrackTemplate
    from vibewhl.core.automation import AutomationLane, AutomationPoint
    from vibewhl.core.errors import ParameterValidationError
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.playlist import PatternClip, render_instrument_notes
    from vibewhl.core.timeline import NoteEvent, PitchBendEvent, Timeline
    from vibewhl.instruments.aquanode_drums import Acid303Synth, Drum808Synth
    from vibewhl.instruments.aquanode_physical import AcousticGuitarSynth
    from vibewhl.instruments.aquanode_synths import DX7Synth
    from vibewhl.instruments.aquanode_synths_ext import AM20Synth
    from vibewhl.instruments.downspout_physical_drums import (
        BoreSynth,
        DownspoutDrumkitSynth,
    )
    from vibewhl.instruments.downspout_synths import BasilicoSynth
    from vibewhl.instruments.swtd_drums import DichtDrumSynth
    from vibewhl.instruments.swtd_physical import PequodSynth
    from vibewhl.instruments.swtd_synths_analog import Ba55Synth
    from vibewhl.instruments.swtd_synths_digital import FikhStSynth
    from vibewhl.instruments.swtd_synths_poly import SaunaSynth

    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=100)]
    bends = [
        PitchBendEvent(beat=0.0, semitones=0.0),
        PitchBendEvent(beat=0.5, semitones=4.0),
    ]
    custom_tuning = lambda midi: 440.0 * (2.0 ** ((int(midi) - 69) / 19.0))

    pitched_reps = [
        DX7Synth(),
        AM20Synth(),
        AcousticGuitarSynth(),
        Acid303Synth(),
        BoreSynth(),
        BasilicoSynth(),
        PequodSynth(),
        DichtDrumSynth(),
        Ba55Synth(),
        SaunaSynth(),
        FikhStSynth(),
    ]

    for inst in pitched_reps:
        # 1. Bit-identical deterministic fast path
        base1 = inst.render(notes, timeline=tl, duration_beats=1.5)
        base2 = inst.render(notes, timeline=tl, duration_beats=1.5)
        np.testing.assert_array_equal(base1.data, base2.data)
        assert float(np.max(np.abs(base1.data))) > 1e-4

        # 2. Pitch bends alter rendered output
        bent = inst.render(notes, timeline=tl, duration_beats=1.5, pitch_bends=bends)
        assert not np.array_equal(base1.data, bent.data), (
            f"{type(inst).__name__} pitch_bends did not affect audio"
        )

        # 3. Parameter automation alters rendered output
        specs = inst.parameter_specs()
        preferred = ("cutoff_hz", "field_hz", "drive", "output_gain", "gain")
        auto_param = next(
            (k for k in preferred if k in specs),
            next(
                (
                    k
                    for k, v in specs.items()
                    if k != "impact"
                    and v.min_value is not None
                    and v.max_value is not None
                    and isinstance(getattr(inst, k, None), float)
                ),
                next(iter(specs)),
            ),
        )
        sp = specs[auto_param]
        lo = 0.1 if sp.min_value is None else float(sp.min_value)
        hi = 0.9 if sp.max_value is None else float(sp.max_value)
        lane = AutomationLane(
            points=[AutomationPoint(0.0, lo), AutomationPoint(1.0, hi)]
        )
        auto_buf = inst.render(
            notes,
            timeline=tl,
            duration_beats=1.5,
            param_automation={auto_param: lane},
        )
        assert not np.array_equal(base1.data, auto_buf.data), (
            f"{type(inst).__name__} param_automation on {auto_param!r} did not affect audio"
        )

        # 4. Custom tuning alters rendered output on pitched synths
        if not isinstance(inst, DichtDrumSynth):
            tuned = inst.render(
                notes, timeline=tl, duration_beats=1.5, tuning=custom_tuning
            )
            assert not np.array_equal(base1.data, tuned.data), (
                f"{type(inst).__name__} tuning did not affect audio"
            )

    # 5. TrackTemplate + .dawproject round-trip preserves exact studio instrument class
    s = Session(bpm=120.0)
    s.add_track("dx", DX7Synth(output_gain=0.65))
    s.add_clip("dx", PatternClip(Pattern(notes=notes), start_beat=0.0))
    tmpl = TrackTemplate.from_track(s.tracks["dx"], name="dx_tpl")
    tpl_path = tmp_path / "dx_tpl.json"
    tmpl.save(tpl_path)
    loaded_tpl = TrackTemplate.load(tpl_path)
    s2 = Session(bpm=120.0)
    s2.add_track("dx_copy", **loaded_tpl.to_track_kwargs())
    assert isinstance(s2.tracks["dx_copy"].instrument, DX7Synth)

    dp_path = tmp_path / "studio_roundtrip.dawproject"
    export_dawproject(s, dp_path)
    s_imp, report = import_dawproject(dp_path)
    assert isinstance(s_imp.tracks["dx"].instrument, DX7Synth)
    assert not any("fallback placeholder" in iss.message for iss in report.approximated)

    # 6. Unpitched drum engines declare opt-out via render_capabilities()
    for drum_inst in (Drum808Synth(), DownspoutDrumkitSynth()):
        caps = drum_inst.render_capabilities()
        assert caps["pitch_bends"] is False
        assert caps["tuning"] is False
        with pytest.warns(UserWarning):
            render_instrument_notes(
                drum_inst, notes, tl, 1.5, pitch_bends=bends, strict_events=False
            )
        with pytest.raises(ParameterValidationError):
            render_instrument_notes(
                drum_inst, notes, tl, 1.5, pitch_bends=bends, strict_events=True
            )
        with pytest.raises(ParameterValidationError):
            render_instrument_notes(
                drum_inst,
                notes,
                tl,
                1.5,
                tuning=custom_tuning,
                strict_events=True,
            )


@pytest.mark.runtime
def test_track_freeze_field_classification_contract() -> None:
    """Every Track dataclass field is explicitly classified in TRACK_FREEZE_FIELD_CLASSIFICATION."""
    import dataclasses

    from vibewhl.assembly._session_freeze import TRACK_FREEZE_FIELD_CLASSIFICATION
    from vibewhl.assembly._session_models import Track

    valid_categories = frozenset(
        {"source_only", "pre_fader", "post_strip_live", "internal_state"}
    )
    track_fields = {f.name for f in dataclasses.fields(Track)}
    classified_fields = set(TRACK_FREEZE_FIELD_CLASSIFICATION)

    missing = sorted(track_fields - classified_fields)
    extra = sorted(classified_fields - track_fields)
    invalid_vals = {
        k: v
        for k, v in TRACK_FREEZE_FIELD_CLASSIFICATION.items()
        if v not in valid_categories
    }

    assert not missing, (
        "Unclassified Track field(s) missing from TRACK_FREEZE_FIELD_CLASSIFICATION: "
        f"{missing}"
    )
    assert not extra, (
        f"Stale field(s) in TRACK_FREEZE_FIELD_CLASSIFICATION not on Track: {extra}"
    )
    assert not invalid_vals, f"Invalid freeze classification categories: {invalid_vals}"


@pytest.mark.runtime
def test_dawproject_interchange_field_coverage_contract() -> None:
    """Every Session, Track, and NoteEvent field has an explicit DAWproject coverage classification (ADR 0025)."""
    import dataclasses

    from vibewhl.assembly._dawproject_sidecar_v5 import (
        DAWPROJECT_NOTE_FIELD_COVERAGE,
        DAWPROJECT_SESSION_FIELD_COVERAGE,
        DAWPROJECT_TRACK_FIELD_COVERAGE,
    )
    from vibewhl.assembly._session_models import Track
    from vibewhl.assembly.session import Session
    from vibewhl.theory.events import NoteEvent

    valid_modes = frozenset({"xml", "sidecar", "xml+sidecar", "dropped", "transient"})

    for model_name, actual_fields, manifest in (
        (
            "Session",
            {f.name for f in dataclasses.fields(Session)},
            DAWPROJECT_SESSION_FIELD_COVERAGE,
        ),
        (
            "Track",
            {f.name for f in dataclasses.fields(Track)},
            DAWPROJECT_TRACK_FIELD_COVERAGE,
        ),
        (
            "NoteEvent",
            set(NoteEvent.model_fields.keys()),
            DAWPROJECT_NOTE_FIELD_COVERAGE,
        ),
    ):
        missing = sorted(actual_fields - set(manifest))
        extra = sorted(set(manifest) - actual_fields)
        invalid = {k: v for k, v in manifest.items() if v not in valid_modes}
        assert not missing, (
            f"Unclassified {model_name} field(s) missing from DAWproject coverage manifest: {missing}"
        )
        assert not extra, (
            f"Stale {model_name} field(s) in DAWproject coverage manifest: {extra}"
        )
        assert not invalid, (
            f"Invalid DAWproject coverage modes for {model_name}: {invalid}"
        )


@pytest.mark.runtime
def test_rpp_interchange_field_coverage_contract() -> None:
    """Every Session, Track, and NoteEvent field has an explicit REAPER .rpp coverage classification (ADR 0025)."""
    import dataclasses

    from vibewhl.assembly._session_models import Track
    from vibewhl.assembly.rpp import (
        RPP_NOTE_FIELD_COVERAGE,
        RPP_SESSION_FIELD_COVERAGE,
        RPP_TRACK_FIELD_COVERAGE,
    )
    from vibewhl.assembly.session import Session
    from vibewhl.theory.events import NoteEvent

    valid_modes = frozenset({"rpp", "dropped", "transient"})

    for model_name, actual_fields, manifest in (
        (
            "Session",
            {f.name for f in dataclasses.fields(Session)},
            RPP_SESSION_FIELD_COVERAGE,
        ),
        (
            "Track",
            {f.name for f in dataclasses.fields(Track)},
            RPP_TRACK_FIELD_COVERAGE,
        ),
        (
            "NoteEvent",
            set(NoteEvent.model_fields.keys()),
            RPP_NOTE_FIELD_COVERAGE,
        ),
    ):
        missing = sorted(actual_fields - set(manifest))
        extra = sorted(set(manifest) - actual_fields)
        invalid = {k: v for k, v in manifest.items() if v not in valid_modes}
        assert not missing, (
            f"Unclassified {model_name} field(s) missing from RPP coverage manifest: {missing}"
        )
        assert not extra, (
            f"Stale {model_name} field(s) in RPP coverage manifest: {extra}"
        )
        assert not invalid, f"Invalid RPP coverage modes for {model_name}: {invalid}"


@pytest.mark.runtime
def test_deterministic_zip_exports_contract(tmp_path: Path) -> None:
    """ZIP-based exporters (.dawproject, .mxl, .mscz) produce byte-identical SHA-256 hashes with fixed timestamps."""
    import hashlib
    import zipfile

    from vibewhl.assembly.dawproject import export_dawproject
    from vibewhl.assembly.session import Session
    from vibewhl.core._archive_security import DETERMINISTIC_ZIP_DATE_TIME
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.score_io import export_musescore, export_musicxml
    from vibewhl.instruments import Synth
    from vibewhl.theory.events import NoteEvent

    notes = [
        NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=96),
        NoteEvent(pitch=64, start_beat=1.0, duration_beats=1.0, velocity=92),
    ]
    pat = Pattern(notes=notes, length_beats=4.0, name="Lead")
    session = Session(bpm=120.0, bars=2.0, title="DetZipTest")
    session.add_track("Lead", instrument=Synth("epiano"), pattern=pat)

    # 1. .dawproject
    dp1 = tmp_path / "a.dawproject"
    dp2 = tmp_path / "b.dawproject"
    export_dawproject(session, dp1)
    export_dawproject(session, dp2)
    assert (
        hashlib.sha256(dp1.read_bytes()).hexdigest()
        == hashlib.sha256(dp2.read_bytes()).hexdigest()
    )

    # 2. .mxl
    mxl1 = tmp_path / "a.mxl"
    mxl2 = tmp_path / "b.mxl"
    export_musicxml(pat, mxl1, bpm=120.0, title="DetZipTest")
    export_musicxml(pat, mxl2, bpm=120.0, title="DetZipTest")
    assert (
        hashlib.sha256(mxl1.read_bytes()).hexdigest()
        == hashlib.sha256(mxl2.read_bytes()).hexdigest()
    )

    # 3. .mscz (uses stem as internal .mscx filename, so compare same filename across runs)
    mscz1 = tmp_path / "run1" / "det_score.mscz"
    mscz2 = tmp_path / "run2" / "det_score.mscz"
    export_musescore(pat, mscz1, bpm=120.0, title="DetZipTest")
    export_musescore(pat, mscz2, bpm=120.0, title="DetZipTest")
    assert (
        hashlib.sha256(mscz1.read_bytes()).hexdigest()
        == hashlib.sha256(mscz2.read_bytes()).hexdigest()
    )

    # Verify fixed DOS epoch timestamp and sorted member order on all three archives
    for archive_path in (dp1, mxl1, mscz1):
        with zipfile.ZipFile(archive_path, "r") as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            assert names == sorted(names), (
                f"Unsorted ZIP entries in {archive_path.name}: {names}"
            )
            for info in infos:
                assert info.date_time == DETERMINISTIC_ZIP_DATE_TIME, (
                    f"Non-deterministic timestamp {info.date_time} for {info.filename} in {archive_path.name}"
                )


def test_docs_canonical_symbols_and_cli_flags_no_drift() -> None:
    """Verify GLOSSARY.md, SPEC.md, AGENTS.md, README.md, and SKILL.md stay in sync with live CLI/API contracts."""
    glossary = (REPO_ROOT / "GLOSSARY.md").read_text(encoding="utf-8")
    spec = (REPO_ROOT / "SPEC.md").read_text(encoding="utf-8")
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    skill = (REPO_ROOT / ".agents" / "skills" / "vibe-producer" / "SKILL.md").read_text(
        encoding="utf-8"
    )

    # GLOSSARY.md PanMode & Delivery Preset canonical refs
    assert "stereo_combined" not in glossary
    assert "dual_pan" not in glossary
    assert "`PanMode`: `balance`, `stereo`, `dual`" in glossary
    assert "vibewhl.core._loudness" not in glossary
    assert "vibewhl.fx.master" in glossary

    # SPEC.md CLI flags & catalog counts
    assert "warp <input> <output> [--speed" not in spec
    assert "separate-stems <wav> --out <dir>" not in spec
    assert "separate-stems <wav> --out-dir <dir>" in spec
    assert "modulator_catalog()" in spec
    assert "59 entries" in spec

    # AGENTS.md, README.md, and SKILL.md document modulators catalog
    assert "modulator_catalog" in agents
    assert (
        "--kind all|instruments|effects|midi_fx|modulators|export|subsystems" in agents
    )
    assert "vibewhl catalog --kind modulators" in readme
    assert "59 MIDI FX" in skill
    assert "--kind modulators" in skill


def test_deprecation_policy_ast_compliance() -> None:
    """Verify all internal deprecation warnings use VibewhlDeprecationWarning and shims are TID251-banned."""
    import tomllib

    violations: list[str] = []
    for py_path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if "_vendor" in py_path.parts:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                is_warn = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "warn"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "warnings"
                )
                if not is_warn:
                    continue
                all_args = list(node.args) + [kw.value for kw in node.keywords]
                for arg in all_args:
                    if isinstance(arg, ast.Name) and arg.id == "DeprecationWarning":
                        rel = py_path.relative_to(REPO_ROOT)
                        violations.append(f"{rel}:{node.lineno}")
    assert not violations, (
        "Use VibewhlDeprecationWarning instead of raw DeprecationWarning in "
        f"warnings.warn(): {violations}"
    )

    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    banned = (
        pyproject.get("tool", {})
        .get("ruff", {})
        .get("lint", {})
        .get("flake8-tidy-imports", {})
        .get("banned-api", {})
    )
    required_shim_bans = (
        "vibewhl.analysis",
        "vibewhl.foley",
        "vibewhl.genres",
        "vibewhl.fx.racks",
        "vibewhl.core.session",
        "vibewhl.core.dawproject",
        "vibewhl.core.meter",
        "vibewhl.fx.oversample",
    )
    missing = [m for m in required_shim_bans if m not in banned]
    assert not missing, (
        f"Deprecated shim modules missing from Ruff TID251 bans: {missing}"
    )

    filters = (
        pyproject.get("tool", {})
        .get("pytest", {})
        .get("ini_options", {})
        .get("filterwarnings", [])
    )
    assert "error::vibewhl.theory._errors.VibewhlDeprecationWarning" in filters


def test_ast_all_ffmpeg_opt_in_parameters_are_keyword_only_false() -> None:
    """AST contract: every allow_ffmpeg parameter under src/vibewhl/ must be keyword-only and default to False,
    and no function may silently hardcode allow_ffmpeg=True or a non-parameter truthy expression."""
    signature_violations: list[str] = []
    callsite_violations: list[str] = []

    for py_path in _non_vendor_python_files():
        rel = py_path.relative_to(REPO_ROOT)
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            # 1. Check parameter declarations named allow_ffmpeg on public entry points and __init__
            if not node.name.startswith("_") or node.name == "__init__":
                pos_names = [a.arg for a in node.args.posonlyargs] + [
                    a.arg for a in node.args.args
                ]
                if "allow_ffmpeg" in pos_names:
                    signature_violations.append(
                        f"{rel}:{node.lineno} ({node.name}): allow_ffmpeg must be keyword-only"
                    )
                for kw_arg, kw_def in zip(
                    node.args.kwonlyargs, node.args.kw_defaults, strict=True
                ):
                    if kw_arg.arg == "allow_ffmpeg" and not (
                        isinstance(kw_def, ast.Constant) and kw_def.value is False
                    ):
                        signature_violations.append(
                            f"{rel}:{node.lineno} ({node.name}): allow_ffmpeg must default to False"
                        )
            # 2. Check call sites passing allow_ffmpeg=... inside this function
            for sub in ast.walk(node):
                if not isinstance(sub, ast.Call):
                    continue
                for kw in sub.keywords:
                    if kw.arg != "allow_ffmpeg":
                        continue
                    if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        callsite_violations.append(
                            f"{rel}:{sub.lineno} ({node.name}): hardcoded allow_ffmpeg=True"
                        )
                    elif isinstance(kw.value, ast.Compare):
                        callsite_violations.append(
                            f"{rel}:{sub.lineno} ({node.name}): implicit allow_ffmpeg comparison bypasses opt-in"
                        )

    assert not signature_violations, (
        "FFmpeg opt-in signature contract violation(s):\n"
        + "\n".join(signature_violations)
    )
    assert not callsite_violations, (
        "FFmpeg opt-in call-site violation(s):\n" + "\n".join(callsite_violations)
    )
