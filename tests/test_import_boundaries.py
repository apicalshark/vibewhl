"""Automated AST import-boundary and DAG enforcement tests (ADR 0010).

Verifies across all non-vendored modules under ``src/vibewhl/`` (excluding
``src/vibewhl/instruments/_vendor`` and ``if TYPE_CHECKING:`` blocks):
1. Zero runtime circular dependency strongly connected components (SCCs).
2. Zero upward runtime imports across the 5-tier layer DAG:
   ``theory (0) -> core (1) -> {fx, instruments, assets} (2) -> assembly (3) -> {cli, root} (4)``.
3. Zero private cross-layer ``instruments -> fx`` imports and zero ``fx -> instruments`` imports.
4. Isolated subprocess checks:
   - Importing ``vibewhl.theory`` (and its public primitives) never loads ``vibewhl.core``.
   - Importing ``vibewhl.core.presets`` schemas never eagerly loads ``vibewhl.fx`` or ``vibewhl.instruments``.
   - ADR 0005: ``src/vibewhl/__init__.py`` imports ``dawdreamer`` before any ``numba``/``librosa``.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
PKG_ROOT = SRC_ROOT / "vibewhl"

LAYER_RANK: dict[str, int] = {
    "theory": 0,
    "core": 1,
    "fx": 2,
    "instruments": 2,
    "assets": 2,
    "assembly": 3,
    "cli": 4,
    "root": 4,
}

# Explicit deprecation allowlist for v0.3.x core -> assembly compatibility shims
# (ADR 0011; scheduled for removal in v0.4.0). No other non-__init__ module may
# dynamically import vibewhl.* via importlib.import_module, __import__, or sys.modules.
DEPRECATED_DYNAMIC_CORE_SHIMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("vibewhl.core.catalog", "vibewhl.assembly.catalog"),
        ("vibewhl.core.dawproject", "vibewhl.assembly.dawproject"),
        ("vibewhl.core.presets", "vibewhl.assembly.presets"),
        ("vibewhl.core.presets", "vibewhl.fx.presets"),
        ("vibewhl.core.presets", "vibewhl.instruments._preset_validation"),
        ("vibewhl.core.registry", "vibewhl.assembly.registry"),
        ("vibewhl.core.session", "vibewhl.assembly.session"),
        ("vibewhl.core.workflow", "vibewhl.assembly.workflow"),
    }
)


@dataclass(frozen=True)
class ImportEdge:
    src: str
    dst: str
    lineno: int
    imported_names: tuple[str, ...]
    file_path: Path
    dynamic: bool = False


def _module_name_for_path(path: Path) -> str:
    rel = path.relative_to(SRC_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _layer_of(module_name: str) -> str:
    parts = module_name.split(".")
    if len(parts) == 1:
        return "root"
    sub = parts[1]
    if sub in ("theory", "core", "fx", "instruments", "assembly"):
        return sub
    if sub == "assets":
        return "assets"
    if sub in ("cli", "cli_preview", "cli_templates"):
        return "cli"
    return "root"


def _discover_modules() -> dict[str, Path]:
    files = sorted(p for p in PKG_ROOT.rglob("*.py") if "_vendor" not in p.parts)
    return {_module_name_for_path(p): p for p in files}


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _resolve_relative(
    current_mod: str, is_pkg: bool, level: int, module: str | None
) -> str:
    parts = current_mod.split(".")
    base = parts if is_pkg else parts[:-1]
    if level > 1:
        base = base[: -(level - 1)]
    if module:
        return ".".join(base + module.split("."))
    return ".".join(base)


def _longest_known_module(candidate: str, known: dict[str, Path]) -> str | None:
    target = candidate
    while target:
        if target in known:
            return target
        if "." not in target:
            return None
        target = target.rsplit(".", 1)[0]
    return None


def _is_dynamic_import_call(node: ast.Call) -> str | None:
    """Return dynamic import kind if ``node`` is ``importlib.import_module`` or ``__import__``."""
    func = node.func
    if isinstance(func, ast.Name):
        if func.id in ("__import__", "import_module"):
            return func.id
    elif isinstance(func, ast.Attribute):
        if (
            func.attr == "import_module"
            and isinstance(func.value, ast.Name)
            and func.value.id == "importlib"
        ):
            return "importlib.import_module"
        if (
            func.attr == "get"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "modules"
            and isinstance(func.value.value, ast.Name)
            and func.value.value.id == "sys"
        ):
            return "sys.modules.get"
    return None


def _extract_runtime_imports(
    path: Path, current_mod: str, known: dict[str, Path]
) -> list[ImportEdge]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    is_pkg = path.name == "__init__.py"
    edges: list[ImportEdge] = []

    def _record_dynamic_target(
        target_str: str | None, lineno: int, kind: str, in_pkg_getattr: bool
    ) -> None:
        if target_str is not None:
            if target_str == "vibewhl" or target_str.startswith("vibewhl."):
                target = _longest_known_module(target_str, known)
                if target is not None and target != current_mod:
                    edges.append(
                        ImportEdge(
                            src=current_mod,
                            dst=target,
                            lineno=lineno,
                            imported_names=(f"{kind}({target_str!r})",),
                            file_path=path,
                            dynamic=True,
                        )
                    )
        elif not in_pkg_getattr and kind in (
            "importlib.import_module",
            "import_module",
            "__import__",
        ):
            # Unresolvable dynamic import in a non-__init__ module is treated as a violation.
            edges.append(
                ImportEdge(
                    src=current_mod,
                    dst="<dynamic>",
                    lineno=lineno,
                    imported_names=(f"{kind}(<non-literal>)",),
                    file_path=path,
                    dynamic=True,
                )
            )

    def visit(
        node: ast.AST,
        in_type_checking: bool = False,
        in_pkg_getattr: bool = False,
    ) -> None:
        if isinstance(node, ast.If):
            is_tc = _is_type_checking_guard(node.test)
            for stmt in node.body:
                visit(stmt, in_type_checking or is_tc, in_pkg_getattr)
            for stmt in node.orelse:
                visit(stmt, in_type_checking, in_pkg_getattr)
            return

        if isinstance(node, ast.FunctionDef) and is_pkg and node.name == "__getattr__":
            for child in ast.iter_child_nodes(node):
                visit(child, in_type_checking, True)
            return

        if not in_type_checking:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "vibewhl" or name.startswith("vibewhl."):
                        target = _longest_known_module(name, known)
                        if target is not None and target != current_mod:
                            edges.append(
                                ImportEdge(
                                    src=current_mod,
                                    dst=target,
                                    lineno=node.lineno,
                                    imported_names=(name,),
                                    file_path=path,
                                )
                            )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = _resolve_relative(
                        current_mod, is_pkg, node.level, node.module
                    )
                else:
                    base = node.module or ""
                if base == "vibewhl" or base.startswith("vibewhl."):
                    # Resolve both `from pkg import sub` (submodule) and `from mod import symbol`
                    grouped: dict[str, list[str]] = defaultdict(list)
                    for alias in node.names:
                        cand = f"{base}.{alias.name}" if alias.name != "*" else base
                        if cand in known:
                            target = cand
                        else:
                            target = _longest_known_module(base, known)
                        if target is not None and target != current_mod:
                            grouped[target].append(alias.name)
                    for target, names in grouped.items():
                        edges.append(
                            ImportEdge(
                                src=current_mod,
                                dst=target,
                                lineno=node.lineno,
                                imported_names=tuple(names),
                                file_path=path,
                            )
                        )
            elif isinstance(node, ast.Call):
                kind = _is_dynamic_import_call(node)
                if kind is not None:
                    arg0 = node.args[0] if node.args else None
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        _record_dynamic_target(
                            arg0.value, node.lineno, kind, in_pkg_getattr
                        )
                    else:
                        _record_dynamic_target(None, node.lineno, kind, in_pkg_getattr)
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.ctx, ast.Load)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "modules"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "sys"
            ):
                sl = node.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    _record_dynamic_target(
                        sl.value, node.lineno, "sys.modules[]", in_pkg_getattr
                    )

        for child in ast.iter_child_nodes(node):
            visit(child, in_type_checking, in_pkg_getattr)

    visit(tree)
    return edges


def _collect_graph() -> tuple[dict[str, Path], list[ImportEdge]]:
    known = _discover_modules()
    all_edges: list[ImportEdge] = []
    for mod, path in known.items():
        all_edges.extend(_extract_runtime_imports(path, mod, known))
    return known, all_edges


def _tarjan_sccs(nodes: list[str], adj: dict[str, set[str]]) -> list[list[str]]:
    index_counter = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        index[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj.get(v, ())):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                sccs.append(sorted(scc))

    for n in sorted(nodes):
        if n not in index:
            strongconnect(n)
    return sccs


def test_from_pkg_import_sub_resolution() -> None:
    """Ensure `from vibewhl.fx import modular as _modular` resolves to `vibewhl.fx.modular`."""
    known, edges = _collect_graph()
    assert "vibewhl.fx.chain" in known
    assert "vibewhl.fx.modular" in known
    chain_targets = {
        e.dst
        for e in edges
        if e.src == "vibewhl.fx.chain" or e.src.startswith("vibewhl.fx._builders_")
    }
    assert "vibewhl.fx.modular" in chain_targets
    assert "vibewhl.fx.effects" in chain_targets


def test_zero_runtime_circular_import_sccs() -> None:
    """All non-vendored modules under src/vibewhl/ must form a strict acyclic DAG."""
    known, edges = _collect_graph()
    adj: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        if edge.dst == "<dynamic>":
            continue
        if edge.dynamic and (edge.src, edge.dst) in DEPRECATED_DYNAMIC_CORE_SHIMS:
            continue
        adj[edge.src].add(edge.dst)

    sccs = _tarjan_sccs(list(known), adj)
    assert sccs == [], (
        f"Found {len(sccs)} runtime circular import SCC(s): "
        + "; ".join(f"({len(c)} modules: {c})" for c in sccs)
    )


def test_zero_upward_runtime_imports() -> None:
    """No lower-layer module may import a higher-layer module at runtime (static or dynamic)."""
    _, edges = _collect_graph()
    violations: list[str] = []
    for edge in edges:
        if edge.dynamic and (edge.src, edge.dst) in DEPRECATED_DYNAMIC_CORE_SHIMS:
            continue
        rel = edge.file_path.relative_to(SRC_ROOT.parent)
        if edge.dst == "<dynamic>":
            violations.append(
                f"{rel}:L{edge.lineno} [dynamic] {edge.src} -> {edge.dst} "
                f"({', '.join(edge.imported_names)})"
            )
            continue
        ls = _layer_of(edge.src)
        ld = _layer_of(edge.dst)
        if LAYER_RANK[ls] < LAYER_RANK[ld]:
            violations.append(
                f"{rel}:L{edge.lineno} [{ls} -> {ld}] {edge.src} -> {edge.dst} "
                f"({', '.join(edge.imported_names)})"
            )
    assert violations == [], (
        f"Found {len(violations)} upward runtime import violation(s):\n"
        + "\n".join(f"  - {v}" for v in sorted(violations))
    )


def test_zero_unallowlisted_dynamic_vibewhl_imports() -> None:
    """Dynamic importlib/__import__/sys.modules edges are limited to the 6 deprecated core shims."""
    _, edges = _collect_graph()
    unexpected: list[str] = []
    for edge in edges:
        if not edge.dynamic:
            continue
        if (edge.src, edge.dst) in DEPRECATED_DYNAMIC_CORE_SHIMS:
            continue
        rel = edge.file_path.relative_to(SRC_ROOT.parent)
        unexpected.append(
            f"{rel}:L{edge.lineno} {edge.src} -> {edge.dst} ({', '.join(edge.imported_names)})"
        )
    assert unexpected == [], (
        "Found unallowlisted dynamic vibewhl import(s) (use typed hooks in core._hooks instead):\n"
        + "\n".join(f"  - {u}" for u in sorted(unexpected))
    )


def test_dynamic_import_ast_gate_catches_importlib_dunder_import_and_sys_modules(
    tmp_path: Path,
) -> None:
    """Synthetic fixture verifying dynamic import AST scanner catches all three bypasses."""
    known = _discover_modules()
    fixture = tmp_path / "sneaky.py"
    fixture.write_text(
        "import importlib\n"
        "import sys\n"
        "def f():\n"
        "    importlib.import_module('vibewhl.core.buffer')\n"
        "    __import__('vibewhl.core.timeline')\n"
        "    sys.modules.get('vibewhl.core.pattern')\n"
        "    sys.modules['vibewhl.core.stream']\n",
        encoding="utf-8",
    )
    edges = _extract_runtime_imports(fixture, "vibewhl.theory.sneaky", known)
    targets = {e.dst for e in edges if e.dynamic}
    assert targets == {
        "vibewhl.core.buffer",
        "vibewhl.core.timeline",
        "vibewhl.core.pattern",
        "vibewhl.core.stream",
    }


def test_zero_private_instruments_to_fx_and_zero_fx_to_instruments() -> None:
    """Peer Layer 2 rules: no private instruments->fx imports and no fx->instruments imports."""
    _, edges = _collect_graph()
    violations: list[str] = []
    for edge in edges:
        ls = _layer_of(edge.src)
        ld = _layer_of(edge.dst)
        rel = edge.file_path.relative_to(SRC_ROOT.parent)
        if ls == "fx" and ld == "instruments":
            violations.append(
                f"{rel}:L{edge.lineno} [fx -> instruments] {edge.src} -> {edge.dst}"
            )
        elif ls == "instruments" and ld == "fx":
            private_names = [
                n
                for n in edge.imported_names
                if n.startswith("_") or edge.dst.rsplit(".", 1)[-1].startswith("_")
            ]
            if private_names:
                violations.append(
                    f"{rel}:L{edge.lineno} [private instruments -> fx] {edge.src} -> {edge.dst} "
                    f"({', '.join(private_names)})"
                )
    assert violations == [], (
        f"Found {len(violations)} forbidden peer Layer 2 import(s):\n"
        + "\n".join(f"  - {v}" for v in sorted(violations))
    )


def test_theory_import_does_not_load_core() -> None:
    """Importing vibewhl.theory and its core primitives must not pull in vibewhl.core."""
    code = (
        "import sys\n"
        "import vibewhl.theory as theory\n"
        "from vibewhl.theory import Chord, Key, MeterMap, TuningSystem, apply_groove\n"
        "from vibewhl.theory.events import NoteEvent\n"
        "bad = sorted(m for m in sys.modules if m == 'vibewhl.core' or m.startswith('vibewhl.core.'))\n"
        "assert not bad, f'vibewhl.theory loaded core modules: {bad}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"


def test_core_presets_import_does_not_eagerly_load_backends() -> None:
    """Importing vibewhl.core.presets schemas must not eagerly load fx or instruments."""
    code = (
        "import sys\n"
        "from vibewhl.core.presets import Preset, FXStageSpec, NoteSpec, save_preset, load_preset\n"
        "bad = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m == 'vibewhl.fx' or m.startswith('vibewhl.fx.')\n"
        "    or m == 'vibewhl.instruments' or m.startswith('vibewhl.instruments.')\n"
        ")\n"
        "assert not bad, f'vibewhl.core.presets eagerly loaded backends: {bad}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"


def test_adr0005_dawdreamer_imported_before_numba_or_librosa() -> None:
    """ADR 0005: vibewhl/__init__.py must import dawdreamer or install the LLVM import guard before numba/librosa."""
    init_path = PKG_ROOT / "__init__.py"
    src = init_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(init_path))
    dawdreamer_line: int | None = None
    forbidden_before: list[tuple[int, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "dawdreamer" and dawdreamer_line is None:
                    dawdreamer_line = node.lineno
                elif alias.name in ("numba", "librosa") and dawdreamer_line is None:
                    forbidden_before.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".", 1)[0]
            if root_mod in ("numba", "librosa") and dawdreamer_line is None:
                forbidden_before.append((node.lineno, node.module))
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_install_llvm_import_guard"
            and dawdreamer_line is None
        ):
            dawdreamer_line = node.lineno
    assert dawdreamer_line is not None, (
        "vibewhl/__init__.py must import dawdreamer or call _install_llvm_import_guard() at top level"
    )
    assert forbidden_before == [], (
        f"numba/librosa imported before dawdreamer: {forbidden_before}"
    )
