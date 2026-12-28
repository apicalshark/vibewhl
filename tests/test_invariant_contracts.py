"""Fast, offline CI contract tests preventing spec, ADR, and runtime invariant drift.

Verifies without network calls or audio synthesis (< 2s):
1. ``pyproject.toml`` version matches ``src/vibewhl/__init__.py`` fallback ``__version__``.
2. ``pyproject.toml`` core, optional, and dev dependencies match ``SPEC.md`` (no nonexistent extras).
3. ``docs/adr/`` has uniform ``## Status`` headers, complete ``README.md`` index coverage,
   documented skipped ``0004`` slot, ADR 0002 / ADR 0012 opt-in FluidSynth contract,
   and accurate ADR 0007 / ADR 0009 invariants.
4. ``reference/`` forbids ``~/.cache/`` recommendations.
5. Mastering invariants (``8x`` ``soxr`` ``VHQ`` and ``±0.15 LU``) agree across specs,
   agent rules, reference docs, and ``fx/master.py``.
6. Catalog counts (live ``effect_catalog()``, ``instrument_catalog()``, ``MASTER_LOOKS``,
   ``SYNTH_PRESETS``) and shipped Phase 6 ``TODO.md`` items stay reconciled.
"""

from __future__ import annotations

import ast
import inspect
import re
import tomllib
from pathlib import Path

from vibewhl.assembly.catalog import effect_catalog, instrument_catalog
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.stream import AudioStreamReader, read_audio_file
from vibewhl.fx.master import MASTER_LOOKS, master_bus, measure_true_peak_dbtp
from vibewhl.instruments.faust_synths import SYNTH_PRESETS
from vibewhl.instruments.soundfont import SoundFont

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
INIT_PATH = REPO_ROOT / "src" / "vibewhl" / "__init__.py"
MASTER_PATH = REPO_ROOT / "src" / "vibewhl" / "fx" / "master.py"
SPEC_PATH = REPO_ROOT / "SPEC.md"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"
README_PATH = REPO_ROOT / "README.md"
DEV_RULES_PATH = REPO_ROOT / ".agents" / "rules" / "vibewhl-dev.md"
TODO_PATH = REPO_ROOT / "TODO.md"
ADR_DIR = REPO_ROOT / "docs" / "adr"
REFERENCE_DIR = REPO_ROOT / "reference"


def _load_pyproject() -> dict:
    return tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))


def _extract_fallback_version(init_source: str) -> str:
    """Extract the fallback ``__version__`` literal assigned inside ``except PackageNotFoundError``."""
    tree = ast.parse(init_source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id in {"__version__", "value"}
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    return stmt.value.value
    raise AssertionError(
        "Could not find fallback __version__ assignment in src/vibewhl/__init__.py"
    )


def test_fallback_version_matches_pyproject() -> None:
    """Fallback __version__ in src/vibewhl/__init__.py matches pyproject.toml version."""
    pyproject_version = _load_pyproject()["project"]["version"]
    fallback_version = _extract_fallback_version(INIT_PATH.read_text(encoding="utf-8"))
    assert fallback_version == pyproject_version, (
        f"Fallback __version__ ({fallback_version!r}) in src/vibewhl/__init__.py "
        f"drifted from pyproject.toml ({pyproject_version!r})"
    )


def test_spec_dependencies_match_pyproject() -> None:
    """SPEC.md lists all core, optional, and dev dependencies from pyproject.toml."""
    data = _load_pyproject()
    core_deps: list[str] = data["project"]["dependencies"]
    dev_deps: list[str] = data["dependency-groups"]["dev"]
    optional_deps: dict[str, list[str]] = data["project"].get(
        "optional-dependencies", {}
    )

    spec_text = SPEC_PATH.read_text(encoding="utf-8")

    assert set(optional_deps) <= {"fluidsynth"}, (
        f"Unexpected optional-dependencies in pyproject.toml: {sorted(optional_deps)}"
    )
    for forbidden in ("fast-sf2", "pyTinySoundFont"):
        assert forbidden not in spec_text, (
            f"SPEC.md must not reference nonexistent extra/package '{forbidden}'"
        )

    for dep in core_deps:
        assert f"`{dep}`" in spec_text, (
            f"Core dependency '{dep}' from pyproject.toml is missing from SPEC.md"
        )
    for extra_name, extra_deps in optional_deps.items():
        assert f"`{extra_name}`" in spec_text, (
            f"Optional extra '{extra_name}' from pyproject.toml is missing from SPEC.md"
        )
        for dep in extra_deps:
            assert f"`{dep}`" in spec_text, (
                f"Optional dependency '{dep}' from pyproject.toml is missing from SPEC.md"
            )
    for dep in dev_deps:
        assert f"`{dep}`" in spec_text, (
            f"Dev dependency '{dep}' from pyproject.toml is missing from SPEC.md"
        )


def test_adr_governance_status_and_index() -> None:
    """All ADRs have ## Status headers, appear in docs/adr/README.md, and document ADR 0004 & 0012."""
    index_path = ADR_DIR / "README.md"
    assert index_path.is_file(), "docs/adr/README.md ADR index is missing"
    index_text = index_path.read_text(encoding="utf-8")

    adr_files = sorted(ADR_DIR.glob("[0-9][0-9][0-9][0-9]-*.md"))
    assert adr_files, "Expected numbered ADR markdown files in docs/adr/"

    for adr_file in adr_files:
        text = adr_file.read_text(encoding="utf-8")
        status_match = re.search(r"^## Status\s*\n+([^\n#]+)", text, flags=re.MULTILINE)
        assert status_match is not None, (
            f"{adr_file.name} is missing a '## Status' section"
        )
        status_line = status_match.group(1).strip()
        assert status_line.startswith(
            ("Accepted", "Superseded", "Proposed", "Deprecated")
        ), f"{adr_file.name} has unrecognized status line: {status_line!r}"
        assert adr_file.name in index_text, (
            f"{adr_file.name} is not indexed in docs/adr/README.md"
        )

    # Skipped 0004 slot must be explicitly documented in the index
    assert "0004" in index_text and "skipped" in index_text.lower(), (
        "docs/adr/README.md must document the skipped 0004 ADR slot"
    )

    # ADR 0002 references ADR 0012 for opt-in fluidsynth, and SoundFont defaults to meltysynth
    adr_0002 = (ADR_DIR / "0002-vendored-meltysynth-over-pypi-sf2.md").read_text(
        encoding="utf-8"
    )
    assert "0012" in adr_0002, (
        "ADR 0002 must reference ADR 0012 for opt-in --extra fluidsynth"
    )

    adr_0012_files = list(ADR_DIR.glob("0012-*.md"))
    assert len(adr_0012_files) == 1, (
        "Expected ADR 0012 documenting optional host binaries"
    )
    adr_0012 = adr_0012_files[0].read_text(encoding="utf-8")
    for backend_name in ("fluidsynth", "meltysynth"):
        assert backend_name in adr_0012, (
            f"ADR 0012 missing SoundFont backend '{backend_name}'"
        )

    # Verify SoundFont runtime signature matches documented backends and default
    sf_sig = inspect.signature(SoundFont.__init__)
    backend_ann = str(sf_sig.parameters["backend"].annotation)
    assert sf_sig.parameters["backend"].default == "meltysynth"
    for backend_name in ("auto", "fluidsynth", "meltysynth"):
        assert backend_name in backend_ann, (
            f"SoundFont.__init__ backend annotation missing '{backend_name}': {backend_ann}"
        )

    # ADR 0007 preset count matches live SYNTH_PRESETS
    adr_0007 = (ADR_DIR / "0007-pure-python-sfz-and-curated-cinema-banks.md").read_text(
        encoding="utf-8"
    )
    assert f"`{len(SYNTH_PRESETS)}` `SYNTH_PRESETS`" in adr_0007, (
        f"ADR 0007 should reflect {len(SYNTH_PRESETS)} SYNTH_PRESETS"
    )

    # ADR 0009 references get_assets_dir() 4-step precedence
    adr_0009 = (
        ADR_DIR / "0009-world-music-primitives-and-dawproject-interchange.md"
    ).read_text(encoding="utf-8")
    assert "get_assets_dir()" in adr_0009 and "platformdirs" in adr_0009, (
        "ADR 0009 must reference get_assets_dir() 4-step precedence ending in platformdirs"
    )


def test_reference_docs_forbid_dot_cache() -> None:
    """Reference docs must not recommend ~/.cache/ storage paths."""
    md_files = sorted(REFERENCE_DIR.glob("*.md"))
    assert md_files, "Expected markdown files under reference/"
    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8")
        assert "~/.cache/" not in text, (
            f"{md_file.relative_to(REPO_ROOT)} contains forbidden '~/.cache/' path"
        )


def test_mastering_invariants_across_docs_and_runtime() -> None:
    """Mastering docs and runtime code agree on 8x soxr VHQ true-peak and ±0.15 LU."""
    tp_sig = inspect.signature(measure_true_peak_dbtp)
    assert tp_sig.parameters["oversample"].default == 8
    assert tp_sig.parameters["quality"].default == "VHQ"

    mb_sig = inspect.signature(master_bus)
    assert mb_sig.parameters["tolerance_lufs"].default == 0.15

    # MasterPipeline.process_with_true_peak post-master checks must use oversample=8, quality="VHQ"
    master_src = MASTER_PATH.read_text(encoding="utf-8")
    master_tree = ast.parse(master_src)
    pipeline_cls = next(
        node
        for node in master_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MasterPipeline"
    )
    tp_calls = [
        node
        for node in ast.walk(pipeline_cls)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "measure_true_peak_dbtp"
    ]
    assert tp_calls, "Expected measure_true_peak_dbtp calls in MasterPipeline"
    for call in tp_calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        if "oversample" in kw:
            assert (
                isinstance(kw["oversample"], ast.Constant)
                and kw["oversample"].value == 8
            ), (
                f"master.py:{call.lineno} calls measure_true_peak_dbtp with non-8x oversample"
            )
        if "quality" in kw:
            assert (
                isinstance(kw["quality"], ast.Constant) and kw["quality"].value == "VHQ"
            ), (
                f"master.py:{call.lineno} calls measure_true_peak_dbtp with non-VHQ quality"
            )

    # master.py _apply_tp8_guard 0.25 dB threshold must match ADR 0003
    adr_0003 = (
        ADR_DIR / "0003-brickwall-limiter-and-two-pass-lufs-mastering.md"
    ).read_text(encoding="utf-8")
    assert "tp8_guard_margin_db = 0.25" in master_src, (
        "master.py missing expected tp8_guard_margin_db = 0.25 guard threshold"
    )
    assert "0.25 dB" in adr_0003, (
        "ADR 0003 must explicitly codify the 0.25 dB 8x VHQ guard threshold"
    )

    # Active docs must specify 8x/8× VHQ and ±0.15 LU, with no stale ±0.2 or 4x final TP claims
    doc_paths = [
        SPEC_PATH,
        AGENTS_PATH,
        README_PATH,
        DEV_RULES_PATH,
        REFERENCE_DIR / "dsp-and-fx-stack.md",
        REFERENCE_DIR / "README.md",
    ]
    stale_patterns = [
        (r"±\s*0\.2\b", "stale ±0.2 LUFS tolerance"),
        (
            r"(?<!/)4[x×]\s*`?soxr`?\s*(?:VHQ\s*)?(?:oversampl|BS\.1770|dBTP|True Peak)",
            "stale 4x soxr true-peak claim",
        ),
        (r"`soxr`\s*4[x×]", "stale soxr 4x true-peak claim"),
        (r"4x-Oversampled True Peak", "stale 4x-Oversampled True Peak heading"),
    ]
    for path in doc_paths:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        assert re.search(r"8[x×].*VHQ|VHQ.*8[x×]", text, flags=re.DOTALL), (
            f"{rel} is missing 8x VHQ mastering true-peak verification"
        )
        assert "0.15" in text, f"{rel} is missing ±0.15 LU loudness tolerance"
        for pat, desc in stale_patterns:
            assert not re.search(pat, text), (
                f"{rel} still contains {desc} (matched {pat!r})"
            )


def test_catalog_counts_and_roadmap_consistency() -> None:
    """Catalog counts and shipped Phase 6 interchange status are consistent across docs."""
    live_effects = len(effect_catalog())
    live_instruments = len(instrument_catalog())
    live_looks = len(MASTER_LOOKS)

    spec_text = SPEC_PATH.read_text(encoding="utf-8")
    readme_text = README_PATH.read_text(encoding="utf-8")
    todo_text = TODO_PATH.read_text(encoding="utf-8")

    # No stale 62 FX stages references
    assert "62 studio FX stages" not in readme_text
    assert "62 cataloged FX stages" not in spec_text
    assert f"{live_effects} studio FX stages" in readme_text
    assert f"{live_effects} cataloged FX stages" in spec_text
    assert f"{live_instruments} instruments" in spec_text

    # TODO.md MASTER_LOOKS count and Phase 6 completion
    assert "8 `MASTER_LOOKS`" not in todo_text
    assert f"{live_looks} `MASTER_LOOKS`" in todo_text

    phase6_match = re.search(
        r"^## Phase 6\b(.*?)(?:^## |\Z)", todo_text, flags=re.MULTILINE | re.DOTALL
    )
    assert phase6_match is not None, "TODO.md is missing Phase 6 section"
    phase6_text = phase6_match.group(1)
    assert "- [ ]" not in phase6_text, (
        "Shipped Phase 6 interchange items in TODO.md must be checked [x]"
    )
    assert phase6_text.count("- [x]") >= 3


def test_ffmpeg_opt_in_default_and_no_package_manager_strings() -> None:
    """FFmpeg fallback must default to keyword-only allow_ffmpeg=False with no apt/brew strings."""
    from vibewhl.assembly.presets import build_instrument_from_preset
    from vibewhl.assembly.session import Session
    from vibewhl.core.delivery import roundtrip_lossy_codec
    from vibewhl.fx.control_room import apply_control_room_dsp
    from vibewhl.instruments.sfz import SFZInstrument

    for fn, label in (
        (AudioStreamReader.__init__, "AudioStreamReader.__init__"),
        (read_audio_file, "read_audio_file"),
        (AudioBuffer.load_wav, "AudioBuffer.load_wav"),
        (SFZInstrument.from_preset, "SFZInstrument.from_preset"),
        (build_instrument_from_preset, "build_instrument_from_preset"),
        (roundtrip_lossy_codec, "roundtrip_lossy_codec"),
        (apply_control_room_dsp, "apply_control_room_dsp"),
        (Session.monitor, "Session.monitor"),
    ):
        sig = inspect.signature(fn)
        assert "allow_ffmpeg" in sig.parameters, (
            f"{label} missing allow_ffmpeg parameter"
        )
        param = sig.parameters["allow_ffmpeg"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY, (
            f"{label} allow_ffmpeg must be keyword-only"
        )
        assert param.default is False, f"{label} allow_ffmpeg must default to False"

    src_root = REPO_ROOT / "src" / "vibewhl"
    forbidden_re = re.compile(r"\b(?:apt(?:-get)?|brew)\s+install\b", re.IGNORECASE)
    violations: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        if "_vendor" in py_file.parts:
            continue
        text = py_file.read_text(encoding="utf-8")
        for match in forbidden_re.finditer(text):
            line_no = text.count("\n", 0, match.start()) + 1
            violations.append(
                f"{py_file.relative_to(REPO_ROOT)}:L{line_no}: {match.group(0)!r}"
            )
    assert not violations, (
        "System package manager install string(s) found under src/vibewhl/:\n"
        + "\n".join(violations)
    )


def _node_emits_deprecation_warning(node: ast.AST) -> bool:
    """Return True if an AST subtree references DeprecationWarning."""
    return any(
        isinstance(child, ast.Name)
        and child.id in {"DeprecationWarning", "VibewhlDeprecationWarning"}
        for child in ast.walk(node)
    )


def _is_module_level_deprecation_shim(tree: ast.Module) -> bool:
    """Return True if a module emits a DeprecationWarning at module level or in __getattr__."""
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name == "__getattr__" and _node_emits_deprecation_warning(stmt):
                return True
            continue
        if _node_emits_deprecation_warning(stmt):
            return True
    return False


_LEGACY_COMPAT_SHIMS = frozenset(
    {
        "src/vibewhl/core/catalog.py",
        "src/vibewhl/core/dawproject.py",
        "src/vibewhl/core/meter.py",
        "src/vibewhl/core/registry.py",
        "src/vibewhl/core/session.py",
        "src/vibewhl/core/workflow.py",
    }
)


def test_no_duplicate_public_functions_within_same_package() -> None:
    """Public sibling modules in the same package must not define duplicate top-level functions."""
    src_root = REPO_ROOT / "src" / "vibewhl"
    package_defs: dict[Path, dict[str, list[str]]] = {}

    for py_file in sorted(src_root.rglob("*.py")):
        if py_file.name.startswith("_") or "_vendor" in py_file.parts:
            continue
        rel_path = py_file.relative_to(REPO_ROOT).as_posix()
        if rel_path in _LEGACY_COMPAT_SHIMS:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        if _is_module_level_deprecation_shim(tree):
            continue

        seen_in_file: set[str] = set()
        pkg_dir = py_file.parent
        for stmt in tree.body:
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if stmt.name.startswith("_") or stmt.name in seen_in_file:
                continue
            # Explicit deprecation wrapper functions (e.g. core/musical_analysis.py:audio_to_midi)
            # are allowed to delegate to a canonical sibling.
            if _node_emits_deprecation_warning(stmt):
                continue
            seen_in_file.add(stmt.name)
            package_defs.setdefault(pkg_dir, {}).setdefault(stmt.name, []).append(
                rel_path
            )

    duplicates: list[str] = []
    for pkg_dir, fn_map in sorted(package_defs.items()):
        pkg_rel = pkg_dir.relative_to(REPO_ROOT).as_posix()
        for fn_name, files in sorted(fn_map.items()):
            if len(files) > 1:
                duplicates.append(
                    f"{pkg_rel}: duplicate public function '{fn_name}' in {files}"
                )

    assert not duplicates, (
        "Duplicate public top-level functions found across sibling modules:\n"
        + "\n".join(duplicates)
    )
