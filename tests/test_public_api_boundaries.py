"""Contract tests for ADR 0011 public API module boundaries, facade parity, and ADR 0005."""

from __future__ import annotations

import ast
import importlib
import re
import subprocess
import sys
import tomllib
import warnings
from pathlib import Path

import pytest

import vibewhl
import vibewhl.assembly as assembly_pkg
import vibewhl.assets as assets_mod
import vibewhl.core as core_pkg
import vibewhl.fx as fx_pkg
import vibewhl.instruments as instruments_pkg
import vibewhl.theory as theory_pkg

REPO_ROOT = Path(__file__).resolve().parent.parent
CANONICAL_SUBPACKAGES = {
    "vibewhl.assembly": assembly_pkg,
    "vibewhl.core": core_pkg,
    "vibewhl.fx": fx_pkg,
    "vibewhl.instruments": instruments_pkg,
    "vibewhl.theory": theory_pkg,
}
CANONICAL_REDIRECT_TARGETS = frozenset((*CANONICAL_SUBPACKAGES, "vibewhl.assets"))


def test_adr0011_exists_and_documents_policy() -> None:
    adr_path = REPO_ROOT / "docs" / "adr" / "0011-public-api-module-boundaries.md"
    assert adr_path.is_file(), "ADR 0011 must exist"
    text = adr_path.read_text(encoding="utf-8")
    for required in (
        "vibewhl.assembly",
        "vibewhl.core",
        "vibewhl.fx",
        "vibewhl.instruments",
        "vibewhl.theory",
        "vibewhl.assets",
        "vibewhl.cli",
        "v0.4.0",
        "ADR 0005",
    ):
        assert required in text, f"ADR 0011 missing required reference {required!r}"


def test_deprecated_root_exports_only_target_canonical_facades() -> None:
    targets = set(vibewhl._DEPRECATED_EXPORTS.values())
    assert targets <= CANONICAL_REDIRECT_TARGETS, (
        f"Non-canonical targets in _DEPRECATED_EXPORTS: {sorted(targets - CANONICAL_REDIRECT_TARGETS)}"
    )
    for symbol, target_mod_name in vibewhl._DEPRECATED_EXPORTS.items():
        target_mod = importlib.import_module(target_mod_name)
        if target_mod_name in CANONICAL_SUBPACKAGES:
            declared = set(target_mod.__all__) | set(
                getattr(target_mod, "_DEPRECATED_ALIASES", ())
            )
            assert symbol in declared, (
                f"{symbol!r} redirected to {target_mod_name!r} but missing from its __all__ or _DEPRECATED_ALIASES"
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            resolved = hasattr(target_mod, symbol)
        assert resolved, (
            f"{symbol!r} redirected to {target_mod_name!r} but not resolvable there"
        )


def test_subpackage_facades_are_acyclic_and_namespace_scoped() -> None:
    """Each canonical subpackage must only lazily export symbols from its own subpackage or allowed downward targets."""
    allowed_downward_reexports = {
        ("vibewhl.core", "vibewhl.theory.meter"),
        ("vibewhl.fx", "vibewhl.core.dsp"),
    }
    for pkg_name, pkg in CANONICAL_SUBPACKAGES.items():
        prefix = f"{pkg_name}."
        for symbol, source_mod in pkg._LAZY_IMPORTS.items():
            if (pkg_name, source_mod) in allowed_downward_reexports:
                continue
            assert source_mod.startswith(prefix), (
                f"Cross-layer re-export in {pkg_name}: {symbol!r} -> {source_mod!r}"
            )
        assert set(pkg.__all__) == set(pkg._LAZY_IMPORTS), (
            f"{pkg_name}.__all__ and _LAZY_IMPORTS are out of sync"
        )

    assert "MidiFXChain" not in fx_pkg.__all__
    assert "MidiFXStage" not in fx_pkg.__all__
    for name in ("MidiFXChain", "MidiFXStage"):
        with pytest.warns(DeprecationWarning, match=r"vibewhl\.core"):
            obj = getattr(fx_pkg, name)
        assert obj is getattr(core_pkg, name)


def test_canonical_facades_cover_required_analysis_foley_and_genre_symbols() -> None:
    for sym in (
        "AudioAnalysisReport",
        "AudioAnalyzer",
        "ReportDiff",
        "analyze_audio",
        "compare_reports",
    ):
        assert sym in core_pkg.__all__
        assert hasattr(core_pkg, sym)

    for sym in (
        "bed_squeak",
        "sparkle_chime",
        "water_drop",
        "GENRE_PALETTES",
        "GenrePalette",
        "ensure_genre_banks",
        "get_genre_palette",
        "plan_genre_banks",
    ):
        assert sym in instruments_pkg.__all__
        assert hasattr(instruments_pkg, sym)

    assert "configure_genre_console" not in instruments_pkg.__all__
    assert "configure_genre_console" in instruments_pkg._DEPRECATED_ALIASES
    assert hasattr(instruments_pkg, "configure_genre_console")

    # Every active root export (except __version__) must also be reachable from a canonical subpackage
    all_subpkg_symbols = (
        set(assembly_pkg.__all__)
        | set(core_pkg.__all__)
        | set(fx_pkg.__all__)
        | set(instruments_pkg.__all__)
        | set(theory_pkg.__all__)
        | set(dir(assets_mod))
    )
    for sym in vibewhl.__all__:
        if sym == "__version__":
            continue
        assert sym in all_subpkg_symbols, (
            f"Root export {sym!r} missing from canonical subpackages"
        )


@pytest.mark.parametrize(
    ("shim_module", "expected_replacement"),
    [
        ("vibewhl.analysis", "vibewhl.core"),
        ("vibewhl.foley", "vibewhl.instruments"),
        ("vibewhl.genres", "vibewhl.instruments"),
    ],
)
def test_deprecated_top_level_shims_emit_deprecation_warning_on_import(
    shim_module: str,
    expected_replacement: str,
) -> None:
    code = (
        "import importlib, warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always', DeprecationWarning)\n"
        f"    mod = importlib.import_module({shim_module!r})\n"
        "    assert mod.__all__\n"
        "msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]\n"
        f"assert any({expected_replacement!r} in m and 'v0.4.0' in m for m in msgs), (\n"
        "    f'Expected DeprecationWarning naming replacement and v0.4.0, got: {msgs}'\n"
        ")\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{shim_module} check failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


def test_fallback_version_matches_pyproject_toml() -> None:
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    declared_version = pyproject["project"]["version"]
    init_text = (REPO_ROOT / "src" / "vibewhl" / "__init__.py").read_text(
        encoding="utf-8"
    )
    match = re.search(r'(?:__version__|value)\s*=\s*"(\d+\.\d+\.\d+[^"]*)"', init_text)
    assert match is not None, (
        "Could not find fallback __version__ in src/vibewhl/__init__.py"
    )
    assert match.group(1) == declared_version
    assert vibewhl.__version__ == declared_version


def test_sampler_import_preserves_adr0005_and_lazy_librosa() -> None:
    code = (
        "import sys\n"
        "import vibewhl.instruments.sampler\n"
        "assert 'librosa' not in sys.modules, 'sampler must not eagerly import librosa'\n"
        "guards = [f for f in sys.meta_path if getattr(f, '_vibewhl_llvm_guard', False)]\n"
        "assert len(guards) == 1, 'ADR 0005 LLVM import guard must be installed'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"sampler lazy check failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


def test_no_deprecated_root_imports_remain_in_tests() -> None:
    deprecated = set(vibewhl._DEPRECATED_EXPORTS)
    offenders: list[str] = []
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "vibewhl":
                for alias in node.names:
                    if alias.name in deprecated:
                        offenders.append(f"{path.name}:{node.lineno}:{alias.name}")
    assert not offenders, f"Deprecated top-level imports remain in tests/: {offenders}"


def _extract_type_checking_imports(init_path: Path) -> set[str]:
    """Extract all symbol names imported inside top-level `if TYPE_CHECKING:` blocks."""
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.If) and (
            (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING")
            or (
                isinstance(node.test, ast.Attribute)
                and node.test.attr == "TYPE_CHECKING"
            )
        ):
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom):
                    for alias in stmt.names:
                        names.add(alias.asname or alias.name)
    return names


def test_subpackage_facades_type_checking_lazy_all_ast_parity() -> None:
    """Every canonical subpackage must keep __all__, _LAZY_IMPORTS, and TYPE_CHECKING in exact parity."""
    for pkg_name, pkg in CANONICAL_SUBPACKAGES.items():
        pkg_file = Path(pkg.__file__ or "")
        assert pkg_file.is_file(), f"Missing __init__.py for {pkg_name}"
        tc_names = _extract_type_checking_imports(pkg_file)
        all_names = set(pkg.__all__)
        lazy_names = set(pkg._LAZY_IMPORTS)
        assert all_names == lazy_names, (
            f"{pkg_name}: __all__ != _LAZY_IMPORTS "
            f"(diff: {sorted(all_names ^ lazy_names)})"
        )
        assert tc_names == all_names, (
            f"{pkg_name}: TYPE_CHECKING imports != __all__ "
            f"(missing from TYPE_CHECKING: {sorted(all_names - tc_names)}, "
            f"extra in TYPE_CHECKING: {sorted(tc_names - all_names)})"
        )


def test_core_has_no_transitive_upward_assembly_reexports_and_deprecates_17_symbols() -> (
    None
):
    """Layer-1 vibewhl.core must not expose Layer-3 assembly symbols in __all__/_LAZY_IMPORTS."""
    for sym, mod_name in core_pkg._LAZY_IMPORTS.items():
        assert not mod_name.startswith("vibewhl.assembly"), (
            f"Upward re-export in vibewhl.core._LAZY_IMPORTS: {sym!r} -> {mod_name!r}"
        )
        mod = importlib.import_module(mod_name)
        compat = getattr(mod, "_COMPAT_ASSEMBLY_EXPORTS", frozenset())
        assert sym not in compat, (
            f"Transitive upward re-export in vibewhl.core: {sym!r} via {mod_name!r}"
        )

    assert len(core_pkg._DEPRECATED_EXPORTS) == 17
    for sym, target in core_pkg._DEPRECATED_EXPORTS.items():
        assert target == "vibewhl.assembly"
        assert sym not in core_pkg.__all__
        assert sym not in core_pkg._LAZY_IMPORTS
        with pytest.warns(
            DeprecationWarning,
            match=r"vibewhl\.assembly.*v0\.4\.0|v0\.4\.0.*vibewhl\.assembly",
        ):
            val = getattr(core_pkg, sym)
        assert val is getattr(assembly_pkg, sym)


def test_core_exports_playback_and_stream_default_48000() -> None:
    import inspect

    for sym in ("play_audio", "detect_playback_backends", "PlaybackResult"):
        assert sym in core_pkg.__all__
        assert hasattr(core_pkg, sym)

    sig = inspect.signature(core_pkg._lazy_stream_read_all)
    assert sig.parameters["target_sample_rate"].default == 48000


def test_backfilled_facade_exports_and_spectral_preset_contract() -> None:
    """Item #30: verify backfilled fx/core/theory/assembly exports and additive SpectralSynth preset."""
    for sym in (
        "bitcrusher",
        "tremolo",
        "flanger",
        "lofi",
        "resonant_filter",
        "bass_booster",
        "waveshaper",
        "slew_distortion",
        "lomm",
        "dispersion",
        "frequency_shifter",
        "stereo_matrix",
        "multitap_echo",
        "preset_from_fx_chain",
        "build_fx_chain_from_preset",
    ):
        assert sym in fx_pkg.__all__, f"{sym} missing from vibewhl.fx.__all__"
        assert hasattr(fx_pkg, sym), f"{sym} not resolvable on vibewhl.fx"

    for sym in (
        "MidiFXStageSpec",
        "MacroBindingSpec",
        "RackLayerSpec",
        "export_buffer",
        "MidiExportResult",
        "StreamingDitherer",
        "MacroRouteDisabledError",
        "preset_from_midi_fx_chain",
        "build_midi_fx_chain_from_preset",
        "AssetNotFoundError",
        "DSPExecutionError",
        "LookupValidationError",
        "TypeValidationError",
    ):
        assert sym in core_pkg.__all__, f"{sym} missing from vibewhl.core.__all__"
        assert hasattr(core_pkg, sym), f"{sym} not resolvable on vibewhl.core"

    for sym in ("preset_from_midi_fx_chain", "build_midi_fx_chain_from_preset"):
        assert sym in assembly_pkg.__all__, (
            f"{sym} missing from vibewhl.assembly.__all__"
        )
        assert hasattr(assembly_pkg, sym), f"{sym} not resolvable on vibewhl.assembly"

    for sym in ("NoteEvent", "NoteExpression"):
        assert sym in theory_pkg.__all__, f"{sym} missing from vibewhl.theory.__all__"
        assert hasattr(theory_pkg, sym), f"{sym} not resolvable on vibewhl.theory"

    from vibewhl.assembly.presets import build_instrument_from_preset
    from vibewhl.instruments.spectral_synth import SpectralSynth

    # Default additive SpectralSynth must round-trip with allow_external_paths=False
    synth = SpectralSynth()
    preset = synth.to_preset(name="additive_default")
    rebuilt = build_instrument_from_preset(preset, allow_external_paths=False)
    assert isinstance(rebuilt, SpectralSynth)

    # Non-empty external params["source"] remains strictly path-gated
    bad_preset = preset.model_copy(
        update={"params": {**preset.params, "source": "/etc/passwd"}}
    )
    with pytest.raises(ValueError, match="external or unknown"):
        build_instrument_from_preset(bad_preset, allow_external_paths=False)


def test_sfx_template_and_scaffold_session_default_filename(tmp_path: Path) -> None:
    """Item #30: _SFX_TEMPLATE imports from vibewhl.instruments and scaffold_session defaults to song.py."""
    from vibewhl.cli_templates import _SFX_TEMPLATE, scaffold_session

    assert "from vibewhl.instruments import render_drum_preset" in _SFX_TEMPLATE
    assert (
        "from vibewhl.instruments.drum_kit import render_drum_preset"
        not in _SFX_TEMPLATE
    )
    out = scaffold_session(tmp_path, template="sfx")
    assert out.name == "song.py"
    assert out.is_file()


@pytest.mark.parametrize(
    ("core_mod_name", "symbol", "canonical_mod_name"),
    [
        ("vibewhl.core.presets", "_build_chain_from_specs", "vibewhl.fx.presets"),
        ("vibewhl.core.presets", "_fx_chain_to_specs", "vibewhl.fx.presets"),
        (
            "vibewhl.core.presets",
            "_validate_preset_paths",
            "vibewhl.instruments._preset_validation",
        ),
        (
            "vibewhl.core.presets",
            "_validate_preset_source",
            "vibewhl.instruments._preset_validation",
        ),
        ("vibewhl.core.presets", "build_fx_chain_from_preset", "vibewhl.fx.presets"),
        (
            "vibewhl.core.presets",
            "build_instrument_from_preset",
            "vibewhl.assembly.presets",
        ),
        ("vibewhl.core.presets", "fx_chain_to_specs", "vibewhl.fx.presets"),
        ("vibewhl.core.presets", "preset_from_fx_chain", "vibewhl.fx.presets"),
        ("vibewhl.core.catalog", "CATALOG_EFFECT_KINDS", "vibewhl.assembly.catalog"),
        ("vibewhl.core.catalog", "effect_catalog", "vibewhl.assembly.catalog"),
        ("vibewhl.core.catalog", "export_catalog", "vibewhl.assembly.catalog"),
        ("vibewhl.core.catalog", "instrument_catalog", "vibewhl.assembly.catalog"),
        ("vibewhl.core.catalog", "midi_fx_catalog", "vibewhl.assembly.catalog"),
        ("vibewhl.core.catalog", "soundbank_catalog", "vibewhl.assembly.catalog"),
        ("vibewhl.core.registry", "InstrumentRegistry", "vibewhl.assembly.registry"),
        (
            "vibewhl.core.registry",
            "get_instrument_registry",
            "vibewhl.assembly.registry",
        ),
        ("vibewhl.core.workflow", "create_studio_session", "vibewhl.assembly.workflow"),
    ],
)
def test_deprecated_core_shims_warn_without_caching_and_match_canonical(
    core_mod_name: str,
    symbol: str,
    canonical_mod_name: str,
) -> None:
    core_mod = importlib.import_module(core_mod_name)
    canonical_mod = importlib.import_module(canonical_mod_name)
    expected = getattr(canonical_mod, symbol)

    # First access must warn and NOT cache in module __dict__
    with pytest.warns(DeprecationWarning, match=re.escape(canonical_mod_name)) as rec1:
        val1 = getattr(core_mod, symbol)
    assert val1 is expected
    assert any("v0.4.0" in str(w.message) for w in rec1)
    assert symbol not in vars(core_mod)

    # Second access must warn again
    with pytest.warns(DeprecationWarning, match=r"v0\.4\.0"):
        val2 = getattr(core_mod, symbol)
    assert val2 is expected


@pytest.mark.parametrize(
    ("shim_module", "canonical_module"),
    [
        ("vibewhl.core.session", "vibewhl.assembly.session"),
        ("vibewhl.core.dawproject", "vibewhl.assembly.dawproject"),
    ],
)
def test_deprecated_core_assembly_shims_warn_and_preserve_identity(
    shim_module: str,
    canonical_module: str,
) -> None:
    code = (
        "import importlib, warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always', DeprecationWarning)\n"
        f"    shim = importlib.import_module({shim_module!r})\n"
        f"    canonical = importlib.import_module({canonical_module!r})\n"
        "    assert shim is canonical, 'shim must preserve exact module identity'\n"
        "msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]\n"
        f"assert any({canonical_module!r} in m and 'v0.4.0' in m for m in msgs), (\n"
        "    f'Expected DeprecationWarning naming canonical module and v0.4.0, got: {msgs}'\n"
        ")\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{shim_module} check failed:\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


def test_deprecated_facade_aliases_hidden_from_all_and_catalog() -> None:
    from vibewhl.assembly.catalog import subsystem_catalog

    for sym in (
        "humanize_notes",
        "transcribe_drums",
        "transcribe_harmony",
        "transcribe_melody",
    ):
        assert sym not in core_pkg.__all__
        assert sym not in core_pkg._LAZY_IMPORTS
        assert sym in core_pkg._DEPRECATED_ALIASES
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            obj = getattr(core_pkg, sym)
        assert callable(obj)
        assert caught == []
        assert sym not in vars(core_pkg)

    assert "configure_genre_console" not in instruments_pkg.__all__
    assert "configure_genre_console" not in instruments_pkg._LAZY_IMPORTS
    assert "configure_genre_console" in instruments_pkg._DEPRECATED_ALIASES
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        fn = instruments_pkg.configure_genre_console
    assert callable(fn)
    assert caught == []
    assert "configure_genre_console" not in vars(instruments_pkg)

    transcription_refs = set(subsystem_catalog()["transcription"]["symbols"])
    assert "vibewhl.core.musical_analysis.transcribe_melody" not in transcription_refs
    assert "vibewhl.core.musical_analysis.transcribe_drums" not in transcription_refs


def test_deprecated_module_exports_hidden_from_all_and_dir_but_still_importable() -> (
    None
):
    import vibewhl.assembly.workflow as assembly_workflow
    import vibewhl.core.midi_fx as midi_fx_mod
    import vibewhl.core.workflow as core_workflow
    from vibewhl.core import musical_analysis
    from vibewhl.fx import studio_chains

    humanize_attr = "humanize_notes"
    canonical_humanize = getattr(midi_fx_mod, humanize_attr)
    for mod in (core_workflow, assembly_workflow):
        assert humanize_attr not in mod.__all__
        assert humanize_attr not in dir(mod)
        assert humanize_attr not in vars(mod)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            resolved = getattr(mod, humanize_attr)
        assert resolved is canonical_humanize
        assert caught == []
        assert humanize_attr not in vars(mod)

    for sym in (
        "audio_to_midi",
        "transcribe_drums",
        "transcribe_harmony",
        "transcribe_melody",
    ):
        assert sym not in musical_analysis.__all__
        assert sym not in dir(musical_analysis)
        assert callable(getattr(musical_analysis, sym))

    assert "CHANNEL_CHAIN_PRESETS" not in studio_chains.__all__
    assert "get_channel_chain" not in studio_chains.__all__
    assert "CHANNEL_CHAIN_PRESETS" not in dir(studio_chains)
    assert "get_channel_chain" not in dir(studio_chains)
    assert callable(studio_chains.get_channel_chain)
    with pytest.warns(DeprecationWarning, match="TRACK_CHAIN_PRESETS"):
        assert studio_chains.CHANNEL_CHAIN_PRESETS is studio_chains.TRACK_CHAIN_PRESETS
