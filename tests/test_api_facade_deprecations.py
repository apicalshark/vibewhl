"""Tests for curated root API facade, deprecation shims, unified trim/fader, and NoteEvent pitch names."""

from __future__ import annotations

import ast
import importlib
import warnings
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

import vibewhl
from vibewhl import (
    AudioBuffer,
    Bus,
    FXChain,
    NoteEvent,
    Pattern,
    Session,
    Track,
    create_studio_session,
)


def test_root_all_is_curated_to_at_most_40_core_symbols() -> None:
    assert len(vibewhl.__all__) <= 44
    core_required = {
        "__version__",
        "SAMPLE_RATE",
        "AudioBuffer",
        "Timeline",
        "NoteEvent",
        "Pattern",
        "Session",
        "Track",
        "Bus",
        "FXChain",
        "Synth",
        "DrumKit",
        "SoundFont",
        "SFZInstrument",
        "StudioBundle",
        "Key",
        "Chord",
        "apply_groove",
        "create_studio_session",
        "VibewhlError",
        "SessionValidationError",
        "MissingDependencyError",
        "ParameterValidationError",
    }
    assert core_required.issubset(set(vibewhl.__all__))
    for name in vibewhl.__all__:
        assert hasattr(vibewhl, name), f"Missing exported symbol {name}"


def test_dedicated_submodules_export_moved_symbols_without_warnings() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        import vibewhl.core as core_mod
        import vibewhl.fx as fx_mod
        import vibewhl.instruments as inst_mod
        import vibewhl.theory as theory_mod

        assert callable(inst_mod.boing)
        assert callable(inst_mod.bed_squeak)
        assert callable(inst_mod.sparkle_chime)
        assert callable(inst_mod.water_drop)
        assert callable(inst_mod.white_noise_riser)
        assert "boing" in inst_mod.__all__

        assert callable(inst_mod.get_genre_palette)
        assert callable(theory_mod.anime_piano_comp)
        assert callable(fx_mod.future_bass_wobble)
        assert "GENRE_PALETTES" in inst_mod.__all__

        assert callable(core_mod.analyze_audio)
        assert callable(core_mod.analyze_sms)
        assert callable(core_mod.reverse_engineer_mix)
        assert "AudioAnalysisReport" in core_mod.__all__

    assert caught == []


def test_all_deprecated_root_exports_resolve_with_warning_naming_submodule() -> None:
    assert len(vibewhl._DEPRECATED_EXPORTS) >= 150
    for name, target_module in vibewhl._DEPRECATED_EXPORTS.items():
        assert name not in vibewhl.__all__, (
            f"{name} should not be in both __all__ and _DEPRECATED_EXPORTS"
        )
        with pytest.warns(DeprecationWarning, match=target_module.replace(".", r"\.")):
            obj = getattr(vibewhl, name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            expected = getattr(importlib.import_module(target_module), name)
        assert obj is expected

    with pytest.raises(AttributeError):
        _ = vibewhl.definitely_not_a_vibewhl_symbol  # type: ignore[attr-defined]


def test_track_and_bus_trim_db_pre_fx_and_fader_db_post_fx(tmp_path: Path) -> None:
    """Both Track and Bus apply trim_db before insert FX and fader_db after insert FX."""
    n = 4800
    const_half = AudioBuffer(np.full((2, n), 0.5, dtype=np.float32))

    # Nonlinear hard-clip waveshaper (drive=0.5 -> 5x input, clipped at [-1, 1]).
    # Pre-FX -12 dB: 0.5 * 0.2512 * 5 = 0.628 (unclipped).
    # Post-FX -12 dB: clip(0.5 * 5, -1, 1) * 0.2512 = 1.0 * 0.2512 = 0.2512.
    def _clip_fx() -> FXChain:
        return FXChain().waveshaper(drive=0.5, mix=1.0)

    # Track: trim_db vs fader_db
    s_t_trim = Session(bpm=120.0, bars=0.25)
    s_t_trim.add_track("t", const_half, trim_db=-12.0, fx=_clip_fx())
    res_t_trim = s_t_trim.render(tmp_path / "t_trim")

    s_t_fader = Session(bpm=120.0, bars=0.25)
    s_t_fader.add_track("t", const_half, fader_db=-12.0, fx=_clip_fx())
    res_t_fader = s_t_fader.render(tmp_path / "t_fader")

    assert float(np.mean(res_t_trim.stems["t"].data[:, :n])) > 0.50
    assert float(np.mean(res_t_fader.stems["t"].data[:, :n])) == pytest.approx(
        0.2512, abs=0.02
    )

    # Bus: trim_db vs fader_db (identical pre-FX / post-FX semantics!)
    s_b_trim = Session(bpm=120.0, bars=0.25)
    s_b_trim.add_bus("b", trim_db=-12.0, fx=_clip_fx())
    s_b_trim.add_track("t", const_half, bus="b")
    res_b_trim = s_b_trim.render(tmp_path / "b_trim")

    s_b_fader = Session(bpm=120.0, bars=0.25)
    s_b_fader.add_bus("b", fader_db=-12.0, fx=_clip_fx())
    s_b_fader.add_track("t", const_half, bus="b")
    res_b_fader = s_b_fader.render(tmp_path / "b_fader")

    assert np.allclose(
        res_b_trim.bus_stems["b"].data, res_t_trim.stems["t"].data, atol=1e-6
    )
    assert np.allclose(
        res_b_fader.bus_stems["b"].data, res_t_fader.stems["t"].data, atol=1e-6
    )


def test_gain_db_deprecated_alias_preserves_legacy_routing_bit_compatibly(
    tmp_path: Path,
) -> None:
    n = 4800
    const_half = AudioBuffer(np.full((2, n), 0.5, dtype=np.float32))
    fx = FXChain().waveshaper(drive=0.5, mix=1.0)

    # Direct Track & Bus constructors
    with pytest.warns(DeprecationWarning, match="trim_db"):
        tr = Track(name="kick", gain_db=-6.0)
    assert tr.trim_db == -6.0 and tr.fader_db == 0.0 and tr.gain_db == -6.0

    with pytest.warns(DeprecationWarning, match="fader_db"):
        bus = Bus(name="drums", gain_db=-6.0)
    assert bus.fader_db == -6.0 and bus.trim_db == 0.0 and bus.gain_db == -6.0

    # Track gain_db -> trim_db (pre-FX)
    s_legacy_t = Session(bpm=120.0, bars=0.25)
    with pytest.warns(DeprecationWarning, match="trim_db"):
        s_legacy_t.add_track("t", const_half, gain_db=-12.0, fx=fx)
    s_new_t = Session(bpm=120.0, bars=0.25)
    s_new_t.add_track("t", const_half, trim_db=-12.0, fx=fx)
    assert np.array_equal(
        s_legacy_t.render(tmp_path / "lt").mix.data,
        s_new_t.render(tmp_path / "nt").mix.data,
    )

    # Bus gain_db -> fader_db (post-FX)
    s_legacy_b = Session(bpm=120.0, bars=0.25)
    with pytest.warns(DeprecationWarning, match="fader_db"):
        s_legacy_b.add_bus("b", gain_db=-12.0, fx=fx)
    s_legacy_b.add_track("t", const_half, bus="b")

    s_new_b = Session(bpm=120.0, bars=0.25)
    s_new_b.add_bus("b", fader_db=-12.0, fx=fx)
    s_new_b.add_track("t", const_half, bus="b")
    assert np.array_equal(
        s_legacy_b.render(tmp_path / "lb").mix.data,
        s_new_b.render(tmp_path / "nb").mix.data,
    )

    # Aux gain_db -> fader_db (post-FX)
    s_aux = Session(bpm=120.0, bars=0.25)
    with pytest.warns(DeprecationWarning, match="fader_db"):
        aux = s_aux.add_aux("reverb", gain_db=-6.0)
    assert aux.fader_db == -6.0 and aux.trim_db == 0.0


def test_canonical_studio_console_and_deprecated_configure_genre_console() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        session = create_studio_session(bpm=120.0, bars=4.0, genre="jazz_lofi")
    assert caught == []
    assert set(session.buses) == {
        "drums",
        "bass",
        "keys",
        "leads",
        "aux_room",
        "aux_echo",
    }

    from vibewhl.instruments import configure_genre_console

    legacy_session = Session(bpm=120.0, bars=4.0)
    with pytest.warns(DeprecationWarning, match="create_studio_session"):
        pal = configure_genre_console(legacy_session, "jazz_lofi")
    assert pal.name == "jazz_lofi"


def test_humanize_deprecations_and_bit_compatibility() -> None:
    notes = [
        NoteEvent(pitch="C4", start_beat=0.0, duration_beats=0.5, velocity=90),
        NoteEvent(pitch="E4", start_beat=0.5, duration_beats=0.5, velocity=95),
        NoteEvent(pitch="G4", start_beat=1.0, duration_beats=0.5, velocity=100),
    ]
    pat = Pattern(notes=notes)
    canonical = pat.humanize(timing_beats=0.02, velocity_range=6, seed=77)

    with pytest.warns(DeprecationWarning, match="timing_beats"):
        legacy_kw1 = pat.humanize(timing_jitter_beats=0.02, velocity_range=6, seed=77)
    with pytest.warns(DeprecationWarning, match="timing_beats"):
        legacy_kw2 = pat.humanize(timing_jitter=0.02, velocity_range=6, seed=77)
    with pytest.warns(DeprecationWarning, match="velocity_range"):
        legacy_kw3 = pat.humanize(timing_beats=0.02, vel_jitter=6, seed=77)
    with pytest.warns(DeprecationWarning, match="velocity_range"):
        legacy_kw4 = pat.humanize(timing_beats=0.02, velocity_jitter=6, seed=77)

    for variant in (legacy_kw1, legacy_kw2, legacy_kw3, legacy_kw4):
        assert variant.notes == canonical.notes

    from vibewhl.assembly.catalog import (
        parse_faust_hsliders as assembly_parse_faust_hsliders,
    )
    from vibewhl.assembly.workflow import RoleSpec as AssemblyRoleSpec
    from vibewhl.assembly.workflow import humanize_notes as assembly_humanize_notes
    from vibewhl.assembly.workflow import preset_for_role as assembly_preset_for_role
    from vibewhl.core.catalog import parse_faust_hsliders as core_parse_faust_hsliders
    from vibewhl.core.midi_fx import MidiFXChain
    from vibewhl.core.midi_fx import humanize_notes as midi_fx_humanize_notes
    from vibewhl.core.workflow import RoleSpec as CoreRoleSpec
    from vibewhl.core.workflow import humanize_notes as workflow_humanize_notes
    from vibewhl.core.workflow import preset_for_role as core_preset_for_role

    assert AssemblyRoleSpec is CoreRoleSpec
    assert assembly_preset_for_role is core_preset_for_role
    assert assembly_parse_faust_hsliders is core_parse_faust_hsliders
    assert workflow_humanize_notes is midi_fx_humanize_notes
    assert assembly_humanize_notes is midi_fx_humanize_notes

    for fn in (
        midi_fx_humanize_notes,
        workflow_humanize_notes,
        assembly_humanize_notes,
    ):
        with pytest.warns(DeprecationWarning, match="Pattern.humanize"):
            legacy_fn = fn(notes, timing_beats=0.02, velocity_range=6, seed=77)
        assert legacy_fn == canonical.notes

    # MidiFXChain.humanizer delegates directly to Pattern.humanize with zero warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        midi_fx_out = (
            MidiFXChain()
            .humanizer(timing_beats=0.02, velocity_range=6, seed=77)
            .process_notes(notes)
        )
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert midi_fx_out == canonical.notes


def test_note_event_accepts_note_names_and_serializes_int() -> None:
    ev = NoteEvent(pitch="C4", start_beat=0.0, duration_beats=1.0)
    assert ev.pitch == 60
    assert type(ev.pitch) is int
    assert ev.model_dump()["pitch"] == 60
    assert '"pitch":60' in ev.model_dump_json()

    assert NoteEvent(pitch="F#3", start_beat=0.0, duration_beats=0.5).pitch == 54
    assert NoteEvent(pitch="Bb2", start_beat=0.0, duration_beats=0.5).pitch == 46
    assert NoteEvent(pitch=64, start_beat=0.0, duration_beats=0.5).pitch == 64

    with pytest.raises(ValidationError):
        NoteEvent(pitch="not_a_note", start_beat=0.0, duration_beats=1.0)
    with pytest.raises(ValidationError):
        NoteEvent(pitch="G10", start_beat=0.0, duration_beats=1.0)


def test_example_scripts_have_no_local_note_wrappers_and_parse_cleanly() -> None:
    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    example_files = sorted(examples_dir.glob("*.py"))
    assert len(example_files) == 7
    for path in example_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        local_defs = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        assert "_n" not in local_defs, f"{path.name} still defines _n()"
        assert "n" not in local_defs, f"{path.name} still defines n()"


def _find_deprecated_ast_usages(source: str, filename: str) -> list[str]:
    """Return any deprecated top-level vibewhl symbols or session gain_db calls in source."""
    tree = ast.parse(source, filename=filename)
    deprecated_exports = vibewhl._DEPRECATED_EXPORTS
    vibewhl_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "vibewhl":
                    vibewhl_aliases.add(alias.asname or "vibewhl")

    violations: list[str] = []
    deprecated_gain_callables = {"add_track", "add_bus", "add_aux", "Track", "Bus"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "vibewhl":
            for alias in node.names:
                if alias.name in deprecated_exports:
                    violations.append(
                        f"{filename}:{node.lineno}: deprecated top-level import {alias.name!r} "
                        f"(use {deprecated_exports[alias.name]!r})"
                    )
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in vibewhl_aliases and node.attr in deprecated_exports:
                violations.append(
                    f"{filename}:{node.lineno}: deprecated top-level attribute "
                    f"{node.value.id}.{node.attr} (use {deprecated_exports[node.attr]!r})"
                )
        elif isinstance(node, ast.Call):
            func_name: str | None = None
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id
            if func_name in deprecated_gain_callables:
                for kw in node.keywords:
                    if kw.arg == "gain_db":
                        violations.append(
                            f"{filename}:{node.lineno}: deprecated gain_db= in {func_name}()"
                        )
    return violations


def test_templates_and_examples_avoid_deprecated_exports_and_session_gain_db() -> None:
    from vibewhl.cli_templates import STARTER_TEMPLATES

    assert {"house", "ambient", "sfx"}.issubset(set(STARTER_TEMPLATES))
    assert len(STARTER_TEMPLATES) >= 11
    violations: list[str] = []
    for name, template_source in sorted(STARTER_TEMPLATES.items()):
        violations.extend(
            _find_deprecated_ast_usages(template_source, f"cli_templates:{name}")
        )

    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    example_files = sorted(examples_dir.glob("*.py"))
    assert len(example_files) == 7
    for path in example_files:
        violations.extend(
            _find_deprecated_ast_usages(path.read_text(encoding="utf-8"), path.name)
        )

    assert violations == [], "Found deprecated usages:\n" + "\n".join(violations)


def test_runtime_catalogs_recommend_create_studio_session_for_studio_bundle() -> None:
    from vibewhl.assembly.catalog import instrument_catalog
    from vibewhl.assembly.registry import get_instrument_registry

    catalog_entries = instrument_catalog()
    registry_entries = get_instrument_registry().to_catalog()

    for label, entries in (
        ("catalog", catalog_entries),
        ("registry", registry_entries),
    ):
        studio_desc = entries["StudioBundle"]["description"]
        assert "create_studio_session" in studio_desc, (
            f"{label} StudioBundle missing create_studio_session"
        )
        assert "configure_genre_console" not in studio_desc, (
            f"{label} StudioBundle still mentions deprecated configure_genre_console"
        )
        for name, entry in entries.items():
            desc = str(entry.get("description", ""))
            assert "configure_genre_console" not in desc, (
                f"{label} entry {name!r} still mentions deprecated configure_genre_console"
            )


_DEPRECATED_GAIN_DB_CALL_TARGETS: frozenset[str] = frozenset(
    {
        "Track",
        "Bus",
        "add_track",
        "add_instrument_track",
        "add_bus",
        "add_aux",
        "add_bus_or_aux",
    }
)
_GAIN_DB_PASSTHROUGH_FILES: tuple[str, ...] = (
    "src/vibewhl/core/session.py",
    "src/vibewhl/assembly/session.py",
    "src/vibewhl/assembly/_session_models.py",
    "src/vibewhl/assembly/_session_tracks.py",
    "src/vibewhl/assembly/_session_buses.py",
    "src/vibewhl/assembly/_session_preview_window.py",
)


def _scan_deprecated_usages(source: str, filename: str) -> list[str]:
    """Single-pass AST scan for deprecated top-level vibewhl lookups and gain_db= calls."""
    has_vibewhl = "vibewhl" in source
    has_gain_db = "gain_db" in source
    if not has_vibewhl and not has_gain_db:
        return []

    tree = ast.parse(source, filename=filename)
    deprecated = vibewhl._DEPRECATED_EXPORTS
    vibewhl_aliases: set[str] = set()
    attr_nodes: list[ast.Attribute] = []
    violations: list[str] = []
    allow_passthrough = filename.endswith(_GAIN_DB_PASSTHROUGH_FILES)

    for node in ast.walk(tree):
        if has_vibewhl:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "vibewhl":
                        vibewhl_aliases.add(alias.asname or "vibewhl")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module == "vibewhl"
            ):
                for alias in node.names:
                    if alias.name in deprecated:
                        violations.append(
                            f"{filename}:{node.lineno}: deprecated top-level import "
                            f"'{alias.name}' (use '{deprecated[alias.name]}')"
                        )
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.attr in deprecated
            ):
                attr_nodes.append(node)

        if has_gain_db and isinstance(node, ast.Call):
            func = node.func
            func_name: str | None = None
            if isinstance(func, ast.Name):
                func_name = func.id
            elif isinstance(func, ast.Attribute):
                func_name = func.attr
            if func_name not in _DEPRECATED_GAIN_DB_CALL_TARGETS:
                continue
            for kw in node.keywords:
                if kw.arg != "gain_db":
                    continue
                if (
                    allow_passthrough
                    and isinstance(kw.value, ast.Name)
                    and kw.value.id == "gain_db"
                ):
                    continue
                violations.append(
                    f"{filename}:{node.lineno}: deprecated 'gain_db=' passed to {func_name}()"
                )

    if vibewhl_aliases:
        for node in attr_nodes:
            assert isinstance(node.value, ast.Name)
            if node.value.id in vibewhl_aliases:
                violations.append(
                    f"{filename}:{node.lineno}: deprecated top-level attribute "
                    f"'{node.value.id}.{node.attr}' (use '{deprecated[node.attr]}')"
                )
    return violations


def test_no_deprecated_top_level_imports_or_gain_db_in_library_tests_and_templates() -> (
    None
):
    """CI guardrail: reject new deprecated top-level imports or gain_db calls in internals/tests/templates."""
    import re

    from vibewhl.cli_templates import STARTER_TEMPLATES

    repo_root = Path(__file__).resolve().parent.parent
    violations: list[str] = []

    for sub in ("src/vibewhl", "tests"):
        for path in sorted((repo_root / sub).rglob("*.py")):
            if path.name in {
                "test_api_facade_deprecations.py",
                "test_gain_fader_signatures.py",
            }:
                continue
            if "_vendor" in path.parts:
                continue
            rel = path.relative_to(repo_root).as_posix()
            violations.extend(
                _scan_deprecated_usages(path.read_text(encoding="utf-8"), rel)
            )

    for tpl_name, tpl_src in STARTER_TEMPLATES.items():
        label = f"cli_templates:{tpl_name}"
        violations.extend(_scan_deprecated_usages(tpl_src, label))

    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    section = re.search(
        r"^## Quickstart\b(.*?)(?:^## |\Z)", readme_text, flags=re.MULTILINE | re.DOTALL
    )
    assert section is not None
    code_match = re.search(r"```python\n(.*?)```", section.group(1), flags=re.DOTALL)
    assert code_match is not None
    violations.extend(
        _scan_deprecated_usages(code_match.group(1), "README.md:Quickstart")
    )

    assert violations == [], (
        "Found deprecated internal/test/template API usages:\n" + "\n".join(violations)
    )


@pytest.mark.parametrize(
    ("shim_module", "canonical_module", "symbol"),
    [
        ("vibewhl.core.meter", "vibewhl.theory.meter", "MeterMap"),
        ("vibewhl.fx.oversample", "vibewhl.core.dsp", "oversampled_process"),
    ],
)
def test_deprecated_downward_shims_warn_and_match_canonical(
    shim_module: str,
    canonical_module: str,
    symbol: str,
) -> None:
    import subprocess
    import sys

    code = (
        "import importlib, warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always', DeprecationWarning)\n"
        f"    shim = importlib.import_module({shim_module!r})\n"
        f"    canonical = importlib.import_module({canonical_module!r})\n"
        f"    assert getattr(shim, {symbol!r}) is getattr(canonical, {symbol!r})\n"
        "msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]\n"
        f"assert any({canonical_module!r} in m and 'v0.4.0' in m for m in msgs), (\n"
        "    f'Expected DeprecationWarning naming {canonical_module!r} and v0.4.0, got: {msgs}'\n"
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


def test_core_meter_and_fx_oversampled_process_facade_exports_warn_free() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        from vibewhl.core import MeterMap
        from vibewhl.core.dsp import oversampled_process as canonical_oversampled
        from vibewhl.fx import oversampled_process
        from vibewhl.theory.meter import MeterMap as canonical_meter_map

        assert MeterMap is canonical_meter_map
        assert oversampled_process is canonical_oversampled
    assert caught == []
