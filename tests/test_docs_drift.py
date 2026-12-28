"""Executable documentation drift checks for onboarding guides.

Verifies offline that:
1. The ``README.md`` Quickstart executes end-to-end with zero deprecation or
   clipping warnings and writes ``mix.wav`` + unclipped ``stems/*.wav``.
2. All three ``vibewhl init`` starter templates execute end-to-end offline with
   zero deprecation or clipping warnings and zero clipped stem samples.
3. All Typer CLI commands in ``vibewhl.cli`` are documented explicitly as
   ``vibewhl <command>`` in both ``README.md`` and ``SPEC.md``.
4. Offline CLI commands in ``README.md``'s CLI Reference execute with exit
   code 0 and produce their documented output paths.
5. Key exported symbols, post-PR #96 agent workflows, and canonical submodule
   imports are valid and documented across all four onboarding guides.
6. Documented registry and FX stage counts in ``README.md``, ``SPEC.md``, and
   ``.agents/skills/vibe-producer/SKILL.md`` match live runtime registries.
7. Soundbank storage precedence in ``README.md``, ``AGENTS.md``, and ``SPEC.md``
   matches ``get_assets_dir()`` (4-step order ending in ``platformdirs``, never ``~/.cache/``).
8. ``examples/``, ``src/vibewhl/cli_templates.py``, and ``tests/test_docs_drift.py``
   contain zero deprecated top-level ``vibewhl`` imports and zero deprecated
   ``gain_db=`` Session/Track/Bus calls.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
import runpy
import shlex
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from typer.main import get_command as typer_get_command
from typer.testing import CliRunner

import vibewhl
from vibewhl.assembly.catalog import (
    effect_catalog,
    instrument_catalog,
    subsystem_catalog,
)
from vibewhl.assets import (
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    get_assets_dir,
    list_starter_sfz,
)
from vibewhl.cli import app as cli_app
from vibewhl.cli_templates import STARTER_TEMPLATES, scaffold_session
from vibewhl.fx._descriptors import FX_STAGE_REGISTRY
from vibewhl.fx.master import MASTER_LOOKS
from vibewhl.fx.studio_chains import TRACK_CHAIN_PRESETS
from vibewhl.instruments.drum_kit import DRUM_PRESETS
from vibewhl.instruments.faust_synths import SYNTH_PRESETS
from vibewhl.instruments.genres import GENRE_PALETTES
from vibewhl.instruments.sample_library import list_sample_categories

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"
SPEC_PATH = REPO_ROOT / "SPEC.md"
SKILL_PATH = REPO_ROOT / ".agents" / "skills" / "vibe-producer" / "SKILL.md"
RULES_PATH = REPO_ROOT / ".agents" / "rules" / "vibewhl-dev.md"
CLI_TEMPLATES_PATH = REPO_ROOT / "src" / "vibewhl" / "cli_templates.py"
EXAMPLES_DIR = REPO_ROOT / "examples"

_DEPRECATED_FACADE_MODULES = frozenset(
    {
        "vibewhl.analysis",
        "vibewhl.foley",
        "vibewhl.genres",
    }
)

_DEPRECATED_HELPER_CALLS = frozenset(
    {
        "configure_genre_console",
        "humanize_notes",
        "get_channel_chain",
        "channel_utility",
    }
)

_DEPRECATED_GAIN_DB_CALLS = frozenset(
    {
        "add_track",
        "add_bus",
        "add_aux",
        "replace_track",
        "replace_bus",
        "Track",
        "Bus",
    }
)


def _extract_quickstart_python(readme_text: str) -> str:
    """Extract the fenced Python snippet from the ``## Quickstart`` section."""
    section_match = re.search(
        r"^## Quickstart\b(.*?)(?:^## |\Z)",
        readme_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert section_match is not None, "README.md is missing a '## Quickstart' section"
    code_match = re.search(
        r"```python\n(.*?)```",
        section_match.group(1),
        flags=re.DOTALL,
    )
    assert code_match is not None, "README.md Quickstart section has no ```python block"
    return code_match.group(1)


def _extract_cli_reference_commands(readme_text: str) -> list[str]:
    """Extract ``vibewhl ...`` command lines from ``## CLI Reference``."""
    section_match = re.search(
        r"^## CLI Reference\b(.*?)(?:^## |\Z)",
        readme_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert section_match is not None, (
        "README.md is missing a '## CLI Reference' section"
    )
    code_match = re.search(
        r"```bash\n(.*?)```",
        section_match.group(1),
        flags=re.DOTALL,
    )
    assert code_match is not None, (
        "README.md CLI Reference section has no ```bash block"
    )

    commands: list[str] = []
    for raw_line in code_match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("vibewhl "):
            commands.append(line)
    return commands


def _parse_int(pattern: str, text: str, label: str) -> int:
    match = re.search(pattern, text)
    assert match is not None, f"Could not find documented count for {label}"
    return int(match.group(1).replace(",", ""))


def _assert_no_deprecation_or_clipping_warnings(
    caught: list[warnings.WarningMessage],
    label: str,
) -> None:
    dep_warnings = [
        str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)
    ]
    assert not dep_warnings, f"{label} emitted DeprecationWarning(s): {dep_warnings}"

    clip_warnings = [
        str(w.message)
        for w in caught
        if issubclass(w.category, UserWarning)
        and (
            "clipped" in str(w.message).lower()
            or "exceeds 0 dbfs" in str(w.message).lower()
        )
    ]
    assert not clip_warnings, (
        f"{label} emitted clipping UserWarning(s): {clip_warnings}"
    )


def _assert_stems_unclipped(stems_dir: Path, label: str) -> list[str]:
    stem_paths = sorted(stems_dir.glob("*.wav"))
    assert stem_paths, f"{label} produced no stems in {stems_dir}"
    for stem_path in stem_paths:
        assert stem_path.stat().st_size > 0, f"{label} stem {stem_path.name} is empty"
        data, _ = sf.read(stem_path, dtype="float32")
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        assert peak <= 1.0, (
            f"{label} stem {stem_path.name} clips above 0 dBFS (peak={peak:.4f})"
        )
    return [p.name for p in stem_paths]


def _scan_source_for_deprecated_apis(source: str, label: str) -> list[str]:
    """AST-scan Python source for deprecated top-level imports and Session gain_db= calls."""
    deprecated_exports = vibewhl._DEPRECATED_EXPORTS
    tree = ast.parse(source, filename=label)
    findings: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _DEPRECATED_FACADE_MODULES:
                    findings.append(
                        f"{label}:L{node.lineno}: deprecated facade import "
                        f"'import {alias.name}' (use canonical subpackage)"
                    )
        elif isinstance(node, ast.ImportFrom) and node.module == "vibewhl":
            for alias in node.names:
                if alias.name in deprecated_exports:
                    findings.append(
                        f"{label}:L{node.lineno}: deprecated top-level import "
                        f"'from vibewhl import {alias.name}' "
                        f"(use '{deprecated_exports[alias.name]}')"
                    )
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module in _DEPRECATED_FACADE_MODULES
        ):
            findings.append(
                f"{label}:L{node.lineno}: deprecated facade import "
                f"'from {node.module} import ...' (use canonical subpackage)"
            )
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "vibewhl"
            and node.attr in deprecated_exports
        ):
            findings.append(
                f"{label}:L{node.lineno}: deprecated attribute access "
                f"'vibewhl.{node.attr}' (use '{deprecated_exports[node.attr]}')"
            )
        elif isinstance(node, ast.Call):
            callee: str | None = None
            if isinstance(node.func, ast.Attribute):
                callee = node.func.attr
            elif isinstance(node.func, ast.Name):
                callee = node.func.id
            if callee in _DEPRECATED_HELPER_CALLS:
                findings.append(
                    f"{label}:L{node.lineno}: deprecated helper call '{callee}()'"
                )
            if callee in _DEPRECATED_GAIN_DB_CALLS:
                for kw in node.keywords:
                    if kw.arg == "gain_db":
                        findings.append(
                            f"{label}:L{node.lineno}: deprecated 'gain_db=' in "
                            f"{callee}() (use 'trim_db=' or 'fader_db=')"
                        )
    return findings


def test_readme_quickstart_executes_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """README.md Quickstart runs end-to-end offline with zero warnings and zero clipping."""
    code = _extract_quickstart_python(README_PATH.read_text(encoding="utf-8"))
    script_path = tmp_path / "quickstart.py"
    script_path.write_text(code, encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runpy.run_path(str(script_path), run_name="__main__")

    _assert_no_deprecation_or_clipping_warnings(caught, "README.md Quickstart")

    out_dir = tmp_path / "outputs" / "quickstart"
    mix_path = out_dir / "mix.wav"
    assert mix_path.is_file() and mix_path.stat().st_size > 0

    stem_files = _assert_stems_unclipped(out_dir / "stems", "README.md Quickstart")
    assert stem_files == ["bass.wav", "drums.wav", "pad.wav", "riser.wav"]


@pytest.mark.parametrize("template_name", sorted(STARTER_TEMPLATES))
def test_init_templates_execute_offline_without_warnings_or_clipping(
    template_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every ``vibewhl init`` template renders offline with zero warnings and unclipped stems."""
    project_dir = tmp_path / template_name
    script_path = scaffold_session(project_dir, template=template_name)
    monkeypatch.chdir(project_dir)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runpy.run_path(str(script_path), run_name="__main__")

    _assert_no_deprecation_or_clipping_warnings(caught, f"template '{template_name}'")

    out_dir = project_dir / "outputs"
    mix_path = out_dir / "mix.wav"
    assert mix_path.is_file() and mix_path.stat().st_size > 0
    _assert_stems_unclipped(out_dir / "stems", f"template '{template_name}'")


def test_cli_commands_documented() -> None:
    """Every Typer command registered in vibewhl.cli appears as ``vibewhl <cmd>`` in README & SPEC."""
    readme = README_PATH.read_text(encoding="utf-8")
    spec = SPEC_PATH.read_text(encoding="utf-8")

    commands = sorted(
        cmd.name or cmd.callback.__name__.replace("_", "-")
        for cmd in cli_app.registered_commands
        if cmd.callback is not None
    )
    assert commands, "Expected registered Typer commands on vibewhl.cli.app"

    for cmd_name in commands:
        pattern = rf"\bvibewhl\s+{re.escape(cmd_name)}\b"
        assert re.search(pattern, readme), (
            f"CLI command 'vibewhl {cmd_name}' is missing from README.md"
        )
        assert re.search(pattern, spec), (
            f"CLI command 'vibewhl {cmd_name}' is missing from SPEC.md"
        )


def test_readme_cli_reference_executes_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All offline CLI commands in README.md exit 0 and produce their documented files."""
    commands = _extract_cli_reference_commands(README_PATH.read_text(encoding="utf-8"))
    assert commands, "Expected at least one vibewhl command in README.md CLI Reference"

    monkeypatch.chdir(tmp_path)
    (tmp_path / "soundbanks").mkdir(exist_ok=True)
    monkeypatch.setenv("VIBEWHL_ASSETS_DIR", str(tmp_path / "soundbanks"))
    runner = CliRunner()

    executed = 0
    for cmd_line in commands:
        argv = shlex.split(cmd_line)
        assert argv[0] == "vibewhl"
        args = argv[1:]
        subcmd = args[0] if args else ""

        # Keep drift tests strictly offline: skip network-bound fetches unless --dry-run is set.
        if subcmd in {"fetch-assets", "fetch-genre"} and "--dry-run" not in args:
            continue

        result = runner.invoke(cli_app, args)
        assert result.exit_code == 0, (
            f"CLI command failed (exit={result.exit_code}): {cmd_line}\n"
            f"Output:\n{result.output}"
        )
        executed += 1

    assert executed >= 10, (
        f"Expected to execute >= 10 offline CLI commands, ran {executed}"
    )

    # Verify documented output files from the README CLI workflow
    assert (tmp_path / "my_track" / "song.py").is_file()
    assert (tmp_path / "my_track" / "outputs" / "mix.wav").is_file()
    assert (tmp_path / "preview.wav").is_file()
    assert (tmp_path / "my_track.dawproject").is_file()

    imported_json = tmp_path / "imported_session.json"
    assert imported_json.is_file()
    imported_data = json.loads(imported_json.read_text(encoding="utf-8"))
    assert "tracks" in imported_data

    report_json = tmp_path / "my_track" / "outputs" / "report.json"
    assert report_json.is_file()
    report_data = json.loads(report_json.read_text(encoding="utf-8"))
    assert isinstance(report_data, dict)


def test_documented_symbols_and_workflows() -> None:
    """Core public symbols and post-PR #96 agent workflows exist and are documented across guides."""
    required_exports = [
        "Chord",
        "DrumKit",
        "FXChain",
        "NoteEvent",
        "Pattern",
        "Playlist",
        "SFX",
        "Section",
        "Session",
        "Synth",
        "note_to_midi",
        "voice_lead",
    ]
    for symbol in required_exports:
        assert symbol in vibewhl.__all__, f"{symbol} missing from vibewhl.__all__"
        assert hasattr(vibewhl, symbol), f"{symbol} missing from vibewhl module"

    for method_name in (
        "validate",
        "inspect",
        "inspect_text",
        "list_targets",
        "replace_track",
        "remove_track",
    ):
        assert callable(getattr(vibewhl.Session, method_name, None)), (
            f"Session.{method_name} missing"
        )

    guides = {
        "README.md": README_PATH.read_text(encoding="utf-8"),
        "SPEC.md": SPEC_PATH.read_text(encoding="utf-8"),
        "AGENTS.md": AGENTS_PATH.read_text(encoding="utf-8"),
        "SKILL.md": SKILL_PATH.read_text(encoding="utf-8"),
    }

    for guide_name in ("README.md", "SPEC.md", "SKILL.md"):
        text = guides[guide_name]
        for term in (
            "vibewhl catalog",
            "vibewhl analyze",
            "Playlist",
            "Pattern",
            "Section",
            "inspect_text()",
        ):
            assert term in text, f"'{term}' is missing from {guide_name}"

    post_pr96_patterns = {
        "Session.validate": r"(?i)session\.validate",
        "Session.inspect": r"(?i)session\.inspect\(",
        "list_targets": r"\blist_targets\b",
        "trim_db": r"\btrim_db\b",
        "fader_db": r"\bfader_db\b",
        "replace_track": r"\breplace_track\b",
        "remove_track": r"\bremove_track\b",
        "vibewhl render": r"\bvibewhl\s+render\b",
        "--compare": r"--compare\b",
        "--curve-mode": r"--curve-mode\b",
        "--dry-run": r"--dry-run\b",
        "MidiFXChain": r"\bMidiFXChain\b",
        "SubtractiveSynth": r"\bSubtractiveSynth\b",
        "FMSynth": r"\bFMSynth\b",
        "DrawbarOrgan": r"\bDrawbarOrgan\b",
        "GranularSynth": r"\bGranularSynth\b",
        "compare_reports": r"\bcompare_reports\b",
        "vibewhl.core": r"\bvibewhl\.core\b",
        "vibewhl.instruments": r"\bvibewhl\.instruments\b",
    }
    for guide_name, text in guides.items():
        for label, pattern in post_pr96_patterns.items():
            assert re.search(pattern, text), (
                f"Post-PR #96 API/flag '{label}' is missing from {guide_name}"
            )

    # SKILL.md must use canonical subpackages (not deprecated facades or helpers).
    skill = guides["SKILL.md"]
    for forbidden in (
        "vibewhl.genres",
        "vibewhl.foley",
        "vibewhl.analysis",
        "configure_genre_console(",
        "humanize_notes(",
        "get_channel_chain(",
    ):
        assert forbidden not in skill, (
            f"SKILL.md still references deprecated API '{forbidden}'"
        )
    for submodule in (
        "vibewhl.instruments",
        "vibewhl.core",
        "vibewhl.fx",
        "vibewhl.assembly",
    ):
        assert submodule in skill, (
            f"Canonical submodule '{submodule}' missing from SKILL.md"
        )

    # SKILL.md must use canonical subpackage facades rather than leaf-module imports.
    leaf_import_matches = re.findall(
        r"(?:from|import)\s+vibewhl\.(?:core|fx|instruments|assembly|theory)\.[a-z_]+",
        skill,
    )
    assert not leaf_import_matches, (
        f"SKILL.md contains non-canonical leaf-module imports: {leaf_import_matches}"
    )

    # All live TRACK_CHAIN_PRESETS must be documented in SKILL.md.
    for preset_name in TRACK_CHAIN_PRESETS:
        assert f"`{preset_name}`" in skill, (
            f"TRACK_CHAIN_PRESETS entry '{preset_name}' missing from SKILL.md"
        )


def test_registry_counts_match_docs() -> None:
    """Documented registry counts in README.md, SPEC.md, and SKILL.md match live registries."""
    readme = README_PATH.read_text(encoding="utf-8")
    spec = SPEC_PATH.read_text(encoding="utf-8")
    skill = SKILL_PATH.read_text(encoding="utf-8")

    live_synths = len(SYNTH_PRESETS)
    live_sfz_banks = len(SFZ_BANK_REGISTRY)
    live_starter_sfz = len(list_starter_sfz())
    live_drums = len(DRUM_PRESETS)
    live_master_looks = len(MASTER_LOOKS)
    live_genres = len(GENRE_PALETTES)
    live_soundfonts = len(SOUNDFONT_REGISTRY)
    live_instruments = len(instrument_catalog())
    live_effects = len(effect_catalog())
    live_samples = sum(list_sample_categories().values())

    # README.md counts
    assert (
        _parse_int(r"\*\*(\d+)\s+Faust DSP Synths", readme, "README synths")
        == live_synths
    )
    assert (
        _parse_int(
            r"\*\*([\d,]+)\*\*\s+ready-to-use bundled samples", readme, "README samples"
        )
        == live_samples
    )
    assert (
        _parse_int(r"\*\*(\d+)\*\*\s+procedural drum presets", readme, "README drums")
        == live_drums
    )
    assert (
        _parse_int(
            r"\*\*(\d+)\*\*\s+offline starter `\.sfz` patches",
            readme,
            "README starter SFZ",
        )
        == live_starter_sfz
    )
    assert (
        _parse_int(r"\*\*(\d+)\*\*\s+GM SoundFonts", readme, "README SoundFonts")
        == live_soundfonts
    )
    assert (
        _parse_int(
            r"\*\*(\d+)\*\*\s+curated CC0/CC-BY SFZ banks", readme, "README SFZ banks"
        )
        == live_sfz_banks
    )
    assert (
        _parse_int(r"\*\*(\d+)\*\*\s+genre palettes", readme, "README genre palettes")
        == live_genres
    )
    assert (
        _parse_int(r"\*\*(\d+)\*\*\s+mastering looks", readme, "README mastering looks")
        == live_master_looks
    )
    assert (
        _parse_int(
            r"instrument engines \((\d+)\)", readme, "README catalog instruments"
        )
        == live_instruments
    )
    assert (
        _parse_int(r"FXChain stages \((\d+)\)", readme, "README catalog effects")
        == live_effects
    )
    assert (
        _parse_int(r"\((\d+)\s+studio FX stages", readme, "README features effects")
        == live_effects
    )

    # SPEC.md counts
    assert (
        _parse_int(r"(\d+)\s+Faust synths", spec, "SPEC layout synths") == live_synths
    )
    assert (
        _parse_int(r"(\d+)\s+polyphonic Faust synths", spec, "SPEC milestone synths")
        == live_synths
    )
    assert (
        _parse_int(r"(\d+)\s+procedural `DRUM_PRESETS`", spec, "SPEC layout drums")
        == live_drums
    )
    assert (
        _parse_int(r"(\d+)\s+procedural drum presets", spec, "SPEC milestone drums")
        == live_drums
    )
    assert (
        _parse_int(r"(\d+)\s+starter SFZ", spec, "SPEC layout starter SFZ")
        == live_starter_sfz
    )
    assert (
        _parse_int(
            r"(\d+)\s+bundled offline starter `\.sfz` patches",
            spec,
            "SPEC milestone starter SFZ",
        )
        == live_starter_sfz
    )
    assert (
        _parse_int(r"(\d+)\s+SFZ banks", spec, "SPEC layout SFZ banks")
        == live_sfz_banks
    )
    assert (
        _parse_int(r"(\d+)\s+downloadable SFZ banks", spec, "SPEC milestone SFZ banks")
        == live_sfz_banks
    )
    assert (
        _parse_int(r"(\d+)\s+`MASTER_LOOKS`", spec, "SPEC layout master looks")
        == live_master_looks
    )
    assert (
        _parse_int(r"(\d+)\s+mastering looks", spec, "SPEC milestone master looks")
        == live_master_looks
    )
    assert (
        _parse_int(
            r"(\d+)\s+curated `GENRE_PALETTES`", spec, "SPEC layout genre palettes"
        )
        == live_genres
    )
    assert (
        _parse_int(r"(\d+)\s+genre palettes", spec, "SPEC milestone genre palettes")
        == live_genres
    )
    assert (
        _parse_int(
            r"`instrument_catalog\(\)` \((\d+)\s+instruments\)",
            spec,
            "SPEC catalog instruments",
        )
        == live_instruments
    )
    assert (
        _parse_int(
            r"`effect_catalog\(\)` \((\d+)\s+FX stages\)", spec, "SPEC catalog effects"
        )
        == live_effects
    )
    assert (
        _parse_int(r"\((\d+)\s+cataloged FX stages\)", spec, "SPEC chain.py effects")
        == live_effects
    )

    # SKILL.md counts & listed names
    assert (
        _parse_int(r"(\d+)\s+instrument engines", skill, "SKILL catalog instruments")
        == live_instruments
    )
    assert (
        _parse_int(r"(\d+)\s+FX stages", skill, "SKILL catalog effects") == live_effects
    )
    assert (
        _parse_int(r"(\d+)\s+Faust `Synth` presets", skill, "SKILL synths")
        == live_synths
    )
    assert (
        _parse_int(r"(\d+)\s+procedural drum presets", skill, "SKILL drums")
        == live_drums
    )
    assert (
        _parse_int(r"(\d+)\s+offline starter SFZ patches", skill, "SKILL starter SFZ")
        == live_starter_sfz
    )
    assert (
        _parse_int(r"(\d+)\s+downloadable SFZ banks", skill, "SKILL SFZ banks")
        == live_sfz_banks
    )
    assert (
        _parse_int(r"(\d+)\s+`GENRE_PALETTES`", skill, "SKILL genre palettes")
        == live_genres
    )
    assert (
        _parse_int(r"\*\*(\d+)\s+Studio Mastering Looks", skill, "SKILL master looks")
        == live_master_looks
    )

    for genre_name in GENRE_PALETTES:
        assert f"`{genre_name}`" in skill, (
            f"Genre palette '{genre_name}' missing from SKILL.md"
        )
    for look_name in MASTER_LOOKS:
        assert f"`{look_name}`" in skill, (
            f"Master look '{look_name}' missing from SKILL.md"
        )


def test_soundbank_precedence_documented_consistently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """README.md, AGENTS.md, and SPEC.md agree with get_assets_dir() 4-step precedence."""
    docs = {
        "README.md": README_PATH.read_text(encoding="utf-8"),
        "AGENTS.md": AGENTS_PATH.read_text(encoding="utf-8"),
        "SPEC.md": SPEC_PATH.read_text(encoding="utf-8"),
    }
    for name, text in docs.items():
        assert "assets_dir" in text, f"{name} missing explicit assets_dir step"
        assert "VIBEWHL_ASSETS_DIR" in text, f"{name} missing VIBEWHL_ASSETS_DIR step"
        assert "./soundbanks/" in text, f"{name} missing existing ./soundbanks/ step"
        assert "platformdirs" in text, f"{name} missing platformdirs fallback step"
        assert "~/.cache" in text, f"{name} missing ~/.cache prohibition"

    # Verify live get_assets_dir() obeys the documented 4-step precedence
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VIBEWHL_ASSETS_DIR", raising=False)

    # Step 4: platformdirs fallback when ./soundbanks does not exist
    default_dir = get_assets_dir(create=False)
    assert default_dir.name == "soundbanks"
    assert default_dir != tmp_path / "soundbanks"
    assert ".cache" not in default_dir.parts

    # Step 3: existing ./soundbanks/ takes precedence over platformdirs
    local_dir = tmp_path / "soundbanks"
    local_dir.mkdir()
    assert get_assets_dir(create=False) == local_dir

    # Step 2: VIBEWHL_ASSETS_DIR overrides ./soundbanks/
    env_dir = tmp_path / "env_banks"
    monkeypatch.setenv("VIBEWHL_ASSETS_DIR", str(env_dir))
    assert get_assets_dir(create=False) == env_dir

    # Step 1: explicit assets_dir overrides VIBEWHL_ASSETS_DIR
    explicit_dir = tmp_path / "explicit_banks"
    assert get_assets_dir(explicit_dir, create=False) == explicit_dir


def test_no_deprecated_apis_in_templates_examples_and_drift_tests() -> None:
    """AST-scan examples/, cli_templates.py, and test_docs_drift.py for deprecated APIs."""
    findings: list[str] = []

    for py_file in sorted(EXAMPLES_DIR.glob("*.py")):
        findings.extend(
            _scan_source_for_deprecated_apis(
                py_file.read_text(encoding="utf-8"),
                str(py_file.relative_to(REPO_ROOT)),
            )
        )

    findings.extend(
        _scan_source_for_deprecated_apis(
            CLI_TEMPLATES_PATH.read_text(encoding="utf-8"),
            str(CLI_TEMPLATES_PATH.relative_to(REPO_ROOT)),
        )
    )
    for template_name, template_src in sorted(STARTER_TEMPLATES.items()):
        findings.extend(
            _scan_source_for_deprecated_apis(
                template_src,
                f"src/vibewhl/cli_templates.py[{template_name}]",
            )
        )

    drift_test_path = Path(__file__).resolve()
    findings.extend(
        _scan_source_for_deprecated_apis(
            drift_test_path.read_text(encoding="utf-8"),
            str(drift_test_path.relative_to(REPO_ROOT)),
        )
    )

    assert not findings, "Deprecated API usage found:\n" + "\n".join(findings)


def test_guides_forbid_deprecated_facade_imports_and_helpers() -> None:
    """Onboarding guides and non-0011 ADRs must not recommend deprecated facades or helpers."""
    forbidden_patterns = (
        (
            r"\b(?:from|import)\s+vibewhl\.(?:analysis|foley|genres)\b",
            "deprecated facade import",
        ),
        (r"\bconfigure_genre_console\s*\(", "deprecated configure_genre_console()"),
        (r"\bhumanize_notes\s*\(", "deprecated humanize_notes()"),
        (r"\bget_channel_chain\s*\(", "deprecated get_channel_chain()"),
    )
    guide_paths = [
        README_PATH,
        AGENTS_PATH,
        SPEC_PATH,
        REPO_ROOT / "TODO.md",
        SKILL_PATH,
        *[
            p
            for p in sorted(
                (REPO_ROOT / "docs" / "adr").glob("[0-9][0-9][0-9][0-9]-*.md")
            )
            if not p.name.startswith("0011-")
        ],
    ]
    violations: list[str] = []
    for path in guide_paths:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        for pattern, desc in forbidden_patterns:
            for match in re.finditer(pattern, text):
                line_no = text.count("\n", 0, match.start()) + 1
                violations.append(f"{rel}:L{line_no}: {desc} ({match.group(0)!r})")
    assert not violations, (
        "Deprecated facade/helper usage found in docs:\n" + "\n".join(violations)
    )


def _extract_spec_documented_filenames(
    spec_text: str,
    *,
    allow_brace_globs: bool = True,
) -> set[str]:
    """Extract documented Python module filenames from SPEC.md.

    Brace globs are only accepted when the line includes a descriptive ``# ...``
    annotation (preventing unannotated glob dumping).
    """
    documented: set[str] = set()
    for match in re.finditer(r"\b([A-Za-z0-9_]+\.py)\b", spec_text):
        documented.add(match.group(1))
    if allow_brace_globs:
        for line in spec_text.splitlines():
            for match in re.finditer(
                r"([A-Za-z0-9_]*)\{([A-Za-z0-9_,]+)\}([A-Za-z0-9_]*\.py)",
                line,
            ):
                # Require an explicit descriptive `# <comment>` on any brace-glob line.
                if not re.search(r"#\s+\S+", line[match.end() :]):
                    continue
                prefix, body, suffix = match.groups()
                for item in body.split(","):
                    item = item.strip()
                    if item:
                        documented.add(f"{prefix}{item}{suffix}")
    return documented


def _find_undocumented_spec_modules(
    module_paths: list[Path],
    spec_text: str,
) -> list[str]:
    """Return relative module paths whose filenames are missing from SPEC.md."""
    documented_all = _extract_spec_documented_filenames(
        spec_text, allow_brace_globs=True
    )
    documented_explicit = _extract_spec_documented_filenames(
        spec_text, allow_brace_globs=False
    )
    deprecated_glob_shims = frozenset(
        {"session.py", "dawproject.py", "catalog.py", "registry.py", "workflow.py"}
    )
    missing: list[str] = []
    for path in module_paths:
        if path.name == "__init__.py" or "_vendor" in path.parts:
            continue
        is_private = path.name.startswith("_")
        is_deprecated_core_shim = (
            path.parent.name == "core" and path.name in deprecated_glob_shims
        )
        if not is_private and not is_deprecated_core_shim:
            if path.name not in documented_explicit:
                missing.append(path.as_posix())
        elif path.name not in documented_all:
            missing.append(path.as_posix())
    return missing


def test_spec_documents_all_non_vendor_modules() -> None:
    """Every non-vendor Python module under src/vibewhl/ is documented in SPEC.md."""
    src_root = REPO_ROOT / "src" / "vibewhl"
    spec_text = SPEC_PATH.read_text(encoding="utf-8")
    all_modules = sorted(p.relative_to(REPO_ROOT) for p in src_root.rglob("*.py"))
    missing = _find_undocumented_spec_modules(all_modules, spec_text)
    assert not missing, (
        "Non-vendor module(s) under src/vibewhl/ missing from SPEC.md:\n"
        + "\n".join(missing)
    )

    # Verify the gate catches a synthetic untracked module AND unannotated brace globs
    dummy = Path("src/vibewhl/core/_untracked_dummy_module_xyz.py")
    assert _find_undocumented_spec_modules([dummy], spec_text) == [dummy.as_posix()]
    unannotated_glob_spec = "└── _untracked_{dummy_module_xyz}.py\n"
    assert _find_undocumented_spec_modules([dummy], unannotated_glob_spec) == [
        dummy.as_posix()
    ]


def test_scaffold_session_formats_custom_filename_docstring(tmp_path: Path) -> None:
    """scaffold_session() dynamically reflects the output filename in the script docstring."""
    script_path = scaffold_session(tmp_path, template="house", filename="song.py")
    text = script_path.read_text(encoding="utf-8")
    assert "song.py" in text
    assert "session.py" not in text


def test_phase2_subsystems_and_stage_registry_documented() -> None:
    """Live subsystem_catalog() entries and FX_STAGE_REGISTRY count match across guides."""
    live_stage_count = len(FX_STAGE_REGISTRY)
    spec_text = SPEC_PATH.read_text(encoding="utf-8")
    glossary_text = (REPO_ROOT / "GLOSSARY.md").read_text(encoding="utf-8")

    # Live subsystem discovery via subsystem_catalog(): every subsystem's primary module
    # or key symbol must be documented in SPEC.md and GLOSSARY.md.
    live_subsystems = subsystem_catalog()
    assert len(live_subsystems) >= 15
    for key, entry in sorted(live_subsystems.items()):
        modules = entry.get("modules") or []
        symbols = entry.get("symbols") or []
        tokens = [
            *(m.rsplit(".", 1)[-1] + ".py" for m in modules if isinstance(m, str)),
            *(s.rsplit(".", 1)[-1] for s in symbols if isinstance(s, str)),
        ]
        if tokens:
            assert any(tok in spec_text for tok in tokens), (
                f"Live subsystem {key!r} is undocumented in SPEC.md (checked {tokens})"
            )
            assert any(tok.removesuffix(".py") in glossary_text for tok in tokens), (
                f"Live subsystem {key!r} is undocumented in GLOSSARY.md (checked {tokens})"
            )

    docs = {
        "README.md": README_PATH.read_text(encoding="utf-8"),
        "AGENTS.md": AGENTS_PATH.read_text(encoding="utf-8"),
        "SKILL.md": SKILL_PATH.read_text(encoding="utf-8"),
        "vibewhl-dev.md": RULES_PATH.read_text(encoding="utf-8"),
    }
    for name, text in docs.items():
        stage_match = re.search(r"(\d+)\s+`?FX_STAGE_REGISTRY`?\s+stages", text)
        assert stage_match is not None, (
            f"Missing live FX_STAGE_REGISTRY stage count in {name}"
        )
        assert int(stage_match.group(1)) == live_stage_count, (
            f"Stale FX_STAGE_REGISTRY count in {name}: "
            f"documented {stage_match.group(1)}, live {live_stage_count}"
        )


def test_documented_cli_options_match_live_typer() -> None:
    """Every documented vibewhl CLI --flag in README.md exists on the live Typer CLI."""
    root_cmd = typer_get_command(cli_app)
    global_opts: set[str] = {
        opt for param in root_cmd.params for opt in param.opts if opt.startswith("--")
    }
    subcmd_opts: dict[str, set[str]] = {}
    all_live_opts: set[str] = set(global_opts)
    for cmd_name, cmd in getattr(root_cmd, "commands", {}).items():
        opts = {
            opt for param in cmd.params for opt in param.opts if opt.startswith("--")
        }
        subcmd_opts[cmd_name] = opts
        all_live_opts.update(opts)

    # Non-vibewhl CLI flags legitimately mentioned in README (uv/pip/ruff/etc.)
    non_vibewhl_flags = frozenset(
        {"--extra", "--group", "--no-sync", "--check", "--locked", "--strict"}
    )

    readme_lines = README_PATH.read_text(encoding="utf-8").splitlines()
    unknown_flags: list[str] = []
    for lineno, line in enumerate(readme_lines, start=1):
        # Skip non-vibewhl tool invocations (uv sync, ruff, etc.)
        stripped = line.strip()
        if stripped.startswith(("uv ", "pip ", "ruff ", "pytest ")):
            continue
        for flag in re.findall(r"(?<![A-Za-z0-9-])--[a-z][a-z0-9-]+", line):
            if flag in non_vibewhl_flags:
                continue
            if flag not in all_live_opts:
                unknown_flags.append(f"README.md:L{lineno}: unknown CLI flag '{flag}'")

        # Also validate flags used on explicit `vibewhl <subcmd> ...` command lines
        cmd_match = re.match(
            r"^(?:uv run\s+)?vibewhl\s+([a-z][a-z0-9-]*)\b(.*)$", stripped
        )
        if cmd_match:
            subcmd, rest = cmd_match.groups()
            if subcmd in subcmd_opts:
                valid_for_subcmd = subcmd_opts[subcmd] | global_opts
                for flag in re.findall(r"(?<![A-Za-z0-9-])--[a-z][a-z0-9-]+", rest):
                    if flag not in valid_for_subcmd:
                        unknown_flags.append(
                            f"README.md:L{lineno}: flag '{flag}' is not valid for "
                            f"'vibewhl {subcmd}'"
                        )

    assert not unknown_flags, "Documented CLI option drift detected:\n" + "\n".join(
        unknown_flags
    )


def test_spec_documented_module_symbols_exist_in_live_modules() -> None:
    """Backticked Python symbols documented on module lines in SPEC.md exist in those modules."""
    spec_text = SPEC_PATH.read_text(encoding="utf-8")
    tree_match = re.search(r"```text\n(.*?)```", spec_text, flags=re.DOTALL)
    assert tree_match is not None, (
        "SPEC.md is missing its repository layout ```text block"
    )

    # Non-symbol identifiers that legitimately appear in backticks on module lines
    # (e.g., parameter/kwarg names, preset names, CLI strings, or external dependency names).
    non_symbol_allowlist = frozenset(
        {
            "trim_db",
            "fader_db",
            "replace_track",
            "remove_track",
            "list_targets",
            "supersaw",
            "reese_bass",
            "fm_bell",
            "pluck",
            "acid_303",
            "FX_STAGE_REGISTRY",
            "AudioBuffer",
            "sounddevice",
        }
    )

    current_subpkg: str | None = None
    missing_symbols: list[str] = []

    for raw_line in tree_match.group(1).splitlines():
        subpkg_match = re.search(
            r"[├└]──\s+(theory|core|instruments|fx|assembly)/\s+#", raw_line
        )
        if subpkg_match:
            current_subpkg = subpkg_match.group(1)
            continue

        if current_subpkg is None:
            continue

        # Stop subpackage context when we leave `src/vibewhl/`
        if raw_line.startswith("└── tests/"):
            break

        mod_match = re.search(r"[├└]──\s+([A-Za-z0-9_]+)\.py\s+#\s*(.+)$", raw_line)
        if not mod_match:
            continue

        mod_stem, comment = mod_match.groups()
        verified_internal_modules = frozenset(
            {
                "_loudness",
                "_preset_helpers",
                "_preset_validation",
                "_render_plan",
                "_session_bounce",
                "_session_monitor",
                "_session_multiout",
            }
        )
        if (
            mod_stem in {"__init__", "__main__"}
            or (mod_stem.startswith("_") and mod_stem not in verified_internal_modules)
            or "Deprecated" in comment
        ):
            continue

        full_mod_name = f"vibewhl.{current_subpkg}.{mod_stem}"
        module = importlib.import_module(full_mod_name)

        # Extract single-identifier backticked tokens (optionally with trailing `()`)
        for token in re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)(?:\(\))?`", comment):
            if token in non_symbol_allowlist:
                continue
            found = hasattr(module, token)
            if not found and mod_stem.startswith("_session_"):
                found = hasattr(vibewhl.Session, token)
            if not found:
                missing_symbols.append(
                    f"{full_mod_name}: documented symbol '{token}' not found"
                )

    assert not missing_symbols, (
        "SPEC.md documents symbols absent from their live modules:\n"
        + "\n".join(missing_symbols)
    )


def test_agent_guides_cover_all_cli_commands_subsystems_and_canonical_imports() -> None:
    """AGENTS.md, SKILL.md, and README.md document every live CLI command, key studio subsystems, and canonical imports."""
    root_cmd = typer_get_command(cli_app)
    live_commands = sorted(getattr(root_cmd, "commands", {}).keys())
    assert live_commands, "No live Typer CLI commands discovered"

    guide_texts = {
        "AGENTS.md": AGENTS_PATH.read_text(encoding="utf-8"),
        "SKILL.md": SKILL_PATH.read_text(encoding="utf-8"),
        "README.md": README_PATH.read_text(encoding="utf-8"),
    }

    # 1. Every live CLI command appears as `vibewhl <cmd>` in AGENTS.md, SKILL.md, and README.md.
    missing_cmds: list[str] = []
    for guide_name, text in guide_texts.items():
        for cmd in live_commands:
            if f"vibewhl {cmd}" not in text:
                missing_cmds.append(f"{guide_name}: missing 'vibewhl {cmd}'")
    assert not missing_cmds, "Undocumented CLI commands in agent guides:\n" + "\n".join(
        missing_cmds
    )

    # 2. Key PR #200 & Wave 1-4 subsystems and canonical preset_for_role are documented in AGENTS.md and SKILL.md.
    required_tokens = (
        "preset_for_role",
        "ControlRoomConfig",
        "ReferenceABResult",
        "RenderQueue",
        "DrumSynth",
        "separate_stems",
        "replace_drums",
        "collect_session_assets",
        "relink_session_assets",
    )
    missing_tokens: list[str] = []
    for guide_name in ("AGENTS.md", "SKILL.md"):
        text = guide_texts[guide_name]
        for tok in required_tokens:
            if tok not in text:
                missing_tokens.append(f"{guide_name}: missing '{tok}'")
    assert not missing_tokens, (
        "Missing studio subsystem/API tokens in agent guides:\n"
        + "\n".join(missing_tokens)
    )

    # 3. Zero deprecated preset_for_role import paths in guides.
    deprecated_preset_patterns = (
        r"from\s+vibewhl\s+import\s+[^\n]*\bpreset_for_role\b",
        r"from\s+vibewhl\.assembly(?:\.session)?\s+import\s+[^\n]*\bpreset_for_role\b",
        r"vibewhl\.assembly\.preset_for_role\b",
    )
    dep_hits: list[str] = []
    for guide_name, text in guide_texts.items():
        for pat in deprecated_preset_patterns:
            for m in re.finditer(pat, text):
                dep_hits.append(f"{guide_name}: deprecated import {m.group(0)!r}")
    assert not dep_hits, "Deprecated preset_for_role imports in guides:\n" + "\n".join(
        dep_hits
    )


def test_aquanode_integration_guide_examples_and_counts_match_runtime(
    tmp_path: Path,
) -> None:
    """Every Python block in docs/aquanode-downspout-swtd-integration.md executes and counts match live catalogs."""
    from vibewhl.assembly.catalog import midi_fx_catalog

    guide_path = REPO_ROOT / "docs" / "aquanode-downspout-swtd-integration.md"
    text = guide_path.read_text(encoding="utf-8")

    # 1. Documented live catalog totals match runtime registries
    inst_doc = _parse_int(
        r"`instrument_catalog\(\)`\s*\|\s*\*\*(\d+)\*\*", text, "instrument_catalog()"
    )
    fx_doc = _parse_int(
        r"`effect_catalog\(\)`\s*\|\s*\*\*(\d+)\*\*", text, "effect_catalog()"
    )
    stage_doc = _parse_int(
        r"Across\s+(\d+)\s+`FX_STAGE_REGISTRY`\s+stages", text, "FX_STAGE_REGISTRY"
    )
    midi_doc = _parse_int(
        r"`midi_fx_catalog\(\)`\s*\|\s*\*\*(\d+)\*\*", text, "midi_fx_catalog()"
    )
    assert inst_doc == len(instrument_catalog())
    assert fx_doc == len(effect_catalog())
    assert stage_doc == len(FX_STAGE_REGISTRY)
    assert midi_doc == len(midi_fx_catalog())

    # 2. All Python code examples execute cleanly offline
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(blocks) >= 3, f"Expected >= 3 Python blocks in {guide_path.name}"
    for idx, block in enumerate(blocks, start=1):
        script_path = tmp_path / f"aquanode_block_{idx}.py"
        script_path.write_text(block, encoding="utf-8")
        runpy.run_path(str(script_path), run_name="__main__")


def test_subsystem_catalog_modules_and_symbols_resolve() -> None:
    """Every subsystem_catalog() entry points to real importable modules and live symbols."""
    catalog = subsystem_catalog()
    assert len(catalog) >= 40
    broken: list[str] = []
    for key, entry in sorted(catalog.items()):
        for sym in entry.get("symbols") or []:
            if not isinstance(sym, str):
                continue
            parts = sym.split(".")
            # Find the longest importable module prefix
            mod = None
            attr_parts: list[str] = []
            for split_idx in range(len(parts) - 1, 0, -1):
                candidate = ".".join(parts[:split_idx])
                try:
                    mod = importlib.import_module(candidate)
                except ImportError:
                    mod = None
                else:
                    attr_parts = parts[split_idx:]
                    break
            if mod is None:
                broken.append(f"{key}: could not import module for {sym!r}")
                continue
            obj: object = mod
            for attr in attr_parts:
                if not hasattr(obj, attr):
                    broken.append(f"{key}: missing attribute {attr!r} in {sym!r}")
                    break
                obj = getattr(obj, attr)
    assert not broken, "Broken subsystem_catalog() entries:\n" + "\n".join(broken)


def test_readme_session_method_references_exist() -> None:
    """Every `Session.<method>` reference in README.md exists on live vibewhl.Session."""
    readme = README_PATH.read_text(encoding="utf-8")
    missing: list[str] = []
    for match in re.finditer(
        r"`Session\.([a-zA-Z_][a-zA-Z0-9_]*)(?:\([^`]*\))?`", readme
    ):
        method_name = match.group(1)
        if not hasattr(vibewhl.Session, method_name):
            missing.append(f"Session.{method_name}")
    assert not missing, f"Broken Session method references in README.md: {missing}"
