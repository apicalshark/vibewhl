"""Executable documentation drift checks for onboarding guides.

Verifies offline that:
1. The ``README.md`` Quickstart executes end-to-end and writes ``mix.wav`` + ``stems/*.wav``.
2. All Typer CLI commands in ``vibewhl.cli`` are documented in ``README.md`` and ``SPEC.md``.
3. Key exported symbols and agent workflows (``Playlist``, ``Pattern``, ``Section``,
   ``Session.inspect_text()``, ``vibewhl catalog``, ``vibewhl analyze``) are valid and documented.
4. Documented registry counts in ``README.md``, ``SPEC.md``, and
   ``.agents/skills/vibe-producer/SKILL.md`` match live runtime registries.
5. Soundbank storage precedence in ``README.md``, ``AGENTS.md``, and ``SPEC.md``
   matches ``get_assets_dir()`` (4-step order ending in ``platformdirs``, never ``~/.cache/``).
"""

from __future__ import annotations

import ast
import re
import warnings
from pathlib import Path

import pytest

import vibewhl
from vibewhl.assets import (
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    get_assets_dir,
    list_starter_sfz,
)
from vibewhl.cli import app as cli_app
from vibewhl.core.catalog import effect_catalog, instrument_catalog
from vibewhl.instruments.sample_library import list_sample_categories

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"
SPEC_PATH = REPO_ROOT / "SPEC.md"
SKILL_PATH = REPO_ROOT / ".agents" / "skills" / "vibe-producer" / "SKILL.md"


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


def _parse_int(pattern: str, text: str, label: str) -> int:
    match = re.search(pattern, text)
    assert match is not None, f"Could not find documented count for {label}"
    return int(match.group(1).replace(",", ""))


def test_readme_quickstart_executes_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """README.md Quickstart runs end-to-end offline and produces mix.wav + stems/*.wav."""
    code = _extract_quickstart_python(README_PATH.read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)

    namespace: dict[str, object] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        exec(compile(code, str(README_PATH), "exec"), namespace)  # noqa: S102

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == [], (
        "README.md Quickstart emitted DeprecationWarning(s): "
        + "; ".join(str(w.message) for w in dep_warnings)
    )

    out_dir = tmp_path / "outputs" / "quickstart"
    mix_path = out_dir / "mix.wav"
    assert mix_path.is_file() and mix_path.stat().st_size > 0

    stems_dir = out_dir / "stems"
    stem_files = sorted(p.name for p in stems_dir.glob("*.wav"))
    assert stem_files == ["bass.wav", "drums.wav", "pad.wav", "riser.wav"]
    for stem_name in stem_files:
        assert (stems_dir / stem_name).stat().st_size > 0


def test_cli_commands_documented() -> None:
    """Every Typer command registered in vibewhl.cli appears in README.md and SPEC.md."""
    readme = README_PATH.read_text(encoding="utf-8")
    spec = SPEC_PATH.read_text(encoding="utf-8")

    commands = sorted(
        cmd.name or cmd.callback.__name__.replace("_", "-")
        for cmd in cli_app.registered_commands
        if cmd.callback is not None
    )
    assert commands, "Expected registered Typer commands on vibewhl.cli.app"

    for cmd_name in commands:
        assert re.search(rf"\b{re.escape(cmd_name)}\b", readme), (
            f"CLI command '{cmd_name}' is missing from README.md"
        )
        assert re.search(rf"\b{re.escape(cmd_name)}\b", spec), (
            f"CLI command '{cmd_name}' is missing from SPEC.md"
        )


def test_documented_symbols_and_workflows() -> None:
    """Core public symbols and agent workflows exist in code and are documented across guides."""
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

    assert callable(getattr(vibewhl.Session, "inspect_text", None))

    guides = {
        "README.md": README_PATH.read_text(encoding="utf-8"),
        "SPEC.md": SPEC_PATH.read_text(encoding="utf-8"),
        "SKILL.md": SKILL_PATH.read_text(encoding="utf-8"),
    }
    required_terms = [
        "vibewhl catalog",
        "vibewhl analyze",
        "Playlist",
        "Pattern",
        "Section",
        "inspect_text()",
    ]
    for guide_name, text in guides.items():
        for term in required_terms:
            assert term in text, f"'{term}' is missing from {guide_name}"


def test_registry_counts_match_docs() -> None:
    """Documented registry counts in README.md, SPEC.md, and SKILL.md match live registries."""
    readme = README_PATH.read_text(encoding="utf-8")
    spec = SPEC_PATH.read_text(encoding="utf-8")
    skill = SKILL_PATH.read_text(encoding="utf-8")

    live_synths = len(vibewhl.SYNTH_PRESETS)
    live_sfz_banks = len(SFZ_BANK_REGISTRY)
    live_starter_sfz = len(list_starter_sfz())
    live_drums = len(vibewhl.DRUM_PRESETS)
    live_master_looks = len(vibewhl.MASTER_LOOKS)
    live_genres = len(vibewhl.GENRE_PALETTES)
    live_soundfonts = len(SOUNDFONT_REGISTRY)
    live_instruments = len(instrument_catalog())
    live_effects = len(effect_catalog())
    live_samples = sum(list_sample_categories().values())

    # README.md counts
    assert _parse_int(r"\*\*(\d+)\s+Faust DSP Synths", readme, "README synths") == live_synths
    assert _parse_int(r"\*\*([\d,]+)\*\*\s+ready-to-use bundled samples", readme, "README samples") == live_samples
    assert _parse_int(r"\*\*(\d+)\*\*\s+procedural drum presets", readme, "README drums") == live_drums
    assert _parse_int(r"\*\*(\d+)\*\*\s+offline starter `\.sfz` patches", readme, "README starter SFZ") == live_starter_sfz
    assert _parse_int(r"\*\*(\d+)\*\*\s+GM SoundFonts", readme, "README SoundFonts") == live_soundfonts
    assert _parse_int(r"\*\*(\d+)\*\*\s+curated CC0/CC-BY SFZ banks", readme, "README SFZ banks") == live_sfz_banks
    assert _parse_int(r"\*\*(\d+)\*\*\s+genre palettes", readme, "README genre palettes") == live_genres
    assert _parse_int(r"\*\*(\d+)\*\*\s+mastering looks", readme, "README mastering looks") == live_master_looks
    assert _parse_int(r"instrument engines \((\d+)\)", readme, "README catalog instruments") == live_instruments
    assert _parse_int(r"FXChain stages \((\d+)\)", readme, "README catalog effects") == live_effects

    # SPEC.md counts
    assert _parse_int(r"(\d+)\s+Faust synths", spec, "SPEC layout synths") == live_synths
    assert _parse_int(r"(\d+)\s+polyphonic Faust synths", spec, "SPEC milestone synths") == live_synths
    assert _parse_int(r"(\d+)\s+procedural `DRUM_PRESETS`", spec, "SPEC layout drums") == live_drums
    assert _parse_int(r"(\d+)\s+procedural drum presets", spec, "SPEC milestone drums") == live_drums
    assert _parse_int(r"(\d+)\s+starter SFZ", spec, "SPEC layout starter SFZ") == live_starter_sfz
    assert _parse_int(r"(\d+)\s+bundled offline starter `\.sfz` patches", spec, "SPEC milestone starter SFZ") == live_starter_sfz
    assert _parse_int(r"(\d+)\s+SFZ banks", spec, "SPEC layout SFZ banks") == live_sfz_banks
    assert _parse_int(r"(\d+)\s+downloadable SFZ banks", spec, "SPEC milestone SFZ banks") == live_sfz_banks
    assert _parse_int(r"(\d+)\s+`MASTER_LOOKS`", spec, "SPEC layout master looks") == live_master_looks
    assert _parse_int(r"(\d+)\s+mastering looks", spec, "SPEC milestone master looks") == live_master_looks
    assert _parse_int(r"(\d+)\s+curated `GENRE_PALETTES`", spec, "SPEC layout genre palettes") == live_genres
    assert _parse_int(r"(\d+)\s+genre palettes", spec, "SPEC milestone genre palettes") == live_genres
    assert _parse_int(r"`instrument_catalog\(\)` \((\d+)\s+instruments\)", spec, "SPEC catalog instruments") == live_instruments
    assert _parse_int(r"`effect_catalog\(\)` \((\d+)\s+FX stages\)", spec, "SPEC catalog effects") == live_effects

    # SKILL.md counts & listed names
    assert _parse_int(r"(\d+)\s+instrument engines", skill, "SKILL catalog instruments") == live_instruments
    assert _parse_int(r"(\d+)\s+FX stages", skill, "SKILL catalog effects") == live_effects
    assert _parse_int(r"(\d+)\s+Faust `Synth` presets", skill, "SKILL synths") == live_synths
    assert _parse_int(r"(\d+)\s+procedural drum presets", skill, "SKILL drums") == live_drums
    assert _parse_int(r"(\d+)\s+offline starter SFZ patches", skill, "SKILL starter SFZ") == live_starter_sfz
    assert _parse_int(r"(\d+)\s+downloadable SFZ banks", skill, "SKILL SFZ banks") == live_sfz_banks
    assert _parse_int(r"(\d+)\s+`GENRE_PALETTES`", skill, "SKILL genre palettes") == live_genres
    assert _parse_int(r"\*\*(\d+)\s+Studio Mastering Looks", skill, "SKILL master looks") == live_master_looks

    for genre_name in vibewhl.GENRE_PALETTES:
        assert f"`{genre_name}`" in skill, f"Genre palette '{genre_name}' missing from SKILL.md"
    for look_name in vibewhl.MASTER_LOOKS:
        assert f"`{look_name}`" in skill, f"Master look '{look_name}' missing from SKILL.md"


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


def test_examples_have_no_deprecated_imports_or_gain_db() -> None:
    """Scripts under examples/ must not use deprecated top-level imports or deprecated gain_db args."""
    examples_dir = REPO_ROOT / "examples"
    example_files = sorted(examples_dir.glob("*.py"))
    assert example_files, "Expected example scripts under examples/"

    deprecated_exports = set(vibewhl._DEPRECATED_EXPORTS.keys())
    deprecated_gain_callables = {"add_track", "add_bus", "add_aux", "replace_track", "Track", "Bus"}
    violations: list[str] = []

    for script_path in example_files:
        tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "vibewhl":
                for alias in node.names:
                    if alias.name in deprecated_exports:
                        violations.append(
                            f"{script_path.name}:{node.lineno}: deprecated top-level import '{alias.name}'"
                        )
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in ("vibewhl", "v")
                and node.attr in deprecated_exports
            ):
                violations.append(
                    f"{script_path.name}:{node.lineno}: deprecated attribute '{node.value.id}.{node.attr}'"
                )
            if isinstance(node, ast.Call):
                fn = node.func
                fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if fn_name in deprecated_gain_callables:
                    for kw in node.keywords:
                        if kw.arg == "gain_db":
                            violations.append(
                                f"{script_path.name}:{node.lineno}: deprecated 'gain_db' argument on {fn_name}()"
                            )

    assert violations == [], "Deprecated API usage found in examples/:\n" + "\n".join(violations)
