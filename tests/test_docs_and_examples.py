"""CI guardrails for README Quickstart, offline examples, CLI docs, and live registry counts."""

from __future__ import annotations

import ast
import re
import runpy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from vibewhl.assets import (
    IR_REGISTRY,
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    list_starter_sfz,
)
from vibewhl.cli import app as cli_app
from vibewhl.instruments.drum_kit import DRUM_PRESETS
from vibewhl.instruments.faust_sfx import SFX_PRESETS
from vibewhl.instruments.faust_synths import SYNTH_PRESETS
from vibewhl.instruments.sample_library import list_sample_categories, list_wavetables

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
SPEC_PATH = REPO_ROOT / "SPEC.md"
EXAMPLES_DIR = REPO_ROOT / "examples"
QUICKSTART_EXAMPLE = EXAMPLES_DIR / "quickstart_offline.py"
EXAMPLES_README = EXAMPLES_DIR / "README.md"


def _extract_readme_quickstart() -> str:
    text = README_PATH.read_text(encoding="utf-8")
    match = re.search(
        r"##\s+Quickstart\b.*?```python\n(.*?)```",
        text,
        flags=re.DOTALL,
    )
    assert match is not None, "Could not find a ```python code block under '## Quickstart' in README.md"
    return match.group(1)


def _assert_render_bundle_has_audio(out_dir: Path) -> None:
    mix_path = out_dir / "mix.wav"
    stems_dir = out_dir / "stems"
    assert mix_path.exists(), f"Missing rendered mix: {mix_path}"
    assert stems_dir.is_dir(), f"Missing stems directory: {stems_dir}"

    mix_audio, sr = sf.read(mix_path, dtype="float32")
    assert sr == 48_000
    assert mix_audio.ndim == 2 and mix_audio.shape[1] == 2
    assert float(np.sqrt(np.mean(mix_audio**2))) > 1e-4, "Rendered mix.wav has near-zero audio energy"

    stem_files = sorted(stems_dir.glob("*.wav"))
    assert stem_files, f"No stem WAV files written in {stems_dir}"
    for stem_path in stem_files:
        stem_audio, stem_sr = sf.read(stem_path, dtype="float32")
        assert stem_sr == 48_000
        assert float(np.max(np.abs(stem_audio))) > 1e-4, f"Stem {stem_path.name} is silent"


def test_readme_quickstart_executes_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = _extract_readme_quickstart()
    script_path = tmp_path / "readme_quickstart.py"
    script_path.write_text(code, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(script_path), run_name="__main__")
    _assert_render_bundle_has_audio(tmp_path / "outputs" / "quickstart")


def test_quickstart_offline_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert QUICKSTART_EXAMPLE.exists(), "examples/quickstart_offline.py is missing"
    source = QUICKSTART_EXAMPLE.read_text(encoding="utf-8")
    lines = source.splitlines()
    assert len(lines) < 80, f"examples/quickstart_offline.py must be < 80 lines, got {len(lines)}"

    tree = ast.parse(source, filename=str(QUICKSTART_EXAMPLE))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("pedalboard"), (
                    "examples/quickstart_offline.py must not import pedalboard directly"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("pedalboard"), (
                "examples/quickstart_offline.py must not import pedalboard directly"
            )
            if mod.startswith("vibewhl"):
                assert mod == "vibewhl", (
                    f"examples/quickstart_offline.py should use only top-level public vibewhl imports, got '{mod}'"
                )

    for forbidden in ("load_sfz", "ensure_soundfont", "ensure_sfz_bank", "ensure_genre_banks", "ensure_ir"):
        assert forbidden not in source, f"Offline starter script must not call '{forbidden}'"

    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(QUICKSTART_EXAMPLE), run_name="__main__")
    _assert_render_bundle_has_audio(tmp_path / "outputs" / "quickstart_offline")


def test_cli_commands_documented() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    spec_text = SPEC_PATH.read_text(encoding="utf-8")

    registered = [
        cmd.name or cmd.callback.__name__
        for cmd in cli_app.registered_commands
        if cmd.callback is not None
    ]
    assert registered, "No CLI commands found on vibewhl.cli.app"

    for cmd_name in registered:
        token = f"vibewhl {cmd_name}"
        assert token in readme_text, f"CLI command '{token}' is missing from README.md"
        assert token in spec_text, f"CLI command '{token}' is missing from SPEC.md"


def test_readme_counts_match_live_registries() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    sample_cats = list_sample_categories()
    expected_counts = {
        "Faust DSP Synths": (r"\*\*(\d+)\s+Faust DSP Synths", len(SYNTH_PRESETS)),
        "Procedural SFX": (r"&\s+(\d+)\s+Procedural SFX\*\*", len(SFX_PRESETS)),
        "bundled sounds": (r"\*\*([\d,]+)\*\*\s+ready-to-use bundled sounds", sum(sample_cats.values())),
        "DrumSynth patches": (r"including\s+([\d,]+)\s+DrumSynth patches", sample_cats.get("drumsynth", 0)),
        "procedural drum presets": (r"\*\*(\d+)\*\*\s+procedural drum presets", len(DRUM_PRESETS)),
        "bandlimited mipmap wavetables": (r"\*\*(\d+)\*\*\s+bandlimited mipmap wavetables", len(list_wavetables())),
        "offline starter .sfz patches": (r"\*\*(\d+)\*\*\s+offline starter `\.sfz` patches", len(list_starter_sfz())),
        "GM SoundFonts": (r"\*\*(\d+)\*\*\s+GM SoundFonts", len(SOUNDFONT_REGISTRY)),
        "curated SFZ banks": (r"\*\*(\d+)\*\*\s+curated CC0/CC-BY SFZ banks", len(SFZ_BANK_REGISTRY)),
        "OpenAIR IRs": (r"\*\*(\d+)\*\*\s+OpenAIR impulse responses \(IRs\)", len(IR_REGISTRY)),
    }

    for label, (pattern, live_value) in expected_counts.items():
        match = re.search(pattern, readme_text)
        assert match is not None, f"Could not find documented count for '{label}' in README.md"
        doc_value = int(match.group(1).replace(",", ""))
        assert doc_value == live_value, (
            f"README.md documents {doc_value} {label}, but live registry has {live_value}"
        )


def test_examples_index_covers_all_scripts() -> None:
    assert EXAMPLES_README.exists(), "examples/README.md is missing"
    index_text = EXAMPLES_README.read_text(encoding="utf-8")

    for script in sorted(EXAMPLES_DIR.glob("*.py")):
        row_match = re.search(
            rf"^\|.*`{re.escape(script.name)}`.*\|.*(Offline|Download-backed).*\|",
            index_text,
            flags=re.MULTILINE,
        )
        assert row_match is not None, (
            f"examples/README.md must list '{script.name}' with an Offline or Download-backed label"
        )
