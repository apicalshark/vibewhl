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

import inspect
import json
import re
import shlex
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import typer.main
from typer.testing import CliRunner

import vibewhl
from vibewhl.assets import (
    SFZ_BANK_REGISTRY,
    SOUNDFONT_REGISTRY,
    get_assets_dir,
    list_starter_sfz,
)
from vibewhl.cli import app as cli_app
from vibewhl.core.catalog import effect_catalog, instrument_catalog
from vibewhl.fx.master import MASTER_LOOKS, measure_true_peak_dbtp
from vibewhl.genres import GENRE_PALETTES
from vibewhl.instruments.drum_kit import DRUM_PRESETS
from vibewhl.instruments.faust_synths import SYNTH_PRESETS
from vibewhl.instruments.sample_library import list_sample_categories

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
AGENTS_PATH = REPO_ROOT / "AGENTS.md"
SPEC_PATH = REPO_ROOT / "SPEC.md"
SKILL_PATH = REPO_ROOT / ".agents" / "skills" / "vibe-producer" / "SKILL.md"
NETWORK_ONLY_CLI_COMMANDS = frozenset({"fetch-assets", "fetch-genre"})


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


def _extract_cli_reference_commands(readme_text: str) -> list[list[str]]:
    """Extract all ``vibewhl ...`` commands from the ``## CLI Reference`` bash block."""
    section_match = re.search(
        r"^## CLI Reference\b(.*?)(?:^## |\Z)",
        readme_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert section_match is not None, "README.md is missing a '## CLI Reference' section"
    code_match = re.search(
        r"```bash\n(.*?)```",
        section_match.group(1),
        flags=re.DOTALL,
    )
    assert code_match is not None, "README.md CLI Reference section has no ```bash block"

    commands: list[list[str]] = []
    for raw_line in code_match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = shlex.split(line)
        assert tokens and tokens[0] == "vibewhl", (
            f"Unexpected non-vibewhl line in README.md CLI Reference: {raw_line!r}"
        )
        commands.append(tokens[1:])
    assert commands, "README.md CLI Reference bash block contained no commands"
    return commands


def _assert_no_onboarding_warnings(
    recorded: list[warnings.WarningMessage], context: str
) -> None:
    """Fail if any DeprecationWarning or UserWarning was emitted."""
    bad = [
        f"{w.category.__name__}: {w.message}"
        for w in recorded
        if issubclass(w.category, (DeprecationWarning, UserWarning))
    ]
    assert not bad, f"{context} emitted unexpected warnings:\n" + "\n".join(bad)


def _assert_stems_non_clipping(stems_dir: Path, *, max_peak_dbfs: float = -1.0) -> list[str]:
    """Verify every stem WAV is non-empty and stays within target headroom (zero clipping)."""
    stem_paths = sorted(stems_dir.glob("*.wav"))
    assert stem_paths, f"No stem WAV files found in {stems_dir}"
    for stem_path in stem_paths:
        assert stem_path.stat().st_size > 0, f"Empty stem file: {stem_path}"
        data, _ = sf.read(stem_path, dtype="float32")
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        peak_db = 20.0 * float(np.log10(peak)) if peak > 0.0 else float("-inf")
        assert peak_db <= max_peak_dbfs, (
            f"Stem '{stem_path.name}' peaked at {peak_db:+.2f} dBFS "
            f"(exceeds {max_peak_dbfs:+.1f} dBFS headroom)"
        )
    return [p.name for p in stem_paths]


def _parse_int(pattern: str, text: str, label: str) -> int:
    match = re.search(pattern, text)
    assert match is not None, f"Could not find documented count for {label}"
    return int(match.group(1).replace(",", ""))


def test_readme_quickstart_executes_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """README.md Quickstart runs end-to-end offline with zero warnings and zero stem clipping."""
    code = _extract_quickstart_python(README_PATH.read_text(encoding="utf-8"))
    monkeypatch.chdir(tmp_path)

    namespace: dict[str, object] = {}
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        exec(compile(code, str(README_PATH), "exec"), namespace)  # noqa: S102

    _assert_no_onboarding_warnings(recorded, "README.md Quickstart")

    out_dir = tmp_path / "outputs" / "quickstart"
    mix_path = out_dir / "mix.wav"
    assert mix_path.is_file() and mix_path.stat().st_size > 0

    stem_files = _assert_stems_non_clipping(out_dir / "stems")
    assert stem_files == ["bass.wav", "drums.wav", "pad.wav", "riser.wav"]


def test_cli_commands_documented() -> None:
    """Every Typer command registered in vibewhl.cli has an explicit CLI entry in README.md and SPEC.md."""
    readme = README_PATH.read_text(encoding="utf-8")
    spec = SPEC_PATH.read_text(encoding="utf-8")

    commands = sorted(
        cmd.name or cmd.callback.__name__.replace("_", "-")
        for cmd in cli_app.registered_commands
        if cmd.callback is not None
    )
    assert commands, "Expected registered Typer commands on vibewhl.cli.app"

    cli_layout_match = re.search(r"cli\.py\s+#(.*)$", spec, flags=re.MULTILINE)
    assert cli_layout_match is not None, "SPEC.md is missing the cli.py repository layout entry"
    cli_layout_comment = cli_layout_match.group(1)

    for cmd_name in commands:
        explicit_pattern = rf"\bvibewhl\s+{re.escape(cmd_name)}\b"
        assert re.search(explicit_pattern, readme), (
            f"CLI command 'vibewhl {cmd_name}' is missing from README.md"
        )
        assert re.search(explicit_pattern, spec), (
            f"CLI command 'vibewhl {cmd_name}' is missing from SPEC.md"
        )
        assert (
            f"`{cmd_name}`" in cli_layout_comment
            or f"`vibewhl {cmd_name}`" in cli_layout_comment
        ), f"CLI command '{cmd_name}' is missing from SPEC.md cli.py layout comment"


def test_readme_cli_reference_executes_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every offline README.md CLI Reference command exits 0 and creates documented outputs."""
    readme = README_PATH.read_text(encoding="utf-8")
    cli_invocations = _extract_cli_reference_commands(readme)
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()
    click_group = typer.main.get_command(cli_app)
    seen_commands: set[str] = set()

    for argv in cli_invocations:
        cmd_name, cmd_args = argv[0], argv[1:]
        seen_commands.add(cmd_name)

        if cmd_name in NETWORK_ONLY_CLI_COMMANDS:
            sub_cmd = click_group.commands.get(cmd_name)
            assert sub_cmd is not None, f"Unknown CLI command in README.md: {cmd_name}"
            with sub_cmd.make_context(cmd_name, list(cmd_args)):
                pass
            help_res = runner.invoke(cli_app, [cmd_name, "--help"])
            assert help_res.exit_code == 0, (
                f"'vibewhl {cmd_name} --help' failed ({help_res.exit_code}):\n{help_res.output}"
            )
            continue

        result = runner.invoke(cli_app, argv)
        assert result.exit_code == 0, (
            f"README.md CLI command 'vibewhl {' '.join(argv)}' failed "
            f"(exit {result.exit_code}):\n{result.output}"
        )

    registered = {
        cmd.name or cmd.callback.__name__.replace("_", "-")
        for cmd in cli_app.registered_commands
        if cmd.callback is not None
    }
    assert registered <= seen_commands, (
        f"CLI commands missing from README.md CLI Reference: {sorted(registered - seen_commands)}"
    )

    # Verify documented artifacts created by the offline CLI Reference sequence
    assert (tmp_path / "my_track" / "song.py").is_file()
    mix_path = tmp_path / "my_track" / "outputs" / "mix.wav"
    assert mix_path.is_file() and mix_path.stat().st_size > 0
    _assert_stems_non_clipping(tmp_path / "my_track" / "outputs" / "stems")

    preview_path = tmp_path / "preview.wav"
    assert preview_path.is_file() and preview_path.stat().st_size > 0

    dawproject_path = tmp_path / "my_track.dawproject"
    assert dawproject_path.is_file() and dawproject_path.stat().st_size > 0

    imported_json_path = tmp_path / "imported_session.json"
    assert imported_json_path.is_file()
    imported_data = json.loads(imported_json_path.read_text(encoding="utf-8"))
    assert isinstance(imported_data, dict) and "tracks" in imported_data

    report_json_path = tmp_path / "my_track" / "outputs" / "report.json"
    assert report_json_path.is_file()
    report_data = json.loads(report_json_path.read_text(encoding="utf-8"))
    assert isinstance(report_data, dict)


@pytest.mark.parametrize("template", ["house", "ambient", "sfx"])
def test_starter_templates_render_zero_warnings(
    template: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All vibewhl init starter templates render cleanly with zero warnings and zero clipping."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    project_dir = tmp_path / f"starter_{template}"

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        init_res = runner.invoke(cli_app, ["init", str(project_dir), "--template", template])
        assert init_res.exit_code == 0, (
            f"vibewhl init --template {template} failed ({init_res.exit_code}):\n{init_res.output}"
        )

        script_path = project_dir / "song.py"
        assert script_path.is_file()

        render_res = runner.invoke(cli_app, ["render", str(script_path)])
        assert render_res.exit_code == 0, (
            f"vibewhl render ({template}) failed ({render_res.exit_code}):\n{render_res.output}"
        )

    _assert_no_onboarding_warnings(recorded, f"starter template '{template}'")

    mix_path = project_dir / "outputs" / "mix.wav"
    assert mix_path.is_file() and mix_path.stat().st_size > 0
    _assert_stems_non_clipping(project_dir / "outputs" / "stems")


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
    live_oversample = int(
        inspect.signature(measure_true_peak_dbtp).parameters["oversample"].default
    )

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
    assert _parse_int(r"`FXChain`\s+\((\d+)\s+studio FX stages", readme, "README features effects") == live_effects
    assert _parse_int(r"verified via (\d+)× `soxr` oversampling", readme, "README features oversample") == live_oversample
    assert _parse_int(r"and (\d+)× `soxr` oversampled true-peak", readme, "README architecture oversample") == live_oversample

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
    assert _parse_int(r"\((\d+)\s+cataloged FX stages\)", spec, "SPEC chain.py effects") == live_effects
    assert _parse_int(r"(\d+)x soxr dBTP verify", spec, "SPEC master.py oversample") == live_oversample
    assert _parse_int(r"`soxr` (\d+)×", spec, "SPEC milestone oversample") == live_oversample

    # SKILL.md counts & listed names
    assert _parse_int(r"(\d+)\s+instrument engines", skill, "SKILL catalog instruments") == live_instruments
    assert _parse_int(r"(\d+)\s+FX stages", skill, "SKILL catalog effects") == live_effects
    assert _parse_int(r"(\d+)\s+Faust `Synth` presets", skill, "SKILL synths") == live_synths
    assert _parse_int(r"(\d+)\s+procedural drum presets", skill, "SKILL drums") == live_drums
    assert _parse_int(r"(\d+)\s+offline starter SFZ patches", skill, "SKILL starter SFZ") == live_starter_sfz
    assert _parse_int(r"(\d+)\s+downloadable SFZ banks", skill, "SKILL SFZ banks") == live_sfz_banks
    assert _parse_int(r"(\d+)\s+`GENRE_PALETTES`", skill, "SKILL genre palettes") == live_genres
    assert _parse_int(r"\*\*(\d+)\s+Studio Mastering Looks", skill, "SKILL master looks") == live_master_looks

    for genre_name in GENRE_PALETTES:
        assert f"`{genre_name}`" in skill, f"Genre palette '{genre_name}' missing from SKILL.md"
    for look_name in MASTER_LOOKS:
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
