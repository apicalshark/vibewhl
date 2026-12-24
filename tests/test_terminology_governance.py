"""Terminology, glossary self-consistency, ADR coverage, and deprecation alias governance tests."""

from __future__ import annotations

import importlib
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from pedalboard import HighpassFilter
from typer.testing import CliRunner

import vibewhl
import vibewhl.fx as fx_pkg
from vibewhl.cli import app
from vibewhl.cli_templates import scaffold_project, scaffold_session
from vibewhl.core.buffer import AudioBuffer
from vibewhl.fx.chain import FXChain
from vibewhl.fx.modular import channel_utility, track_utility
from vibewhl.fx.studio_chains import (
    TRACK_CHAIN_PRESETS,
    get_channel_chain,
    get_track_chain,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GLOSSARY_PATH = REPO_ROOT / "GLOSSARY.md"
ADR_DIR = REPO_ROOT / "docs" / "adr"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ENTRY_RE = re.compile(
    r"^\*\*(?P<term>[^*]+)\*\*:\n(?P<definition>[^\n]+)\n_Avoid_: (?P<avoid>[^\n]+)$",
    re.MULTILINE,
)

# Terms whose _Avoid_ entries explicitly scope out domain-distinct usages in GLOSSARY.md.
_SCOPED_AVOID_EXEMPTIONS: dict[str, tuple[str, ...]] = {
    "channel": ("Audio Buffer", "SoundFont"),
    "layer": ("SFZ Bank",),
    "bus": (
        "Track",
        "Aux Bus",
        "Automation Lane",
        "Session",
        "FX Chain",
        "Sidechain Route",
        "Mix",
    ),
    "grid": ("Meter Map", "Pattern", "Beat Slicer"),
    "project": ("DAWproject",),
    "generator": ("SFX Generator",),
    "sfz": ("SFZ Bank", "Instrument Protocol & Registry"),
    "pedalboard": ("FX Chain",),
}


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _split_avoid_items(avoid_line: str) -> list[str]:
    """Split comma-separated _Avoid_ terms while ignoring commas inside parentheses."""
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in avoid_line:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            items.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    if buf:
        items.append("".join(buf).strip())
    cleaned: list[str] = []
    for raw in items:
        base = re.sub(r"\s*\([^)]*\)", "", raw).strip()
        if base:
            cleaned.append(base)
    return cleaned


def _parse_glossary() -> list[tuple[str, str, list[str]]]:
    text = GLOSSARY_PATH.read_text(encoding="utf-8")
    return [
        (
            m.group("term").strip(),
            m.group("definition").strip(),
            _split_avoid_items(m.group("avoid")),
        )
        for m in _ENTRY_RE.finditer(text)
    ]


def test_glossary_defines_all_audited_subsystems() -> None:
    entries = _parse_glossary()
    terms = {term for term, _, _ in entries}
    required_terms = {
        "Audio Buffer",
        "Timeline",
        "Meter Map",
        "Tuning System",
        "Note Event",
        "Track",
        "Pattern",
        "Clip",
        "Playlist",
        "Section",
        "Chord Lane",
        "Bus",
        "Aux Bus",
        "Automation Lane",
        "Modulator",
        "Modulation Graph",
        "MIDI FX Chain",
        "Session",
        "DAWproject",
        "Instrument",
        "Instrument Protocol & Registry",
        "SoundFont",
        "SFZ Bank",
        "SFX Generator",
        "Foley Engine",
        "DrumSynth",
        "Drum Kit",
        "Sample Instrument",
        "Multi-Zone Sampler",
        "Beat Slicer",
        "Wavetable Synth",
        "Granular Synth",
        "Parameterized Synths",
        "Preset",
        "FX Chain",
        "Mid-Side & Frequency-Split FX",
        "Amp/Cab & Vocal DSP",
        "Sidechain Route",
        "Render Bundle",
        "Mix",
        "Stem",
        "Audio Analyzer",
        "Export Config & Dither Mode",
        "Playback Engine",
        "SMS Synthesis & Mix Reverse-Engineering",
        "Audio Stream I/O",
        "Track Freeze",
        "Elastic Warp",
        "Score Interchange",
        "Audio-to-MIDI Transcription",
        "Audio Restoration FX",
    }
    missing = sorted(required_terms - terms)
    assert not missing, f"GLOSSARY.md is missing canonical terms: {missing}"


def test_glossary_has_no_self_contradictory_avoid_terms() -> None:
    entries = _parse_glossary()
    assert entries, "Failed to parse entries from GLOSSARY.md"

    avoid_terms: list[tuple[str, str]] = []
    for source_term, _, avoids in entries:
        for avoid in avoids:
            avoid_terms.append((source_term, avoid))

    terms_set = {term for term, _, _ in entries}
    bold_term_re = re.compile(r"\*\*([^*]+)\*\*")

    violations: list[str] = []
    for target_term, definition, _ in entries:
        # Remove backticked symbol/file references and references to defined canonical **Terms**
        # (including simple plurals such as **Tracks**, **Buses**, **Audio Buffers**) before checking prose.
        prose = re.sub(r"`[^`]+`", "", definition)
        prose = bold_term_re.sub(
            lambda m: (
                ""
                if (
                    m.group(1) in terms_set
                    or m.group(1).rstrip("s") in terms_set
                    or m.group(1).removesuffix("es") in terms_set
                )
                else m.group(0)
            ),
            prose,
        )
        for source_term, avoid in avoid_terms:
            avoid_lower = avoid.lower()
            if target_term in _SCOPED_AVOID_EXEMPTIONS.get(avoid_lower, ()):
                continue
            pattern = re.compile(rf"\b{re.escape(avoid)}s?\b", re.IGNORECASE)
            if pattern.search(prose):
                violations.append(
                    f"Definition of {target_term!r} uses forbidden term {avoid!r} "
                    f"(avoided by {source_term!r}): {definition}"
                )

    assert not violations, "GLOSSARY.md self-contradictions found:\n" + "\n".join(
        violations
    )


def test_cli_init_and_render_help_use_session_terminology() -> None:
    runner = CliRunner()
    for cmd in ("init", "render"):
        res = runner.invoke(app, [cmd, "--help"])
        assert res.exit_code == 0, res.output
        clean = _strip_ansi(res.output)
        assert "Session" in clean, (
            f"`vibewhl {cmd} --help` should reference Session:\n{clean}"
        )
        assert not re.search(r"\bsong\b", clean, re.IGNORECASE), (
            f"`vibewhl {cmd} --help` must not use forbidden term 'song':\n{clean}"
        )
        assert not re.search(r"\bproject\b", clean, re.IGNORECASE), (
            f"`vibewhl {cmd} --help` must not use forbidden term 'project':\n{clean}"
        )


def _identifier_words(name: str) -> set[str]:
    """Split a snake_case or CamelCase identifier into lowercase word tokens."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", spaced)
    return {tok.lower() for tok in spaced.split("_") if tok}


def test_public_exports_avoid_unaliased_forbidden_synonyms() -> None:
    forbidden_tokens = {
        "rack",
        "racks",
        "channel",
        "channels",
        "plugin",
        "plugins",
        "song",
        "songs",
        "project",
        "projects",
    }

    for name in vibewhl.__all__:
        overlap = _identifier_words(name) & forbidden_tokens
        assert not overlap, (
            f"Top-level export {name!r} uses forbidden term(s): {sorted(overlap)}"
        )

    deprecated_fx = getattr(fx_pkg, "_DEPRECATED_ALIASES", frozenset())
    canonical_rack_exports = frozenset({"AudioEffectRack", "RackMacroBinding"})
    for name in fx_pkg.__all__:
        if name in deprecated_fx or name in canonical_rack_exports:
            continue
        overlap = _identifier_words(name) & forbidden_tokens
        assert not overlap, (
            f"Canonical vibewhl.fx export {name!r} uses forbidden term(s): {sorted(overlap)}"
        )


def test_racks_and_channel_utility_deprecation_aliases() -> None:
    buf = AudioBuffer(
        np.vstack([np.linspace(-0.2, 0.2, 256), np.linspace(0.3, -0.3, 256)]).astype(
            np.float32
        )
    )

    # Canonical track_utility emits no DeprecationWarning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        canonical_out = track_utility(buf, swap_lr=True, gain_db=-3.0)
        chain_out = FXChain().track_utility(swap_lr=True, gain_db=-3.0).process(buf)
    assert not caught
    assert np.allclose(canonical_out.data, chain_out.data)

    # Deprecated channel_utility and FXChain.channel_utility warn and match output.
    with pytest.warns(DeprecationWarning, match="track_utility"):
        legacy_out = channel_utility(buf, swap_lr=True, gain_db=-3.0)
    assert np.array_equal(legacy_out.data, canonical_out.data)

    with pytest.warns(DeprecationWarning, match="track_utility"):
        legacy_chain_out = (
            FXChain().channel_utility(swap_lr=True, gain_db=-3.0).process(buf)
        )
    assert np.array_equal(legacy_chain_out.data, chain_out.data)

    # Deprecated vibewhl.fx.racks module shim warns on import.
    sys.modules.pop("vibewhl.fx.racks", None)
    with pytest.warns(DeprecationWarning, match=r"vibewhl\.fx\.modular"):
        racks_mod = importlib.import_module("vibewhl.fx.racks")
    assert racks_mod.track_utility is track_utility


def test_track_chain_presets_and_get_track_chain_deprecation_aliases() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        canonical_chain = get_track_chain("tight_kit", bpm=124.0)
    assert not caught
    assert len(TRACK_CHAIN_PRESETS) == 14
    assert len(canonical_chain) > 0

    with pytest.warns(DeprecationWarning, match="get_track_chain"):
        legacy_chain = get_channel_chain("tight_kit", bpm=124.0)
    assert len(legacy_chain) == len(canonical_chain)

    with pytest.warns(DeprecationWarning, match="TRACK_CHAIN_PRESETS"):
        legacy_presets = fx_pkg.CHANNEL_CHAIN_PRESETS
    assert legacy_presets is TRACK_CHAIN_PRESETS


def test_fxchain_add_processor_and_add_plugin_deprecation_alias() -> None:
    buf = AudioBuffer(np.full((2, 256), 0.25, dtype=np.float32))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        canonical = (
            FXChain()
            .add_processor(HighpassFilter(cutoff_frequency_hz=120.0))
            .process(buf)
        )
    assert not caught

    with pytest.warns(DeprecationWarning, match="add_processor"):
        legacy = (
            FXChain().add_plugin(HighpassFilter(cutoff_frequency_hz=120.0)).process(buf)
        )
    assert np.array_equal(legacy.data, canonical.data)


def test_scaffold_session_and_scaffold_project_deprecation_alias(
    tmp_path: Path,
) -> None:
    canonical_dir = tmp_path / "canonical"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        session_path = scaffold_session(canonical_dir, template="sfx")
    assert not caught
    assert session_path == canonical_dir / "session.py"
    assert session_path.is_file()

    legacy_dir = tmp_path / "legacy"
    with pytest.warns(DeprecationWarning, match="scaffold_session"):
        legacy_path = scaffold_project(legacy_dir, template="sfx")
    assert legacy_path == legacy_dir / "song.py"
    assert legacy_path.is_file()


def test_adr_index_documents_all_adrs_and_0004_gap() -> None:
    readme = ADR_DIR / "README.md"
    assert readme.is_file(), "docs/adr/README.md is missing"
    content = readme.read_text(encoding="utf-8")
    assert "0004" in content, (
        "docs/adr/README.md must document the skipped 0004 ADR number"
    )

    adr_files = sorted(p.name for p in ADR_DIR.glob("[0-9][0-9][0-9][0-9]-*.md"))
    assert len(adr_files) >= 18
    for fname in adr_files:
        assert fname in content, f"docs/adr/README.md does not list {fname}"
