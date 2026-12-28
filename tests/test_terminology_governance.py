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
import vibewhl.assembly as assembly_pkg
import vibewhl.core as core_pkg
import vibewhl.fx as fx_pkg
import vibewhl.instruments as instruments_pkg
import vibewhl.theory as theory_pkg
from vibewhl.assembly.catalog import subsystem_catalog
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
    """Every live public subpackage module and subsystem_catalog() entry maps to GLOSSARY.md."""
    entries = _parse_glossary()
    terms = {term for term, _, _ in entries}
    glossary_text = GLOSSARY_PATH.read_text(encoding="utf-8")

    # 1. Every live subsystem_catalog() key must map to a canonical GLOSSARY.md term.
    subsystem_to_glossary: dict[str, str] = {
        "album_mastering": "Mix",
        "aquanode_palettes": "Aquanode Palettes",
        "aquanode_presets": "Aquanode Presets",
        "articulation_maps": "Note Event",
        "asset_bundle": "Asset Bundle",
        "audio_alignment": "Audio Alignment",
        "autosampler": "SFZ Bank",
        "batch_processor": "Batch Audio Processor",
        "comping": "Comping",
        "control_room_dsp": "Control Room Monitoring DSP",
        "delivery_presets": "Delivery Preset",
        "dialogue_post": "Dialogue Post-Processing",
        "downspout_midi": "Downspout MIDI",
        "drum_replacement": "Stem Separation & Drum Replacement",
        "elastic_warp": "Elastic Warp",
        "groove_pool": "Groove Pool",
        "hook_registries": "Session",
        "ir_capture": "IR Capture & Deconvolution",
        "modular_cv": "Modular CV",
        "multiout_routing": "Multi-Out Routing",
        "musical_analysis": "Audio-to-MIDI Transcription",
        "otio_interchange": "OpenTimelineIO (OTIO) Interchange",
        "per_note_expression": "Per-Note Expression",
        "pitch_map": "Audio Pitch Map",
        "preflight_mix_check": "Pre-Flight Mix Check",
        "pro_cue_sheet": "PRO Music Cue Sheet",
        "reaper_rpp": "DAWproject",
        "render_matrix": "Render Matrix",
        "render_queue": "Render Queue",
        "reverse_engineer": "SMS Synthesis & Mix Reverse-Engineering",
        "scene_matrix": "Playlist",
        "score_and_dawproject": "Score Interchange",
        "session_monitor": "Control Room",
        "session_players": "Session Players",
        "spatial_ambisonics": "Multichannel & Ambisonics Spatial Audio",
        "spectral_dynamics": "Spectral Dynamics",
        "stem_separation": "Stem Separation & Drum Replacement",
        "stereo_pan_modes": "Pan Mode",
        "streaming_io": "Audio Stream I/O",
        "timeline_interchange": "Timeline",
        "track_freeze": "Track Freeze",
        "transcription": "Audio-to-MIDI Transcription",
        "video_audio_io": "Video Audio Extract & Mux",
    }
    live_subsystems = set(subsystem_catalog())
    unmapped_subsystems = sorted(live_subsystems - set(subsystem_to_glossary))
    assert not unmapped_subsystems, (
        "Live subsystem_catalog() entries missing GLOSSARY.md mapping: "
        f"{unmapped_subsystems}"
    )
    missing_sub_terms = sorted(
        {
            subsystem_to_glossary[k]
            for k in live_subsystems
            if subsystem_to_glossary[k] not in terms
        }
    )
    assert not missing_sub_terms, (
        f"GLOSSARY.md is missing canonical subsystem terms: {missing_sub_terms}"
    )

    # 2. Every live public (non-private, non-deprecated-shim) subpackage module must map
    #    to a canonical GLOSSARY.md entry.
    deprecated_shims = frozenset(
        {
            "core/session.py",
            "core/dawproject.py",
            "core/catalog.py",
            "core/registry.py",
            "core/workflow.py",
            "fx/racks.py",
        }
    )
    module_to_glossary: dict[str, str] = {
        "theory/events.py": "Note Event",
        "theory/meter.py": "Meter Map",
        "theory/harmony.py": "Voice Leading",
        "theory/groove.py": "Groove Template",
        "theory/tuning.py": "Tuning System",
        "core/buffer.py": "Audio Buffer",
        "core/dsp.py": "Audio Buffer",
        "core/params.py": "Instrument Protocol & Registry",
        "core/timeline.py": "Timeline",
        "core/automation.py": "Automation Lane",
        "core/modulation.py": "Modulation Graph",
        "core/midi_fx.py": "MIDI FX Chain",
        "core/midi_io.py": "Note Event",
        "core/pattern.py": "Pattern",
        "core/meter.py": "Meter Map",
        "core/playlist.py": "Playlist",
        "core/comping.py": "Comping",
        "core/presets.py": "Preset",
        "core/analysis.py": "Audio Analyzer",
        "core/musical_analysis.py": "Audio-to-MIDI Transcription",
        "core/stems.py": "Stem Separation & Drum Replacement",
        "core/transcription.py": "Audio-to-MIDI Transcription",
        "core/stream.py": "Audio Stream I/O",
        "core/freeze.py": "Track Freeze",
        "core/warp.py": "Elastic Warp",
        "core/score_io.py": "Score Interchange",
        "core/interchange.py": "Score Interchange",
        "core/export.py": "Export Config & Dither Mode",
        "core/dither.py": "Export Config & Dither Mode",
        "core/playback.py": "Playback Engine",
        "core/sms_synth.py": "SMS Synthesis & Mix Reverse-Engineering",
        "core/reverse_engineer.py": "SMS Synthesis & Mix Reverse-Engineering",
        "core/faust_util.py": "Instrument",
        "core/routing_types.py": "Aux Bus",
        "core/errors.py": "Typed Error Hierarchy",
        "core/validation.py": "Session",
        "core/aquanode_modular.py": "Modulation Graph",
        "core/downspout_midi.py": "MIDI FX Chain",
        "core/swtd_control.py": "MIDI FX Chain",
        "instruments/protocol.py": "Instrument Protocol & Registry",
        "instruments/rack.py": "Instrument Rack",
        "instruments/aquanode_presets.py": "Preset",
        "instruments/aquanode_synths.py": "Instrument",
        "instruments/aquanode_synths_ext.py": "Instrument",
        "instruments/aquanode_physical.py": "Instrument",
        "instruments/aquanode_drums.py": "Instrument",
        "instruments/downspout_physical_drums.py": "Instrument",
        "instruments/downspout_synths.py": "Instrument",
        "instruments/swtd_physical.py": "Instrument",
        "instruments/swtd_drums.py": "Instrument",
        "instruments/swtd_synths_analog.py": "Instrument",
        "instruments/swtd_synths_poly.py": "Instrument",
        "instruments/swtd_synths_digital.py": "Instrument",
        "instruments/studio.py": "SFZ Bank",
        "instruments/soundfont.py": "SoundFont",
        "instruments/sfz.py": "SFZ Bank",
        "instruments/sampler.py": "Sample Instrument",
        "instruments/sample_library.py": "Sample Instrument",
        "instruments/drum_kit.py": "Drum Kit",
        "instruments/drum_synth.py": "DrumSynth",
        "instruments/drumsynth.py": "DrumSynth",
        "instruments/electric_piano.py": "Instrument",
        "instruments/foley.py": "Foley Engine",
        "instruments/genres.py": "Session",
        "instruments/parameterized_synths.py": "Parameterized Synths",
        "instruments/physical_synth.py": "Physical Synth",
        "instruments/spectral_synth.py": "Spectral Synth",
        "instruments/granular.py": "Granular Synth",
        "instruments/wavetable.py": "Wavetable Synth",
        "instruments/faust_synths.py": "Instrument",
        "instruments/faust_world.py": "Instrument",
        "instruments/faust_sfx.py": "SFX Generator",
        "fx/chain.py": "FX Chain",
        "fx/effect_rack.py": "Audio Effect Rack",
        "fx/spatial.py": "Spatial Audio FX",
        "fx/studio_reverb.py": "Studio Reverb Suite",
        "fx/creative_media.py": "Creative & Media FX",
        "fx/spectral.py": "Spectral FX",
        "fx/linear_eq.py": "Linear-Phase & Match EQ",
        "fx/parametric_eq.py": "FX Chain",
        "fx/routing.py": "Sidechain Route",
        "fx/master.py": "Mix",
        "fx/restoration.py": "Audio Restoration FX",
        "fx/effects.py": "FX Chain",
        "fx/swtd_fx_space_color.py": "FX Chain",
        "fx/swtd_fx_dynamics_drive.py": "FX Chain",
        "fx/modular.py": "Mid-Side & Frequency-Split FX",
        "fx/reverb.py": "Convolution Reverb",
        "fx/dynamics.py": "FX Chain",
        "fx/saturation.py": "FX Chain",
        "fx/console.py": "FX Chain",
        "fx/amp_cab.py": "Amp/Cab & Vocal DSP",
        "fx/vocal_dsp.py": "Amp/Cab & Vocal DSP",
        "fx/studio_chains.py": "FX Chain",
        "fx/oversample.py": "FX Chain",
        "fx/presets.py": "Preset",
        "fx/validation.py": "FX Chain",
        "fx/aquanode_reverb_delay.py": "Studio Reverb Suite",
        "fx/aquanode_filters_eq.py": "FX Chain",
        "fx/aquanode_mod_dynamics.py": "Creative & Media FX",
        "fx/aquanode_spectral.py": "Spectral FX",
        "fx/downspout_space_time.py": "Studio Reverb Suite",
        "fx/downspout_filters_spectral.py": "Spectral FX",
        "fx/downspout_dynamics_mix.py": "Creative & Media FX",
        "assembly/aquanode_palettes.py": "Preset",
        "assembly/session.py": "Session",
        "assembly/dawproject.py": "DAWproject",
        "assembly/rpp.py": "DAWproject",
        "assembly/catalog.py": "Instrument Protocol & Registry",
        "assembly/registry.py": "Instrument Protocol & Registry",
        "assembly/presets.py": "Preset",
        "assembly/workflow.py": "Session",
        "assembly/drum_replace.py": "Stem Separation & Drum Replacement",
        "assembly/asset_bundle.py": "Asset Bundle",
        "assembly/render_queue.py": "Render Queue",
        "assembly/track_template.py": "Preset",
        "core/metronome.py": "Timeline",
        "core/midi_fx_rack.py": "MIDI FX Chain",
        "core/pitch_map.py": "Elastic Warp",
        "core/scene_matrix.py": "Playlist",
        "core/timeline_interchange.py": "Timeline",
        "core/articulation.py": "Note Event",
        "instruments/autosampler.py": "SFZ Bank",
        "assembly/album.py": "Mix",
        "core/multichannel.py": "Multichannel & Ambisonics Spatial Audio",
        "core/alignment.py": "Audio Alignment",
        "fx/ambisonics.py": "Multichannel & Ambisonics Spatial Audio",
        "fx/control_room.py": "Control Room Monitoring DSP",
        "fx/spectral_dynamics.py": "Spectral Dynamics",
        "assembly/spatial_scene.py": "Multichannel & Ambisonics Spatial Audio",
        "core/delivery.py": "Export Config & Dither Mode",
        "core/session_players.py": "Playlist",
        "instruments/modular_synth.py": "Modulation Graph",
        "assembly/otio.py": "Timeline",
        "core/ir_capture.py": "Convolution Reverb",
        "core/plotting.py": "Audio Analyzer",
        "instruments/multisample_io.py": "Sample Instrument",
        "assembly/batch_processor.py": "Batch Audio Processor",
        "core/dialogue.py": "Dialogue Post-Processing",
        "core/pro_cue_sheet.py": "PRO Music Cue Sheet",
        "core/video.py": "Video Audio Extract & Mux",
        "fx/dialogue_automix.py": "Dialogue Post-Processing",
    }
    src_root = REPO_ROOT / "src" / "vibewhl"
    live_public_modules: set[str] = set()
    for subpkg in ("theory", "core", "instruments", "fx", "assembly"):
        for path in (src_root / subpkg).glob("*.py"):
            if path.name == "__init__.py" or path.name.startswith("_"):
                continue
            rel = f"{subpkg}/{path.name}"
            if rel in deprecated_shims:
                continue
            live_public_modules.add(rel)

    unmapped_modules = sorted(live_public_modules - set(module_to_glossary))
    assert not unmapped_modules, (
        "Live public subpackage modules missing GLOSSARY.md mapping: "
        f"{unmapped_modules}"
    )
    missing_mod_terms = sorted(
        {
            module_to_glossary[m]
            for m in live_public_modules
            if module_to_glossary[m] not in terms
        }
    )
    assert not missing_mod_terms, (
        f"GLOSSARY.md is missing canonical terms for live modules: {missing_mod_terms}"
    )

    # 3. Key domain primitives & post-PR #196 capabilities must also be defined.
    for required_term in (
        "Track",
        "Clip",
        "Section",
        "Chord Lane",
        "Bus",
        "Modulator",
        "Multi-Zone Sampler",
        "Beat Slicer",
        "Render Bundle",
        "Stem",
        "VCA Group",
        "Mix Variant",
        "Render Plan",
        "Export Wildcards",
        "WAV RIFF Chunks",
        "Archive Security",
    ):
        assert required_term in terms, (
            f"GLOSSARY.md missing key domain term: {required_term!r}"
        )
    assert "vibewhl.core._archive_security" in glossary_text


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
    """Every live Typer subcommand help avoids unexempted 'song'/'project' terms."""
    runner = CliRunner()
    commands = sorted(
        cmd.name or cmd.callback.__name__.replace("_", "-")
        for cmd in app.registered_commands
        if cmd.callback is not None
    )
    assert commands, "Expected registered Typer commands on vibewhl.cli.app"

    violations: list[str] = []
    for cmd in commands:
        res = runner.invoke(app, [cmd, "--help"])
        assert res.exit_code == 0, f"`vibewhl {cmd} --help` failed:\n{res.output}"
        clean = _strip_ansi(res.output)
        if cmd in ("init", "render"):
            assert "Session" in clean, (
                f"`vibewhl {cmd} --help` should reference Session:\n{clean}"
            )
        # Allow explicit .dawproject / DAWproject interchange format references.
        scrubbed = re.sub(r"\.?dawproject", "", clean, flags=re.IGNORECASE)
        if re.search(r"\bsongs?\b", scrubbed, re.IGNORECASE):
            violations.append(
                f"`vibewhl {cmd} --help` uses forbidden term 'song':\n{clean}"
            )
        if re.search(r"\bprojects?\b", scrubbed, re.IGNORECASE):
            violations.append(
                f"`vibewhl {cmd} --help` uses forbidden term 'project':\n{clean}"
            )

    assert not violations, "\n\n".join(violations)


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
        "bounce",
        "bounces",
    }
    # Intentional domain-distinct exceptions across canonical subpackages:
    # - AudioEffectRack / InstrumentRack / RackLayer / RackLayerSpec (named Rack containers)
    # - SMSChannelModel (stereo L/R audio channel model, distinct from mixer Tracks)
    # - LAYOUT_CHANNELS / ChannelLayout (surround/Ambisonic speaker layouts, distinct from mixer Tracks)
    # - CHANNEL_MODES / apply_channel_mode (Control Room stereo L/R/M/S monitoring modes)
    intentional_exceptions: dict[str, frozenset[str]] = {
        "vibewhl": frozenset(),
        "vibewhl.core": frozenset(
            {
                "ChannelLayout",
                "LAYOUT_CHANNELS",
                "MidiFXRack",
                "MidiFXRackChain",
                "RackLayerSpec",
                "SMSChannelModel",
            }
        ),
        "vibewhl.fx": frozenset(
            {
                "AudioEffectRack",
                "CHANNEL_MODES",
                "apply_channel_mode",
                "build_effect_rack_from_preset",
                "preset_from_effect_rack",
            }
        ),
        "vibewhl.instruments": frozenset({"InstrumentRack", "RackLayer"}),
        "vibewhl.assembly": frozenset(
            {
                "build_effect_rack_from_preset",
                "build_midi_fx_rack_from_preset",
                "preset_from_effect_rack",
                "preset_from_midi_fx_rack",
            }
        ),
        "vibewhl.theory": frozenset(),
    }
    packages = (
        ("vibewhl", vibewhl),
        ("vibewhl.core", core_pkg),
        ("vibewhl.fx", fx_pkg),
        ("vibewhl.instruments", instruments_pkg),
        ("vibewhl.assembly", assembly_pkg),
        ("vibewhl.theory", theory_pkg),
    )

    for pkg_name, pkg in packages:
        deprecated = getattr(pkg, "_DEPRECATED_ALIASES", frozenset())
        allowed = intentional_exceptions[pkg_name]
        # Guard against stale exemptions (e.g., removed RackMacroBinding).
        stale_allowed = allowed - set(pkg.__all__)
        assert not stale_allowed, (
            f"Stale exemption(s) in {pkg_name}: {sorted(stale_allowed)}"
        )
        for name in pkg.__all__:
            if name in deprecated or name in allowed:
                continue
            overlap = _identifier_words(name) & forbidden_tokens
            assert not overlap, (
                f"Canonical {pkg_name} export {name!r} uses forbidden term(s): {sorted(overlap)}"
            )

    # Intentional Session bounce methods (offline in-place bounce) are allowed on Session.
    session_bounce_methods = frozenset({"bounce_track", "bounce_in_place"})
    for method_name in session_bounce_methods:
        assert callable(getattr(vibewhl.Session, method_name, None))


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
    assert session_path == canonical_dir / "song.py"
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
    assert len(adr_files) >= 23
    for fname in adr_files:
        assert fname in content, f"docs/adr/README.md does not list {fname}"


def test_deprecated_fx_stage_aliases_excluded_from_default_discovery() -> None:
    from vibewhl.assembly.catalog import effect_catalog
    from vibewhl.fx.chain import (
        _DEPRECATED_FXCHAIN_ALIAS_TARGETS,
        ALLOWED_PRESET_STAGES,
        FX_STAGE_REGISTRY,
    )

    assert "channel_utility" in FX_STAGE_REGISTRY
    assert FX_STAGE_REGISTRY["channel_utility"].deprecated is True
    assert FX_STAGE_REGISTRY["track_utility"].deprecated is False
    assert "channel_utility" not in ALLOWED_PRESET_STAGES
    assert "track_utility" in ALLOWED_PRESET_STAGES
    assert _DEPRECATED_FXCHAIN_ALIAS_TARGETS["channel_utility"] == "track_utility"
    assert _DEPRECATED_FXCHAIN_ALIAS_TARGETS["add_plugin"] == "add_processor"

    default_cat = effect_catalog()
    assert "channel_utility" not in default_cat
    assert "track_utility" in default_cat

    dep_cat = effect_catalog(include_deprecated=True)
    assert "channel_utility" in dep_cat
    assert dep_cat["channel_utility"].get("deprecated") is True
