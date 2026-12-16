"""vibewhl: Headless pure-Python agentic DAW and procedural SFX engine."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

# ADR 0005: Import dawdreamer before any module that loads numba/librosa
# to prevent LLVM runtime symbol clashes (SIGSEGV) on Linux.
import dawdreamer as _dawdreamer  # noqa: F401

try:
    __version__: str = _pkg_version("vibewhl")
except PackageNotFoundError:  # pragma: no cover - editable/uninstalled fallback
    __version__ = "0.1.0"

from vibewhl.assets import (
    ensure_sfz_bank,
    ensure_soundfont,
    get_assets_dir,
    get_starter_sfz,
    list_soundbanks,
    list_starter_sfz,
)
from vibewhl.core.automation import AutomationLane, AutomationPoint
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.midi_io import MidiData, export_midi, import_midi
from vibewhl.core.presets import (
    FXStageSpec,
    NoteSpec,
    Preset,
    build_fx_chain_from_preset,
    build_instrument_from_preset,
    load_preset,
    notes_from_preset,
    save_preset,
)
from vibewhl.core.session import Bus, RenderBundle, Session, SidechainRoute, Track
from vibewhl.core.timeline import (
    CCEvent,
    NoteEvent,
    PitchBendEvent,
    Timeline,
    expression_swell,
    sustain_pedal_events,
)
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import master_bus, measure_true_peak_dbtp
from vibewhl.fx.routing import dynamic_vocal_pocket, parallel_saturate, sidechain_duck
from vibewhl.instruments.drum_kit import (
    DRUM_PRESETS,
    DrumKit,
    design_sound,
    render_drum_preset,
    render_kicker,
    render_sfxr,
)
from vibewhl.instruments.drumsynth import render_drumsynth
from vibewhl.instruments.faust_sfx import SFX
from vibewhl.instruments.faust_synths import SYNTH_PRESETS, Synth
from vibewhl.instruments.genres import (
    GENRE_PALETTES,
    GenrePalette,
    ensure_genre_banks,
    get_genre_palette,
)
from vibewhl.instruments.sample_library import (
    SoundEntry,
    list_sample_categories,
    list_samples,
    list_wavetables,
    load_sample,
    load_wavetable,
)
from vibewhl.instruments.sampler import (
    BeatSlicer,
    SampleInstrument,
    reverse_buffer,
    time_stretch,
)
from vibewhl.instruments.sfz import SFZInstrument
from vibewhl.instruments.soundfont import SoundFont
from vibewhl.instruments.studio import StudioBundle
from vibewhl.instruments.wavetable import WavetableSynth
from vibewhl.theory import (
    Chord,
    GrooveTemplate,
    Key,
    apply_groove,
    arpeggiate,
    midi_to_note,
    note_to_midi,
    shape_dynamics,
    strum_chord,
    voice_lead,
)

__all__ = [
    "DRUM_PRESETS",
    "GENRE_PALETTES",
    "SAMPLE_RATE",
    "SFX",
    "SYNTH_PRESETS",
    "AudioBuffer",
    "AutomationLane",
    "AutomationPoint",
    "BeatSlicer",
    "Bus",
    "CCEvent",
    "Chord",
    "DrumKit",
    "FXChain",
    "FXStageSpec",
    "GenrePalette",
    "GrooveTemplate",
    "Key",
    "MidiData",
    "NoteEvent",
    "NoteSpec",
    "PitchBendEvent",
    "Preset",
    "RenderBundle",
    "SFZInstrument",
    "SampleInstrument",
    "Session",
    "SidechainRoute",
    "SoundEntry",
    "SoundFont",
    "StudioBundle",
    "Synth",
    "Timeline",
    "Track",
    "WavetableSynth",
    "__version__",
    "apply_groove",
    "arpeggiate",
    "build_fx_chain_from_preset",
    "build_instrument_from_preset",
    "design_sound",
    "dynamic_vocal_pocket",
    "ensure_genre_banks",
    "ensure_sfz_bank",
    "ensure_soundfont",
    "export_midi",
    "expression_swell",
    "get_assets_dir",
    "get_genre_palette",
    "get_starter_sfz",
    "import_midi",
    "list_sample_categories",
    "list_samples",
    "list_soundbanks",
    "list_starter_sfz",
    "list_wavetables",
    "load_preset",
    "load_sample",
    "load_wavetable",
    "master_bus",
    "measure_true_peak_dbtp",
    "midi_to_note",
    "note_to_midi",
    "notes_from_preset",
    "parallel_saturate",
    "render_drum_preset",
    "render_drumsynth",
    "render_kicker",
    "render_sfxr",
    "reverse_buffer",
    "save_preset",
    "shape_dynamics",
    "sidechain_duck",
    "strum_chord",
    "sustain_pedal_events",
    "time_stretch",
    "voice_lead",
]
