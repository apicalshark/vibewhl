"""Multi-track Session mixing console emitting a complete Render Bundle.

Inspired by professional studio consoles and studio console's mix engine:
- Full channel strips per Track (gain, constant-power pan, M/S width, phase invert, FX, sends)
- Submix Buses (`add_bus`) and shared Send/Return Aux Buses (`add_aux`)
- Breakpoint Volume & Pan Automation (`AutomationLane`)
- Solo-in-Place, Track & Bus Sidechain Routing, and 2-pass LUFS + 8x True-Peak Mastering
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import InitVar, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Literal, overload

import numpy as np

from vibewhl.core._dag import topological_sort_with_cycle
from vibewhl.core._suggestions import format_unknown_name_error
from vibewhl.core.analysis import (
    ISO_THIRD_OCTAVE_CENTERS_HZ,
    AudioAnalysisReport,
    CurveMode,
    ReportDiff,
    StemDiagnostics,
    StemMaskingEntry,
    _validate_curve_options,
    analyze_audio,
    analyze_stems,
    compare_reports,
)
from vibewhl.core.automation import (
    AutomationLane,
    apply_gain_db_curve,
    apply_pan_automation,
    apply_pan_curve,
    apply_volume_automation,
    apply_width_automation,
    apply_width_curve,
)
from vibewhl.core.buffer import (
    CHANNELS,
    AudioBuffer,
    ClipGuard,
    _validate_wav_export_options,
    compute_m4a_peak_trim_db,
    validate_m4a_export,
)
from vibewhl.core.dither import DitherMode, normalize_dither_mode
from vibewhl.core.export import ExportConfig, ExportFormat, ExportMetadata
from vibewhl.core.freeze import (
    FreezeMode,
    TrackFreezeState,
    find_unfrozen_pre_fader_trigger_deps,
    load_cached_freeze,
    prune_track_modulations,
    save_cached_freeze,
    slice_frozen_buffer,
    timeline_signature,
    track_freeze_fingerprint,
    validate_freeze_mode,
)
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.meter import MeterChange, MeterMap
from vibewhl.core.midi_fx import MidiFXChain
from vibewhl.core.midi_io import (
    KeySignatureEvent,
    MidiExportResult,
    ProgramChangeEvent,
)
from vibewhl.core.midi_io import export_midi as _export_midi_file
from vibewhl.core.modulation import (
    ADSRModulator,
    EnvelopeFollower,
    MacroKnob,
    MacroRouteDisabledError,
    ModulatorRoute,
    _modulator_base_param,
    _modulator_params,
    evaluate_modulation_graph,
    evaluate_modulator,
    notes_to_gate_array,
)
from vibewhl.core.pattern import Pattern
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    Clip,
    OverlapMode,
    PatternClip,
    Playlist,
    _resolve_add_clip_args,
    _validate_overlap_mode,
    assemble_audio_clips,
    clip_summary,
    expand_pattern_clip,
    filter_events_for_muted_sections,
    mask_audio_for_muted_sections,
    render_instrument_notes,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import _PARAM_ALIASES, FXChain, FXStage, ParallelFX
from vibewhl.fx.effects import dynamic_eq
from vibewhl.fx.master import (
    MasterLook,
    MasterPipeline,
    master_bus,
    resolve_master_look,
)
from vibewhl.fx.racks import _is_chain_like_param
from vibewhl.fx.routing import multiband_sidechain_duck, sidechain_duck
from vibewhl.instruments._tuning import TuningProtocol, validate_tuning

_DEFAULT_MASTER_BUS = master_bus


@dataclass
class SendRoute:
    """A Send from a Track/Bus to another Bus/Aux with routing options.

    - ``pre_fader=True`` taps the channel before its fader (gain/width/pan and
      volume automation), so fader moves do not change the send level.
    - ``sidechain_only=True`` routes the signal only into the target's
      sidechain/trigger path (level-0) without adding audible signal to the
      target bus.
    """

    target: str = ""
    gain_db: float = 0.0
    pre_fader: bool = False
    sidechain_only: bool = False
    pan: float | None = None

    def __post_init__(self) -> None:
        self.target = str(self.target)
        self.gain_db = float(self.gain_db)
        self.pre_fader = bool(self.pre_fader)
        self.sidechain_only = bool(self.sidechain_only)
        if self.pan is not None:
            p = float(self.pan)
            if not math.isfinite(p):
                raise ValueError(f"SendRoute.pan must be finite, got {self.pan!r}")
            self.pan = float(np.clip(p, -1.0, 1.0))


@dataclass
class ModulationRoute:
    """Route an LFO/EnvelopeFollower/ADSR/Step/Macro/AutomationLane to a parameter.

    ``target`` follows the universal target grammar, e.g. ``"bass.gain_db"``,
    ``"bus:drums.pan"``, ``"bass.send:hall"``, ``"bass.fx:0.feedback"`` or
    ``"bass.fx.delay.feedback"``.
    """

    target: str
    source: Any = None
    depth: float = 1.0
    base: float | None = None
    mode: Literal["add", "replace", "multiply"] | None = None
    enabled: bool = True
    min_value: float | None = None
    max_value: float | None = None
    trigger: Any = None
    sample_range: tuple[int, int] | None = None
    trigger_tap: Literal["pre_fx", "post_fx", "bus"] | None = None


SendsSpec = Mapping[str, float | SendRoute] | Sequence[SendRoute] | None

_SAFE_STEM_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")


def _safe_stem_filename_map(
    names: Sequence[str], fallback_prefix: str
) -> dict[str, str]:
    """Map arbitrary stem or bus names to safe, collision-free ``.wav`` filenames.

    Names matching ``[A-Za-z0-9_-]+`` that do not collide case-insensitively and
    do not start with ``fallback_prefix`` keep their readable ``<name>.wav``
    filename. All other names are encoded as ``<fallback_prefix><utf8_hex>.wav``.
    """
    if not _SAFE_STEM_NAME_RE.fullmatch(fallback_prefix):
        raise ValueError(f"Invalid stem fallback_prefix: {fallback_prefix!r}")
    unique_names = list(dict.fromkeys(names))
    prefix_lower = fallback_prefix.lower()
    lower_counts: dict[str, int] = {}
    for name in unique_names:
        lk = name.lower()
        lower_counts[lk] = lower_counts.get(lk, 0) + 1

    mapping: dict[str, str] = {}
    for name in unique_names:
        lk = name.lower()
        if (
            _SAFE_STEM_NAME_RE.fullmatch(name)
            and not lk.startswith(prefix_lower)
            and lower_counts[lk] == 1
        ):
            mapping[name] = f"{name}.wav"
        else:
            mapping[name] = f"{fallback_prefix}{name.encode('utf-8').hex()}.wav"
    return mapping


def _resolve_contained_stem_path(base_dir: Path, filename: str) -> Path:
    """Resolve ``base_dir / filename`` and verify it stays strictly inside ``base_dir``."""
    base_resolved = base_dir.resolve()
    target = (base_dir / filename).resolve()
    if not target.is_relative_to(base_resolved) or target == base_resolved:
        raise ValueError(
            f"Stem output path {target!r} escapes staging directory {base_resolved!r}"
        )
    return target


def _normalize_sends(sends: SendsSpec) -> dict[str, SendRoute]:
    """Normalize dict/sequence send specifications into ordered SendRoutes."""
    out: dict[str, SendRoute] = {}
    if sends is None:
        return out
    if isinstance(sends, Mapping):
        for key, value in sends.items():
            key_s = str(key)
            if isinstance(value, SendRoute):
                route = SendRoute(
                    target=value.target or key_s,
                    gain_db=value.gain_db,
                    pre_fader=value.pre_fader,
                    sidechain_only=value.sidechain_only,
                    pan=value.pan,
                )
                out[route.target] = route
            elif isinstance(value, (int, float, np.floating)):
                out[key_s] = SendRoute(target=key_s, gain_db=float(value))
            elif isinstance(value, (tuple, list)) and len(value) >= 1:
                # Convenience tuple form: (gain_db, pre_fader[, sidechain_only[, pan]])
                gain = float(value[0])
                pre = bool(value[1]) if len(value) > 1 else False
                sc = bool(value[2]) if len(value) > 2 else False
                send_pan = float(value[3]) if len(value) > 3 and value[3] is not None else None
                out[key_s] = SendRoute(
                    target=key_s,
                    gain_db=gain,
                    pre_fader=pre,
                    sidechain_only=sc,
                    pan=send_pan,
                )
            elif isinstance(value, Mapping):
                raw_pan = value.get("pan")
                route = SendRoute(
                    target=str(value.get("target", key_s) or key_s),
                    gain_db=float(value.get("gain_db", value.get("gain", 0.0))),
                    pre_fader=bool(value.get("pre_fader", value.get("pre", False))),
                    sidechain_only=bool(
                        value.get("sidechain_only", value.get("sidechain", False))
                    ),
                    pan=None if raw_pan is None else float(raw_pan),
                )
                out[route.target] = route
            else:
                raise TypeError(
                    f"Invalid send spec for '{key}': {type(value).__name__}"
                )
        return out
    for item in sends:
        if not isinstance(item, SendRoute):
            raise TypeError(
                f"sends sequence must contain SendRoute, got {type(item).__name__}"
            )
        route = SendRoute(
            target=item.target,
            gain_db=item.gain_db,
            pre_fader=item.pre_fader,
            sidechain_only=item.sidechain_only,
            pan=item.pan,
        )
        out[route.target] = route
    return out


def _snapshot_sends(sends: SendsSpec) -> Any:
    """Store sends in a user-friendly form: floats stay floats, routes stay SendRoute."""
    if sends is None:
        return {}
    if isinstance(sends, Mapping):
        return copy.deepcopy(dict(sends))
    return copy.deepcopy(list(sends))


def _remove_send_target(sends: Any, bus_name: str) -> Any:
    """Return `sends` with any route targeting `bus_name` removed."""
    if sends is None:
        return {}
    if isinstance(sends, Mapping):
        out: dict[str, Any] = {}
        for key, val in sends.items():
            target = (
                (val.target or str(key))
                if isinstance(val, SendRoute)
                else (
                    str(val.get("target", key) or key)
                    if isinstance(val, Mapping)
                    else str(key)
                )
            )
            if target == bus_name or str(key) == bus_name:
                continue
            out[str(key)] = val
        return out
    if isinstance(sends, Sequence) and not isinstance(sends, (str, bytes)):
        return [
            item
            for item in sends
            if not (isinstance(item, SendRoute) and item.target == bus_name)
        ]
    return sends


def _rename_send_target(sends: Any, old_name: str, new_name: str) -> Any:
    """Return `sends` with any route targeting `old_name` rewritten to `new_name`."""
    if sends is None:
        return {}
    if isinstance(sends, Mapping):
        out: dict[str, Any] = {}
        for key, val in sends.items():
            key_s = str(key)
            if isinstance(val, SendRoute):
                target = val.target or key_s
                if target == old_name or key_s == old_name:
                    val.target = new_name
                    out[new_name] = val
                else:
                    out[key_s] = val
            elif isinstance(val, Mapping):
                target = str(val.get("target", key_s) or key_s)
                if target == old_name or key_s == old_name:
                    updated = dict(val)
                    if "target" in updated:
                        updated["target"] = new_name
                    out[new_name] = updated
                else:
                    out[key_s] = val
            else:
                out[new_name if key_s == old_name else key_s] = val
        return out
    if isinstance(sends, Sequence) and not isinstance(sends, (str, bytes)):
        out_list: list[Any] = []
        for item in sends:
            if isinstance(item, SendRoute) and item.target == old_name:
                item.target = new_name
            out_list.append(item)
        return out_list
    return sends


@dataclass
class Track:
    """An isolated musical lane within a Session with a full studio channel strip.

    Source may be a pre-rendered `audio` buffer (v1/v2 backward compatible),
    an `instrument` rendered from PatternClips in `clips`, an audio-clip
    lane in `clips`, or any combination (summed). Always emits one Stem.
    """

    name: str
    audio: AudioBuffer | None = None
    trim_db: float = 0.0
    pan: float = 0.0
    width: float = 1.0
    phase_invert: bool = False
    offset_samples: int = 0
    fx: FXChain | None = None
    bus: str = "master"
    sends: dict[str, float | SendRoute] | list[SendRoute] = field(default_factory=dict)
    volume_automation: AutomationLane | None = None
    pan_automation: AutomationLane | None = None
    mute: bool = False
    solo: bool = False
    width_automation: AutomationLane | None = None
    modulations: list[ModulationRoute] = field(default_factory=list)
    instrument: Any | None = None
    clips: list[Clip] = field(default_factory=list)
    follow_chords: bool = False
    fader_db: float = 0.0
    midi_fx: MidiFXChain | None = None
    tuning: TuningProtocol | Callable[[int], float] | None = None
    overlap_mode: OverlapMode = "crossfade"
    gain_db: InitVar[float | None] = None
    _playlist: Playlist | None = field(
        default=None, init=False, repr=False, compare=False
    )
    freeze_state: TrackFreezeState | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def is_frozen(self) -> bool:
        """True when the track has an attached frozen audio buffer."""
        return self.freeze_state is not None

    @property
    def freeze_mode(self) -> FreezeMode | None:
        """Freeze tap mode ('source_only' or 'pre_fader'), or None if unfrozen."""
        return self.freeze_state.mode if self.freeze_state is not None else None

    @property
    def freeze_include_fx(self) -> bool:
        """Whether insert FX/trim/phase were baked into the frozen audio."""
        return bool(
            self.freeze_state is not None and self.freeze_state.mode == "pre_fader"
        )

    @property
    def freeze_hash(self) -> str | None:
        """Deterministic SHA-256 content hash of the current freeze, or ``None``."""
        return self.freeze_state.fingerprint if self.freeze_state is not None else None

    @property
    def frozen_audio(self) -> AudioBuffer | None:
        """Cached frozen AudioBuffer, or None if unfrozen."""
        return self.freeze_state.audio if self.freeze_state is not None else None

    @property
    def frozen_samples(self) -> int | None:
        """Sample length of the frozen buffer, or None if unfrozen."""
        return self.freeze_state.num_samples if self.freeze_state is not None else None

    @property
    def freeze_cache_path(self) -> Path | None:
        """Optional on-disk WAV cache path for the frozen stem."""
        return self.freeze_state.cache_path if self.freeze_state is not None else None

    def __post_init__(self, gain_db: float | None) -> None:
        validate_tuning(self.tuning)
        self.overlap_mode = _validate_overlap_mode(self.overlap_mode)
        if gain_db is not None:
            warnings.warn(
                "Track 'gain_db' is deprecated and applies pre-FX (input trim). "
                "Use 'trim_db' for pre-FX input trim or 'fader_db' for post-FX level.",
                DeprecationWarning,
                stacklevel=3,
            )
            if (
                abs(float(self.trim_db)) > 1e-12
                and abs(float(self.trim_db) - float(gain_db)) > 1e-12
            ):
                raise ValueError(
                    "Track() received both 'trim_db' and deprecated 'gain_db' with different values."
                )
            self.trim_db = float(gain_db)

    def __getattribute__(self, name: str) -> Any:
        if name == "clips":
            d = object.__getattribute__(self, "__dict__")
            pl = d.get("_playlist")
            if pl is not None:
                return pl.clips_by_track.setdefault(d["name"], [])
        return object.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "clips":
            pl = self.__dict__.get("_playlist")
            if pl is not None:
                pl.clips_by_track[self.__dict__["name"]] = sorted(
                    value, key=lambda c: float(c.start_beat)
                )
                return
        object.__setattr__(self, name, value)


def _track_get_gain_db(self: Track) -> float:
    return self.trim_db


def _track_set_gain_db(self: Track, value: float) -> None:
    warnings.warn(
        "Track.gain_db is deprecated and applies pre-FX (input trim). "
        "Use 'trim_db' for pre-FX input trim or 'fader_db' for post-FX level.",
        DeprecationWarning,
        stacklevel=2,
    )
    self.trim_db = float(value)


Track.gain_db = property(_track_get_gain_db, _track_set_gain_db)  # type: ignore[assignment]


@dataclass
class VCAGroup:
    """Voltage-Controlled Amplifier (VCA) fader group linking member Track/Bus faders.

    VCA gain is applied additively in dB at each member's fader stage (before
    post-fader sends and after pre-fader taps), so riding a VCA fader scales
    dry member stems and post-fader aux sends equally without shifting wet/dry
    balance.
    """

    name: str
    members: list[str] = field(default_factory=list)
    fader_db: float = 0.0
    mute: bool = False
    solo: bool = False
    volume_automation: AutomationLane | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ValueError("VCAGroup name cannot be empty")
        self.members = list(dict.fromkeys(str(m) for m in self.members))
        self.fader_db = float(self.fader_db)
        self.mute = bool(self.mute)
        self.solo = bool(self.solo)


@dataclass
class Bus:
    """A shared audio path that sums Tracks (submix) or Aux sends for collective processing."""

    name: str
    fx: FXChain | None = None
    trim_db: float = 0.0
    fader_db: float = 0.0
    pan: float = 0.0
    width: float = 1.0
    sends: dict[str, float | SendRoute] | list[SendRoute] = field(default_factory=dict)
    volume_automation: AutomationLane | None = None
    is_aux: bool = False
    mute: bool = False
    pan_automation: AutomationLane | None = None
    width_automation: AutomationLane | None = None
    output_bus: str | None = None
    modulations: list[ModulationRoute] = field(default_factory=list)
    phase_invert: bool = False
    solo: bool = False
    gain_db: InitVar[float | None] = None

    def __post_init__(self, gain_db: float | None) -> None:
        if gain_db is not None:
            warnings.warn(
                "Bus 'gain_db' is deprecated and applies post-FX (output fader). "
                "Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
                DeprecationWarning,
                stacklevel=3,
            )
            if (
                abs(float(self.fader_db)) > 1e-12
                and abs(float(self.fader_db) - float(gain_db)) > 1e-12
            ):
                raise ValueError(
                    "Bus() received both 'fader_db' and deprecated 'gain_db' with different values."
                )
            self.fader_db = float(gain_db)


def _bus_get_gain_db(self: Bus) -> float:
    return self.fader_db


def _bus_set_gain_db(self: Bus, value: float) -> None:
    warnings.warn(
        "Bus.gain_db is deprecated and applies post-FX (output fader). "
        "Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
        DeprecationWarning,
        stacklevel=2,
    )
    self.fader_db = float(value)


Bus.gain_db = property(_bus_get_gain_db, _bus_set_gain_db)  # type: ignore[assignment]


@dataclass
class SidechainRoute:
    """A Sidechain Route where `trigger` (Track or Bus) modulates `target` (Track or Bus)."""

    target: str
    trigger: str
    threshold_db: float = -24.0
    ratio: float = 6.0
    attack_ms: float = 5.0
    release_ms: float = 120.0
    mode: Literal["fullband", "multiband", "dynamic_eq"] = "fullband"
    trigger_tap: Literal["pre_fx", "post_fx", "bus"] | None = None
    low_hz: float | None = None
    high_hz: float | None = None
    max_depth_db: float = 9.0
    key_hp_hz: float | None = None
    key_lp_hz: float | None = None
    freq_hz: float = 3200.0
    q: float = 1.4
    max_cut_db: float = 5.0

    def __post_init__(self) -> None:
        if self.mode not in ("fullband", "multiband", "dynamic_eq"):
            raise ValueError(
                f"Unknown SidechainRoute mode '{self.mode}'. "
                "Valid: fullband, multiband, dynamic_eq"
            )
        if self.trigger_tap is not None and self.trigger_tap not in (
            "pre_fx",
            "post_fx",
            "bus",
        ):
            raise ValueError(
                f"Unknown SidechainRoute trigger_tap '{self.trigger_tap}'. "
                "Valid: pre_fx, post_fx, bus"
            )


@dataclass
class RenderBundle:
    """Audio output emitted by Session.render()."""

    mix: AudioBuffer
    stems: dict[str, AudioBuffer]
    mix_path: Path
    stems_dir: Path
    bus_stems: dict[str, AudioBuffer] = field(default_factory=dict)
    bus_stems_dir: Path | None = None
    report: AudioAnalysisReport | None = None
    report_path: Path | None = None
    mix_m4a_path: Path | None = None
    report_diff: ReportDiff | None = None
    report_diff_path: Path | None = None
    exports: dict[str, Path] = field(default_factory=dict)
    stem_exports: dict[str, dict[str, Path]] = field(default_factory=dict)
    stem_reports: dict[str, StemDiagnostics] = field(default_factory=dict)
    masking_matrix: list[StemMaskingEntry] = field(default_factory=list)
    stem_diagnostics_path: Path | None = None


@dataclass
class PreviewResult:
    """Audio output emitted by Session.render_preview()."""

    audio: AudioBuffer
    out_path: Path | None = None
    start_beat: float = 0.0
    end_beat: float = 0.0
    preroll_beats: float = 0.0
    tracks: list[str] = field(default_factory=list)
    mastered: bool = False

    @property
    def mix(self) -> AudioBuffer:
        """Alias for ``audio`` for parity with :class:`RenderBundle`."""
        return self.audio


@dataclass
class Session:
    """Coordinates Timeline, Tracks, Buses, Aux Returns, Sidechains, Automation, and Mastering."""

    bpm: float = 120.0
    bars: float = 8.0
    beats_per_bar: int = 4
    title: str = "vibewhl session"
    tempo_points: list[tuple[float, float]] = field(default_factory=list)
    meter_map: MeterMap | None = None
    tuning: TuningProtocol | Callable[[int], float] | None = None
    tracks: dict[str, Track] = field(default_factory=dict)
    buses: dict[str, Bus] = field(default_factory=dict)
    vca_groups: dict[str, VCAGroup] = field(default_factory=dict)
    sidechains: list[SidechainRoute] = field(default_factory=list)
    master_fx: FXChain | None = None
    master_gain_db: float = 0.0
    master_width: float = 1.0
    modulations: list[ModulationRoute] = field(default_factory=list)
    modulators: dict[str, Any] = field(default_factory=dict)
    post_master_fx: FXChain | None = None
    playlist: Playlist = field(default_factory=Playlist)
    cache_dir: str | Path | None = None
    tuning_system: InitVar[Any | None] = None

    def __post_init__(self, tuning_system: Any | None) -> None:
        if tuning_system is not None:
            warnings.warn(
                "Session 'tuning_system' is deprecated; use 'tuning' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            if (
                self.tuning is not None
                and self.tuning is not tuning_system
                and self.tuning != tuning_system
            ):
                raise ValueError(
                    "Session() received both 'tuning' and deprecated 'tuning_system' "
                    "with different values."
                )
            self.tuning = tuning_system

    @property
    def timeline(self) -> Timeline:
        return Timeline(
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            tempo_points=list(self.tempo_points),
            meter_map=self.meter_map,
        )

    @property
    def total_samples(self) -> int:
        return self.timeline.bars_to_samples(self.bars)

    def add_track(
        self,
        name: str,
        audio: AudioBuffer | Any | None = None,
        *,
        instrument: Any | None = None,
        clips: list[Clip] | None = None,
        pattern: Pattern | list[NoteEvent] | None = None,
        follow_chords: bool = False,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        width: float = 1.0,
        phase_invert: bool = False,
        offset_beats: float = 0.0,
        fx: FXChain | None = None,
        midi_fx: MidiFXChain | None = None,
        tuning: TuningProtocol | Callable[[int], float] | None = None,
        bus: str = "master",
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        overlap_mode: OverlapMode = "crossfade",
        overwrite: bool = False,
    ) -> Track:
        """Add a Track from a pre-rendered buffer (v1/v2), an instrument, and/or clips.

        Backward compatible: ``add_track(name, audio_buffer)`` is unchanged.
        An instrument passed positionally (any object with ``render(notes, ...)``)
        is treated as ``instrument=``. ``pattern=`` wraps a Pattern/notes in a
        PatternClip at beat 0. At least one source is required.
        Raises ``ValueError`` if ``name`` already exists unless ``overwrite=True``.
        """
        existed = name in self.tracks
        if existed and not overwrite:
            raise ValueError(
                f"Track '{name}' already exists; pass overwrite=True or use replace_track()"
            )
        if audio is not None and not isinstance(audio, AudioBuffer):
            if callable(getattr(audio, "render", None)):
                if instrument is not None:
                    raise TypeError(
                        "add_track(): pass the instrument either positionally or as instrument="
                    )
                instrument, audio = audio, None
            else:
                raise TypeError(
                    "add_track() audio must be an AudioBuffer or an instrument with render(); "
                    f"got {type(audio).__name__}"
                )
        if instrument is not None and not callable(getattr(instrument, "render", None)):
            raise TypeError(
                f"add_track() instrument {type(instrument).__name__} has no callable render(notes, ...)"
            )
        clip_list: list[Clip] = list(clips or [])
        for c in clip_list:
            if not isinstance(c, Clip):
                raise TypeError(
                    f"add_track() clips must be Clip instances, got {type(c).__name__}"
                )
        if pattern is not None:
            pat = (
                pattern
                if isinstance(pattern, Pattern)
                else Pattern(notes=list(pattern))
            )
            clip_list.append(PatternClip(pattern=pat, start_beat=0.0))
        if audio is None and instrument is None and not clip_list:
            raise ValueError(
                "add_track() requires an audio buffer, instrument, pattern, or clips"
            )
        if not existed and name in self.playlist.clips_by_track:
            existing = self.playlist.clips_by_track[name]
            clip_list = list(existing) + [
                clip for clip in clip_list if all(clip is not old for old in existing)
            ]
        clip_list.sort(key=lambda c: float(c.start_beat))
        if gain_db is not None:
            warnings.warn(
                "Session.add_track() argument 'gain_db' is deprecated and applies pre-FX "
                "(input trim). Use 'trim_db' for pre-FX input trim or 'fader_db' for post-FX level.",
                DeprecationWarning,
                stacklevel=2,
            )
            if (
                abs(float(trim_db)) > 1e-12
                and abs(float(trim_db) - float(gain_db)) > 1e-12
            ):
                raise ValueError(
                    "add_track() received both 'trim_db' and deprecated 'gain_db' with different values."
                )
            trim_db = float(gain_db)
        offset_samples = self.timeline.beats_to_samples(offset_beats)
        track = Track(
            name=name,
            audio=audio,
            trim_db=trim_db,
            pan=pan,
            width=width,
            phase_invert=phase_invert,
            offset_samples=offset_samples,
            fx=fx,
            bus=bus,
            sends=_snapshot_sends(sends),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            modulations=list(modulations or []),
            mute=mute,
            solo=solo,
            instrument=instrument,
            clips=[],
            follow_chords=follow_chords,
            fader_db=fader_db,
            midi_fx=midi_fx,
            tuning=tuning,
            overlap_mode=overlap_mode,
        )
        if existed:
            old_track = self.tracks[name]
            old_track._playlist = None
            old_track.__dict__["clips"] = list(
                self.playlist.clips_by_track.get(name, [])
            )
        self.tracks[name] = track
        # Playlist.clips_by_track is the single canonical clip store for session-managed tracks.
        self.playlist.clips_by_track[name] = list(clip_list)
        track._playlist = self.playlist
        if existed:
            self._prune_invalid_modulations()
        return track

    def replace_track(
        self,
        name: str,
        audio: AudioBuffer | Any | None = None,
        *,
        instrument: Any | None = None,
        clips: list[Clip] | None = None,
        pattern: Pattern | list[NoteEvent] | None = None,
        follow_chords: bool = False,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        width: float = 1.0,
        phase_invert: bool = False,
        offset_beats: float = 0.0,
        fx: FXChain | None = None,
        midi_fx: MidiFXChain | None = None,
        tuning: TuningProtocol | Callable[[int], float] | None = None,
        bus: str = "master",
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        overlap_mode: OverlapMode = "crossfade",
    ) -> Track:
        """Replace an existing Track in place and prune stale modulation targets."""
        if name not in self.tracks:
            raise KeyError(f"Unknown track '{name}'")
        return self.add_track(
            name,
            audio,
            instrument=instrument,
            clips=clips,
            pattern=pattern,
            follow_chords=follow_chords,
            trim_db=trim_db,
            fader_db=fader_db,
            gain_db=gain_db,
            pan=pan,
            width=width,
            phase_invert=phase_invert,
            offset_beats=offset_beats,
            fx=fx,
            midi_fx=midi_fx,
            tuning=tuning,
            bus=bus,
            sends=sends,
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            modulations=modulations,
            mute=mute,
            solo=solo,
            overlap_mode=overlap_mode,
            overwrite=True,
        )

    def remove_track(self, name: str) -> Track:
        """Remove a Track, its playlist clips, and dependent modulations/sidechains/automation clips."""
        if name not in self.tracks:
            raise KeyError(f"Unknown track '{name}'")
        # Classify routes and AutomationClips before mutating self.tracks so target ownership is exact.
        drop_session = self._routes_matching(
            self.modulations,
            owner_kind="track",
            owner=name,
            trigger_name=name,
        )
        drop_per_track = {
            tname: self._routes_matching(
                t.modulations,
                owner_kind="track",
                owner=name,
                trigger_name=name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
            if tname != name
        }
        drop_per_bus = {
            bname: self._routes_matching(
                b.modulations,
                owner_kind="track",
                owner=name,
                trigger_name=name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
        }
        drop_auto_clips = self._automation_clips_matching(
            owner_kind="track", owner=name
        )

        removed = self.tracks.pop(name)
        removed_clips = self.playlist.clips_by_track.pop(name, [])
        removed._playlist = None
        removed.__dict__["clips"] = list(removed_clips)

        if drop_auto_clips:
            for tname, clip_ids in drop_auto_clips.items():
                if tname in self.playlist.clips_by_track:
                    self.playlist.clips_by_track[tname] = [
                        c
                        for c in self.playlist.clips_by_track[tname]
                        if id(c) not in clip_ids
                    ]

        if drop_session:
            self.modulations = [
                r for r in self.modulations if id(r) not in drop_session
            ]
        for tname, drop_ids in drop_per_track.items():
            if drop_ids:
                self.tracks[tname].modulations = [
                    r for r in self.tracks[tname].modulations if id(r) not in drop_ids
                ]
        for bname, drop_ids in drop_per_bus.items():
            if drop_ids:
                self.buses[bname].modulations = [
                    r for r in self.buses[bname].modulations if id(r) not in drop_ids
                ]
        if name not in self.buses:
            self.sidechains = [
                sc
                for sc in self.sidechains
                if sc.target != name and sc.trigger != name
            ]
        for vca in self.vca_groups.values():
            vca.members = [
                m for m in vca.members if m not in (name, f"track:{name}")
            ]
        return removed

    def rename_track(self, old_name: str, new_name: str) -> Track:
        """Rename a Track and cascade the rename across clips, modulations, and sidechains."""
        if old_name not in self.tracks:
            raise KeyError(f"Unknown track '{old_name}'")
        new_name = str(new_name).strip()
        if not new_name:
            raise ValueError("Track name cannot be empty")
        if new_name == old_name:
            return self.tracks[old_name]
        if new_name in self.tracks:
            raise ValueError(f"Track '{new_name}' already exists")

        # Resolve modulation and AutomationClip ownership before renaming.
        session_hits = self._routes_matching(
            self.modulations, owner_kind="track", owner=old_name
        )
        track_hits = {
            tname: self._routes_matching(
                t.modulations,
                owner_kind="track",
                owner=old_name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
        }
        bus_hits = {
            bname: self._routes_matching(
                b.modulations,
                owner_kind="track",
                owner=old_name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
        }
        clip_owner_hits = self._automation_clips_matching(
            owner_kind="track", owner=old_name
        )

        track = self.tracks[old_name]
        rebuilt: dict[str, Track] = {}
        for k, v in self.tracks.items():
            rebuilt[new_name if k == old_name else k] = v
        self.tracks = rebuilt
        track.name = new_name

        if old_name in self.playlist.clips_by_track:
            clips = self.playlist.clips_by_track.pop(old_name)
            self.playlist.clips_by_track[new_name] = clips

        for r in self.modulations:
            if id(r) in session_hits:
                r.target = self._rewrite_owner_target(
                    r.target, old_name, new_name, owner_kind="track"
                )
            if isinstance(r.trigger, str) and r.trigger == old_name:
                r.trigger = new_name
        for tname, hits in track_hits.items():
            eff_name = new_name if tname == old_name else tname
            for r in self.tracks[eff_name].modulations:
                if id(r) in hits:
                    r.target = self._rewrite_owner_target(
                        r.target, old_name, new_name, owner_kind="track"
                    )
                if isinstance(r.trigger, str) and r.trigger == old_name:
                    r.trigger = new_name
        for bname, hits in bus_hits.items():
            for r in self.buses[bname].modulations:
                if id(r) in hits:
                    r.target = self._rewrite_owner_target(
                        r.target, old_name, new_name, owner_kind="track"
                    )
                if isinstance(r.trigger, str) and r.trigger == old_name:
                    r.trigger = new_name
        for orig_tname, clip_ids in clip_owner_hits.items():
            eff_tname = new_name if orig_tname == old_name else orig_tname
            for c in self.playlist.clips_by_track.get(eff_tname, []):
                if isinstance(c, AutomationClip) and id(c) in clip_ids:
                    c.target = self._rewrite_owner_target(
                        c.target, old_name, new_name, owner_kind="track"
                    )
        if old_name not in self.buses:
            for sc in self.sidechains:
                if sc.target == old_name:
                    sc.target = new_name
                if sc.trigger == old_name:
                    sc.trigger = new_name
        for vca in self.vca_groups.values():
            vca.members = [
                (
                    new_name
                    if m == old_name
                    else (f"track:{new_name}" if m == f"track:{old_name}" else m)
                )
                for m in vca.members
            ]
        return track

    def _render_track_for_freeze(
        self,
        track: Track,
        mode: FreezeMode,
    ) -> AudioBuffer:
        """Render a single track up to the requested freeze boundary ('source_only' or 'pre_fader')."""
        tl = self.timeline
        total = self.total_samples
        if total <= 0:
            return AudioBuffer.silence(0)

        source_cache: dict[str, AudioBuffer] = {}
        for tname, other in self.tracks.items():
            if other.is_frozen and other.frozen_audio is not None:
                source_cache[tname] = other.frozen_audio.pad_or_trim(total)

        param_curves, fx_curves = self._build_curves(
            tl,
            total,
            source_cache=source_cache,
            target_nodes={("track", track.name)},
        )
        aligned = self._assemble_track_source(
            track, tl, total, param_curves
        ).pad_or_trim(total)

        if mode == "source_only":
            return aligned

        trim_curve = param_curves.get(("track", track.name, "trim_db", None))
        if trim_curve is None:
            trim_curve = param_curves.get(("track", track.name, "gain_db", None))
        if trim_curve is not None:
            aligned = apply_gain_db_curve(aligned, trim_curve)
        elif abs(float(track.trim_db)) > 1e-12:
            aligned = aligned.apply_gain_db(float(track.trim_db))

        if track.fx is not None:
            aligned = track.fx.process(
                aligned,
                param_curves=self._fx_curves_for(fx_curves, "track", track.name),
                timeline=tl,
            ).pad_or_trim(total)

        if track.phase_invert:
            aligned = AudioBuffer(-aligned.data)

        return aligned.pad_or_trim(total)

    def _ensure_frozen_tracks_fresh(
        self,
        track_names: Iterable[str] | None = None,
    ) -> None:
        """Warn and refresh any frozen tracks whose timeline length or tempo/meter changed."""
        names = list(self.tracks.keys()) if track_names is None else list(track_names)
        cur_total = self.total_samples
        cur_tl_sig = timeline_signature(self)
        for name in names:
            track = self.tracks.get(name)
            if track is None or track.freeze_state is None:
                continue
            fs = track.freeze_state
            tl_changed = (
                fs.num_samples != cur_total
                or (fs.timeline_signature is not None and fs.timeline_signature != cur_tl_sig)
            )
            if tl_changed:
                warnings.warn(
                    f"Frozen track '{name}' (mode={fs.mode!r}, {fs.num_samples} samples) "
                    f"is out of sync with the current Session timeline ({cur_total} samples); "
                    "refreshing frozen buffer automatically.",
                    UserWarning,
                    stacklevel=3,
                )
                self.freeze_track(
                    name,
                    mode=fs.mode,
                    cache_dir=fs.cache_dir,
                    force=False,
                )

    def freeze_track(
        self,
        name: str,
        *,
        mode: FreezeMode | None = None,
        include_fx: bool | None = None,
        cache_dir: str | Path | None = None,
        force: bool = False,
    ) -> Track:
        """Render and cache a track's audio without mutating its source or FX configuration.

        Parameters
        ----------
        name:
            Name of the track to freeze.
        mode:
            ``"source_only"`` caches the output of ``_assemble_track_source()`` while
            keeping ``trim_db``, ``fx``, ``phase_invert``, ``fader_db``, ``pan``,
            ``width``, and sends live. ``"pre_fader"`` additionally bakes ``trim_db``,
            ``track.fx``, and ``phase_invert`` while keeping ``fader_db``, ``pan``,
            ``width``, ``volume_automation``, and sends live.
        include_fx:
            Convenience boolean alias for ``mode``: ``True`` maps to ``"pre_fader"``
            and ``False`` maps to ``"source_only"``.
        cache_dir:
            Optional directory for persistent float32 WAV + JSON sidecar caching across
            runs. Defaults to ``self.cache_dir`` when omitted.
        force:
            When ``True``, bypass any existing disk cache and re-render the frozen stem.
        """
        if name not in self.tracks:
            raise KeyError(f"Unknown track '{name}'")
        if mode is not None and include_fx is not None:
            norm_mode = validate_freeze_mode(mode)
            expected = "pre_fader" if include_fx else "source_only"
            if norm_mode != expected:
                raise ValueError(
                    f"Conflicting freeze_track() arguments: mode={mode!r} vs include_fx={include_fx!r}"
                )
        elif include_fx is not None:
            norm_mode = "pre_fader" if include_fx else "source_only"
        else:
            norm_mode = validate_freeze_mode(mode if mode is not None else "source_only")
        track = self.tracks[name]

        if norm_mode == "pre_fader":
            unfrozen_deps = find_unfrozen_pre_fader_trigger_deps(self, name)
            if unfrozen_deps:
                deps_s = ", ".join(repr(d) for d in unfrozen_deps)
                raise ValueError(
                    f"Cannot freeze track '{name}' in 'pre_fader' mode because its FX/trim "
                    f"chain depends on trigger audio from unfrozen track(s): {deps_s}. "
                    "Freeze the trigger track(s) first or use mode='source_only'."
                )

        total = self.total_samples
        tl_sig = timeline_signature(self)
        fingerprint = track_freeze_fingerprint(self, track, norm_mode)
        resolved_cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else (Path(self.cache_dir) if self.cache_dir is not None else None)
        )

        wav_path: Path | None = None
        meta_path: Path | None = None
        rendered: AudioBuffer | None = None

        if resolved_cache_dir is not None and not force:
            cached = load_cached_freeze(
                resolved_cache_dir, name, norm_mode, fingerprint, total
            )
            if cached is not None:
                rendered, wav_path, meta_path = cached

        if rendered is None:
            rendered = self._render_track_for_freeze(track, norm_mode)
            if resolved_cache_dir is not None:
                wav_path, meta_path = save_cached_freeze(
                    resolved_cache_dir,
                    name,
                    norm_mode,
                    fingerprint,
                    rendered,
                    bpm=self.bpm,
                    bars=self.bars,
                    beats_per_bar=self.beats_per_bar,
                )

        track.freeze_state = TrackFreezeState(
            mode=norm_mode,
            audio=rendered,
            num_samples=int(rendered.num_samples),
            fingerprint=fingerprint,
            cache_path=wav_path,
            metadata_path=meta_path,
            timeline_signature=tl_sig,
            cache_dir=resolved_cache_dir,
        )
        return track

    def freeze_tracks(
        self,
        names: Sequence[str] | None = None,
        *,
        mode: FreezeMode = "source_only",
        cache_dir: str | Path | None = None,
        force: bool = False,
    ) -> list[Track]:
        """Freeze multiple tracks (or all tracks when ``names=None``)."""
        target_names = list(self.tracks.keys()) if names is None else list(names)
        for n in target_names:
            if n not in self.tracks:
                raise KeyError(f"Unknown track '{n}'")
        return [
            self.freeze_track(n, mode=mode, cache_dir=cache_dir, force=force)
            for n in target_names
        ]

    def unfreeze_track(self, name: str) -> Track:
        """Clear frozen audio state on ``name`` and restore live synthesis/FX processing."""
        if name not in self.tracks:
            raise KeyError(f"Unknown track '{name}'")
        track = self.tracks[name]
        track.freeze_state = None
        return track

    def unfreeze_tracks(
        self,
        names: Sequence[str] | None = None,
    ) -> list[Track]:
        """Unfreeze multiple tracks (or all tracks when ``names=None``)."""
        target_names = list(self.tracks.keys()) if names is None else list(names)
        for n in target_names:
            if n not in self.tracks:
                raise KeyError(f"Unknown track '{n}'")
        return [self.unfreeze_track(n) for n in target_names]

    def bounce_track(
        self,
        name: str,
        *,
        mode: FreezeMode = "source_only",
        in_place: bool = True,
        new_name: str | None = None,
    ) -> Track:
        """Permanently commit a track's rendered audio in place or to a new audio track."""
        if name not in self.tracks:
            raise KeyError(f"Unknown track '{name}'")
        norm_mode = validate_freeze_mode(mode)
        track = self.tracks[name]

        if norm_mode == "pre_fader":
            unfrozen_deps = find_unfrozen_pre_fader_trigger_deps(self, name)
            if unfrozen_deps:
                deps_s = ", ".join(repr(d) for d in unfrozen_deps)
                raise ValueError(
                    f"Cannot bounce track '{name}' in 'pre_fader' mode because its FX/trim "
                    f"chain depends on trigger audio from unfrozen track(s): {deps_s}. "
                    "Freeze the trigger track(s) first or use mode='source_only'."
                )

        total = self.total_samples
        tl_sig = timeline_signature(self)
        fs = track.freeze_state
        if (
            fs is not None
            and fs.mode == norm_mode
            and fs.num_samples == total
            and (fs.timeline_signature is None or fs.timeline_signature == tl_sig)
            and (
                fs.fingerprint is None
                or fs.fingerprint == track_freeze_fingerprint(self, track, norm_mode)
            )
        ):
            rendered = AudioBuffer(fs.audio.data.copy())
        else:
            rendered = self._render_track_for_freeze(track, norm_mode)

        if in_place:
            remaining_clips = [
                c for c in self._merged_clips(track) if isinstance(c, AutomationClip)
            ]
            track.audio = rendered
            track.offset_samples = 0
            track.instrument = None
            track.midi_fx = None
            track.follow_chords = False
            track.clips = remaining_clips
            if track._playlist is None and name in self.playlist.clips_by_track:
                self.playlist.clips_by_track[name] = list(remaining_clips)
            track.freeze_state = None
            if norm_mode == "pre_fader":
                track.fx = None
                track.trim_db = 0.0
                track.phase_invert = False
                prune_track_modulations(
                    self, name, ("synth", "fx", "trim_db", "gain_db")
                )
            else:
                prune_track_modulations(self, name, ("synth",))
            return track

        target_name = str(new_name).strip() if new_name is not None else f"{name}_bounced"
        if not target_name:
            raise ValueError("new_name cannot be empty")
        if target_name in self.tracks:
            raise ValueError(
                f"Track '{target_name}' already exists; pass a distinct new_name="
            )
        return self.add_track(
            target_name,
            rendered,
            trim_db=0.0 if norm_mode == "pre_fader" else track.trim_db,
            fader_db=track.fader_db,
            pan=track.pan,
            width=track.width,
            phase_invert=False if norm_mode == "pre_fader" else track.phase_invert,
            fx=None if norm_mode == "pre_fader" else track.fx,
            bus=track.bus,
            sends=copy.deepcopy(track.sends),
            volume_automation=copy.deepcopy(track.volume_automation),
            pan_automation=copy.deepcopy(track.pan_automation),
            width_automation=copy.deepcopy(track.width_automation),
            mute=track.mute,
            solo=track.solo,
        )

    def add_instrument_track(
        self,
        name: str,
        instrument: Any,
        *,
        pattern: Pattern | list[NoteEvent] | None = None,
        clips: list[Clip] | None = None,
        follow_chords: bool = False,
        **kwargs: Any,
    ) -> Track:
        """Add a Track owned by an Instrument, rendered from its PatternClips."""
        return self.add_track(
            name,
            instrument=instrument,
            pattern=pattern,
            clips=clips,
            follow_chords=follow_chords,
            **kwargs,
        )

    def add_drum_kit(
        self,
        name: str,
        kit: Any,
        notes: Sequence[NoteEvent] | Pattern | None = None,
        *,
        default_bus: str | None = None,
        parent_bus: str | None = None,
        per_pad: bool = False,
        create_buses: bool = True,
        gain_db: float = 0.0,
        pan: float = 0.0,
        tail_seconds: float = 0.0,
    ) -> dict[str, Track]:
        """Render a multi-out `DrumKit` via `render_stems()` and route each stem into its `Session` Bus."""
        render_stems = getattr(kit, "render_stems", None)
        if not callable(render_stems):
            raise TypeError(
                f"add_drum_kit() expects a DrumKit with render_stems(), got {type(kit).__name__}"
            )
        if isinstance(notes, Pattern):
            note_list: list[NoteEvent] = list(notes.notes)
        elif notes is not None:
            note_list = list(notes)
        else:
            note_list = []

        tl = self.timeline
        total_beats = float(self.bars) * float(tl.beats_per_bar)
        stems: dict[str, AudioBuffer] = render_stems(
            note_list,
            timeline=tl,
            duration_beats=total_beats,
            tail_seconds=tail_seconds,
            default_bus=default_bus or name,
            per_pad=per_pad,
        )

        if create_buses and parent_bus and parent_bus != "master" and parent_bus not in self.buses:
            self.add_bus(parent_bus)

        created_tracks: dict[str, Track] = {}
        for bus_name, stem_buf in stems.items():
            if create_buses and bus_name != "master" and bus_name not in self.buses:
                out_bus = parent_bus if (parent_bus and parent_bus != bus_name) else None
                self.add_bus(bus_name, output_bus=out_bus)
            track_name = bus_name if bus_name == name else f"{name}_{bus_name}"
            created_tracks[bus_name] = self.add_track(
                track_name,
                stem_buf,
                trim_db=gain_db,
                pan=pan,
                bus=bus_name,
            )
        return created_tracks

    def add_clip(
        self,
        track_name: str | Clip | None = None,
        clip: Clip | str | None = None,
        *,
        track: str | None = None,
    ) -> Clip:
        """Place a clip on a track's Playlist lane (track must exist).

        Canonical forms::

            session.add_clip("lead", clip)
            session.add_clip(clip, track="lead")
        """
        resolved_track, resolved_clip = _resolve_add_clip_args(
            track_name, clip, track, method_name="Session.add_clip"
        )
        if resolved_track not in self.tracks:
            raise KeyError(
                f"Unknown track '{resolved_track}'. Add it with add_track() first."
            )
        return self.playlist.add_clip(resolved_track, resolved_clip)

    def remove_clip(self, track_name: str, clip: Clip | int) -> Clip:
        """Remove a clip (object or index) from a track's canonical Playlist lane."""
        if track_name not in self.tracks:
            raise KeyError(f"Unknown track '{track_name}'")
        return self.playlist.remove_clip(track_name, clip)

    def place_pattern(
        self,
        pattern: Pattern,
        start_beat: float,
        *,
        tracks: Sequence[str] | Mapping[str, str] | None = None,
        length_beats: float | None = None,
        offset_beats: float = 0.0,
        gain_db: float = 0.0,
        transpose: int = 0,
        follow_chords: bool = False,
        mute: bool = False,
        seed: int = 0,
        midi_fx: MidiFXChain | None = None,
    ) -> list[PatternClip]:
        """Place a single-track or multi-track Pattern onto one or more Session Tracks."""
        if pattern.tracks:
            if tracks is None:
                lane_to_track = {lane: lane for lane in pattern.tracks}
            elif isinstance(tracks, Mapping):
                lane_to_track = {str(k): str(v) for k, v in tracks.items()}
            else:
                lane_to_track = {str(name): str(name) for name in tracks}
        else:
            if not tracks or isinstance(tracks, Mapping):
                raise ValueError(
                    "place_pattern() requires tracks=[...] for a single-track Pattern"
                )
            lane_to_track = {str(name): str(name) for name in tracks}

        placed: list[PatternClip] = []
        for lane_name, target_track in lane_to_track.items():
            if target_track not in self.tracks:
                raise KeyError(f"Unknown Track '{target_track}' in place_pattern()")
            clip = PatternClip(
                pattern=pattern,
                start_beat=float(start_beat),
                length_beats=length_beats,
                offset_beats=offset_beats,
                gain_db=gain_db,
                transpose=transpose,
                follow_chords=follow_chords,
                mute=mute,
                seed=seed,
                track_lane=lane_name if pattern.tracks else None,
                midi_fx=midi_fx,
            )
            self.add_clip(target_track, clip)
            placed.append(clip)
        return placed

    def _merged_clips(self, track: Track) -> list[Clip]:
        """Return sorted clips for `track` from the single canonical Playlist store."""
        if track._playlist is self.playlist:
            out = list(self.playlist.clips_by_track.get(track.name, []))
            out.sort(key=lambda c: float(c.start_beat))
            return out
        # Fallback for standalone Track objects inserted directly into session.tracks.
        seen: set[int] = set()
        out = []
        standalone_clips = track.__dict__.get("clips", [])
        for c in [*standalone_clips, *self.playlist.clips_by_track.get(track.name, [])]:
            if id(c) not in seen:
                seen.add(id(c))
                out.append(c)
        out.sort(key=lambda c: float(c.start_beat))
        return out

    def _assemble_track_source(
        self,
        track: Track,
        tl: Timeline,
        total: int,
        param_curves: dict[tuple[Any, ...], np.ndarray] | None = None,
        *,
        total_beats: float | None = None,
    ) -> AudioBuffer:
        """Sum legacy audio + instrument PatternClips + AudioClips into one fixed-size buffer."""
        if total <= 0:
            return AudioBuffer.silence(0)

        clips = self._merged_clips(track)
        pattern_clips = [c for c in clips if isinstance(c, PatternClip)]
        audio_clips = [c for c in clips if isinstance(c, AudioClip)]

        acc = np.zeros((2, total), dtype=np.float32)

        def _accumulate(src_buf: AudioBuffer, offset_samples: int = 0) -> None:
            if src_buf.num_samples <= 0:
                return
            off = int(offset_samples)
            if off >= total:
                return
            src_start = max(0, -off)
            dst_start = max(0, off)
            count = min(src_buf.num_samples - src_start, total - dst_start)
            if count > 0:
                acc[:, dst_start : dst_start + count] += src_buf.data[
                    :, src_start : src_start + count
                ]

        if track.audio is not None:
            _accumulate(track.audio, track.offset_samples)

        total_beats_eff = (
            float(total_beats)
            if total_beats is not None
            else tl.bars_to_beats(self.bars)
        )
        sections = self.playlist.sections
        live_pattern_clips = [
            c
            for c in pattern_clips
            if not c.mute
            and float(c.start_beat) < total_beats_eff
            and sections.has_unmuted_overlap(
                float(c.start_beat), min(float(c.end_beat), total_beats_eff)
            )
        ]
        if live_pattern_clips:
            if track.instrument is None:
                raise ValueError(
                    f"Track '{track.name}' has PatternClips but no instrument; "
                    "pass instrument= to add_track()/add_instrument_track()"
                )
            notes: list[NoteEvent] = []
            cc_events: list[CCEvent] = []
            pitch_bends: list[PitchBendEvent] = []
            for pc in live_pattern_clips:
                follow = bool(pc.follow_chords or track.follow_chords)
                n, cc, bends = expand_pattern_clip(
                    pc,
                    chord_lane=self.playlist.chord_lane if follow else None,
                    follow_chords=follow,
                    track_name=track.name,
                    meter_map=tl.meter_map,
                )
                n, cc, bends = filter_events_for_muted_sections(
                    n, cc, bends, sections
                )
                notes.extend(e for e in n if float(e.start_beat) < total_beats_eff)
                cc_events.extend(cc)
                pitch_bends.extend(bends)
            if notes:
                notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
                if track.midi_fx is not None:
                    notes, cc_events, pitch_bends = track.midi_fx.process(
                        notes,
                        cc_events,
                        pitch_bends,
                    )
                    notes, cc_events, pitch_bends = filter_events_for_muted_sections(
                        notes, cc_events, pitch_bends, sections
                    )
                    notes = [e for e in notes if float(e.start_beat) < total_beats_eff]
            if notes:
                synth_automation: dict[str, Any] = {}
                if param_curves:
                    for (kind, owner, category, extra), arr in param_curves.items():
                        if (
                            kind == "track"
                            and owner == track.name
                            and category == "synth"
                        ):
                            synth_automation[str(extra)] = arr
                session_tuning = self.tuning
                if (
                    session_tuning is None
                    and self.tuning_system is not None
                    and (
                        isinstance(self.tuning_system, TuningProtocol)
                        or callable(self.tuning_system)
                    )
                ):
                    session_tuning = self.tuning_system

                tuning_spans: list[tuple[Any, list[NoteEvent]]] = []
                if track.tuning is not None:
                    tuning_spans.append((track.tuning, notes))
                else:
                    km_markers = (
                        self.playlist.key_map.markers
                        if hasattr(self.playlist.key_map, "markers")
                        else list(self.playlist.key_map)
                    )
                    has_km_tuning = any(m.tuning is not None for m in km_markers)
                    if not has_km_tuning:
                        tuning_spans.append((session_tuning, notes))
                    else:
                        sorted_markers = sorted(
                            km_markers, key=lambda m: float(m.start_beat)
                        )
                        for note in notes:
                            active_marker = None
                            nb = float(note.start_beat)
                            for m in sorted_markers:
                                if float(m.start_beat) <= nb + 1e-9:
                                    active_marker = m
                                else:
                                    break
                            eff_tuning = (
                                active_marker.tuning
                                if active_marker is not None
                                and active_marker.tuning is not None
                                else session_tuning
                            )
                            same_as_prev = False
                            if tuning_spans:
                                prev_tuning = tuning_spans[-1][0]
                                if eff_tuning is prev_tuning:
                                    same_as_prev = True
                                else:
                                    try:
                                        same_as_prev = bool(eff_tuning == prev_tuning)
                                    except (TypeError, ValueError):
                                        same_as_prev = False
                            if same_as_prev:
                                tuning_spans[-1][1].append(note)
                            else:
                                tuning_spans.append((eff_tuning, [note]))

                for span_tuning, span_notes in tuning_spans:
                    rendered = render_instrument_notes(
                        track.instrument,
                        span_notes,
                        tl,
                        total_beats_eff,
                        cc_events=cc_events,
                        pitch_bends=pitch_bends,
                        param_automation=synth_automation or None,
                        tuning=span_tuning,
                    )
                    _accumulate(rendered, 0)

        if audio_clips:
            clips_buf = assemble_audio_clips(
                audio_clips,
                tl,
                total,
                overlap_mode=track.overlap_mode,
                section_muted=lambda c: not sections.has_unmuted_overlap(
                    float(c.start_beat),
                    min(float(c.end_beat_for(tl)), total_beats_eff),
                ),
            )
            clips_buf = mask_audio_for_muted_sections(
                clips_buf,
                clip_start_beat=0.0,
                sections=sections,
                timeline=tl,
            )
            _accumulate(clips_buf, 0)

        return AudioBuffer(acc)

    @classmethod
    def _fingerprint_value(cls, value: Any, *, _depth: int = 0) -> Any:
        """Convert an arbitrary Python/DSP object into a deterministic JSON-serializable fingerprint."""
        if _depth > 6:
            return type(value).__qualname__
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, (float, np.floating)):
            fval = float(value)
            return repr(fval) if not math.isfinite(fval) else fval
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, AudioBuffer):
            digest = hashlib.sha256(value.data.tobytes()).hexdigest()
            return {"__audio_buffer__": [list(value.data.shape), digest]}
        if isinstance(value, np.ndarray):
            digest = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            return {"__ndarray__": [list(value.shape), str(value.dtype), digest]}
        if isinstance(value, Mapping):
            return {
                str(k): cls._fingerprint_value(v, _depth=_depth + 1)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        if isinstance(value, (list, tuple)):
            return [cls._fingerprint_value(v, _depth=_depth + 1) for v in value]
        if isinstance(value, (set, frozenset)):
            items = [cls._fingerprint_value(v, _depth=_depth + 1) for v in value]
            return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
        if isinstance(value, Enum):
            return f"{type(value).__qualname__}.{value.name}"
        if callable(value) and not hasattr(value, "__dict__"):
            return f"{type(value).__qualname__}:{getattr(value, '__qualname__', repr(value))}"
        obj_dict = getattr(value, "__dict__", None)
        if isinstance(obj_dict, Mapping):
            _ignored_counter_names = {
                "calls",
                "count",
                "render_count",
                "call_count",
                "render_calls",
                "invocations",
            }
            fields: dict[str, Any] = {}
            for k in sorted(obj_dict):
                ks = str(k)
                if ks.startswith("_"):
                    continue
                if ks in _ignored_counter_names or ks.endswith(
                    ("_count", "_calls", "_invocations")
                ):
                    continue
                v = obj_dict[k]
                if callable(v) and not hasattr(v, "__dict__"):
                    continue
                fields[ks] = cls._fingerprint_value(v, _depth=_depth + 1)
            return {"__type__": f"{type(value).__module__}.{type(value).__qualname__}", "fields": fields}
        return f"{type(value).__qualname__}:{value!r}"

    def _compute_track_freeze_hash(
        self, track: Track, *, include_fx: bool
    ) -> str:
        """Compute a deterministic SHA-256 content hash for ``track``."""
        tl = self.timeline
        clips_payload: list[dict[str, Any]] = []
        uses_chords = bool(track.follow_chords)
        for clip in self._merged_clips(track):
            sec_muted = self.playlist.sections.is_muted_at(float(clip.start_beat))
            if isinstance(clip, PatternClip):
                if clip.follow_chords:
                    uses_chords = True
                pat = clip.pattern
                clips_payload.append(
                    {
                        "type": "PatternClip",
                        "start_beat": float(clip.start_beat),
                        "length_beats": (
                            None
                            if clip.length_beats is None
                            else float(clip.length_beats)
                        ),
                        "offset_beats": float(clip.offset_beats),
                        "transpose": int(clip.transpose),
                        "gain_db": float(clip.gain_db),
                        "mute": bool(clip.mute),
                        "section_muted": bool(sec_muted),
                        "follow_chords": bool(clip.follow_chords),
                        "seed": clip.seed,
                        "groove": self._fingerprint_value(clip.groove),
                        "groove_amount": float(clip.groove_amount),
                        "groove_quantize": float(clip.groove_quantize),
                        "midi_fx": self._fingerprint_value(clip.midi_fx),
                        "pattern": {
                            "name": pat.name,
                            "length_beats": (
                                None
                                if pat.length_beats is None
                                else float(pat.length_beats)
                            ),
                            "notes": [
                                self._fingerprint_value(n) for n in pat.notes
                            ],
                            "cc_events": [
                                self._fingerprint_value(c) for c in pat.cc_events
                            ],
                            "pitch_bends": [
                                self._fingerprint_value(b) for b in pat.pitch_bends
                            ],
                        },
                    }
                )
            elif isinstance(clip, AudioClip):
                clips_payload.append(
                    {
                        "type": "AudioClip",
                        "start_beat": float(clip.start_beat),
                        "trim_start_sec": float(clip.trim_start_sec),
                        "trim_end_sec": (
                            None
                            if clip.trim_end_sec is None
                            else float(clip.trim_end_sec)
                        ),
                        "gain_db": float(clip.gain_db),
                        "pan": float(clip.pan),
                        "fade_in_ms": float(clip.fade_in_ms),
                        "fade_out_ms": float(clip.fade_out_ms),
                        "declick": bool(clip.declick),
                        "stretch_rate": float(clip.stretch_rate),
                        "reverse": bool(clip.reverse),
                        "warp_markers": (
                            None
                            if clip.warp_markers is None
                            else [[float(a), float(b)] for a, b in clip.warp_markers]
                        ),
                        "mute": bool(clip.mute),
                        "section_muted": bool(sec_muted),
                        "length_beats": (
                            None
                            if clip.length_beats is None
                            else float(clip.length_beats)
                        ),
                        "source": self._fingerprint_value(clip.source),
                    }
                )

        chord_lane_payload: list[dict[str, Any]] = []
        if uses_chords:
            for blk in self.playlist.chord_lane.blocks:
                chord_lane_payload.append(
                    {
                        "start_beat": float(blk.start_beat),
                        "duration_beats": float(blk.duration_beats),
                        "chord": (
                            blk.chord.symbol
                            if hasattr(blk.chord, "symbol")
                            else str(blk.chord)
                        ),
                    }
                )

        midi_fx_payload: list[dict[str, Any]] = []
        if track.midi_fx is not None:
            for st in getattr(track.midi_fx, "_stages", ()):
                midi_fx_payload.append(
                    {
                        "name": getattr(st, "name", type(st).__name__),
                        "enabled": bool(getattr(st, "enabled", True)),
                        "params": self._fingerprint_value(
                            getattr(st, "params", {})
                        ),
                    }
                )

        tuning_obj = self.tuning if self.tuning is not None else self.tuning_system
        payload: dict[str, Any] = {
            "version": 1,
            "include_fx": bool(include_fx),
            "timeline": {
                "bpm": float(self.bpm),
                "bars": float(self.bars),
                "beats_per_bar": int(self.beats_per_bar),
                "tempo_points": [
                    [float(b), float(v)] for b, v in self.tempo_points
                ],
                "meter_map": (
                    [
                        [
                            int(mc.bar),
                            int(mc.numerator),
                            int(mc.denominator),
                            list(mc.accent_grouping)
                            if mc.accent_grouping is not None
                            else None,
                        ]
                        for mc in tl.meter_map.changes
                    ]
                    if tl.meter_map is not None
                    else None
                ),
            },
            "offset_samples": int(track.offset_samples),
            "audio": (
                None
                if track.audio is None
                else self._fingerprint_value(track.audio)
            ),
            "clips": clips_payload,
            "follow_chords": bool(track.follow_chords),
            "chord_lane": chord_lane_payload,
            "tuning": {
                "inspect": self._tuning_for_inspect(tuning_obj),
                "fingerprint": (
                    None
                    if tuning_obj is None
                    else self._fingerprint_value(tuning_obj)
                ),
            },
            "instrument": (
                None
                if track.instrument is None
                else self._fingerprint_value(track.instrument)
            ),
            "midi_fx": midi_fx_payload,
        }
        if include_fx:
            payload["trim_db"] = float(track.trim_db)
            payload["phase_invert"] = bool(track.phase_invert)
            payload["fx"] = self._fx_stage_details(track.fx)

        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    @staticmethod
    def _invalidate_track_freeze(track: Track) -> None:
        """Clear cached freeze state on ``track`` without mutating its live source/FX."""
        track.freeze_state = None

    def bounce_in_place(
        self,
        track_name: str,
        *,
        include_fx: bool = False,
        tail_beats: float = 0.0,
        target_track: str | None = None,
        keep_source: bool = True,
    ) -> AudioClip:
        """Render ``track_name`` (and optional insert FX + tail) into an editable ``AudioClip``.

        - When ``target_track`` is omitted and ``keep_source=True``, creates a new
          audio track (``<track_name>_bounced``) inheriting console routing.
        - When ``target_track`` is omitted and ``keep_source=False``, replaces
          ``track_name`` in-place with the bounced ``AudioClip``.
        - When ``target_track`` names a distinct track, places the clip there (creating
          the track if needed) and mutes ``track_name`` when ``keep_source=False``.
        """
        if track_name not in self.tracks:
            raise KeyError(f"Unknown track '{track_name}'")
        tail = float(tail_beats)
        if not math.isfinite(tail) or tail < 0.0:
            raise ValueError(
                f"bounce_in_place() tail_beats must be finite and >= 0, got {tail_beats!r}"
            )
        if target_track == track_name and keep_source:
            raise ValueError(
                "bounce_in_place() cannot target the source track when keep_source=True; "
                "pass keep_source=False or a different target_track."
            )

        src = self.tracks[track_name]
        tl = self.timeline
        base_beats = tl.bars_to_beats(self.bars)
        render_beats = base_beats + tail
        render_samples = tl.beats_to_samples(render_beats)

        param_curves, fx_curves = self._build_curves(
            tl,
            render_samples,
            target_nodes={("track", track_name)},
        )
        bounced = self._assemble_track_source(
            src,
            tl,
            render_samples,
            param_curves,
            total_beats=render_beats,
        )
        if include_fx:
            trim_curve = param_curves.get(("track", track_name, "trim_db", None))
            if trim_curve is None:
                trim_curve = param_curves.get(("track", track_name, "gain_db", None))
            if trim_curve is not None:
                bounced = apply_gain_db_curve(bounced, trim_curve)
            elif abs(float(src.trim_db)) > 1e-12:
                bounced = bounced.apply_gain_db(float(src.trim_db))
            if src.fx is not None:
                bounced = src.fx.process(
                    bounced,
                    param_curves=self._fx_curves_for(fx_curves, "track", track_name),
                    timeline=tl,
                ).pad_or_trim(render_samples)
            if src.phase_invert:
                bounced = AudioBuffer(-bounced.data)
        bounced = bounced.pad_or_trim(render_samples)

        clip = AudioClip(
            source=bounced,
            start_beat=0.0,
            fade_in_ms=0.0,
            fade_out_ms=0.0,
            declick=False,
        )

        if target_track is None and not keep_source:
            self._invalidate_track_freeze(src)
            src.audio = None
            src.offset_samples = 0
            src.instrument = None
            src.midi_fx = None
            src.clips = [clip]
            if include_fx:
                src.fx = None
                src.trim_db = 0.0
                src.phase_invert = False
            return clip

        if target_track is None:
            candidate = f"{track_name}_bounced"
            suffix = 2
            while candidate in self.tracks:
                candidate = f"{track_name}_bounced_{suffix}"
                suffix += 1
            dest_name = candidate
        else:
            dest_name = str(target_track)

        if dest_name == track_name:
            self._invalidate_track_freeze(src)
            src.audio = None
            src.offset_samples = 0
            src.instrument = None
            src.midi_fx = None
            src.clips = [clip]
            if include_fx:
                src.fx = None
                src.trim_db = 0.0
                src.phase_invert = False
            return clip

        if dest_name in self.tracks:
            self.tracks[dest_name].clips.append(clip)
        else:
            self.add_track(
                dest_name,
                clips=[clip],
                trim_db=0.0 if include_fx else float(src.trim_db),
                fader_db=float(src.fader_db),
                pan=float(src.pan),
                width=float(src.width),
                phase_invert=False if include_fx else bool(src.phase_invert),
                fx=None if include_fx else copy.deepcopy(src.fx),
                bus=src.bus,
                sends=_snapshot_sends(src.sends),
                volume_automation=copy.deepcopy(src.volume_automation),
                pan_automation=copy.deepcopy(src.pan_automation),
                width_automation=copy.deepcopy(src.width_automation),
            )

        if not keep_source:
            src.mute = True

        return clip

    def _validate_vca_member(self, member: str) -> str:
        raw = str(member).strip()
        if not raw:
            raise ValueError("VCA member name cannot be empty")
        if raw.startswith("track:"):
            tname = raw[6:].strip()
            if tname not in self.tracks:
                raise KeyError(f"Unknown track '{tname}' for VCA group")
            return f"track:{tname}"
        if raw.startswith("bus:"):
            bname = raw[4:].strip()
            if bname not in self.buses:
                raise KeyError(f"Unknown bus '{bname}' for VCA group")
            return f"bus:{bname}"
        if raw not in self.tracks and raw not in self.buses:
            raise KeyError(
                f"Unknown track or bus '{raw}' for VCA group; add it first."
            )
        return raw

    def add_vca_group(
        self,
        name: str,
        members: Sequence[str] = (),
        *,
        fader_db: float = 0.0,
        mute: bool = False,
        solo: bool = False,
        volume_automation: AutomationLane | None = None,
        overwrite: bool = False,
    ) -> VCAGroup:
        """Register a :class:`VCAGroup` linking member Track/Bus faders."""
        vca_name = str(name).strip()
        if not vca_name:
            raise ValueError("VCA group name cannot be empty")
        if vca_name in self.vca_groups and not overwrite:
            raise ValueError(
                f"VCA group '{vca_name}' already exists; pass overwrite=True to replace."
            )
        validated = [self._validate_vca_member(m) for m in members]
        group = VCAGroup(
            name=vca_name,
            members=validated,
            fader_db=fader_db,
            mute=mute,
            solo=solo,
            volume_automation=volume_automation,
        )
        self.vca_groups[vca_name] = group
        return group

    def assign_vca(
        self,
        vca_name: str,
        *members: str | Sequence[str],
    ) -> VCAGroup:
        """Assign one or more Track/Bus names to an existing :class:`VCAGroup`."""
        if vca_name not in self.vca_groups:
            raise KeyError(f"Unknown VCA group '{vca_name}'")
        group = self.vca_groups[vca_name]
        flat: list[str] = []
        for item in members:
            if isinstance(item, str):
                flat.append(item)
            else:
                flat.extend(str(x) for x in item)
        for m in flat:
            validated = self._validate_vca_member(m)
            if validated not in group.members:
                group.members.append(validated)
        return group

    def _vca_groups_for(self, owner_kind: str, owner: str) -> list[VCAGroup]:
        """Return all VCA groups that include ``(owner_kind, owner)``."""
        if not self.vca_groups:
            return []
        qualified = f"{owner_kind}:{owner}"
        out: list[VCAGroup] = []
        for vca in self.vca_groups.values():
            if qualified in vca.members or owner in vca.members:
                out.append(vca)
        return out

    def _is_effectively_muted(self, owner_kind: str, owner: str) -> bool:
        obj = self.tracks[owner] if owner_kind == "track" else self.buses[owner]
        if obj.mute:
            return True
        return any(vca.mute for vca in self._vca_groups_for(owner_kind, owner))

    def _is_effectively_soloed(self, owner_kind: str, owner: str) -> bool:
        obj = self.tracks[owner] if owner_kind == "track" else self.buses[owner]
        if obj.solo:
            return True
        return any(vca.solo for vca in self._vca_groups_for(owner_kind, owner))

    def export_midi(
        self,
        path: str | Path,
        *,
        ticks_per_beat: int = 480,
        tempo_step_beats: float = 0.25,
        include_muted_tracks: bool = False,
        key_signatures: Sequence[KeySignatureEvent | tuple[float, str]] | None = None,
        program_changes: Mapping[
            str,
            Sequence[
                ProgramChangeEvent | tuple[float, int] | tuple[float, int, int]
            ],
        ]
        | None = None,
        report: InterchangeReport | None = None,
    ) -> MidiExportResult:
        """Export active ``PatternClip`` tracks in this Session to a Type-1 MIDI file.

        Expands non-muted ``PatternClip`` instances (respecting muted sections and
        track mute/solo state unless ``include_muted_tracks=True``), preserving
        ``NoteEvent``, ``CCEvent``, ``PitchBendEvent``, ``tempo_points``, and
        ``meter_map``. Audio-only ``AudioClip`` tracks, FX chains, and other
        non-MIDI features are omitted and recorded in the returned
        ``MidiExportResult.report`` (and in ``report`` if supplied).
        """
        active_report = (
            report
            if report is not None
            else InterchangeReport(format="midi", direction="export")
        )
        tl = self.timeline
        total_beats = tl._bars_to_beats(self.bars)
        any_solo = any(t.solo for t in self.tracks.values())

        sections = self.playlist.sections

        tracks_notes: dict[str, list[NoteEvent]] = {}
        tracks_cc: dict[str, list[CCEvent]] = {}
        tracks_bends: dict[str, list[PitchBendEvent]] = {}

        for track in self.tracks.values():
            if not include_muted_tracks and (
                track.mute or (any_solo and not track.solo)
            ):
                continue
            if track.fx is not None and len(track.fx) > 0:
                active_report.add_dropped(
                    "effects",
                    f"{track.name}:fx_chain",
                    f"Track FXChain ({len(track.fx)} stage(s)) cannot be represented in Standard MIDI.",
                )
            if track.audio is not None:
                active_report.add_dropped(
                    "audio",
                    f"{track.name}:audio",
                    "Pre-rendered Track.audio buffer cannot be represented in Standard MIDI.",
                )
            for lane_name, lane_obj in (
                ("volume_automation", track.volume_automation),
                ("pan_automation", track.pan_automation),
                ("width_automation", track.width_automation),
            ):
                if lane_obj is not None:
                    active_report.add_dropped(
                        "automation",
                        f"{track.name}:{lane_name}",
                        f"Track '{lane_name}' curve is not converted to Standard MIDI.",
                    )

            clips = self._merged_clips(track)
            for c in clips:
                if getattr(c, "mute", False) or sections.is_muted_at(float(c.start_beat)):
                    continue
                if float(c.start_beat) >= total_beats:
                    continue
                if isinstance(c, AudioClip):
                    active_report.add_dropped(
                        "audio",
                        f"{track.name}:AudioClip@{float(c.start_beat):.3f}",
                        "Standard MIDI cannot represent AudioClip audio lanes.",
                    )
                elif isinstance(c, AutomationClip):
                    active_report.add_dropped(
                        "automation",
                        f"{track.name}:AutomationClip@{float(c.start_beat):.3f}",
                        "Standard MIDI export does not convert AutomationClip parameter curves.",
                    )

            live_pattern_clips = [
                c
                for c in clips
                if isinstance(c, PatternClip)
                and not c.mute
                and float(c.start_beat) < total_beats
                and sections.has_unmuted_overlap(
                    float(c.start_beat), min(float(c.end_beat), total_beats)
                )
            ]
            if not live_pattern_clips:
                continue

            notes: list[NoteEvent] = []
            cc_events: list[CCEvent] = []
            pitch_bends: list[PitchBendEvent] = []
            for pc in live_pattern_clips:
                follow = bool(pc.follow_chords or track.follow_chords)
                n, cc, bends = expand_pattern_clip(
                    pc,
                    chord_lane=self.playlist.chord_lane if follow else None,
                    follow_chords=follow,
                    track_name=track.name,
                    meter_map=tl.meter_map,
                )
                n, cc, bends = filter_events_for_muted_sections(
                    n, cc, bends, sections
                )
                notes.extend(e for e in n if float(e.start_beat) < total_beats)
                cc_events.extend(e for e in cc if float(e.beat) < total_beats)
                pitch_bends.extend(e for e in bends if float(e.beat) < total_beats)

            if notes or cc_events or pitch_bends:
                notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
                cc_events.sort(key=lambda e: (e.beat, e.channel, e.controller))
                pitch_bends.sort(key=lambda e: (e.beat, e.channel))
                tracks_notes[track.name] = notes
                if cc_events:
                    tracks_cc[track.name] = cc_events
                if pitch_bends:
                    tracks_bends[track.name] = pitch_bends

        for bus in self.buses.values():
            if bus.fx is not None and len(bus.fx) > 0:
                active_report.add_dropped(
                    "effects",
                    f"bus:{bus.name}:fx_chain",
                    f"Bus FXChain ({len(bus.fx)} stage(s)) cannot be represented in Standard MIDI.",
                )
        if self.master_fx is not None and len(self.master_fx) > 0:
            active_report.add_dropped(
                "effects",
                "master:fx_chain",
                f"Master FXChain ({len(self.master_fx)} stage(s)) cannot be represented in Standard MIDI.",
            )
        if self.post_master_fx is not None and len(self.post_master_fx) > 0:
            active_report.add_dropped(
                "effects",
                "post_master:fx_chain",
                f"Post-master FXChain ({len(self.post_master_fx)} stage(s)) cannot be represented in Standard MIDI.",
            )

        resolved_keys: list[KeySignatureEvent | tuple[float, str]] | None = (
            list(key_signatures) if key_signatures is not None else None
        )
        if resolved_keys is None and self.playlist.key_map.markers:
            import mido

            derived_keys: list[KeySignatureEvent] = []
            for marker in self.playlist.key_map.markers:
                if float(marker.start_beat) >= total_beats:
                    continue
                mode_l = marker.mode.strip().lower()
                if mode_l in ("major", "ionian"):
                    key_str = marker.tonic
                elif mode_l in ("minor", "aeolian", "natural_minor"):
                    key_str = f"{marker.tonic}m"
                else:
                    active_report.add_dropped(
                        "key_signature",
                        f"key_marker:{marker.tonic} {marker.mode}@{float(marker.start_beat):.3f}",
                        f"MIDI key_signature meta message only supports major/minor, not mode '{marker.mode}'.",
                    )
                    continue
                try:
                    mido.MetaMessage("key_signature", key=key_str, time=0)
                except ValueError:
                    active_report.add_dropped(
                        "key_signature",
                        f"key_marker:{key_str}@{float(marker.start_beat):.3f}",
                        f"Key signature '{key_str}' is not valid in Standard MIDI.",
                    )
                    continue
                derived_keys.append(
                    KeySignatureEvent(key=key_str, beat=float(marker.start_beat))
                )
            if derived_keys:
                resolved_keys = derived_keys

        out_path = _export_midi_file(
            tracks_notes,
            path,
            bpm=self.bpm,
            beats_per_bar=self.beats_per_bar,
            ticks_per_beat=ticks_per_beat,
            tempo_points=self.tempo_points or None,
            tempo_step_beats=tempo_step_beats,
            cc_events=tracks_cc or None,
            pitch_bends=tracks_bends or None,
            program_changes=program_changes,
            key_signatures=resolved_keys,
            meter_map=self.meter_map,
            report=active_report,
        )
        return MidiExportResult(out_path, report=active_report)

    def add_bus(
        self,
        name: str,
        *,
        fx: FXChain | None = None,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        width: float = 1.0,
        phase_invert: bool = False,
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        output_bus: str | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        overwrite: bool = False,
    ) -> Bus:
        """Create a submix Bus that sums any Track with `bus=name`.

        ``output_bus`` routes this bus into another Bus (forming a DAG) or to
        ``"master"``/``None`` for the master mix.
        Raises ``ValueError`` if ``name`` already exists unless ``overwrite=True``.
        """
        existed = name in self.buses
        if existed and not overwrite:
            raise ValueError(
                f"Bus '{name}' already exists; pass overwrite=True or use replace_bus()"
            )
        if gain_db is not None:
            warnings.warn(
                "Session.add_bus() argument 'gain_db' is deprecated and applies post-FX "
                "(output fader). Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
                DeprecationWarning,
                stacklevel=2,
            )
            if (
                abs(float(fader_db)) > 1e-12
                and abs(float(fader_db) - float(gain_db)) > 1e-12
            ):
                raise ValueError(
                    "add_bus() received both 'fader_db' and deprecated 'gain_db' with different values."
                )
            fader_db = float(gain_db)
        bus = Bus(
            name=name,
            fx=fx,
            trim_db=trim_db,
            fader_db=fader_db,
            pan=pan,
            width=width,
            phase_invert=phase_invert,
            sends=_snapshot_sends(sends),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            output_bus=output_bus,
            modulations=list(modulations or []),
            is_aux=False,
            mute=mute,
            solo=solo,
        )
        self.buses[name] = bus
        if existed:
            self._prune_invalid_modulations()
        return bus

    def add_aux(
        self,
        name: str,
        *,
        fx: FXChain | None = None,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        width: float = 1.0,
        phase_invert: bool = False,
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        output_bus: str | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        solo: bool = False,
        overwrite: bool = False,
    ) -> Bus:
        """Create a shared Send/Return Aux Bus (e.g., Concert Hall Reverb, Ping-Pong Delay).

        Raises ``ValueError`` if ``name`` already exists unless ``overwrite=True``.
        """
        existed = name in self.buses
        if existed and not overwrite:
            raise ValueError(
                f"Bus '{name}' already exists; pass overwrite=True or use replace_bus()"
            )
        if gain_db is not None:
            warnings.warn(
                "Session.add_aux() argument 'gain_db' is deprecated and applies post-FX "
                "(output fader). Use 'fader_db' for post-FX level or 'trim_db' for pre-FX input trim.",
                DeprecationWarning,
                stacklevel=2,
            )
            if (
                abs(float(fader_db)) > 1e-12
                and abs(float(fader_db) - float(gain_db)) > 1e-12
            ):
                raise ValueError(
                    "add_aux() received both 'fader_db' and deprecated 'gain_db' with different values."
                )
            fader_db = float(gain_db)
        aux = Bus(
            name=name,
            fx=fx,
            trim_db=trim_db,
            fader_db=fader_db,
            pan=pan,
            width=width,
            phase_invert=phase_invert,
            sends=_snapshot_sends(sends),
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            output_bus=output_bus,
            modulations=list(modulations or []),
            is_aux=True,
            mute=mute,
            solo=solo,
        )
        self.buses[name] = aux
        if existed:
            for track in self.tracks.values():
                if track.bus == name:
                    track.bus = "master"
            self._prune_invalid_modulations()
        return aux

    def replace_bus(
        self,
        name: str,
        *,
        fx: FXChain | None = None,
        trim_db: float = 0.0,
        fader_db: float = 0.0,
        gain_db: float | None = None,
        pan: float = 0.0,
        width: float = 1.0,
        sends: SendsSpec = None,
        volume_automation: AutomationLane | None = None,
        pan_automation: AutomationLane | None = None,
        width_automation: AutomationLane | None = None,
        output_bus: str | None = None,
        modulations: Sequence[ModulationRoute] | None = None,
        mute: bool = False,
        is_aux: bool | None = None,
    ) -> Bus:
        """Replace an existing Bus/Aux in place and prune stale modulation targets."""
        if name not in self.buses:
            raise KeyError(f"Unknown bus '{name}'")
        resolved_aux = self.buses[name].is_aux if is_aux is None else bool(is_aux)
        fn = self.add_aux if resolved_aux else self.add_bus
        return fn(
            name,
            fx=fx,
            trim_db=trim_db,
            fader_db=fader_db,
            gain_db=gain_db,
            pan=pan,
            width=width,
            sends=sends,
            volume_automation=volume_automation,
            pan_automation=pan_automation,
            width_automation=width_automation,
            output_bus=output_bus,
            modulations=modulations,
            mute=mute,
            overwrite=True,
        )

    def remove_bus(self, name: str) -> Bus:
        """Remove a Bus/Aux and cascade cleanup across tracks, buses, sends, modulations, automation clips, and sidechains."""
        if name not in self.buses:
            raise KeyError(f"Unknown bus '{name}'")
        drop_session = self._routes_matching(
            self.modulations, owner_kind="bus", owner=name, send_target=name
        )
        drop_per_track = {
            tname: self._routes_matching(
                t.modulations,
                owner_kind="bus",
                owner=name,
                send_target=name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
        }
        drop_per_bus = {
            bname: self._routes_matching(
                b.modulations,
                owner_kind="bus",
                owner=name,
                send_target=name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
            if bname != name
        }
        drop_auto_clips = self._automation_clips_matching(
            owner_kind="bus", owner=name, send_target=name
        )

        removed = self.buses.pop(name)
        for track in self.tracks.values():
            if track.bus == name:
                track.bus = "master"
            track.sends = _remove_send_target(track.sends, name)
        for other in self.buses.values():
            if other.output_bus == name:
                other.output_bus = None
            other.sends = _remove_send_target(other.sends, name)
        for vca in self.vca_groups.values():
            vca.members = [
                m for m in vca.members if m not in (name, f"bus:{name}")
            ]

        if drop_auto_clips:
            for tname, clip_ids in drop_auto_clips.items():
                if tname in self.playlist.clips_by_track:
                    self.playlist.clips_by_track[tname] = [
                        c
                        for c in self.playlist.clips_by_track[tname]
                        if id(c) not in clip_ids
                    ]

        if drop_session:
            self.modulations = [
                r for r in self.modulations if id(r) not in drop_session
            ]
        for tname, drop_ids in drop_per_track.items():
            if drop_ids:
                self.tracks[tname].modulations = [
                    r for r in self.tracks[tname].modulations if id(r) not in drop_ids
                ]
        for bname, drop_ids in drop_per_bus.items():
            if drop_ids:
                self.buses[bname].modulations = [
                    r for r in self.buses[bname].modulations if id(r) not in drop_ids
                ]
        if name not in self.tracks:
            self.sidechains = [
                sc
                for sc in self.sidechains
                if sc.target != name and sc.trigger != name
            ]
        return removed

    def rename_bus(self, old_name: str, new_name: str) -> Bus:
        """Rename a Bus/Aux and cascade across track.bus, sends, output_bus, modulations, automation clips, and sidechains."""
        if old_name not in self.buses:
            raise KeyError(f"Unknown bus '{old_name}'")
        new_name = str(new_name).strip()
        if not new_name:
            raise ValueError("Bus name cannot be empty")
        if new_name == old_name:
            return self.buses[old_name]
        if new_name in self.buses:
            raise ValueError(f"Bus '{new_name}' already exists")

        session_owner_hits = self._routes_matching(
            self.modulations, owner_kind="bus", owner=old_name
        )
        session_send_hits = self._routes_matching(
            self.modulations, send_target=old_name
        )
        track_owner_hits = {
            tname: self._routes_matching(
                t.modulations,
                owner_kind="bus",
                owner=old_name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
        }
        track_send_hits = {
            tname: self._routes_matching(
                t.modulations,
                send_target=old_name,
                default_owner_kind="track",
                default_owner=tname,
            )
            for tname, t in self.tracks.items()
        }
        bus_owner_hits = {
            bname: self._routes_matching(
                b.modulations,
                owner_kind="bus",
                owner=old_name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
        }
        bus_send_hits = {
            bname: self._routes_matching(
                b.modulations,
                send_target=old_name,
                default_owner_kind="bus",
                default_owner=bname,
            )
            for bname, b in self.buses.items()
        }
        clip_owner_hits = self._automation_clips_matching(
            owner_kind="bus", owner=old_name
        )
        clip_send_hits = self._automation_clips_matching(send_target=old_name)

        bus = self.buses[old_name]
        rebuilt: dict[str, Bus] = {}
        for k, v in self.buses.items():
            rebuilt[new_name if k == old_name else k] = v
        self.buses = rebuilt
        bus.name = new_name

        for track in self.tracks.values():
            if track.bus == old_name:
                track.bus = new_name
            track.sends = _rename_send_target(track.sends, old_name, new_name)
        for other in self.buses.values():
            if other.output_bus == old_name:
                other.output_bus = new_name
            other.sends = _rename_send_target(other.sends, old_name, new_name)
        for vca in self.vca_groups.values():
            vca.members = [
                (
                    new_name
                    if m == old_name
                    else (f"bus:{new_name}" if m == f"bus:{old_name}" else m)
                )
                for m in vca.members
            ]

        def _rewrite_bus_routes(
            routes: list[ModulationRoute], owner_hits: set[int], send_hits: set[int]
        ) -> None:
            for r in routes:
                if id(r) in owner_hits:
                    r.target = self._rewrite_owner_target(
                        r.target, old_name, new_name, owner_kind="bus"
                    )
                if id(r) in send_hits:
                    r.target = self._rewrite_send_target(r.target, old_name, new_name)

        _rewrite_bus_routes(self.modulations, session_owner_hits, session_send_hits)
        for tname in self.tracks:
            _rewrite_bus_routes(
                self.tracks[tname].modulations,
                track_owner_hits[tname],
                track_send_hits[tname],
            )
        for bname in list(bus_owner_hits):
            eff_name = new_name if bname == old_name else bname
            _rewrite_bus_routes(
                self.buses[eff_name].modulations,
                bus_owner_hits[bname],
                bus_send_hits[bname],
            )
        for tname, clips in self.playlist.clips_by_track.items():
            owner_ids = clip_owner_hits.get(tname, set())
            send_ids = clip_send_hits.get(tname, set())
            if not owner_ids and not send_ids:
                continue
            for c in clips:
                if isinstance(c, AutomationClip):
                    if id(c) in owner_ids:
                        c.target = self._rewrite_owner_target(
                            c.target, old_name, new_name, owner_kind="bus"
                        )
                    if id(c) in send_ids:
                        c.target = self._rewrite_send_target(
                            c.target, old_name, new_name
                        )
        if old_name not in self.tracks:
            for sc in self.sidechains:
                if sc.target == old_name:
                    sc.target = new_name
                if sc.trigger == old_name:
                    sc.trigger = new_name
        return bus

    def add_modulator(self, name: str, modulator: Any) -> Any:
        """Register a named modulator on the Session for nested modulation routing."""
        self.modulators[str(name)] = modulator
        return modulator

    def _ensure_modulator_name(self, modulator: Any) -> str:
        for existing_name, existing_mod in self.modulators.items():
            if existing_mod is modulator:
                return existing_name
        base = getattr(modulator, "name", None) or type(modulator).__name__.lower()
        cand = str(base)
        suffix = 1
        while cand in self.modulators:
            cand = f"{base}_{suffix}"
            suffix += 1
        self.modulators[cand] = modulator
        return cand

    def add_modulation(
        self,
        target: str | Any | None = None,
        param_or_source: Any = None,
        source_arg: Any = None,
        *,
        param: str | None = None,
        source: Any = None,
        track: str | None = None,
        bus: str | None = None,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] | None = None,
        enabled: bool = True,
        min_value: float | None = None,
        max_value: float | None = None,
        trigger: Any = None,
        trigger_tap: Literal["pre_fx", "post_fx", "bus"] | None = None,
    ) -> ModulationRoute:
        """Attach an AutomationLane/Modulator to any Track, Bus, Send, Modulator, or FX stage parameter.

        Supported forms::

            session.add_modulation("bass.pan", LFO("sine", rate_hz=0.5), depth=0.4)
            session.add_modulation("bass", "fx:0.feedback", lfo, depth=0.3)
            session.add_modulation("bass", "send:hall", source=lane)
            session.add_modulation(track="bass", param="send:hall", source=lane)
            session.add_modulation(lfo, "depth", macro, mode="replace")
        """
        owner_kind: str | None = None
        owner_name: str | None = None
        if track is not None and bus is not None:
            raise TypeError(
                "add_modulation() accepts at most one of 'track=' or 'bus=', not both"
            )
        if track is not None:
            owner_kind, owner_name = "track", str(track)
        elif bus is not None:
            owner_kind, owner_name = "bus", str(bus)

        # Object-targeted nested modulation form: (target_modulator, param_str, source)
        if (
            target is not None
            and not isinstance(target, str)
            and hasattr(target, "evaluate")
            and (source_arg is not None or source is not None)
        ):
            mod_name = self._ensure_modulator_name(target)
            if isinstance(param_or_source, str):
                if param is not None:
                    raise TypeError(
                        "add_modulation() received multiple values for 'param'"
                    )
                param = param_or_source
                param_or_source = None
                if source_arg is not None:
                    if source is not None:
                        raise TypeError(
                            "add_modulation() received multiple values for 'source'"
                        )
                    source = source_arg
                    source_arg = None
            if param is None:
                raise ValueError(
                    "add_modulation() targeting a modulator object requires param="
                )
            target = f"mod:{mod_name}.{param}"
            param = None
        elif target is not None and not isinstance(target, str):
            raise TypeError(
                f"add_modulation() expected 'target' to be a str, got {type(target).__name__}. "
                "Use add_modulation(target, source) or add_modulation(target, param, source)."
            )

        if param_or_source is not None:
            if isinstance(param_or_source, str):
                if param is not None:
                    raise TypeError(
                        "add_modulation() received multiple values for 'param' "
                        "(both positional and keyword 'param=')"
                    )
                param = param_or_source
                if source_arg is not None:
                    if source is not None:
                        raise TypeError(
                            "add_modulation() received multiple values for 'source' "
                            "(both positional and keyword 'source=')"
                        )
                    source = source_arg
            else:
                if source_arg is not None:
                    raise TypeError(
                        "add_modulation() expected a parameter name (str) as the second argument "
                        "when three positional arguments are given; use add_modulation(target, param, source)"
                    )
                if source is not None:
                    raise TypeError(
                        "add_modulation() received multiple values for 'source' "
                        "(both positional and keyword 'source=')"
                    )
                source = param_or_source
        elif source_arg is not None:
            if source is not None:
                raise TypeError(
                    "add_modulation() received multiple values for 'source' "
                    "(both positional and keyword 'source=')"
                )
            source = source_arg

        if source is None:
            raise ValueError(
                "add_modulation() requires a source (Modulator or AutomationLane)"
            )
        if isinstance(source, str):
            raise TypeError(
                "add_modulation() expected a Modulator or AutomationLane for 'source', got str"
            )
        if mode is not None and mode not in ("add", "replace", "multiply"):
            raise ValueError(
                f"Unknown modulation mode '{mode}'. Valid: add, replace, multiply"
            )
        if trigger_tap is not None and trigger_tap not in ("pre_fx", "post_fx", "bus"):
            raise ValueError(
                f"Unknown trigger_tap '{trigger_tap}'. Valid: pre_fx, post_fx, bus"
            )

        owner_prefix = (
            f"bus:{owner_name}"
            if owner_kind == "bus" and owner_name is not None
            else owner_name
        )
        if target is None:
            if owner_prefix is not None:
                target = f"{owner_prefix}.{param or 'gain_db'}"
            elif param is not None:
                raise ValueError(
                    "add_modulation() needs a target/owner when param is given"
                )
            else:
                raise ValueError("add_modulation() requires target")
        else:
            target = str(target)
            if owner_kind is not None and owner_prefix is not None:
                # With explicit track=/bus=, attach either a relative param or
                # an already-qualified target belonging to another owner.
                low = target.lower()
                prefixed = low.startswith(("track:", "bus:", "aux:", "mod:", "modulator:"))
                named = any(
                    target.startswith((nm + ".", nm + ":"))
                    for nm in (*self.tracks.keys(), *self.buses.keys())
                )
                if param is not None:
                    target = f"{owner_prefix}.{param}"
                elif not prefixed and not named:
                    target = f"{owner_prefix}.{target}"
            elif param is not None:
                target = f"{target}.{param}"

        # Validate the universal target immediately for clear early feedback.
        self._resolve_target(target)
        route = ModulationRoute(
            target=target,
            source=source,
            depth=float(depth),
            base=None if base is None else float(base),
            mode=mode,
            enabled=bool(enabled),
            min_value=min_value,
            max_value=max_value,
            trigger=trigger,
            trigger_tap=trigger_tap,
        )
        self.modulations.append(route)
        return route

    def modulate(
        self,
        target: str | None = None,
        param_or_source: Any = None,
        source_arg: Any = None,
        *,
        param: str | None = None,
        source: Any = None,
        track: str | None = None,
        bus: str | None = None,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] | None = None,
        enabled: bool = True,
        min_value: float | None = None,
        max_value: float | None = None,
        trigger: Any = None,
    ) -> ModulationRoute:
        """Deprecated alias for :meth:`add_modulation`."""
        warnings.warn(
            "Session.modulate() is deprecated; use Session.add_modulation() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.add_modulation(
            target,
            param_or_source,
            source_arg,
            param=param,
            source=source,
            track=track,
            bus=bus,
            depth=depth,
            base=base,
            mode=mode,
            enabled=enabled,
            min_value=min_value,
            max_value=max_value,
            trigger=trigger,
        )

    def add_macro(
        self,
        macro: Any,
        *,
        enabled: bool = True,
        track: str | None = None,
        bus: str | None = None,
    ) -> list[ModulationRoute]:
        """Attach every enabled route of a :class:`MacroKnob` as a session modulation."""
        routes = getattr(macro, "routes", None)
        if routes is None:
            raise TypeError(
                f"add_macro() expects a MacroKnob-like object with routes, got {type(macro).__name__}"
            )
        added: list[ModulationRoute] = []
        for macro_route in routes:
            if not getattr(macro_route, "enabled", True):
                continue
            target = str(macro_route.target)
            if track is not None or bus is not None:
                owner = str(track if track is not None else bus)
                owner_prefix = "track" if track is not None else "bus"
                low = target.lower()
                prefixed = low.startswith(("track:", "bus:", "aux:"))
                named = any(
                    target.startswith((nm + ".", nm + ":"))
                    for nm in (*self.tracks.keys(), *self.buses.keys())
                )
                if not prefixed and not named:
                    target = f"{owner_prefix}:{owner}.{target}"
            added.append(
                self.add_modulation(
                    target=target,
                    source=macro,
                    depth=1.0,
                    mode="replace",
                    enabled=enabled,
                )
            )
        return added

    def add_automation(
        self,
        target: str | None = None,
        param_or_lane: str | AutomationLane | None = None,
        lane_arg: AutomationLane | None = None,
        *,
        param: str | None = None,
        lane: AutomationLane | None = None,
        source: AutomationLane | None = None,
        track: str | None = None,
        bus: str | None = None,
        depth: float = 1.0,
        base: float | None = None,
        mode: Literal["add", "replace", "multiply"] | None = None,
        enabled: bool = True,
        min_value: float | None = None,
        max_value: float | None = None,
        trigger: Any = None,
    ) -> ModulationRoute:
        """Attach an :class:`AutomationLane` to any universal target."""
        if target is not None and not isinstance(target, str):
            raise TypeError(
                f"add_automation() expected 'target' to be a str, got {type(target).__name__}. "
                "Use add_automation(target, lane) or add_automation(target, param, lane)."
            )
        if lane is not None and source is not None:
            raise TypeError(
                "add_automation() received both 'lane=' and 'source='; pass only 'lane='"
            )
        kw_lane: Any = lane if lane is not None else source

        resolved_lane: Any = None
        if param_or_lane is not None:
            if isinstance(param_or_lane, str):
                if param is not None:
                    raise TypeError(
                        "add_automation() received multiple values for 'param' "
                        "(both positional and keyword 'param=')"
                    )
                param = param_or_lane
                if lane_arg is not None:
                    if kw_lane is not None:
                        raise TypeError(
                            "add_automation() received multiple values for 'lane' "
                            "(both positional and keyword)"
                        )
                    resolved_lane = lane_arg
                else:
                    resolved_lane = kw_lane
            else:
                if lane_arg is not None:
                    raise TypeError(
                        "add_automation() expected a parameter name (str) as the second argument "
                        "when three positional arguments are given; use add_automation(target, param, lane)"
                    )
                if kw_lane is not None:
                    raise TypeError(
                        "add_automation() received multiple values for 'lane' "
                        "(both positional and keyword)"
                    )
                resolved_lane = param_or_lane
        elif lane_arg is not None:
            if kw_lane is not None:
                raise TypeError(
                    "add_automation() received multiple values for 'lane' "
                    "(both positional and keyword)"
                )
            resolved_lane = lane_arg
        else:
            resolved_lane = kw_lane

        if resolved_lane is None:
            raise ValueError("add_automation() requires an AutomationLane")
        if not isinstance(resolved_lane, AutomationLane):
            raise TypeError(
                f"add_automation() expects an AutomationLane, got {type(resolved_lane).__name__}. "
                "Use add_modulation() for modulators such as LFO or EnvelopeFollower."
            )

        return self.add_modulation(
            target=target,
            param=param,
            source=resolved_lane,
            track=track,
            bus=bus,
            depth=depth,
            base=base,
            mode=mode,
            enabled=enabled,
            min_value=min_value,
            max_value=max_value,
            trigger=trigger,
        )

    def add_sidechain(
        self,
        *,
        target: str,
        trigger: str,
        threshold_db: float = -24.0,
        ratio: float = 6.0,
        attack_ms: float = 5.0,
        release_ms: float = 120.0,
        mode: Literal["fullband", "multiband", "dynamic_eq"] = "fullband",
        trigger_tap: Literal["pre_fx", "post_fx", "bus"] | None = None,
        low_hz: float | None = None,
        high_hz: float | None = None,
        max_depth_db: float = 9.0,
        key_hp_hz: float | None = None,
        key_lp_hz: float | None = None,
        freq_hz: float = 3200.0,
        q: float = 1.4,
        max_cut_db: float = 5.0,
    ) -> SidechainRoute:
        route = SidechainRoute(
            target=target,
            trigger=trigger,
            threshold_db=threshold_db,
            ratio=ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
            mode=mode,
            trigger_tap=trigger_tap,
            low_hz=low_hz,
            high_hz=high_hz,
            max_depth_db=max_depth_db,
            key_hp_hz=key_hp_hz,
            key_lp_hz=key_lp_hz,
            freq_hz=freq_hz,
            q=q,
            max_cut_db=max_cut_db,
        )
        self.sidechains.append(route)
        return route

    def remove_modulation(
        self, modulation: ModulationRoute | int | str
    ) -> ModulationRoute | list[ModulationRoute]:
        """Remove a modulation by ModulationRoute object, integer index, or target string."""
        if isinstance(modulation, ModulationRoute):
            for i, r in enumerate(self.modulations):
                if r is modulation:
                    return self.modulations.pop(i)
            for track in self.tracks.values():
                for i, r in enumerate(track.modulations):
                    if r is modulation:
                        return track.modulations.pop(i)
            for bus in self.buses.values():
                for i, r in enumerate(bus.modulations):
                    if r is modulation:
                        return bus.modulations.pop(i)
            raise ValueError("ModulationRoute not found in Session")
        if isinstance(modulation, int) and not isinstance(modulation, bool):
            return self.modulations.pop(modulation)
        if isinstance(modulation, str):
            target_str = modulation.strip()
            try:
                resolved_target = self._resolve_target(target_str)
            except ValueError:
                resolved_target = None

            def _filter_routes(
                routes: list[ModulationRoute],
                ctx_kind: str | None = None,
                ctx_owner: str | None = None,
            ) -> tuple[list[ModulationRoute], list[ModulationRoute]]:
                rem: list[ModulationRoute] = []
                keep: list[ModulationRoute] = []
                for r in routes:
                    matched = r.target.strip() == target_str
                    if not matched and resolved_target is not None:
                        try:
                            matched = (
                                self._resolve_target(
                                    r.target,
                                    default_owner_kind=ctx_kind,
                                    default_owner=ctx_owner,
                                )
                                == resolved_target
                            )
                        except ValueError:
                            matched = False
                    if matched:
                        rem.append(r)
                    else:
                        keep.append(r)
                return rem, keep

            removed: list[ModulationRoute] = []
            rem_s, keep_s = _filter_routes(self.modulations)
            removed.extend(rem_s)
            self.modulations = keep_s
            for tname, track in self.tracks.items():
                rem_t, keep_t = _filter_routes(
                    track.modulations, ctx_kind="track", ctx_owner=tname
                )
                if rem_t:
                    removed.extend(rem_t)
                    track.modulations = keep_t
            for bname, bus in self.buses.items():
                rem_b, keep_b = _filter_routes(
                    bus.modulations, ctx_kind="bus", ctx_owner=bname
                )
                if rem_b:
                    removed.extend(rem_b)
                    bus.modulations = keep_b
            if not removed:
                raise KeyError(f"No modulation found for target '{modulation}'")
            return removed
        raise TypeError(
            f"remove_modulation() expected ModulationRoute, int, or str; got {type(modulation).__name__}"
        )

    def remove_sidechain(
        self,
        sidechain: SidechainRoute | int | None = None,
        *,
        target: str | None = None,
        trigger: str | None = None,
    ) -> SidechainRoute | list[SidechainRoute]:
        """Remove a sidechain by SidechainRoute object, index, or target/trigger filter."""
        if sidechain is not None:
            if isinstance(sidechain, SidechainRoute):
                for i, sc in enumerate(self.sidechains):
                    if sc is sidechain:
                        return self.sidechains.pop(i)
                for i, sc in enumerate(self.sidechains):
                    if sc == sidechain:
                        return self.sidechains.pop(i)
                raise ValueError("SidechainRoute not found in Session")
            if isinstance(sidechain, int) and not isinstance(sidechain, bool):
                return self.sidechains.pop(sidechain)
            raise TypeError(
                f"remove_sidechain() expected SidechainRoute or int; got {type(sidechain).__name__}"
            )
        if target is None and trigger is None:
            raise ValueError(
                "remove_sidechain() requires a SidechainRoute, index, or target=/trigger= filter"
            )
        removed: list[SidechainRoute] = []
        kept: list[SidechainRoute] = []
        for sc in self.sidechains:
            if (target is None or sc.target == target) and (
                trigger is None or sc.trigger == trigger
            ):
                removed.append(sc)
            else:
                kept.append(sc)
        if not removed:
            raise KeyError(
                f"No sidechain found matching target={target!r}, trigger={trigger!r}"
            )
        self.sidechains = kept
        return removed

    def _routes_matching(
        self,
        routes: Sequence[ModulationRoute],
        *,
        owner_kind: str | None = None,
        owner: str | None = None,
        send_target: str | None = None,
        trigger_name: str | None = None,
        default_owner_kind: str | None = None,
        default_owner: str | None = None,
    ) -> set[int]:
        """Return object ids of routes matching the given owner, send destination, or trigger."""
        matched: set[int] = set()
        for r in routes:
            if (
                trigger_name is not None
                and isinstance(r.trigger, str)
                and r.trigger == trigger_name
            ):
                matched.add(id(r))
                continue
            try:
                okind, own, cat, extra = self._resolve_target(
                    r.target,
                    default_owner_kind=default_owner_kind,
                    default_owner=default_owner,
                )
            except ValueError:
                continue
            if (
                owner_kind is not None
                and owner is not None
                and okind == owner_kind
                and own == owner
            ):
                matched.add(id(r))
                continue
            if send_target is not None and cat == "send" and str(extra) == send_target:
                matched.add(id(r))
        return matched

    def _automation_clips_matching(
        self,
        *,
        owner_kind: str | None = None,
        owner: str | None = None,
        send_target: str | None = None,
    ) -> dict[str, set[int]]:
        """Return `{track_name: {id(clip), ...}}` for AutomationClips resolving to owner/send."""
        matched: dict[str, set[int]] = {}
        for tname, clips in self.playlist.clips_by_track.items():
            for c in clips:
                if not isinstance(c, AutomationClip):
                    continue
                target_raw = c.target.strip()
                if not target_raw:
                    continue
                try:
                    okind, own, cat, extra = self._resolve_target(
                        target_raw,
                        default_owner_kind="track",
                        default_owner=tname,
                    )
                except ValueError:
                    continue
                hit = False
                if (
                    owner_kind is not None
                    and owner is not None
                    and okind == owner_kind
                    and own == owner
                ):
                    hit = True
                if (
                    send_target is not None
                    and cat == "send"
                    and str(extra) == send_target
                ):
                    hit = True
                if hit:
                    matched.setdefault(tname, set()).add(id(c))
        return matched

    def _prune_invalid_modulations(self) -> None:
        """Drop any modulation routes whose targets no longer resolve."""

        def _is_valid(
            route: ModulationRoute,
            ctx_kind: str | None = None,
            ctx_owner: str | None = None,
        ) -> bool:
            try:
                self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                )
                return True
            except ValueError:
                return False

        self.modulations = [r for r in self.modulations if _is_valid(r)]
        for track in self.tracks.values():
            track.modulations = [
                r for r in track.modulations if _is_valid(r, "track", track.name)
            ]
        for bus in self.buses.values():
            bus.modulations = [
                r for r in bus.modulations if _is_valid(r, "bus", bus.name)
            ]

    @staticmethod
    def _rewrite_owner_target(
        raw_target: str, old_name: str, new_name: str, *, owner_kind: str
    ) -> str:
        raw = str(raw_target).strip()
        prefix = ""
        body = raw
        m = re.match(r"^(track|bus|aux):", raw, flags=re.IGNORECASE)
        if m:
            tag = m.group(1).lower()
            tag_kind = "bus" if tag in ("bus", "aux") else "track"
            if tag_kind != owner_kind:
                return raw_target
            prefix = raw[: m.end()]
            body = raw[m.end() :]
        if body == old_name:
            return f"{prefix}{new_name}"
        if body.startswith((old_name + ".", old_name + ":")):
            return f"{prefix}{new_name}{body[len(old_name) :]}"
        return raw_target

    @staticmethod
    def _rewrite_send_target(raw_target: str, old_name: str, new_name: str) -> str:
        pattern = re.compile(
            r"((?:^|[.:])(?:send|sends)[.:])" + re.escape(old_name) + r"$",
            flags=re.IGNORECASE,
        )
        return pattern.sub(lambda m: f"{m.group(1)}{new_name}", str(raw_target).strip())

    # ------------------------------------------------------------------ Universal routing helpers
    _PARAM_GAIN: ClassVar[frozenset[str]] = frozenset({"gain_db", "gain"})
    _PARAM_TRIM: ClassVar[frozenset[str]] = frozenset({"trim_db", "trim"})
    _PARAM_FADER: ClassVar[frozenset[str]] = frozenset(
        {"fader_db", "fader", "volume", "volume_db", "level"}
    )
    _PARAM_PAN: ClassVar[frozenset[str]] = frozenset({"pan"})
    _PARAM_WIDTH: ClassVar[frozenset[str]] = frozenset({"width", "stereo_width"})

    def _stage_names(
        self,
        owner_kind: str,
        owner: str,
        *,
        post_master_fx: FXChain | None = None,
    ) -> list[str]:
        if owner_kind == "master":
            chain = self.master_fx
        elif owner_kind == "post_master":
            chain = post_master_fx if post_master_fx is not None else self.post_master_fx
        else:
            obj = (
                self.tracks.get(owner)
                if owner_kind == "track"
                else self.buses.get(owner)
            )
            chain = getattr(obj, "fx", None) if obj is not None else None
        if chain is None:
            return []
        names: list[str] = []
        for st in chain._stages:
            names.append(str(st.name))
            if st.method_name:
                names.append(str(st.method_name))
        return names

    @staticmethod
    def _synth_parameter_defaults(
        obj: Any, *, allow_compile: bool = True
    ) -> dict[str, float]:
        inst = getattr(obj, "instrument", None)
        if inst is None:
            return {}
        if not allow_compile:
            defaults: dict[str, float] = {}
            dsp_code = getattr(inst, "dsp_code", None)
            if isinstance(dsp_code, str) and dsp_code:
                for raw_name in re.findall(
                    r'\b(?:hslider|vslider|nentry|button|checkbox)\s*\(\s*"([^"]+)"',
                    dsp_code,
                ):
                    short = raw_name.split("[", 1)[0].strip()
                    if short:
                        defaults[short] = 0.0
            inst_params = getattr(inst, "params", None)
            if isinstance(inst_params, Mapping):
                for k, v in inst_params.items():
                    if isinstance(v, (int, float, np.integer, np.floating)):
                        defaults[str(k)] = float(v)
            if not defaults and not (isinstance(dsp_code, str) and dsp_code):
                spec_getter = getattr(inst, "parameter_specs", None)
                if callable(spec_getter):
                    try:
                        defaults = {
                            str(k): float(v.default) for k, v in spec_getter().items()
                        }
                    except Exception:  # noqa: BLE001 - custom instrument probe
                        defaults = {}
            return defaults
        getter = getattr(inst, "parameter_defaults", None)
        if callable(getter):
            try:
                defaults = {str(k): float(v) for k, v in getter().items()}
                if defaults:
                    return defaults
            except Exception:  # noqa: BLE001 - custom instrument probe
                defaults = {}
        spec_getter = getattr(inst, "parameter_specs", None)
        if callable(spec_getter):
            try:
                return {str(k): float(v.default) for k, v in spec_getter().items()}
            except Exception:  # noqa: BLE001 - custom instrument probe
                return {}
        return {}

    def _resolve_synth_parameter(
        self, owner: str, param: str, *, allow_compile: bool = True
    ) -> str | None:
        obj = self.tracks.get(owner)
        if obj is None:
            return None
        defaults = self._synth_parameter_defaults(obj, allow_compile=allow_compile)
        raw = str(param).strip()
        if raw in defaults:
            return raw
        low = raw.lower()
        for name in defaults:
            if name.lower() == low:
                return name
        if low == "cutoff" and "cutoff_hz" in defaults:
            return "cutoff_hz"
        if low == "cutoff_hz" and "cutoff" in defaults:
            return "cutoff"
        return None

    def _resolve_fx_target(
        self,
        owner_kind: str,
        owner: str,
        *,
        stage_spec: str | None,
        param: str | None,
        post_master_fx: FXChain | None = None,
    ) -> tuple[int, str]:
        if owner_kind == "master":
            chain = self.master_fx
            if chain is None:
                raise ValueError(
                    "Target owner 'master' has no master_fx FXChain to target"
                )
        elif owner_kind == "post_master":
            chain = post_master_fx if post_master_fx is not None else self.post_master_fx
            if chain is None:
                raise ValueError(
                    "Target owner 'post_master' has no post_master_fx FXChain to target"
                )
        else:
            obj = (
                self.tracks.get(owner)
                if owner_kind == "track"
                else self.buses.get(owner)
            )
            if obj is None or obj.fx is None:
                raise ValueError(f"Target owner '{owner}' has no FXChain to target")
            chain = obj.fx
        if param is None or not str(param).strip():
            raise ValueError(
                f"FX target on '{owner}' must include a parameter, e.g. 'fx:0.feedback'"
            )
        if stage_spec is None:
            for idx, st in enumerate(chain._stages):
                try:
                    canon = st.param_name(param)
                    st.get_param(canon)
                    return idx, canon
                except (KeyError, ValueError, TypeError):
                    continue
            raise ValueError(
                f"FXChain on '{owner}' has no stage exposing modulatable parameter '{param}'"
            )
        try:
            if str(stage_spec).lstrip("-").isdigit():
                stage_idx = chain._resolve_stage_index(int(stage_spec))
            else:
                stage_idx = chain._resolve_stage_index(str(stage_spec))
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(
                f"FX stage '{stage_spec}' not found on '{owner}'. "
                + ", ".join(f"{i}:{st.name}" for i, st in enumerate(chain._stages))
            ) from exc
        stage = chain._stages[stage_idx]
        canon = stage.param_name(str(param))
        try:
            stage.get_param(canon)
        except (KeyError, ValueError, TypeError) as exc:
            avail = ", ".join(stage.params) or "(none)"
            raise ValueError(
                f"FX stage {stage_idx}:{stage.name} on '{owner}' has no numeric parameter "
                f"'{param}'. Available: {avail}"
            ) from exc
        return stage_idx, canon

    def _resolve_target(
        self,
        raw_target: str,
        *,
        default_owner_kind: str | None = None,
        default_owner: str | None = None,
        allow_faust_compile: bool = True,
        post_master_fx: FXChain | None = None,
    ) -> tuple[str, str, str, Any]:
        """Resolve a universal target string to ``(owner_kind, owner, category, extra)``.

        ``category`` is one of ``gain_db``, ``pan``, ``width``, ``send`` or
        ``fx`` (with ``extra=(stage_index, param_name)``).
        """
        raw = str(raw_target).strip()
        if not raw:
            raise ValueError("Universal target cannot be empty")
        forced: str | None = None
        owner_kind: str | None = None
        owner: str | None = None
        rest = raw
        m = re.match(
            r"^(track|bus|aux|vca|post_master_fx|post_master|master|mod|modulator):",
            raw,
            flags=re.IGNORECASE,
        )
        if m:
            tag = m.group(1).lower()
            if tag == "master":
                owner_kind, owner, rest = "master", "master", raw[m.end() :]
            elif tag in ("post_master", "post_master_fx"):
                owner_kind, owner, rest = "post_master", "post_master", raw[m.end() :]
            elif tag == "vca":
                vca_tail = raw[m.end() :].strip()
                vca_name: str | None = None
                vca_rest = ""
                for cand in sorted(self.vca_groups, key=len, reverse=True):
                    if vca_tail == cand:
                        vca_name, vca_rest = cand, ""
                        break
                    if vca_tail.startswith((cand + ".", cand + ":")):
                        vca_name, vca_rest = cand, vca_tail[len(cand) + 1 :]
                        break
                if vca_name is None:
                    parts = re.split(r"[.:]", vca_tail, maxsplit=1)
                    vca_name = parts[0].strip()
                    vca_rest = parts[1].strip() if len(parts) > 1 else ""
                if vca_name not in self.vca_groups:
                    raise ValueError(
                        f"Unknown VCA group '{vca_name}' in target '{raw_target}'. "
                        "Register it with add_vca_group() first."
                    )
                vca_low = vca_rest.strip().lower()
                if (
                    vca_low == ""
                    or vca_low in self._PARAM_FADER
                    or vca_low in self._PARAM_GAIN
                ):
                    return "vca", vca_name, "fader_db", None
                raise ValueError(
                    f"Unsupported VCA target '{raw_target}': VCA groups support 'fader_db' "
                    f"(e.g. 'vca:{vca_name}.fader_db')"
                )
            elif tag in ("mod", "modulator"):
                mod_tail = raw[m.end() :]
                sep_idxs = [idx for idx, ch in enumerate(mod_tail) if ch in ".:"]
                if not sep_idxs:
                    raise ValueError(
                        f"Modulator target '{raw_target}' must include a parameter, e.g. 'mod:lfo1.depth'"
                    )
                idx = sep_idxs[0]
                mod_name = mod_tail[:idx].strip()
                mod_param = mod_tail[idx + 1 :].strip()
                if mod_name not in self.modulators:
                    raise ValueError(
                        f"Unknown modulator '{mod_name}' in target '{raw_target}'. "
                        "Register it with add_modulator() first."
                    )
                if not mod_param:
                    raise ValueError(
                        f"Modulator target '{raw_target}' is missing a parameter name"
                    )
                return "mod", mod_name, "param", mod_param
            else:
                forced = "bus" if tag == "aux" else tag
                raw = raw[m.end() :]
                rest = raw
        if owner is None:
            candidates: list[tuple[str, str]] = []
            if forced in (None, "track"):
                candidates.extend(("track", n) for n in self.tracks)
            if forced in (None, "bus"):
                candidates.extend(("bus", n) for n in self.buses)
            candidates.sort(key=lambda item: len(item[1]), reverse=True)
            for kind, nm in candidates:
                if raw == nm:
                    owner_kind, owner, rest = kind, nm, ""
                    break
                if raw.startswith((nm + ".", nm + ":")):
                    owner_kind, owner, rest = kind, nm, raw[len(nm) + 1 :]
                    break
            if owner is None and forced is None:
                m_pm = re.match(
                    r"^(post_master_fx|post_master)(\.|:|$)",
                    raw,
                    flags=re.IGNORECASE,
                )
                if m_pm:
                    owner_kind, owner = "post_master", "post_master"
                    rest = raw[m_pm.end() :]
                else:
                    m_m = re.match(r"^master(\.|:|$)", raw, flags=re.IGNORECASE)
                    if m_m:
                        owner_kind, owner = "master", "master"
                        rest = raw[m_m.end() :]
        if owner is None:
            first = re.split(r"[.:]", raw, maxsplit=1)[0].lower()
            param_tokens = {
                "fx",
                "send",
                "sends",
                "send_pan",
                "gain_db",
                "gain",
                "trim_db",
                "trim",
                "fader_db",
                "fader",
                "volume",
                "volume_db",
                "level",
                "pan",
                "width",
                "stereo_width",
            }
            default_stage_names = (
                set(
                    self._stage_names(
                        default_owner_kind or "track",
                        default_owner,
                        post_master_fx=post_master_fx,
                    )
                )
                if default_owner is not None
                else set()
            )
            if default_owner is not None and (
                first in param_tokens or first in default_stage_names or "." not in raw
            ):
                owner_kind, owner, rest = default_owner_kind, default_owner, raw
            else:
                parts = re.split(r"[.:]", raw, maxsplit=1)
                owner = parts[0]
                rest = parts[1] if len(parts) > 1 else ""
                if forced is not None:
                    owner_kind = forced
                elif owner in self.tracks:
                    owner_kind = "track"
                elif owner in self.buses:
                    owner_kind = "bus"
                else:
                    raise ValueError(
                        f"Unknown target '{raw_target}': no Track or Bus named '{owner}'"
                    )
        assert owner_kind is not None and owner is not None
        if owner_kind == "track" and owner not in self.tracks:
            raise ValueError(f"Unknown Track '{owner}' in target '{raw_target}'")
        if owner_kind == "bus" and owner not in self.buses:
            raise ValueError(f"Unknown Bus '{owner}' in target '{raw_target}'")

        r = rest.strip()
        if owner_kind == "master":
            m_post = re.match(
                r"^(post_master_fx|post_master|post_fx|post)[.:]",
                r,
                flags=re.IGNORECASE,
            )
            if m_post:
                owner_kind, owner = "post_master", "post_master"
                r = r[m_post.end() :].strip()
        low = r.lower()
        if owner_kind == "master":
            if low == "" or low in self._PARAM_GAIN:
                return owner_kind, owner, "gain_db", None
            if low in self._PARAM_WIDTH:
                return owner_kind, owner, "width", None
            if (
                low in self._PARAM_FADER
                or low in self._PARAM_PAN
                or low.startswith(
                    (
                        "send:",
                        "send.",
                        "sends:",
                        "synth:",
                        "synth.",
                        "inst:",
                        "inst.",
                        "instrument:",
                        "instrument.",
                    )
                )
            ):
                raise ValueError(
                    f"Master target '{raw_target}' supports master gain_db, width, "
                    "master_fx, or post_master_fx stage parameters, e.g. 'master.gain_db', "
                    "'master.width', 'master.fx:0.gain_db', or 'post_master.fx:0.cutoff_hz'"
                )
        elif owner_kind == "post_master":
            if (
                low == ""
                or low in self._PARAM_GAIN
                or low in self._PARAM_TRIM
                or low in self._PARAM_FADER
                or low in self._PARAM_PAN
                or low in self._PARAM_WIDTH
                or low.startswith(
                    (
                        "send:",
                        "send.",
                        "sends:",
                        "synth:",
                        "synth.",
                        "inst:",
                        "inst.",
                        "instrument:",
                        "instrument.",
                    )
                )
            ):
                raise ValueError(
                    f"Post-master target '{raw_target}' requires a post_master_fx stage "
                    "parameter, e.g. 'post_master.fx:0.cutoff_hz'"
                )
        elif low == "" or low in self._PARAM_GAIN:
            return owner_kind, owner, "gain_db", None
        if low in self._PARAM_TRIM:
            return owner_kind, owner, "trim_db", None
        if low in self._PARAM_FADER:
            return owner_kind, owner, "fader_db", None
        if low in self._PARAM_PAN:
            return owner_kind, owner, "pan", None
        if low in self._PARAM_WIDTH:
            return owner_kind, owner, "width", None
        if low.startswith(("send_pan:", "send_pan.")):
            sep_pos = min(idx for idx, ch in enumerate(r) if ch in ".:")
            send_target = r[sep_pos + 1 :].strip()
            if not send_target:
                raise ValueError(
                    f"Send pan target '{raw_target}' is missing the destination bus name"
                )
            return owner_kind, owner, "send_pan", send_target
        if low.startswith(("send:", "send.", "sends:")):
            sep_pos = min(idx for idx, ch in enumerate(r) if ch in ".:")
            send_target = r[sep_pos + 1 :].strip()
            if not send_target:
                raise ValueError(
                    f"Send target '{raw_target}' is missing the destination bus name"
                )
            return owner_kind, owner, "send", send_target

        # Faust Synth hslider parameter target, e.g. "synth:cutoff" / "synth.cutoff".
        if low.startswith(
            ("synth:", "synth.", "inst:", "inst.", "instrument:", "instrument.")
        ):
            sep_pos = min(idx for idx, ch in enumerate(r) if ch in ".:")
            synth_param = r[sep_pos + 1 :].strip()
            if owner_kind != "track" or self.tracks[owner].instrument is None:
                raise ValueError(
                    f"Synth parameter target '{raw_target}' requires a Track with an instrument"
                )
            defaults = self._synth_parameter_defaults(
                self.tracks[owner], allow_compile=allow_faust_compile
            )
            if defaults:
                resolved = self._resolve_synth_parameter(
                    owner, synth_param, allow_compile=allow_faust_compile
                )
                if resolved is None:
                    raise ValueError(
                        f"Synth on track '{owner}' has no Faust hslider parameter '{synth_param}'. "
                        f"Available: {', '.join(sorted(defaults))}"
                    )
                return owner_kind, owner, "synth", resolved
            if not synth_param:
                raise ValueError(
                    f"Synth target '{raw_target}' is missing a parameter name"
                )
            return owner_kind, owner, "synth", synth_param

        # FX stage parameter target.
        chain_names = set(
            self._stage_names(owner_kind, owner, post_master_fx=post_master_fx)
        )
        stage_spec: str | None = None
        param: str | None = None
        if low.startswith("fx"):
            tail = r[2:]
            if tail and tail[0] in ".:":
                tail = tail[1:]
            if not tail:
                raise ValueError(
                    f"FX target '{raw_target}' must include a parameter, e.g. 'fx:0.feedback'"
                )
            sep_idxs = [idx for idx, ch in enumerate(tail) if ch in ".:"]
            if sep_idxs:
                idx = sep_idxs[0]
                stage_spec = tail[:idx]
                param = tail[idx + 1 :]
            else:
                stage_spec = None
                param = tail
        else:
            sep_idxs = [idx for idx, ch in enumerate(r) if ch in ".:"]
            if sep_idxs:
                idx = sep_idxs[0]
                left = r[:idx]
                right = r[idx + 1 :]
                if left.lstrip("-").isdigit() or left in chain_names:
                    stage_spec, param = left, right
                else:
                    stage_spec, param = None, r
            else:
                stage_spec, param = None, r
        try:
            stage_idx, canon = self._resolve_fx_target(
                owner_kind,
                owner,
                stage_spec=stage_spec,
                param=param,
                post_master_fx=post_master_fx,
            )
        except ValueError as exc:
            # Unprefixed ``bass.cutoff`` may target a Faust Synth hslider when
            # the owner is an instrument track without a matching FX stage.
            if owner_kind == "track" and not low.startswith("fx"):
                resolved = self._resolve_synth_parameter(
                    owner, r, allow_compile=allow_faust_compile
                )
                if resolved is not None:
                    return owner_kind, owner, "synth", resolved
            raise ValueError(
                f"Unsupported target '{raw_target}' on {owner_kind} '{owner}': {exc}"
            ) from exc
        return owner_kind, owner, "fx", (stage_idx, canon)

    def _target_base(
        self,
        owner_kind: str,
        owner: str,
        category: str,
        extra: Any,
        *,
        post_master_fx: FXChain | None = None,
    ) -> float:
        if owner_kind == "mod":
            mod = self.modulators.get(owner)
            if mod is None:
                raise ValueError(f"Unknown modulator '{owner}'")
            return _modulator_base_param(mod, str(extra))
        if owner_kind == "vca":
            vca = self.vca_groups.get(owner)
            if vca is None:
                raise ValueError(f"Unknown VCA group '{owner}'")
            return float(vca.fader_db)
        if owner_kind == "master":
            if category == "gain_db":
                return float(self.master_gain_db)
            if category == "width":
                return float(self.master_width)
            if category != "fx" or self.master_fx is None:
                raise ValueError(
                    "Master target requires master gain_db/width or master_fx stage parameter"
                )
            stage_idx, param = extra
            return float(self.master_fx.get_stage(int(stage_idx)).get_param(str(param)))
        if owner_kind == "post_master":
            post_chain = (
                post_master_fx if post_master_fx is not None else self.post_master_fx
            )
            if category != "fx" or post_chain is None:
                raise ValueError(
                    "Post-master target requires post_master_fx and an FX stage parameter"
                )
            stage_idx, param = extra
            return float(post_chain.get_stage(int(stage_idx)).get_param(str(param)))
        obj = self.tracks.get(owner) if owner_kind == "track" else self.buses.get(owner)
        if obj is None:
            raise ValueError(f"Unknown {owner_kind} '{owner}'")
        if category in ("gain_db", "trim_db", "fader_db", "pan", "width"):
            return float(getattr(obj, category))
        if category == "send":
            sends = _normalize_sends(obj.sends)
            route = sends.get(str(extra))
            if route is None:
                # case-insensitive fallback
                for key, candidate in sends.items():
                    if key.lower() == str(extra).lower():
                        route = candidate
                        break
            return float(route.gain_db) if route is not None else 0.0
        if category == "send_pan":
            sends = _normalize_sends(obj.sends)
            route = sends.get(str(extra))
            if route is None:
                for key, candidate in sends.items():
                    if key.lower() == str(extra).lower():
                        route = candidate
                        break
            return float(route.pan) if (route is not None and route.pan is not None) else 0.0
        if category == "fx":
            stage_idx, param = extra
            assert obj.fx is not None
            return float(obj.fx.get_stage(int(stage_idx)).get_param(str(param)))
        if category == "synth":
            param = str(extra)
            defaults = self._synth_parameter_defaults(obj)
            inst_params = getattr(getattr(obj, "instrument", None), "params", None)
            if isinstance(inst_params, Mapping) and param in inst_params:
                return float(inst_params[param])
            return float(defaults.get(param, 0.0))
        raise ValueError(f"Unknown target category '{category}'")

    @staticmethod
    def _legacy_clip_category(track_name: str, raw_target: str) -> str | None:
        """Classify legacy bare volume/pan AutomationClip targets for ``track_name``.

        Only track-local legacy targets are treated as sample-rate volume/pan
        lanes. Qualified targets (``bus:...``, ``fx:...``, ``send:...``, other
        owners, ``gain_db``/``width``) flow through the universal routing path.
        """
        target = str(raw_target).strip()
        low = target.lower()
        tname = str(track_name).lower()
        if low in ("volume", "gain", "volume_db"):
            return "volume"
        if low == "pan":
            return "pan"
        if low in (
            tname,
            f"{tname}.volume",
            f"{tname}.gain",
            f"{tname}.volume_db",
            f"{tname}.pan",
        ):
            return "volume" if low != f"{tname}.pan" else "pan"
        if low in (
            f"track:{tname}.volume",
            f"track:{tname}.gain",
            f"track:{tname}.volume_db",
        ):
            return "volume"
        if low == f"track:{tname}.pan":
            return "pan"
        if not low.startswith(
            (
                "track:",
                "bus:",
                "aux:",
                "master:",
                "post_master:",
                "post_master_fx:",
                "fx:",
                "send:",
                "sends:",
            )
        ):
            if low.endswith("_volume"):
                return "volume"
            if low.endswith("_pan"):
                return "pan"
        return None

    def _track_note_gate(
        self, track_name: str, tl: Timeline, total: int
    ) -> np.ndarray | None:
        """Build a sample-rate note gate array from live PatternClips on ``track_name``."""
        track = self.tracks.get(track_name)
        if track is None or total <= 0:
            return None
        total_beats = float(self.bars) * float(tl.beats_per_bar)
        sections = self.playlist.sections
        pattern_clips = [
            c
            for c in self._merged_clips(track)
            if isinstance(c, PatternClip)
            and not c.mute
            and float(c.start_beat) < total_beats
            and sections.has_unmuted_overlap(
                float(c.start_beat), min(float(c.end_beat), total_beats)
            )
        ]
        if not pattern_clips:
            return None
        notes: list[NoteEvent] = []
        for pc in pattern_clips:
            follow = bool(pc.follow_chords or track.follow_chords)
            n_ev, _, _ = expand_pattern_clip(
                pc,
                chord_lane=self.playlist.chord_lane if follow else None,
                follow_chords=follow,
                track_name=track.name,
                meter_map=tl.meter_map,
            )
            n_ev, _, _ = filter_events_for_muted_sections(n_ev, [], [], sections)
            notes.extend(e for e in n_ev if float(e.start_beat) < total_beats)
        if not notes:
            return None
        return notes_to_gate_array(notes, tl, total)

    def _parse_trigger_spec(
        self,
        trigger: Any,
        *,
        trigger_tap: str | None = None,
        default_track_tap: str = "pre_fx",
    ) -> tuple[str, Any]:
        """Classify a trigger reference into ``(kind, value)``."""
        if trigger is None:
            return "none", None
        if isinstance(trigger, AudioBuffer):
            return "buffer", trigger
        if isinstance(trigger, np.ndarray) or (
            isinstance(trigger, Sequence) and not isinstance(trigger, (str, bytes))
        ):
            return "array", trigger
        if isinstance(trigger, str):
            raw = trigger.strip()
            m = re.match(
                r"^(pre_fx|pre|post_fx|post|bus|aux|track):(.*)$",
                raw,
                flags=re.IGNORECASE,
            )
            if m:
                prefix = m.group(1).lower()
                name = m.group(2).strip()
                if prefix in ("pre_fx", "pre"):
                    return "pre_fx", name
                if prefix in ("post_fx", "post"):
                    return "post_fx", name
                if prefix in ("bus", "aux"):
                    return "bus", name
                return (trigger_tap or default_track_tap), name
            if trigger_tap == "bus":
                return "bus", raw
            if trigger_tap in ("pre_fx", "post_fx"):
                return trigger_tap, raw
            if raw in self.buses and raw not in self.tracks:
                return "bus", raw
            if raw in self.tracks:
                return default_track_tap, raw
            if raw in self.buses:
                return "bus", raw
            return "unknown", raw
        return "unknown", trigger

    def _trigger_buffer(
        self,
        trigger: Any,
        total: int,
        source_cache: dict[str, AudioBuffer] | None = None,
        tl: Timeline | None = None,
        *,
        rendered_post_fx: Mapping[str, AudioBuffer] | None = None,
        rendered_buses: Mapping[str, AudioBuffer] | None = None,
        rendered_stems: Mapping[str, AudioBuffer] | None = None,
        sidechain_trigger_accum: Mapping[str, AudioBuffer] | None = None,
        trigger_tap: str | None = None,
        default_track_tap: str = "pre_fx",
    ) -> AudioBuffer | None:
        kind, val = self._parse_trigger_spec(
            trigger, trigger_tap=trigger_tap, default_track_tap=default_track_tap
        )
        if kind in ("none", "array"):
            return None
        if kind == "buffer":
            return val.pad_or_trim(total)
        if kind == "bus":
            name = str(val)
            if sidechain_trigger_accum is not None and name in sidechain_trigger_accum:
                return sidechain_trigger_accum[name].pad_or_trim(total)
            if rendered_buses is not None and name in rendered_buses:
                return rendered_buses[name].pad_or_trim(total)
            return None
        if kind == "post_fx":
            name = str(val)
            if rendered_post_fx is not None and name in rendered_post_fx:
                return rendered_post_fx[name].pad_or_trim(total)
            if rendered_stems is not None and name in rendered_stems:
                return rendered_stems[name].pad_or_trim(total)
            return None
        if kind == "pre_fx":
            name = str(val)
            if name in self.tracks:
                if source_cache is not None and name in source_cache:
                    cached = source_cache[name]
                    if cached.num_samples == int(total):
                        return cached
                    return cached.pad_or_trim(total)
                track = self.tracks[name]
                if track.is_frozen and track.frozen_audio is not None:
                    buf = track.frozen_audio.pad_or_trim(total)
                    if source_cache is not None:
                        source_cache[name] = buf
                    return buf
                resolved_tl = tl if tl is not None else self.timeline
                buf = self._assemble_track_source(
                    track, resolved_tl, int(total)
                ).pad_or_trim(total)
                if source_cache is not None:
                    source_cache[name] = buf
                return buf
            return None
        return None

    @staticmethod
    def _apply_sidechain_route(
        target_buf: AudioBuffer,
        trigger_buf: AudioBuffer,
        route: SidechainRoute,
        total: int,
    ) -> AudioBuffer:
        if route.mode == "multiband":
            return multiband_sidechain_duck(
                target=target_buf,
                trigger=trigger_buf,
                threshold_db=route.threshold_db,
                ratio=route.ratio,
                max_depth_db=route.max_depth_db,
                attack_ms=route.attack_ms,
                release_ms=route.release_ms,
                low_hz=route.low_hz,
                high_hz=route.high_hz,
                key_hp_hz=route.key_hp_hz,
                key_lp_hz=route.key_lp_hz,
            ).pad_or_trim(total)
        if route.mode == "dynamic_eq":
            return dynamic_eq(
                target_buf,
                freq_hz=route.freq_hz,
                q=route.q,
                threshold_db=route.threshold_db,
                max_cut_db=route.max_cut_db,
                ratio=route.ratio,
                attack_ms=route.attack_ms,
                release_ms=route.release_ms,
                trigger=trigger_buf,
            ).pad_or_trim(total)
        return sidechain_duck(
            target=target_buf,
            trigger=trigger_buf,
            threshold_db=route.threshold_db,
            ratio=route.ratio,
            attack_ms=route.attack_ms,
            release_ms=route.release_ms,
        ).pad_or_trim(total)

    def _collect_modulation_entries(
        self,
        tl: Timeline,
        *,
        post_master_fx: FXChain | None = None,
    ) -> list[tuple[str | None, str | None, ModulationRoute]]:
        """Collect all session/Track/Bus modulation routes and universal AutomationClips."""
        entries: list[tuple[str | None, str | None, ModulationRoute]] = []
        for route in self.modulations:
            entries.append((None, None, route))
        for track in self.tracks.values():
            for route in track.modulations:
                entries.append(("track", track.name, route))
        for bus in self.buses.values():
            for route in bus.modulations:
                entries.append(("bus", bus.name, route))
        # Universal AutomationClip targets (legacy volume/pan handled in track loop).
        sections = self.playlist.sections
        for tname, track in self.tracks.items():
            for ac in self._merged_clips(track):
                if not isinstance(ac, AutomationClip) or ac.mute:
                    continue
                spans = sections.active_spans(float(ac.start_beat), float(ac.end_beat))
                if not spans:
                    continue
                target_raw = ac.target.strip()
                if self._legacy_clip_category(tname, target_raw) is not None:
                    continue
                if not ac.lane.points:
                    continue
                # Validate target early and choose additive dB semantics for trim/gain/fader.
                _, _, cat, _ = self._resolve_target(
                    target_raw,
                    default_owner_kind="track",
                    default_owner=tname,
                    post_master_fx=post_master_fx,
                )
                clip_mode: Literal["add", "replace"] = (
                    "add" if cat in ("gain_db", "trim_db", "fader_db") else "replace"
                )
                clip_start = float(ac.start_beat)
                for span_lo, span_hi in spans:
                    lane = ac.lane.slice(
                        span_lo - clip_start, span_hi - clip_start, tl
                    ).shift(span_lo)
                    if not lane.points:
                        continue
                    entries.append(
                        (
                            "track",
                            tname,
                            ModulationRoute(
                                target=target_raw,
                                source=lane,
                                depth=1.0,
                                mode=clip_mode,
                                sample_range=(
                                    tl.beats_to_samples(span_lo),
                                    tl.beats_to_samples(span_hi),
                                ),
                            ),
                        )
                    )
        return entries

    def _build_curves(
        self,
        tl: Timeline,
        total: int,
        source_cache: dict[str, AudioBuffer] | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
        post_master_fx: FXChain | None = None,
        *,
        rendered_post_fx: Mapping[str, AudioBuffer] | None = None,
        rendered_buses: Mapping[str, AudioBuffer] | None = None,
        rendered_stems: Mapping[str, AudioBuffer] | None = None,
        sidechain_trigger_accum: Mapping[str, AudioBuffer] | None = None,
        target_nodes: set[tuple[str, str]] | None = None,
    ) -> tuple[
        dict[tuple[Any, ...], np.ndarray],
        dict[tuple[str, str, int], dict[str, np.ndarray]],
    ]:
        """Evaluate all session/Track/Bus modulation and AutomationClip routes."""
        if entries is None:
            entries = self._collect_modulation_entries(tl, post_master_fx=post_master_fx)
        cache = source_cache if source_cache is not None else {}

        # 1. Partition modulator-targeted routes vs audio-node routes.
        mod_routes: list[ModulatorRoute] = []
        audio_entries: list[
            tuple[str | None, str | None, ModulationRoute, tuple[str, str, str, Any]]
        ] = []
        for ctx_kind, ctx_owner, route in entries:
            if not route.enabled:
                continue
            if route.source is None:
                raise ValueError(f"Modulation route for '{route.target}' has no source")
            resolved = self._resolve_target(
                route.target,
                default_owner_kind=ctx_kind,
                default_owner=ctx_owner,
                post_master_fx=post_master_fx,
            )
            owner_kind, owner, category, extra = resolved
            if owner_kind == "mod":
                mod_routes.append(
                    ModulatorRoute(
                        source=route.source,
                        target=owner,
                        param=str(extra),
                        depth=float(route.depth),
                        base=route.base,
                        mode=route.mode,
                        enabled=route.enabled,
                        min_value=route.min_value,
                        max_value=route.max_value,
                        target_key=route.target,
                        trigger=self._trigger_buffer(
                            route.trigger,
                            total,
                            source_cache=cache,
                            tl=tl,
                            rendered_post_fx=rendered_post_fx,
                            rendered_buses=rendered_buses,
                            rendered_stems=rendered_stems,
                            sidechain_trigger_accum=sidechain_trigger_accum,
                            trigger_tap=route.trigger_tap,
                        ),
                    )
                )
            else:
                audio_entries.append((ctx_kind, ctx_owner, route, resolved))

        # 2. Evaluate registered modulator graph topologically (with cycle detection).
        mod_curves: dict[str, np.ndarray] = {}
        mod_by_id: dict[int, str] = {}
        if self.modulators or mod_routes:
            mod_registry: dict[str, Any] = dict(self.modulators)
            mod_triggers: dict[str, AudioBuffer | None] = {}
            mod_gates: dict[str, np.ndarray | None] = {}
            # Scan upstream ModulatorRoute sources so EnvelopeFollowers used only
            # upstream in a ModulatorRoute still receive their trigger buffer.
            for mr in mod_routes:
                for mname, mod_obj in mod_registry.items():
                    if (
                        mr.source is mod_obj
                        and isinstance(mod_obj, EnvelopeFollower)
                        and mr.trigger is not None
                        and mname not in mod_triggers
                    ):
                        mod_triggers[mname] = mr.trigger
            for _, _, route, (okind, owner, _, _) in audio_entries:
                for mname, mod_obj in mod_registry.items():
                    if route.source is mod_obj:
                        if isinstance(mod_obj, EnvelopeFollower) and route.trigger is not None:
                            mod_triggers[mname] = self._trigger_buffer(
                                route.trigger,
                                total,
                                source_cache=cache,
                                tl=tl,
                                rendered_post_fx=rendered_post_fx,
                                rendered_buses=rendered_buses,
                                rendered_stems=rendered_stems,
                                sidechain_trigger_accum=sidechain_trigger_accum,
                                trigger_tap=route.trigger_tap,
                            )
                        if (
                            isinstance(mod_obj, ADSRModulator)
                            and mname not in mod_gates
                            and okind == "track"
                        ):
                            mod_gates[mname] = self._track_note_gate(owner, tl, total)
            mod_curves = evaluate_modulation_graph(
                mod_registry,
                mod_routes,
                tl,
                total,
                triggers=mod_triggers,
                gates=mod_gates,
            )
            mod_by_id = {id(mod_obj): mname for mname, mod_obj in mod_registry.items()}

        curves: dict[tuple[Any, ...], np.ndarray] = {}
        for ctx_kind, ctx_owner, route, (owner_kind, owner, category, extra) in audio_entries:
            if target_nodes is not None and (owner_kind, owner) not in target_nodes:
                continue
            if category == "fx":
                if owner_kind == "track":
                    fx_chain = self.tracks[owner].fx
                elif owner_kind == "bus":
                    fx_chain = self.buses[owner].fx
                elif owner_kind == "post_master":
                    fx_chain = (
                        post_master_fx
                        if post_master_fx is not None
                        else self.post_master_fx
                    )
                else:
                    fx_chain = self.master_fx
                stage_index = int(extra[0])
                stage_param = str(extra[1])
                if (
                    fx_chain is not None
                    and 0 <= stage_index < len(fx_chain._stages)
                    and not fx_chain._stages[stage_index].enabled
                    and stage_param != "enabled"
                ):
                    continue
            key = (owner_kind, owner, category, extra)
            trigger_buf = self._trigger_buffer(
                route.trigger,
                total,
                source_cache=cache,
                tl=tl,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                trigger_tap=route.trigger_tap,
            )
            gate_arr: np.ndarray | Sequence[float] | None = None
            if isinstance(route.source, ADSRModulator):
                trig_kind, trig_val = self._parse_trigger_spec(
                    route.trigger, trigger_tap=route.trigger_tap
                )
                if trig_kind == "array":
                    gate_arr = trig_val
                elif isinstance(route.trigger, str) and route.trigger in self.tracks:
                    gate_arr = self._track_note_gate(route.trigger, tl, total)
                elif owner_kind == "track":
                    gate_arr = self._track_note_gate(owner, tl, total)
                elif ctx_kind == "track" and ctx_owner is not None:
                    gate_arr = self._track_note_gate(ctx_owner, tl, total)
            mode = route.mode
            if mode is None:
                from vibewhl.core.automation import AutomationLane as _AL
                from vibewhl.core.modulation import MacroKnob as _MK

                mode = "replace" if isinstance(route.source, (_AL, _MK)) else "add"
            if mode not in ("add", "replace", "multiply"):
                raise ValueError(
                    f"Unknown modulation mode '{mode}'. Valid: add, replace, multiply"
                )
            src_mod_name = mod_by_id.get(id(route.source))
            if src_mod_name is not None and src_mod_name in mod_curves:
                if isinstance(route.source, MacroKnob):
                    try:
                        ctrl = route.source.evaluate(
                            tl,
                            total,
                            target=route.target,
                            curve=mod_curves[src_mod_name],
                        )
                    except MacroRouteDisabledError:
                        continue
                    except KeyError:
                        ctrl = mod_curves[src_mod_name]
                else:
                    ctrl = mod_curves[src_mod_name]
            else:
                try:
                    ctrl = evaluate_modulator(
                        route.source,
                        tl,
                        total,
                        trigger=trigger_buf,
                        target=route.target,
                        gate=gate_arr,
                    )
                except MacroRouteDisabledError:
                    # Explicit disabled MacroKnob route skips this modulation.
                    continue
                except KeyError:
                    # MacroKnob route string may differ from the session target string.
                    ctrl = evaluate_modulator(
                        route.source,
                        tl,
                        total,
                        trigger=trigger_buf,
                        target=None,
                        gate=gate_arr,
                    )
            ctrl_arr = np.asarray(ctrl, dtype=np.float64).reshape(-1)
            if ctrl_arr.size < total:
                ctrl_arr = np.pad(ctrl_arr, (0, total - ctrl_arr.size))
            ctrl_arr = ctrl_arr[:total]
            sample_range = route.sample_range
            if sample_range is not None:
                start, end = (max(0, min(total, int(x))) for x in sample_range)
                clip_mask = np.zeros(total, dtype=bool)
                clip_mask[start:end] = True
            else:
                clip_mask = None
            depth = float(route.depth)
            base_default = self._target_base(
                owner_kind,
                owner,
                category,
                extra,
                post_master_fx=post_master_fx,
            )
            if mode == "replace":
                if route.base is not None:
                    vals = float(route.base) + depth * ctrl_arr
                else:
                    vals = depth * ctrl_arr
            elif mode == "multiply":
                if key in curves:
                    prev = curves[key]
                else:
                    base_v = base_default if route.base is None else float(route.base)
                    prev = np.full(total, base_v, dtype=np.float64)
                vals = prev * (1.0 + depth * ctrl_arr)
            else:  # add
                if key in curves:
                    prev = curves[key]
                else:
                    base_v = base_default if route.base is None else float(route.base)
                    prev = np.full(total, base_v, dtype=np.float64)
                vals = prev + depth * ctrl_arr
            if route.min_value is not None:
                vals = np.maximum(vals, float(route.min_value))
            if route.max_value is not None:
                vals = np.minimum(vals, float(route.max_value))
            if clip_mask is not None:
                send_unconfigured = False
                if category == "send":
                    owner_obj = (
                        self.tracks.get(owner)
                        if owner_kind == "track"
                        else self.buses.get(owner)
                    )
                    configured_sends = (
                        _normalize_sends(owner_obj.sends)
                        if owner_obj is not None
                        else {}
                    )
                    send_unconfigured = str(extra) not in configured_sends and not any(
                        k.lower() == str(extra).lower() for k in configured_sends
                    )
                if send_unconfigured and key not in curves and not np.any(clip_mask):
                    # Out-of-session clip on an unconfigured send creates no effective send.
                    continue
                if mode == "add":
                    # Additive gain automation has no effect outside the clip.
                    vals = np.where(clip_mask, vals, prev)
                else:
                    # Replacing automation restores the underlying target curve
                    # outside the clip's placed range. Unconfigured sends stay
                    # silent (-inf dB) outside their clip.
                    default_outside = -np.inf if send_unconfigured else base_default
                    baseline = curves.get(
                        key, np.full(total, default_outside, dtype=np.float64)
                    )
                    vals = np.where(clip_mask, vals, baseline)
            curves[key] = np.asarray(vals, dtype=np.float64)

        param_curves: dict[tuple[Any, ...], np.ndarray] = {}
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}
        for key, arr in curves.items():
            owner_kind, owner, category, extra = key
            if category == "fx":
                stage_idx, param = extra
                fx_curves.setdefault((owner_kind, owner, int(stage_idx)), {})[
                    str(param)
                ] = arr.astype(np.float32)
            else:
                param_curves[key] = arr.astype(np.float32)
        return param_curves, fx_curves

    def _resolve_sidechain_target_node(self, target: str) -> tuple[str, str] | None:
        raw = str(target).strip()
        m = re.match(r"^(track|bus|aux):(.*)$", raw, flags=re.IGNORECASE)
        if m:
            tag = m.group(1).lower()
            name = m.group(2).strip()
            kind = "bus" if tag in ("bus", "aux") else "track"
            if kind == "track" and name in self.tracks:
                return ("track", name)
            if kind == "bus" and name in self.buses:
                return ("bus", name)
            return None
        if raw in self.tracks:
            return ("track", raw)
        if raw in self.buses:
            return ("bus", raw)
        return None

    def _render_order(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[tuple[str, str]]:
        """Unified cycle-checked topological sort across Tracks, Buses, Sidechains, and Modulators."""
        tl_eff = tl or self.timeline
        bus_names = list(self.buses)
        nodes: list[tuple[str, str]] = [
            *(("track", n) for n in self.tracks),
            *(("bus", n) for n in self.buses),
        ]
        adj: dict[tuple[str, str], set[tuple[str, str]]] = {node: set() for node in nodes}
        deps: dict[tuple[str, str], set[tuple[str, str]]] = {node: set() for node in nodes}

        def _fmt_node(node: tuple[str, str]) -> str:
            kind, name = node
            return name if kind == "bus" else f"{kind}:{name}"

        def add_edge(src: tuple[str, str], dst: tuple[str, str]) -> None:
            if src == dst:
                if src[0] == "bus":
                    raise ValueError(f"Bus routing cycle detected: {src[1]} -> {src[1]}")
                raise ValueError(
                    f"Routing cycle detected: {_fmt_node(src)} -> {_fmt_node(src)}"
                )
            if dst not in adj or src not in adj:
                return
            if dst not in adj[src]:
                adj[src].add(dst)
                deps[dst].add(src)

        # 1. Track -> Bus audio edges (submix routing + sends).
        for t_name, track in self.tracks.items():
            t_node = ("track", t_name)
            if (
                track.bus != "master"
                and track.bus in self.buses
                and not self.buses[track.bus].is_aux
            ):
                add_edge(t_node, ("bus", track.bus))
            for send in _normalize_sends(track.sends).values():
                if send.target in self.buses:
                    add_edge(t_node, ("bus", send.target))

        # 2. Bus -> Bus audio edges (output_bus + sends).
        for b_name, bus in self.buses.items():
            b_node = ("bus", b_name)
            if bus.output_bus is not None and bus.output_bus != "master":
                if bus.output_bus not in self.buses:
                    raise ValueError(
                        format_unknown_name_error(
                            "bus",
                            str(bus.output_bus),
                            ["master", *bus_names],
                            prefix=f"Bus '{b_name}' routes to unknown Bus '{bus.output_bus}'.",
                            extra_hint="Add it with add_bus() first.",
                        )
                    )
                add_edge(b_node, ("bus", str(bus.output_bus)))
            for send in _normalize_sends(bus.sends).values():
                if send.target in self.buses:
                    add_edge(b_node, ("bus", send.target))
                elif send.target == "master":
                    continue
                else:
                    raise ValueError(
                        format_unknown_name_error(
                            "bus",
                            send.target,
                            ["master", *bus_names],
                            prefix=f"Bus '{b_name}' sends to unknown Bus '{send.target}'.",
                            extra_hint="Add it with add_aux()/add_bus() first.",
                        )
                    )

        # 3. Modulation entries: send edges, modulator cycle validation, and EnvelopeFollower trigger edges.
        mod_entries = (
            entries
            if entries is not None
            else self._collect_modulation_entries(tl_eff)
        )
        mod_routes: list[ModulatorRoute] = []
        mod_trigger_deps: dict[str, set[tuple[str, str]]] = {}

        def _trigger_dep_node(
            trigger: Any, trigger_tap: str | None, *, default_track_tap: str
        ) -> tuple[str, str] | None:
            kind, val = self._parse_trigger_spec(
                trigger, trigger_tap=trigger_tap, default_track_tap=default_track_tap
            )
            if kind == "bus" and str(val) in self.buses:
                return ("bus", str(val))
            if kind == "post_fx" and str(val) in self.tracks:
                return ("track", str(val))
            return None

        mod_id_to_name = {id(m): nm for nm, m in self.modulators.items()}
        for ctx_kind, ctx_owner, route in mod_entries:
            if not route.enabled:
                continue
            try:
                okind, owner, cat, extra = self._resolve_target(
                    route.target, default_owner_kind=ctx_kind, default_owner=ctx_owner
                )
            except ValueError:
                continue
            if okind == "mod":
                mod_routes.append(
                    ModulatorRoute(
                        source=route.source,
                        target=owner,
                        param=str(extra),
                        enabled=True,
                    )
                )
                dep_node = _trigger_dep_node(
                    route.trigger, route.trigger_tap, default_track_tap="pre_fx"
                )
                if dep_node is not None:
                    mod_trigger_deps.setdefault(owner, set()).add(dep_node)
                continue
            if okind in ("track", "bus") and cat in ("send", "send_pan") and str(extra) in self.buses:
                add_edge((okind, owner), ("bus", str(extra)))
            if okind in ("track", "bus"):
                target_node = (okind, owner)
                dep_node = _trigger_dep_node(
                    route.trigger, route.trigger_tap, default_track_tap="pre_fx"
                )
                if dep_node is not None:
                    add_edge(dep_node, target_node)
                src_mod = mod_id_to_name.get(id(route.source))
                if src_mod is not None:
                    for mdep in mod_trigger_deps.get(src_mod, ()):
                        add_edge(mdep, target_node)

        # Validate modulator graph cycles eagerly (zero-length dry run).
        if self.modulators or mod_routes:
            evaluate_modulation_graph(self.modulators, mod_routes, tl_eff, 0)

        # 4. SidechainRoute dependencies (Track->Track, Track->Bus, Bus->Track, Bus->Bus).
        for sc in self.sidechains:
            dst_node = self._resolve_sidechain_target_node(sc.target)
            if dst_node is None:
                continue
            src_node = _trigger_dep_node(
                sc.trigger, sc.trigger_tap, default_track_tap="post_fx"
            )
            if src_node is not None:
                add_edge(src_node, dst_node)

        def _priority(node: tuple[str, str]) -> int:
            kind, name = node
            if kind == "track":
                return 0
            return 2 if self.buses[name].is_aux else 1

        result = topological_sort_with_cycle(nodes, adj, deps, priority=_priority)
        if result.cycle is not None:
            cycle_nodes = result.cycle
            if all(k == "bus" for k, _ in cycle_nodes):
                cycle_desc = " -> ".join(nm for _, nm in cycle_nodes)
                raise ValueError(
                    f"Bus routing cycle detected: {cycle_desc} "
                    "(check Bus.output_bus and Bus.sends edges)"
                )
            cycle_desc = " -> ".join(_fmt_node(n) for n in cycle_nodes)
            raise ValueError(
                f"Routing cycle detected: {cycle_desc} "
                "(check Track/Bus routing, SidechainRoute, and EnvelopeFollower triggers)"
            )
        return result.order

    def _bus_order(
        self,
        tl: Timeline | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
    ) -> list[str]:
        """Kahn topological sort for buses (derived from the unified Session DAG)."""
        return [name for kind, name in self._render_order(tl, entries=entries) if kind == "bus"]

    def _fx_curves_for(
        self,
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
        owner_kind: str,
        owner: str,
    ) -> dict[Any, dict[str, Any]] | None:
        out: dict[Any, dict[str, Any]] = {}
        for (kind, name, stage_idx), pmap in fx_curves.items():
            if kind == owner_kind and name == owner and pmap:
                out[stage_idx] = pmap
        return out or None

    @staticmethod
    def _sends_for_inspect(sends: Any) -> Any:
        if isinstance(sends, Mapping):
            out: dict[str, Any] = {}
            for key, val in sends.items():
                if isinstance(val, SendRoute):
                    out[str(key)] = {
                        "target": val.target or str(key),
                        "gain_db": val.gain_db,
                        "pre_fader": val.pre_fader,
                        "sidechain_only": val.sidechain_only,
                        "pan": val.pan,
                    }
                elif hasattr(val, "target") and hasattr(val, "gain_db"):
                    out[str(key)] = {
                        "target": str(val.target),
                        "gain_db": float(val.gain_db),
                        "pre_fader": bool(getattr(val, "pre_fader", False)),
                        "sidechain_only": bool(getattr(val, "sidechain_only", False)),
                        "pan": getattr(val, "pan", None),
                    }
                else:
                    out[str(key)] = copy.deepcopy(val)
            return out
        if isinstance(sends, Sequence) and not isinstance(sends, (str, bytes)):
            return [
                {
                    "target": getattr(val, "target", ""),
                    "gain_db": float(getattr(val, "gain_db", 0.0)),
                    "pre_fader": bool(getattr(val, "pre_fader", False)),
                    "sidechain_only": bool(getattr(val, "sidechain_only", False)),
                    "pan": getattr(val, "pan", None),
                }
                for val in sends
            ]
        return sends

    @staticmethod
    def _json_safe(value: Any) -> Any:
        """Convert arbitrary Python/NumPy values into strict JSON-safe primitives."""
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            fval = float(value)
            return fval if math.isfinite(fval) else None
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, str):
            return value
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, Enum):
            return Session._json_safe(value.value)
        if isinstance(value, np.ndarray):
            return {
                "type": "ndarray",
                "shape": [int(dim) for dim in value.shape],
                "dtype": str(value.dtype),
            }
        if isinstance(value, Mapping):
            return {str(k): Session._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [Session._json_safe(v) for v in value]
        return type(value).__name__

    @staticmethod
    def _fx_stage_names(chain: FXChain | MidiFXChain | None) -> list[str]:
        if chain is None:
            return []
        names: list[str] = []
        for stage in getattr(chain, "_stages", []):
            nm = getattr(stage, "name", None)
            if not nm:
                raw_nm = getattr(stage, "__name__", None)
                nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(stage).__name__
            names.append(str(nm))
        return names

    @classmethod
    def _serialize_parallel_branch(
        cls,
        branch_index: int,
        branch: Any,
        weight: float,
    ) -> dict[str, Any]:
        safe_weight = cls._json_safe(float(weight))
        if branch is None:
            return {
                "index": branch_index,
                "weight": safe_weight,
                "type": "dry",
                "stages": [],
            }
        if isinstance(branch, FXChain):
            return {
                "index": branch_index,
                "weight": safe_weight,
                "type": "FXChain",
                "stages": cls._fx_stage_details(branch),
            }
        if isinstance(branch, ParallelFX):
            return {
                "index": branch_index,
                "weight": safe_weight,
                "type": "ParallelFX",
                "enabled": bool(branch.enabled),
                "mix": cls._json_safe(float(branch.mix)),
                "weights": [cls._json_safe(float(w)) for w in branch.weights],
                "branches": [
                    cls._serialize_parallel_branch(idx, sub, w)
                    for idx, (sub, w) in enumerate(
                        zip(branch.chains, branch.weights, strict=True)
                    )
                ],
            }
        if isinstance(branch, FXStage):
            return {
                "index": branch_index,
                "weight": safe_weight,
                "type": "FXStage",
                "stages": [cls._serialize_fx_stage(0, branch)],
            }
        raw_nm = getattr(branch, "__name__", None)
        nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(branch).__name__
        return {
            "index": branch_index,
            "weight": safe_weight,
            "type": "callable",
            "name": str(nm),
        }

    @classmethod
    def _serialize_fx_stage(cls, idx: int, stage: Any) -> dict[str, Any]:
        nm = getattr(stage, "name", None)
        if not nm:
            raw_nm = getattr(stage, "__name__", None)
            nm = raw_nm if raw_nm and raw_nm != "<lambda>" else type(stage).__name__
        processor = getattr(stage, "processor", None)
        inspect_fn = getattr(processor, "inspect", None)
        proc_info: Mapping[str, Any] | None = None
        if callable(inspect_fn):
            try:
                res = inspect_fn()
            except Exception:  # noqa: BLE001 - custom processor probe
                res = None
            if isinstance(res, Mapping):
                proc_info = res
        has_inspect = proc_info is not None

        raw_params = getattr(stage, "params", None)
        params_dict: dict[str, Any] = {}
        if isinstance(raw_params, Mapping):
            for k, v in raw_params.items():
                key = str(k)
                if _is_chain_like_param(key, v, has_inspect=has_inspect):
                    continue
                params_dict[key] = cls._json_safe(v)

        enabled = bool(getattr(stage, "enabled", True))
        mix = float(getattr(stage, "mix", 1.0))
        if proc_info is not None:
            if isinstance(proc_info.get("enabled"), bool):
                enabled = bool(enabled and proc_info["enabled"])
            proc_mix = proc_info.get("mix")
            if isinstance(proc_mix, (int, float, np.integer, np.floating)) and not isinstance(
                proc_mix, bool
            ):
                mix = mix * float(proc_mix)

        entry: dict[str, Any] = {
            "index": int(idx),
            "name": str(nm),
            "method_name": getattr(stage, "method_name", None),
            "enabled": enabled,
            "mix": cls._json_safe(mix),
            "params": params_dict,
        }
        if proc_info is not None:
            for k, v in proc_info.items():
                key = str(k)
                if key in ("index", "name", "method_name", "enabled", "mix", "params"):
                    continue
                entry[key] = cls._json_safe(v)
        return entry

    @classmethod
    def _fx_stage_details(cls, chain: FXChain | None) -> list[dict[str, Any]]:
        if chain is None:
            return []
        return [
            cls._serialize_fx_stage(idx, stage)
            for idx, stage in enumerate(getattr(chain, "_stages", []))
        ]

    @classmethod
    def _midi_fx_stage_details(cls, chain: MidiFXChain | None) -> list[dict[str, Any]]:
        if chain is None:
            return []
        inspect_fn = getattr(chain, "inspect", None)
        if callable(inspect_fn):
            raw = inspect_fn()
            safe = cls._json_safe(raw)
            return safe if isinstance(safe, list) else []
        return []

    @classmethod
    def _instrument_details(cls, track: Track) -> dict[str, Any] | None:
        inst = track.instrument
        if inst is None:
            return None
        details: dict[str, Any] = {"class": type(inst).__name__}

        preset = getattr(inst, "preset", None)
        if isinstance(preset, str) and preset:
            details["preset"] = preset

        num_voices = getattr(inst, "num_voices", None)
        if num_voices is None:
            num_voices = getattr(inst, "voices", None)
        if isinstance(num_voices, (int, np.integer)) and not isinstance(
            num_voices, bool
        ):
            details["num_voices"] = int(num_voices)

        oversample = getattr(inst, "oversample", None)
        if isinstance(oversample, (int, np.integer)) and not isinstance(
            oversample, bool
        ):
            details["oversample"] = int(oversample)

        wavetable = getattr(inst, "wavetable", None)
        if wavetable is not None:
            details["wavetable"] = cls._json_safe(wavetable)
        if hasattr(inst, "wavetable_b"):
            details["wavetable_b"] = cls._json_safe(getattr(inst, "wavetable_b", None))
        if hasattr(inst, "morph"):
            details["morph"] = cls._json_safe(getattr(inst, "morph", None))

        sf2_path = getattr(inst, "sf2_path", None)
        if sf2_path is not None:
            details["sf2_path"] = cls._json_safe(sf2_path)
        backend = getattr(inst, "backend", None)
        if isinstance(backend, str) and backend:
            details["backend"] = backend

        live_params: dict[str, Any] = {}
        defaults = cls._synth_parameter_defaults(track)
        for k, v in defaults.items():
            live_params[str(k)] = cls._json_safe(v)
        inst_params = getattr(inst, "params", None)
        if isinstance(inst_params, Mapping):
            for k, v in inst_params.items():
                live_params[str(k)] = cls._json_safe(v)

        for attr in (
            "morph",
            "unison_detune_cents",
            "cutoff_hz",
            "resonance",
            "env_amount",
            "attack_s",
            "decay_s",
            "sustain",
            "release_s",
            "flt_attack_s",
            "flt_decay_s",
            "flt_sustain",
            "flt_release_s",
            "root_note",
            "start_frac",
            "end_frac",
        ):
            if hasattr(inst, attr) and attr not in live_params:
                val = getattr(inst, attr)
                if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(
                    val, bool
                ):
                    live_params[attr] = cls._json_safe(val)

        inspect_fn = getattr(inst, "inspect", None)
        if callable(inspect_fn):
            try:
                inst_extra = inspect_fn()
            except Exception:  # noqa: BLE001 - custom instrument probe
                inst_extra = None
            if isinstance(inst_extra, Mapping):
                for k, v in inst_extra.items():
                    key = str(k)
                    if key == "params" and isinstance(v, Mapping):
                        for pk, pv in v.items():
                            live_params[str(pk)] = cls._json_safe(pv)
                    elif key != "class":
                        details[key] = cls._json_safe(v)

        if live_params:
            details["params"] = live_params

        return details

    @classmethod
    def _tuning_for_inspect(cls, tuning_system: Any | None) -> dict[str, Any]:
        if tuning_system is None:
            return {"name": "12-TET", "status": "default"}
        if isinstance(tuning_system, str):
            return {"name": tuning_system, "status": "configured"}
        name = getattr(tuning_system, "name", None)
        is_plain_callable = callable(tuning_system) and name is None and getattr(tuning_system, "cents", None) is None
        if not name:
            fn_name = getattr(tuning_system, "__name__", None)
            name = (
                fn_name
                if fn_name and fn_name != "<lambda>"
                else type(tuning_system).__name__
            )
        out: dict[str, Any] = {
            "name": str(name),
            "status": "custom" if is_plain_callable else "configured",
        }
        description = getattr(tuning_system, "description", None)
        if isinstance(description, str) and description:
            out["description"] = description
        cents = getattr(tuning_system, "cents", None)
        if isinstance(cents, Sequence) and not isinstance(cents, (str, bytes)):
            cents_list = [cls._json_safe(float(c)) for c in cents]
            out["cents"] = cents_list
            steps = getattr(tuning_system, "steps_per_period", len(cents_list))
            out["steps_per_period"] = int(steps)
            out["scale_size"] = int(steps)
            if cents_list:
                period = getattr(tuning_system, "period_cents", cents_list[-1])
                out["period_cents"] = cls._json_safe(float(period))
        for attr in ("root_midi", "reference_midi"):
            val = getattr(tuning_system, attr, None)
            if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                out[attr] = int(val)
        ref_hz = getattr(tuning_system, "reference_hz", None)
        if isinstance(ref_hz, (int, float, np.integer, np.floating)) and not isinstance(
            ref_hz, bool
        ):
            out["reference_hz"] = cls._json_safe(float(ref_hz))
        unmapped_policy = getattr(tuning_system, "unmapped_policy", None)
        if isinstance(unmapped_policy, str) and unmapped_policy:
            out["unmapped_policy"] = unmapped_policy
        kbm = getattr(tuning_system, "kbm", None)
        if kbm is not None:
            out["kbm"] = {
                "map_size": int(getattr(kbm, "map_size", 0)),
                "first_midi": int(getattr(kbm, "first_midi", 0)),
                "last_midi": int(getattr(kbm, "last_midi", 127)),
                "middle_midi": int(getattr(kbm, "middle_midi", 60)),
                "reference_midi": int(getattr(kbm, "reference_midi", 69)),
                "reference_hz": cls._json_safe(float(getattr(kbm, "reference_hz", 440.0))),
                "formal_octave": int(getattr(kbm, "formal_octave", 0)),
                "mapping": [
                    int(deg) if deg is not None else None
                    for deg in getattr(kbm, "mapping", ())
                ],
            }
        return out

    def _canonical_owner_prefix(self, owner_kind: str, owner: str) -> str:
        if owner_kind == "bus":
            return f"bus:{owner}"
        if owner_kind == "master":
            if "master" in self.tracks or "master" in self.buses:
                return "master:"
            return "master"
        low = owner.lower()
        if low == "master" or low.startswith(("track:", "bus:", "aux:", "master:")):
            return f"track:{owner}"
        return owner

    @staticmethod
    def _stage_param_aliases(stage: Any, canon: str) -> list[str]:
        alias_map = _PARAM_ALIASES.get(
            getattr(stage, "method_name", None) or getattr(stage, "name", ""), {}
        )
        if not alias_map:
            return []
        candidates = set(alias_map.keys()) | set(alias_map.values())
        aliases: list[str] = []
        param_name_fn = getattr(stage, "param_name", None)
        for cand in sorted(candidates):
            if cand == canon:
                continue
            resolved = (
                param_name_fn(cand)
                if callable(param_name_fn)
                else alias_map.get(cand, cand)
            )
            if resolved == canon:
                aliases.append(str(cand))
        return aliases

    def _collect_fx_targets(
        self,
        owner_kind: str,
        owner: str,
        chain: FXChain | None,
        *,
        include_aliases: bool,
    ) -> list[dict[str, Any]]:
        if chain is None:
            return []
        if owner_kind == "post_master":
            fx_prefix = "post_master_fx:"
        else:
            prefix = self._canonical_owner_prefix(owner_kind, owner)
            sep = "" if prefix.endswith(":") else "."
            fx_prefix = f"{prefix}{sep}fx:"
        entries: list[dict[str, Any]] = []
        for stage_idx, stage in enumerate(getattr(chain, "_stages", [])):
            stage_params = getattr(stage, "params", None)
            if not isinstance(stage_params, Mapping):
                continue
            seen_params: set[str] = set()
            for raw_param, raw_val in stage_params.items():
                if isinstance(raw_val, bool):
                    continue
                canon = (
                    stage.param_name(str(raw_param))
                    if callable(getattr(stage, "param_name", None))
                    else str(raw_param)
                )
                if canon in seen_params:
                    continue
                try:
                    base_val = float(stage.get_param(canon))
                except (KeyError, ValueError, TypeError):
                    continue
                if not math.isfinite(base_val):
                    continue
                seen_params.add(canon)
                target_str = f"{fx_prefix}{stage_idx}.{canon}"
                entry: dict[str, Any] = {
                    "target": target_str,
                    "owner_kind": owner_kind,
                    "owner": owner,
                    "category": "fx",
                    "param": canon,
                    "stage_index": int(stage_idx),
                    "stage_name": str(getattr(stage, "name", f"stage_{stage_idx}")),
                    "base": base_val,
                }
                if include_aliases:
                    aliases = self._stage_param_aliases(stage, canon)
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [
                        f"{fx_prefix}{stage_idx}.{alias}" for alias in aliases
                    ]
                entries.append(entry)
        return entries

    def list_targets(
        self,
        owner: str | None = None,
        include_aliases: bool = False,
    ) -> list[dict[str, Any]]:
        """Enumerate valid canonical modulation targets for tracks, buses, master, post-master FX, and modulators.

        Every returned ``target`` string resolves cleanly in ``Session._resolve_target()``.
        Pass ``owner`` (e.g. ``"lead"``, ``"track:lead"``, ``"bus:drums"``, ``"master"``,
        ``"post_master"``, ``"post_master_fx"``, ``"mod"``, ``"mod:lfo1"``)
        to filter results to a specific owner, and ``include_aliases=True`` to include
        accepted parameter aliases.
        """
        filter_kind: str | None = None
        filter_name: str | None = None
        if owner is not None:
            raw_owner = str(owner).strip()
            m = re.match(
                r"^(track|bus|aux|vca|post_master_fx|post_master|master|mod|modulator):(.*)$",
                raw_owner,
                flags=re.IGNORECASE,
            )
            if m:
                tag = m.group(1).lower()
                tail = m.group(2).strip()
                if tag == "master":
                    filter_kind, filter_name = "master", "master"
                elif tag in ("post_master", "post_master_fx"):
                    filter_kind, filter_name = "post_master", "post_master"
                elif tag in ("mod", "modulator"):
                    filter_kind = "mod"
                    filter_name = tail if tail else None
                else:
                    filter_kind = "bus" if tag == "aux" else tag
                    filter_name = tail
            elif raw_owner.lower() == "master":
                filter_kind, filter_name = "master", "master"
            elif raw_owner.lower() in ("post_master", "post_master_fx"):
                filter_kind, filter_name = "post_master", "post_master"
            elif raw_owner.lower() in ("mod", "modulator"):
                filter_kind, filter_name = "mod", None
            else:
                filter_name = raw_owner

        def _matches(kind: str, name: str) -> bool:
            if filter_kind is None and filter_name is None:
                return True
            if filter_kind is not None and kind != filter_kind:
                return False
            return not (filter_name is not None and name != filter_name)

        targets: list[dict[str, Any]] = []

        # 1. Track targets
        for name, track in self.tracks.items():
            if not _matches("track", name):
                continue
            prefix = self._canonical_owner_prefix("track", name)
            channel_specs = (
                ("trim_db", float(track.trim_db), sorted(self._PARAM_TRIM - {"trim_db"})),
                ("gain_db", float(track.gain_db), sorted(self._PARAM_GAIN - {"gain_db"})),
                ("fader_db", float(track.fader_db), sorted(self._PARAM_FADER - {"fader_db"})),
                ("pan", float(track.pan), sorted(self._PARAM_PAN - {"pan"})),
                ("width", float(track.width), sorted(self._PARAM_WIDTH - {"width"})),
            )
            for cat, base_val, aliases in channel_specs:
                entry: dict[str, Any] = {
                    "target": f"{prefix}.{cat}",
                    "owner_kind": "track",
                    "owner": name,
                    "category": cat,
                    "param": cat,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [f"{prefix}.{a}" for a in aliases]
                targets.append(entry)

            for send_target, route in _normalize_sends(track.sends).items():
                entry = {
                    "target": f"{prefix}.send:{send_target}",
                    "owner_kind": "track",
                    "owner": name,
                    "category": "send",
                    "param": send_target,
                    "send_target": send_target,
                    "base": self._json_safe(float(route.gain_db)),
                }
                if include_aliases:
                    entry["aliases"] = []
                    entry["target_aliases"] = [
                        f"{prefix}.send.{send_target}",
                        f"{prefix}.sends:{send_target}",
                    ]
                targets.append(entry)
                pan_entry: dict[str, Any] = {
                    "target": f"{prefix}.send_pan:{send_target}",
                    "owner_kind": "track",
                    "owner": name,
                    "category": "send_pan",
                    "param": send_target,
                    "send_target": send_target,
                    "base": self._json_safe(
                        float(route.pan) if route.pan is not None else 0.0
                    ),
                }
                if include_aliases:
                    pan_entry["aliases"] = []
                    pan_entry["target_aliases"] = [f"{prefix}.send_pan.{send_target}"]
                targets.append(pan_entry)

            targets.extend(
                self._collect_fx_targets(
                    "track", name, track.fx, include_aliases=include_aliases
                )
            )

            synth_defaults = self._synth_parameter_defaults(track)
            if synth_defaults:
                for param_name in synth_defaults:
                    base_val = self._target_base("track", name, "synth", param_name)
                    if not math.isfinite(base_val):
                        continue
                    entry = {
                        "target": f"{prefix}.synth:{param_name}",
                        "owner_kind": "track",
                        "owner": name,
                        "category": "synth",
                        "param": param_name,
                        "base": float(base_val),
                    }
                    if include_aliases:
                        entry["aliases"] = []
                        entry["target_aliases"] = [
                            f"{prefix}.synth.{param_name}",
                            f"{prefix}.inst:{param_name}",
                            f"{prefix}.instrument:{param_name}",
                        ]
                    targets.append(entry)

        # 2. Bus targets
        for name, bus in self.buses.items():
            if not _matches("bus", name):
                continue
            prefix = self._canonical_owner_prefix("bus", name)
            channel_specs = (
                ("trim_db", float(bus.trim_db), sorted(self._PARAM_TRIM - {"trim_db"})),
                ("gain_db", float(bus.gain_db), sorted(self._PARAM_GAIN - {"gain_db"})),
                ("fader_db", float(bus.fader_db), sorted(self._PARAM_FADER - {"fader_db"})),
                ("pan", float(bus.pan), sorted(self._PARAM_PAN - {"pan"})),
                ("width", float(bus.width), sorted(self._PARAM_WIDTH - {"width"})),
            )
            for cat, base_val, aliases in channel_specs:
                entry = {
                    "target": f"{prefix}.{cat}",
                    "owner_kind": "bus",
                    "owner": name,
                    "category": cat,
                    "param": cat,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [f"{prefix}.{a}" for a in aliases]
                targets.append(entry)

            for send_target, route in _normalize_sends(bus.sends).items():
                entry = {
                    "target": f"{prefix}.send:{send_target}",
                    "owner_kind": "bus",
                    "owner": name,
                    "category": "send",
                    "param": send_target,
                    "send_target": send_target,
                    "base": self._json_safe(float(route.gain_db)),
                }
                if include_aliases:
                    entry["aliases"] = []
                    entry["target_aliases"] = [
                        f"{prefix}.send.{send_target}",
                        f"{prefix}.sends:{send_target}",
                    ]
                targets.append(entry)
                pan_entry = {
                    "target": f"{prefix}.send_pan:{send_target}",
                    "owner_kind": "bus",
                    "owner": name,
                    "category": "send_pan",
                    "param": send_target,
                    "send_target": send_target,
                    "base": self._json_safe(
                        float(route.pan) if route.pan is not None else 0.0
                    ),
                }
                if include_aliases:
                    pan_entry["aliases"] = []
                    pan_entry["target_aliases"] = [f"{prefix}.send_pan.{send_target}"]
                targets.append(pan_entry)

            targets.extend(
                self._collect_fx_targets(
                    "bus", name, bus.fx, include_aliases=include_aliases
                )
            )

        # 3. VCA group targets
        for v_name, vca in self.vca_groups.items():
            if not _matches("vca", v_name):
                continue
            v_entry: dict[str, Any] = {
                "target": f"vca:{v_name}.fader_db",
                "owner_kind": "vca",
                "owner": v_name,
                "category": "fader_db",
                "param": "fader_db",
                "base": self._json_safe(float(vca.fader_db)),
            }
            if include_aliases:
                aliases = sorted(self._PARAM_FADER - {"fader_db"})
                v_entry["aliases"] = aliases
                v_entry["target_aliases"] = [f"vca:{v_name}.{a}" for a in aliases]
            targets.append(v_entry)

        # 4. Master strip & Master FX targets
        if _matches("master", "master"):
            master_prefix = self._canonical_owner_prefix("master", "master")
            master_sep = "" if master_prefix.endswith(":") else "."
            master_specs = (
                (
                    "gain_db",
                    float(self.master_gain_db),
                    sorted(self._PARAM_GAIN - {"gain_db"}),
                ),
                (
                    "width",
                    float(self.master_width),
                    sorted(self._PARAM_WIDTH - {"width"}),
                ),
            )
            for cat, base_val, aliases in master_specs:
                if not math.isfinite(base_val):
                    continue
                entry = {
                    "target": f"{master_prefix}{master_sep}{cat}",
                    "owner_kind": "master",
                    "owner": "master",
                    "category": cat,
                    "param": cat,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [
                        f"{master_prefix}{master_sep}{a}" for a in aliases
                    ]
                targets.append(entry)
            targets.extend(
                self._collect_fx_targets(
                    "master", "master", self.master_fx, include_aliases=include_aliases
                )
            )

        # 4. Post-master FX targets
        if _matches("post_master", "post_master"):
            targets.extend(
                self._collect_fx_targets(
                    "post_master",
                    "post_master",
                    self.post_master_fx,
                    include_aliases=include_aliases,
                )
            )

        # 5. Registered modulator parameter targets
        for mod_name, mod in self.modulators.items():
            if not _matches("mod", mod_name):
                continue
            for param_name, base_val, aliases in _modulator_params(mod):
                entry = {
                    "target": f"mod:{mod_name}.{param_name}",
                    "owner_kind": "mod",
                    "owner": mod_name,
                    "category": "param",
                    "param": param_name,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [
                        f"mod:{mod_name}.{a}" for a in aliases
                    ]
                targets.append(entry)

        return targets

    def inspect(self, include_targets: bool = False) -> dict[str, Any]:
        """Return a structured, read-only session summary (ADR 0008 introspection).

        Covers Timeline/tempo, Meter Map, Tuning System, Tracks with
        instruments/clips/FX stages and structured details, Playlist
        clips/Sections/Chord Lane, and Bus/Aux routing with sidechains.
        Existing keys and types are preserved; pass ``include_targets=True``
        to embed ``self.list_targets()``.
        """
        tl = self.timeline
        tracks: dict[str, Any] = {}
        for name, t in self.tracks.items():
            tracks[name] = {
                "trim_db": self._json_safe(t.trim_db),
                "gain_db": self._json_safe(t.gain_db),
                "fader_db": self._json_safe(t.fader_db),
                "pan": self._json_safe(t.pan),
                "width": self._json_safe(t.width),
                "bus": t.bus,
                "sends": self._json_safe(self._sends_for_inspect(t.sends)),
                "mute": t.mute,
                "solo": t.solo,
                "has_volume_automation": t.volume_automation is not None,
                "has_pan_automation": t.pan_automation is not None,
                "has_width_automation": t.width_automation is not None,
                "has_modulations": bool(t.modulations),
                "offset_samples": t.offset_samples,
                "phase_invert": t.phase_invert,
                "fx_stages": self._fx_stage_names(t.fx),
                "fx_stage_details": self._fx_stage_details(t.fx),
                "midi_fx_stages": self._fx_stage_names(t.midi_fx),
                "midi_fx_stage_details": self._midi_fx_stage_details(t.midi_fx),
                "instrument": type(t.instrument).__name__
                if t.instrument is not None
                else None,
                "instrument_details": self._instrument_details(t),
                "has_audio": t.audio is not None,
                "frozen": t.is_frozen,
                "freeze_mode": t.freeze_mode,
                "follow_chords": t.follow_chords,
                "tuning": self._tuning_for_inspect(t.tuning)["name"]
                if t.tuning is not None
                else None,
                "is_frozen": t.is_frozen,
                "freeze_include_fx": t.freeze_include_fx if t.is_frozen else None,
                "freeze_hash": t.freeze_hash,
                "clips": [self._json_safe(clip_summary(c, tl)) for c in self._merged_clips(t)],
            }
        playlist_clips: dict[str, Any] = {
            track_name: [self._json_safe(clip_summary(c, tl)) for c in clips]
            for track_name, clips in self.playlist.clips_by_track.items()
        }
        # Tracks may own clips not registered on the playlist (direct Track.clips appends).
        for name, t in self.tracks.items():
            merged = [self._json_safe(clip_summary(c, tl)) for c in self._merged_clips(t)]
            if merged:
                playlist_clips[name] = merged
        summary: dict[str, Any] = {
            "title": self.title,
            "bpm": self._json_safe(self.bpm),
            "bars": self._json_safe(self.bars),
            "beats_per_bar": self.beats_per_bar,
            "duration_seconds": self._json_safe(tl.bars_to_seconds(self.bars)),
            "tempo_points": [
                [self._json_safe(p[0]), self._json_safe(p[1])]
                for p in self.tempo_points
            ],
            "total_samples": self.total_samples,
            "timeline": {
                "bpm": self._json_safe(self.bpm),
                "beats_per_bar": self.beats_per_bar,
                "tempo_points": [
                    [self._json_safe(p[0]), self._json_safe(p[1])]
                    for p in self.tempo_points
                ],
                "duration_seconds": self._json_safe(tl.bars_to_seconds(self.bars)),
                "total_samples": self.total_samples,
            },
            "meter_map": (
                {
                    "beats_per_bar": self.beats_per_bar,
                    "changes": [
                        {
                            "bar": int(mc.bar),
                            "numerator": int(mc.numerator),
                            "denominator": int(mc.denominator),
                            "label": mc.label,
                            "beats_per_bar": self._json_safe(float(mc.beats_per_bar)),
                            "accent_grouping": list(mc.accent_grouping)
                            if mc.accent_grouping is not None
                            else None,
                        }
                        for mc in tl.meter_map.changes
                    ],
                }
                if tl.meter_map is not None
                else {"beats_per_bar": self.beats_per_bar, "changes": []}
            ),
            "tuning_system": self._tuning_for_inspect(self.tuning),
            "tracks": tracks,
            "buses": {
                name: {
                    "is_aux": b.is_aux,
                    "trim_db": self._json_safe(b.trim_db),
                    "gain_db": self._json_safe(b.gain_db),
                    "fader_db": self._json_safe(b.fader_db),
                    "pan": self._json_safe(b.pan),
                    "width": self._json_safe(b.width),
                    "phase_invert": b.phase_invert,
                    "sends": self._json_safe(self._sends_for_inspect(b.sends)),
                    "output_bus": b.output_bus,
                    "mute": b.mute,
                    "solo": b.solo,
                    "has_volume_automation": b.volume_automation is not None,
                    "has_pan_automation": b.pan_automation is not None,
                    "has_width_automation": b.width_automation is not None,
                    "has_modulations": bool(b.modulations),
                    "fx_stages": self._fx_stage_names(b.fx),
                    "fx_stage_details": self._fx_stage_details(b.fx),
                }
                for name, b in self.buses.items()
            },
            "vca_groups": {
                name: {
                    "members": list(v.members),
                    "fader_db": self._json_safe(v.fader_db),
                    "mute": v.mute,
                    "solo": v.solo,
                    "has_volume_automation": v.volume_automation is not None,
                }
                for name, v in self.vca_groups.items()
            },
            "sidechains": [
                {
                    "target": s.target,
                    "trigger": s.trigger,
                    "ratio": self._json_safe(s.ratio),
                    "mode": s.mode,
                }
                for s in self.sidechains
            ],
            "modulations": [
                *[
                    {
                        "owner": "session",
                        "target": r.target,
                        "source": type(r.source).__name__
                        if r.source is not None
                        else None,
                        "depth": self._json_safe(r.depth),
                        "mode": r.mode or "auto",
                        "enabled": r.enabled,
                    }
                    for r in self.modulations
                ],
                *[
                    {
                        "owner": f"track:{t.name}",
                        "target": r.target,
                        "source": type(r.source).__name__
                        if r.source is not None
                        else None,
                        "depth": self._json_safe(r.depth),
                        "mode": r.mode or "auto",
                        "enabled": r.enabled,
                    }
                    for t in self.tracks.values()
                    for r in t.modulations
                ],
                *[
                    {
                        "owner": f"bus:{b.name}",
                        "target": r.target,
                        "source": type(r.source).__name__
                        if r.source is not None
                        else None,
                        "depth": self._json_safe(r.depth),
                        "mode": r.mode or "auto",
                        "enabled": r.enabled,
                    }
                    for b in self.buses.values()
                    for r in b.modulations
                ],
            ],
            "master_fx_stages": self._fx_stage_names(self.master_fx),
            "master_fx_stage_details": self._fx_stage_details(self.master_fx),
            "post_master_fx_stages": self._fx_stage_names(self.post_master_fx),
            "post_master_fx_stage_details": self._fx_stage_details(self.post_master_fx),
            "playlist": {
                "clips": playlist_clips,
                "sections": [
                    {
                        "name": s.name,
                        "start_beat": self._json_safe(float(s.start_beat)),
                        "length_beats": self._json_safe(float(s.length_beats)),
                        "end_beat": self._json_safe(float(s.end_beat)),
                        "mute": bool(s.mute),
                    }
                    for s in self.playlist.sections.sections
                ],
                "chord_lane": [
                    {
                        "start_beat": self._json_safe(float(b.start_beat)),
                        "duration_beats": self._json_safe(float(b.duration_beats)),
                        "end_beat": self._json_safe(float(b.end_beat)),
                        "chord": b.chord.symbol
                        if hasattr(b.chord, "symbol")
                        else str(b.chord),
                    }
                    for b in self.playlist.chord_lane.blocks
                ],
            },
        }
        if include_targets:
            summary["targets"] = self.list_targets()
        return summary

    @staticmethod
    def _format_fx_stages_text(
        stage_names: list[str],
        stage_details: list[dict[str, Any]],
    ) -> list[str]:
        if not stage_details:
            return stage_names
        return [
            f"{st['name']}(bypassed)" if not st.get("enabled", True) else str(st["name"])
            for st in stage_details
        ]

    def inspect_text(self) -> str:
        """Return a compact, human-readable text summary of ``self.inspect()``."""
        info = self.inspect()
        meter_changes = info["meter_map"]["changes"]
        if not meter_changes:
            meter_s = f"{info['beats_per_bar']}/4"
        elif len(meter_changes) == 1 and meter_changes[0]["bar"] == 0:
            mc = meter_changes[0]
            meter_s = f"{mc['numerator']}/{mc['denominator']}"
        else:
            meter_s = ", ".join(
                f"{mc['numerator']}/{mc['denominator']}@bar{mc['bar']}"
                for mc in meter_changes
            )
        lines = [
            (
                f"Session '{info['title']}' | {info['bpm']:.1f} BPM | {info['bars']} bars "
                f"({meter_s}, {info['duration_seconds']:.2f}s)"
            )
        ]
        tuning_info = info["tuning_system"]
        if tuning_info.get("status") != "default":
            details = []
            if "scale_size" in tuning_info:
                details.append(f"{tuning_info['scale_size']}-note")
            if "reference_hz" in tuning_info:
                details.append(f"ref={tuning_info['reference_hz']:.1f}Hz")
            detail_s = f" ({', '.join(details)})" if details else ""
            lines.append(f"Tuning: {tuning_info['name']}{detail_s}")
        if info["tracks"]:
            lines.append(f"Tracks ({len(info['tracks'])}):")
            for name, t in info["tracks"].items():
                flags = []
                if t["mute"]:
                    flags.append("M")
                if t["solo"]:
                    flags.append("S")
                if t.get("frozen") or t.get("is_frozen"):
                    flags.append(
                        "F:pre" if t.get("freeze_mode") == "pre_fader" else "F"
                    )
                flag_s = f" [{','.join(flags)}]" if flags else ""
                fx_labels = self._format_fx_stages_text(
                    t["fx_stages"], t.get("fx_stage_details", [])
                )
                fx_s = f" fx={fx_labels}" if fx_labels else ""
                tuning_s = f" tuning={t['tuning']}" if t.get("tuning") else ""
                midi_fx_labels = self._format_fx_stages_text(
                    t.get("midi_fx_stages", []), t.get("midi_fx_stage_details", [])
                )
                midi_fx_s = f" midi_fx={midi_fx_labels}" if midi_fx_labels else ""
                lines.append(
                    f"  - {name}: bus={t['bus']} trim={t['trim_db']:+.1f}dB "
                    f"fader={t['fader_db']:+.1f}dB pan={t['pan']:+.2f}{flag_s}{tuning_s}{fx_s}{midi_fx_s}"
                )
        if info["buses"]:
            lines.append(f"Buses ({len(info['buses'])}):")
            for name, b in info["buses"].items():
                kind = "aux" if b["is_aux"] else "bus"
                out_b = b["output_bus"] or "master"
                fx_labels = self._format_fx_stages_text(
                    b["fx_stages"], b.get("fx_stage_details", [])
                )
                fx_s = f" fx={fx_labels}" if fx_labels else ""
                lines.append(
                    f"  - {name} ({kind} -> {out_b}): trim={b['trim_db']:+.1f}dB "
                    f"fader={b['fader_db']:+.1f}dB pan={b['pan']:+.2f}{fx_s}"
                )
        if info.get("vca_groups"):
            lines.append(f"VCA Groups ({len(info['vca_groups'])}):")
            for vname, v in info["vca_groups"].items():
                vflags = []
                if v["mute"]:
                    vflags.append("M")
                if v["solo"]:
                    vflags.append("S")
                vflag_s = f" [{','.join(vflags)}]" if vflags else ""
                lines.append(
                    f"  - {vname}: fader={v['fader_db']:+.1f}dB "
                    f"members={v['members']}{vflag_s}"
                )
        if info["sidechains"]:
            lines.append(
                "Sidechains: "
                + ", ".join(
                    f"{s['trigger']}->{s['target']} ({s['ratio']}:1)"
                    for s in info["sidechains"]
                )
            )
        if info["modulations"]:
            lines.append(f"Modulations ({len(info['modulations'])}):")
            for m in info["modulations"]:
                lines.append(
                    f"  - [{m['owner']}] {m['source']} -> {m['target']} "
                    f"(depth={m['depth']}, mode={m['mode']})"
                )
        if info["playlist"]["sections"]:
            lines.append(
                "Sections: "
                + ", ".join(
                    f"{s['name']}@{s['start_beat']:.1f}..{s['end_beat']:.1f}"
                    for s in info["playlist"]["sections"]
                )
            )
        if info["master_fx_stages"]:
            master_labels = self._format_fx_stages_text(
                info["master_fx_stages"], info.get("master_fx_stage_details", [])
            )
            lines.append(f"Master FX: {master_labels}")
        if info["post_master_fx_stages"]:
            post_labels = self._format_fx_stages_text(
                info["post_master_fx_stages"],
                info.get("post_master_fx_stage_details", []),
            )
            lines.append(f"Post-Master FX: {post_labels}")
        return "\n".join(lines)

    def validate(
        self,
        *,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        post_master_fx: FXChain | None = None,
        report_curve_mode: CurveMode = "full",
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        dither: DitherMode = "auto",
        clip_guard: ClipGuard = "warn",
        exports: ExportConfig | Sequence[ExportConfig] | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        include_metadata: bool = True,
    ) -> ValidationReport:
        """Preflight-validate Session routing, chains, racks, instruments, and exports.

        Performs zero Faust compilation, zero audio synthesis, and zero disk writes.
        """
        report = ValidationReport()
        tl = self.timeline
        total_beats = float(self.bars) * float(tl.beats_per_bar)
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )
        valid_post_fx: FXChain | None = (
            effective_post if isinstance(effective_post, FXChain) else None
        )

        # 1. Master FX, master look / chain, and post-master FX
        if self.master_fx is not None:
            if isinstance(self.master_fx, FXChain):
                report.extend(self.master_fx.validate(location="master_fx"))
            else:
                report.add_error(
                    code="invalid_master_fx",
                    location="master_fx",
                    message=(
                        "Session.master_fx must be an FXChain or None, "
                        f"got {type(self.master_fx).__name__}."
                    ),
                    hint="Assign an FXChain instance or None to Session.master_fx.",
                )

        if master_chain is not None and not isinstance(master_chain, FXChain):
            report.add_error(
                code="invalid_master_chain",
                location="master_chain",
                message=(
                    "master_chain must be an FXChain or None, "
                    f"got {type(master_chain).__name__}."
                ),
                hint="Pass an FXChain instance (e.g. build_master_chain() or FXChain()) or None.",
            )
        elif isinstance(master_chain, FXChain):
            report.extend(master_chain.validate(location="master_chain"))

        if master_chain is not None and master_look is not None:
            report.add_error(
                code="conflicting_master_look_and_chain",
                location="master_look",
                message="Pass either 'master_look' or 'master_chain', not both.",
                hint="Provide only one of master_look or master_chain.",
            )
        elif isinstance(master_look, FXChain):
            report.extend(master_look.validate(location="master_look"))
        elif master_look is not None:
            try:
                resolve_master_look(master_look)
            except ValueError as exc:
                report.add_error(
                    code="invalid_master_look",
                    location="master_look",
                    message=str(exc),
                    hint="Pass a valid MASTER_LOOKS key, MasterLook, FXChain, or None.",
                )

        if effective_post is not None:
            if isinstance(effective_post, FXChain):
                report.extend(effective_post.validate(location="post_master_fx"))
            else:
                report.add_error(
                    code="invalid_post_master_fx",
                    location="post_master_fx",
                    message=(
                        "post_master_fx must be an FXChain or None, "
                        f"got {type(effective_post).__name__}."
                    ),
                    hint="Pass an FXChain instance or None for post_master_fx.",
                )

        # 1b. Tuning validation
        if self.tuning is not None:
            has_note_to_hz = callable(getattr(self.tuning, "note_to_hz", None))
            if not has_note_to_hz and not callable(self.tuning):
                report.add_error(
                    code="invalid_tuning",
                    location="tuning",
                    message=(
                        "Session 'tuning' must expose a callable .note_to_hz(pitch) "
                        f"method or be a callable(pitch)->hz, got {type(self.tuning).__name__}."
                    ),
                    hint=(
                        "Pass a TuningSystem (e.g. TuningSystem.preset('24-TET')), "
                        "an object implementing TuningProtocol, a callable(midi_note)->hz, or None."
                    ),
                )

        non_aux_buses = sorted(
            name for name, b in self.buses.items() if not b.is_aux
        )
        all_buses = sorted(self.buses.keys())
        all_tracks = sorted(self.tracks.keys())

        # 2. Track routing, sends, and pattern instruments
        for name, track in self.tracks.items():
            if track.bus != "master":
                if track.bus not in self.buses:
                    avail = ", ".join(["master", *non_aux_buses])
                    report.add_error(
                        code="unknown_track_bus",
                        location=f"track:{name}.bus",
                        message=format_unknown_name_error(
                            f"Track '{name}' routes to unknown bus",
                            track.bus,
                            ["master", *non_aux_buses],
                        ),
                        hint=f"Call add_bus('{track.bus}') or route to one of: {avail}.",
                    )
                elif self.buses[track.bus].is_aux:
                    avail = ", ".join(["master", *non_aux_buses])
                    report.add_error(
                        code="aux_track_bus_target",
                        location=f"track:{name}.bus",
                        message=(
                            f"Track '{name}' cannot route its main output to aux bus "
                            f"'{track.bus}'."
                        ),
                        hint=(
                            f"Send to '{track.bus}' via sends={{'{track.bus}': -6.0}} "
                            f"and set bus to one of: {avail}."
                        ),
                    )

            try:
                track_sends = _normalize_sends(track.sends)
            except TypeError as exc:
                report.add_error(
                    code="invalid_track_send",
                    location=f"track:{name}.sends",
                    message=str(exc),
                    hint="Pass sends as dict[str, float | SendRoute] or list[SendRoute].",
                )
                track_sends = {}
            for send in track_sends.values():
                if send.target not in self.buses:
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_track_send",
                        location=f"track:{name}.sends.{send.target}",
                        message=format_unknown_name_error(
                            f"Track '{name}' sends to unknown bus",
                            send.target,
                            all_buses,
                        ),
                        hint=(
                            f"Call add_aux('{send.target}') / add_bus('{send.target}') "
                            f"or choose from: {avail}."
                        ),
                    )

            clips = self._merged_clips(track)
            live_pattern_clips = [
                c
                for c in clips
                if isinstance(c, PatternClip)
                and not c.mute
                and float(c.start_beat) < total_beats
                and self.playlist.sections.has_unmuted_overlap(
                    float(c.start_beat), min(float(c.end_beat), total_beats)
                )
            ]
            if live_pattern_clips and track.instrument is None:
                report.add_error(
                    code="missing_pattern_instrument",
                    location=f"track:{name}.instrument",
                    message=(
                        f"Track '{name}' has {len(live_pattern_clips)} live PatternClip(s) "
                        "but no instrument."
                    ),
                    hint="Pass instrument= to add_track() or add_instrument_track().",
                )
            elif (
                live_pattern_clips
                and track.instrument is not None
                and hasattr(track.instrument, "validate")
                and callable(track.instrument.validate)
            ):
                report.extend(
                    track.instrument.validate(
                        location=f"track:{name}.instrument"
                    )
                )

            if track.midi_fx is not None:
                if hasattr(track.midi_fx, "validate") and callable(
                    track.midi_fx.validate
                ):
                    report.extend(
                        track.midi_fx.validate(location=f"track:{name}.midi_fx")
                    )
                else:
                    report.add_error(
                        code="invalid_track_midi_fx",
                        location=f"track:{name}.midi_fx",
                        message=(
                            f"Track '{name}' midi_fx must be a MidiFXChain or None, "
                            f"got {type(track.midi_fx).__name__}."
                        ),
                        hint="Pass a MidiFXChain instance or None for track midi_fx.",
                    )

            for clip_idx, clip in enumerate(clips):
                if (
                    isinstance(clip, PatternClip)
                    and not clip.mute
                    and clip.midi_fx is not None
                ):
                    if hasattr(clip.midi_fx, "validate") and callable(
                        clip.midi_fx.validate
                    ):
                        report.extend(
                            clip.midi_fx.validate(
                                location=f"track:{name}.clips[{clip_idx}].midi_fx"
                            )
                        )
                    else:
                        report.add_error(
                            code="invalid_clip_midi_fx",
                            location=f"track:{name}.clips[{clip_idx}].midi_fx",
                            message=(
                                f"PatternClip[{clip_idx}] midi_fx on track '{name}' must be a "
                                f"MidiFXChain or None, got {type(clip.midi_fx).__name__}."
                            ),
                            hint="Pass a MidiFXChain instance or None for PatternClip.midi_fx.",
                        )

            if track.fx is not None:
                if isinstance(track.fx, FXChain):
                    report.extend(track.fx.validate(location=f"track:{name}.fx"))
                else:
                    report.add_error(
                        code="invalid_track_fx",
                        location=f"track:{name}.fx",
                        message=(
                            f"Track '{name}' fx must be an FXChain or None, "
                            f"got {type(track.fx).__name__}."
                        ),
                        hint="Pass an FXChain instance or None for track fx.",
                    )

            if track.freeze_state is not None:
                fs = track.freeze_state
                cur_total = self.total_samples
                cur_tl_sig = timeline_signature(self)
                if fs.num_samples != cur_total or (
                    fs.timeline_signature is not None
                    and fs.timeline_signature != cur_tl_sig
                ):
                    report.add_warning(
                        code="stale_frozen_track",
                        location=f"track:{name}",
                        message=(
                            f"Frozen track '{name}' (mode={fs.mode!r}, {fs.num_samples} samples) "
                            f"does not match current Session timeline ({cur_total} samples)."
                        ),
                        hint=f"Call freeze_track('{name}') to refresh or unfreeze_track('{name}').",
                    )
                elif fs.fingerprint is not None and fs.fingerprint != track_freeze_fingerprint(
                    self, track, fs.mode
                ):
                    report.add_warning(
                        code="stale_frozen_track",
                        location=f"track:{name}",
                        message=(
                            f"Frozen track '{name}' (mode={fs.mode!r}) has modified source/FX "
                            "inputs since it was frozen."
                        ),
                        hint=f"Call freeze_track('{name}') to refresh or unfreeze_track('{name}').",
                    )
                if fs.cache_path is not None and not fs.cache_path.is_file():
                    report.add_warning(
                        code="missing_freeze_cache",
                        location=f"track:{name}",
                        message=(
                            f"Disk cache file '{fs.cache_path}' for frozen track '{name}' "
                            "is missing."
                        ),
                        hint=f"Call freeze_track('{name}') to regenerate the cached stem.",
                    )

        # 3. Bus output_bus and sends
        for b_name, bus in self.buses.items():
            if (
                bus.output_bus is not None
                and bus.output_bus != "master"
                and bus.output_bus not in self.buses
            ):
                avail = ", ".join(["master", *all_buses])
                report.add_error(
                    code="unknown_bus_output",
                    location=f"bus:{b_name}.output_bus",
                    message=(
                        f"Bus '{b_name}' routes to unknown Bus '{bus.output_bus}'."
                    ),
                    hint=f"Call add_bus('{bus.output_bus}') or route to one of: {avail}.",
                )
            try:
                bus_sends = _normalize_sends(bus.sends)
            except TypeError as exc:
                report.add_error(
                    code="invalid_bus_send",
                    location=f"bus:{b_name}.sends",
                    message=str(exc),
                    hint="Pass sends as dict[str, float | SendRoute] or list[SendRoute].",
                )
                bus_sends = {}
            for send in bus_sends.values():
                if send.target != "master" and send.target not in self.buses:
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_bus_send",
                        location=f"bus:{b_name}.sends.{send.target}",
                        message=format_unknown_name_error(
                            f"Bus '{b_name}' sends to unknown Bus",
                            send.target,
                            ["master", *all_buses],
                        ),
                        hint=(
                            f"Call add_aux('{send.target}') / add_bus('{send.target}') "
                            f"or choose from: {avail}."
                        ),
                    )
            if bus.fx is not None:
                if isinstance(bus.fx, FXChain):
                    report.extend(bus.fx.validate(location=f"bus:{b_name}.fx"))
                else:
                    report.add_error(
                        code="invalid_bus_fx",
                        location=f"bus:{b_name}.fx",
                        message=(
                            f"Bus '{b_name}' fx must be an FXChain or None, "
                            f"got {type(bus.fx).__name__}."
                        ),
                        hint="Pass an FXChain instance or None for bus fx.",
                    )

        # 4. Sidechain routes (unknown targets/triggers and bus-to-track sidechains)
        sc_candidates = sorted(set(all_tracks) | set(all_buses))
        valid_sc_names = ", ".join(sc_candidates) or "(none)"
        for idx, route in enumerate(self.sidechains):
            target_is_track = route.target in self.tracks
            target_is_bus = route.target in self.buses
            trigger_is_track = route.trigger in self.tracks
            trigger_is_bus = route.trigger in self.buses

            if not (target_is_track or target_is_bus):
                report.add_error(
                    code="unknown_sidechain_target",
                    location=f"sidechain[{idx}].target",
                    message=format_unknown_name_error(
                        "Sidechain target",
                        route.target,
                        sc_candidates,
                    ),
                    hint=f"Use an existing Track or Bus name: {valid_sc_names}.",
                )
            if not (trigger_is_track or trigger_is_bus):
                report.add_error(
                    code="unknown_sidechain_trigger",
                    location=f"sidechain[{idx}].trigger",
                    message=format_unknown_name_error(
                        "Sidechain trigger",
                        route.trigger,
                        sc_candidates,
                    ),
                    hint=f"Use an existing Track or Bus name: {valid_sc_names}.",
                )

        # 5. Modulations (session, track, bus, and non-legacy AutomationClips)
        bus_mod_send_edges: list[tuple[str, str]] = []

        def _check_modulation(
            ctx_kind: str | None,
            ctx_owner: str | None,
            route: ModulationRoute,
            location: str,
        ) -> None:
            if not route.enabled:
                return
            if route.source is None:
                report.add_error(
                    code="missing_modulation_source",
                    location=f"{location}.source",
                    message=f"Modulation route for '{route.target}' has no source.",
                    hint="Provide an LFO, EnvelopeFollower, ADSRModulator, MacroKnob, or AutomationLane.",
                )
            if route.mode is not None and route.mode not in (
                "add",
                "replace",
                "multiply",
            ):
                report.add_error(
                    code="invalid_modulation_mode",
                    location=f"{location}.mode",
                    message=(
                        f"Unknown modulation mode '{route.mode}' on '{route.target}'."
                    ),
                    hint="Use one of: add, replace, multiply.",
                )
            if route.trigger is not None and not isinstance(
                route.trigger, AudioBuffer
            ):
                if isinstance(route.trigger, str):
                    trig_kind, trig_name = self._parse_trigger_spec(
                        route.trigger, trigger_tap=route.trigger_tap
                    )
                    if trig_kind == "unknown":
                        avail_nodes = ", ".join(all_tracks + all_buses) or "(none)"
                        report.add_error(
                            code="unknown_modulation_trigger",
                            location=f"{location}.trigger",
                            message=(
                                f"Modulation route for '{route.target}' references unknown "
                                f"trigger '{route.trigger}'."
                            ),
                            hint=f"Pass an AudioBuffer or an existing Track/Bus name: {avail_nodes}.",
                        )
                    elif trig_kind in ("pre_fx", "post_fx") and trig_name not in self.tracks:
                        avail_nodes = ", ".join(all_tracks + all_buses) or "(none)"
                        report.add_error(
                            code="unknown_modulation_trigger",
                            location=f"{location}.trigger",
                            message=(
                                f"Modulation route for '{route.target}' references unknown "
                                f"trigger Track '{trig_name}'."
                            ),
                            hint=f"Pass an AudioBuffer or an existing Track/Bus name: {avail_nodes}.",
                        )
                    elif trig_kind == "bus" and trig_name not in self.buses:
                        avail_nodes = ", ".join(all_tracks + all_buses) or "(none)"
                        report.add_error(
                            code="unknown_modulation_trigger",
                            location=f"{location}.trigger",
                            message=(
                                f"Modulation route for '{route.target}' references unknown "
                                f"trigger Bus '{trig_name}'."
                            ),
                            hint=f"Pass an AudioBuffer or an existing Track/Bus name: {avail_nodes}.",
                        )
                else:
                    report.add_error(
                        code="invalid_modulation_trigger",
                        location=f"{location}.trigger",
                        message=(
                            f"Modulation trigger for '{route.target}' must be a Track/Bus name, "
                            f"AudioBuffer, or None; got {type(route.trigger).__name__}."
                        ),
                        hint="Pass a Track/Bus name string, an AudioBuffer, or None.",
                    )
            try:
                okind, owner, cat, extra = self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                    allow_faust_compile=False,
                    post_master_fx=valid_post_fx,
                )
            except ValueError as exc:
                report.add_error(
                    code="invalid_modulation_target",
                    location=f"{location}.target",
                    message=str(exc),
                    hint="Check target owner name, FX stage index/name, and parameter name.",
                )
                return
            if cat == "send":
                send_dst = str(extra)
                if send_dst not in self.buses:
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_modulation_send_target",
                        location=f"{location}.target",
                        message=(
                            f"Modulation target '{route.target}' references unknown send "
                            f"destination Bus '{send_dst}'."
                        ),
                        hint=(
                            f"Call add_aux('{send_dst}') / add_bus('{send_dst}') "
                            f"or target an existing Bus: {avail}."
                        ),
                    )
                elif okind == "bus":
                    bus_mod_send_edges.append((owner, send_dst))

        for idx, route in enumerate(self.modulations):
            _check_modulation(None, None, route, f"modulation[{idx}]")
        for tname, track in self.tracks.items():
            for idx, route in enumerate(track.modulations):
                _check_modulation(
                    "track", tname, route, f"track:{tname}.modulations[{idx}]"
                )
        for bname, bus in self.buses.items():
            for idx, route in enumerate(bus.modulations):
                _check_modulation(
                    "bus", bname, route, f"bus:{bname}.modulations[{idx}]"
                )
        for tname, track in self.tracks.items():
            for idx, ac in enumerate(self._merged_clips(track)):
                if not isinstance(ac, AutomationClip) or ac.mute:
                    continue
                if not self.playlist.sections.has_unmuted_overlap(
                    float(ac.start_beat), float(ac.end_beat)
                ):
                    continue
                target_raw = ac.target.strip()
                if self._legacy_clip_category(tname, target_raw) is not None:
                    continue
                if not ac.lane.points:
                    continue
                _check_modulation(
                    "track",
                    tname,
                    ModulationRoute(target=target_raw, source=ac.lane),
                    f"track:{tname}.clips[{idx}]",
                )

        # 6. Bus DAG cycle detection (using valid bus edges so all issues are reported together)
        if self.buses:
            names = list(self.buses)
            index = {n: i for i, n in enumerate(names)}
            adj: dict[str, set[str]] = {n: set() for n in names}
            deps: dict[str, set[str]] = {n: set() for n in names}
            self_loops: set[str] = set()

            def _add_valid_edge(src: str, dst: str) -> None:
                if src not in self.buses or dst not in self.buses:
                    return
                if src == dst:
                    self_loops.add(src)
                    return
                if dst not in adj[src]:
                    adj[src].add(dst)
                    deps[dst].add(src)

            for b_name, bus in self.buses.items():
                if bus.output_bus is not None and bus.output_bus != "master":
                    _add_valid_edge(b_name, str(bus.output_bus))
                try:
                    b_sends = _normalize_sends(bus.sends).values()
                except TypeError:
                    b_sends = ()
                for send in b_sends:
                    if send.target in self.buses:
                        _add_valid_edge(b_name, send.target)
            for src, dst in bus_mod_send_edges:
                _add_valid_edge(src, dst)
            for route in self.sidechains:
                if route.target in self.buses and route.trigger in self.buses:
                    _add_valid_edge(route.trigger, route.target)

            for node in sorted(self_loops, key=lambda x: index[x]):
                report.add_error(
                    code="bus_routing_cycle",
                    location=f"bus:{node}",
                    message=f"Bus routing cycle detected: {node} -> {node}.",
                    hint="Remove the self-referencing output_bus, send, or sidechain edge.",
                )

            result = topological_sort_with_cycle(
                names,
                adj,
                deps,
                priority=lambda n: 1 if self.buses[n].is_aux else 0,
            )
            if result.cycle is not None:
                cycle_desc = " -> ".join(result.cycle)
                report.add_error(
                    code="bus_routing_cycle",
                    location="buses",
                    message=f"Bus routing cycle detected: {cycle_desc}.",
                    hint="Break the cycle in Bus.output_bus, Bus.sends, or bus sidechains.",
                )

        # 6b. Unified Track/Bus/Sidechain/Modulator DAG cycle check
        if not report.errors:
            try:
                self._render_order(self.timeline)
            except ValueError as exc:
                if "cycle" in str(exc).lower():
                    report.add_error(
                        code="routing_cycle",
                        location="routing",
                        message=str(exc),
                        hint="Break the cycle across tracks, buses, sidechains, or modulator triggers.",
                    )

        # 7. Export, WAV, curve, metadata, and M4A / ffmpeg preflight
        try:
            _validate_wav_export_options(clip_guard, "auto")
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_clip_guard",
                location="export.clip_guard",
                message=str(exc),
                hint="Use one of: limit, none, raise, warn.",
            )
        try:
            normalize_dither_mode(dither)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_dither_mode",
                location="export.dither",
                message=str(exc),
                hint="Use one of: auto, tpdf, none.",
            )
        try:
            _validate_curve_options(report_curve_mode)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_report_curve_mode",
                location="report.curve_mode",
                message=str(exc),
                hint="Use one of: full, downsampled, none.",
            )

        checked_m4a: set[tuple[str, str, float | None]] = set()

        def _check_m4a(
            *,
            bitrate: str,
            codec: str,
            max_peak_dbfs: float | None,
            location: str,
        ) -> None:
            key = (str(bitrate), str(codec), max_peak_dbfs)
            if key in checked_m4a:
                return
            checked_m4a.add(key)
            try:
                validate_m4a_export(
                    bitrate=bitrate,
                    codec=codec,
                    max_peak_dbfs=max_peak_dbfs,
                )
            except (ValueError, TypeError) as exc:
                report.add_error(
                    code="invalid_m4a_export_option",
                    location=location,
                    message=str(exc),
                    hint=(
                        "Pass a valid bitrate (e.g. '320k'), codec (e.g. 'aac'), "
                        "and finite max_peak_dbfs or None."
                    ),
                )
            except RuntimeError as exc:
                report.add_error(
                    code="missing_ffmpeg",
                    location=location,
                    message=str(exc),
                    hint="Install ffmpeg and ensure it is available on PATH, or disable M4A export.",
                )

        if export_m4a:
            _check_m4a(
                bitrate=m4a_bitrate,
                codec=m4a_codec,
                max_peak_dbfs=m4a_max_peak_dbfs,
                location="export.m4a",
            )

        if exports is not None or metadata is not None:
            metadata_ok = True
            if metadata is not None:
                try:
                    ExportMetadata.coerce(metadata)
                except (ValueError, TypeError) as exc:
                    metadata_ok = False
                    report.add_error(
                        code="invalid_export_metadata",
                        location="export.metadata",
                        message=str(exc),
                        hint=(
                            "Pass an ExportMetadata, a mapping with supported keys "
                            "(album, artist, bpm, comment, title), or None."
                        ),
                    )

            try:
                mix_plan, stem_plan, bus_plan = self._resolve_export_plan(
                    exports=exports,
                    export_m4a=export_m4a,
                    m4a_bitrate=m4a_bitrate,
                    metadata=metadata if metadata_ok else None,
                    include_metadata=include_metadata,
                )
            except (ValueError, TypeError) as exc:
                report.add_error(
                    code="invalid_export_plan",
                    location="export.exports",
                    message=str(exc),
                    hint=(
                        "Pass an ExportConfig or non-empty sequence of ExportConfig "
                        "with unique non-reserved filenames."
                    ),
                )
                # Still inspect any ExportFormat.M4A entries so codec/ffmpeg issues report together.
                raw_cfgs: list[ExportConfig] = []
                if isinstance(exports, ExportConfig):
                    raw_cfgs = [exports]
                elif isinstance(exports, Sequence) and not isinstance(exports, (str, bytes)):
                    raw_cfgs = [c for c in exports if isinstance(c, ExportConfig)]
                for idx, cfg in enumerate(raw_cfgs):
                    if cfg.format == ExportFormat.M4A:
                        _check_m4a(
                            bitrate=str(cfg.resolved_quality or m4a_bitrate),
                            codec=m4a_codec,
                            max_peak_dbfs=m4a_max_peak_dbfs,
                            location=f"export.exports[{idx}]",
                        )
            else:
                for _, filename, cfg, _ in (*mix_plan, *stem_plan, *bus_plan):
                    if cfg.format == ExportFormat.M4A:
                        _check_m4a(
                            bitrate=str(cfg.resolved_quality or m4a_bitrate),
                            codec=m4a_codec,
                            max_peak_dbfs=m4a_max_peak_dbfs,
                            location=f"export.m4a({filename})",
                        )

        return report

    def _render_mix_graph(
        self,
        tl: Timeline,
        total: int,
        *,
        bus_order: list[str],
        mod_entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
        audible_tracks: set[str] | None = None,
        needed_tracks: set[str] | None = None,
        audible_buses: set[str] | None = None,
        needed_buses: set[str] | None = None,
        post_master_fx: FXChain | None = None,
        out_curves: dict[str, Any] | None = None,
    ) -> tuple[AudioBuffer, dict[str, AudioBuffer], dict[str, AudioBuffer]]:
        """Render tracks, sidechains, buses/auxes, and pre-master FX into ``mix_raw``."""
        del bus_order
        if mod_entries is None:
            mod_entries = self._collect_modulation_entries(
                tl, post_master_fx=post_master_fx
            )
        render_order = self._render_order(tl, entries=mod_entries)

        # Validate sidechain targets/triggers up front.
        for sc in self.sidechains:
            if self._resolve_sidechain_target_node(sc.target) is None:
                raise ValueError(
                    f"Sidechain route targets unknown Track/Bus '{sc.target}'."
                )
            trig_kind, trig_val = self._parse_trigger_spec(
                sc.trigger, trigger_tap=sc.trigger_tap, default_track_tap="post_fx"
            )
            if trig_kind == "unknown" or (
                trig_kind in ("pre_fx", "post_fx") and str(trig_val) not in self.tracks
            ) or (trig_kind == "bus" and str(trig_val) not in self.buses):
                raise ValueError(
                    f"Sidechain route uses unknown trigger Track/Bus '{sc.trigger}'."
                )

        # Solo-in-Place across both Tracks and Buses (including VCA mute/solo).
        solo_tracks = {
            name for name in self.tracks if self._is_effectively_soloed("track", name)
        }
        solo_buses = {
            name for name in self.buses if self._is_effectively_soloed("bus", name)
        }
        any_solo = bool(solo_tracks or solo_buses)
        active_tracks: set[str]
        active_buses: set[str]
        tracks_to_master: set[str]
        buses_to_master: set[str]
        if needed_tracks is not None or needed_buses is not None:
            active_tracks = (
                set(needed_tracks)
                if needed_tracks is not None
                else {
                    n
                    for n in self.tracks
                    if not self._is_effectively_muted("track", n)
                }
            )
            active_buses = (
                set(needed_buses)
                if needed_buses is not None
                else {
                    n
                    for n in self.buses
                    if not self._is_effectively_muted("bus", n)
                }
            )
            tracks_to_master = (
                set(audible_tracks) if audible_tracks is not None else set(active_tracks)
            )
            buses_to_master = (
                set(audible_buses) if audible_buses is not None else set(active_buses)
            )
        elif not any_solo:
            active_tracks = {
                n for n in self.tracks if not self._is_effectively_muted("track", n)
            }
            active_buses = {
                n for n in self.buses if not self._is_effectively_muted("bus", n)
            }
            tracks_to_master = set(active_tracks)
            buses_to_master = set(active_buses)
        else:
            fwd: dict[tuple[str, str], set[tuple[str, str]]] = {}
            rev: dict[tuple[str, str], set[tuple[str, str]]] = {}

            def _add_flow(u: tuple[str, str], v: tuple[str, str]) -> None:
                fwd.setdefault(u, set()).add(v)
                rev.setdefault(v, set()).add(u)

            for t_name, t in self.tracks.items():
                if self._is_effectively_muted("track", t_name):
                    continue
                if t.bus != "master" and t.bus in self.buses and not self.buses[t.bus].is_aux:
                    _add_flow(("track", t_name), ("bus", t.bus))
                for send in _normalize_sends(t.sends).values():
                    if not send.sidechain_only and send.target in self.buses:
                        _add_flow(("track", t_name), ("bus", send.target))
            for b_name, b in self.buses.items():
                if self._is_effectively_muted("bus", b_name):
                    continue
                if b.output_bus is not None and b.output_bus != "master" and b.output_bus in self.buses:
                    _add_flow(("bus", b_name), ("bus", b.output_bus))
                for send in _normalize_sends(b.sends).values():
                    if not send.sidechain_only and send.target in self.buses:
                        _add_flow(("bus", b_name), ("bus", send.target))

            upstream_of_solo_bus: set[tuple[str, str]] = set()
            q = [
                ("bus", bn)
                for bn in solo_buses
                if not self._is_effectively_muted("bus", bn)
            ]
            while q:
                cur = q.pop()
                for prev in rev.get(cur, ()):
                    if prev not in upstream_of_solo_bus:
                        upstream_of_solo_bus.add(prev)
                        q.append(prev)

            downstream_of_solo: set[tuple[str, str]] = set()
            q2 = [
                *(
                    ("track", tn)
                    for tn in solo_tracks
                    if not self._is_effectively_muted("track", tn)
                ),
                *(
                    ("bus", bn)
                    for bn in solo_buses
                    if not self._is_effectively_muted("bus", bn)
                ),
            ]
            while q2:
                cur = q2.pop()
                for nxt in fwd.get(cur, ()):
                    if nxt not in downstream_of_solo:
                        downstream_of_solo.add(nxt)
                        q2.append(nxt)

            active_tracks = {
                n
                for n in self.tracks
                if not self._is_effectively_muted("track", n)
                and (
                    n in solo_tracks
                    or ("track", n) in upstream_of_solo_bus
                )
            }
            active_buses = {
                n
                for n in self.buses
                if not self._is_effectively_muted("bus", n)
                and (
                    n in solo_buses
                    or ("bus", n) in upstream_of_solo_bus
                    or ("bus", n) in downstream_of_solo
                )
            }
            tracks_to_master = {n for n in active_tracks if n in solo_tracks}
            buses_to_master = {
                n
                for n in active_buses
                if n in solo_buses or ("bus", n) in downstream_of_solo
            }

        rendered_stems: dict[str, AudioBuffer] = {}
        rendered_post_fx: dict[str, AudioBuffer] = {}
        rendered_buses: dict[str, AudioBuffer] = {}
        source_cache: dict[str, AudioBuffer] = {}
        bus_accum: dict[str, np.ndarray] = {
            b_name: np.zeros((CHANNELS, total), dtype=np.float32)
            for b_name in self.buses
        }
        sidechain_trigger_accum_arr: dict[str, np.ndarray] = {}
        sidechain_trigger_accum: dict[str, AudioBuffer] = {}
        mix_raw_arr = np.zeros((CHANNELS, total), dtype=np.float32)

        param_curves: dict[tuple[Any, ...], np.ndarray] = {}
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}

        def _refresh_curves_for(nodes: set[tuple[str, str]]) -> None:
            p_c, f_c = self._build_curves(
                tl,
                total,
                source_cache=source_cache,
                entries=mod_entries,
                post_master_fx=post_master_fx,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                target_nodes=nodes,
            )
            param_curves.update(p_c)
            fx_curves.update(f_c)

        def _param_curve(
            owner_kind: str, owner: str, category: str, extra: Any = None
        ) -> np.ndarray | None:
            return param_curves.get((owner_kind, owner, category, extra))

        def _apply_width_only(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_width: float,
            *,
            width_automation: AutomationLane | None = None,
        ) -> AudioBuffer:
            w_curve = _param_curve(owner_kind, owner, "width")
            if w_curve is not None:
                buf = apply_width_curve(buf, w_curve)
            elif width_automation is not None:
                buf = apply_width_automation(buf, width_automation, tl)
            elif abs(float(static_width) - 1.0) > 1e-6:
                buf = buf.apply_width(static_width)
            return buf

        def _apply_width_pan(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_width: float,
            static_pan: float,
            *,
            pan_automation: AutomationLane | None = None,
            width_automation: AutomationLane | None = None,
        ) -> AudioBuffer:
            buf = _apply_width_only(
                buf,
                owner_kind,
                owner,
                static_width,
                width_automation=width_automation,
            )
            p_curve = _param_curve(owner_kind, owner, "pan")
            if p_curve is not None:
                buf = apply_pan_curve(buf, p_curve)
            elif pan_automation is not None:
                buf = apply_pan_automation(buf, pan_automation, tl)
            elif abs(float(static_pan)) > 1e-6:
                buf = buf.apply_pan(static_pan)
            return buf

        def _send_curve(owner_kind: str, owner: str, target: str) -> np.ndarray | None:
            curve = _param_curve(owner_kind, owner, "send", target)
            if curve is not None:
                return curve
            low = str(target).lower()
            for (k, o, category, extra), arr in param_curves.items():
                if (
                    k == owner_kind
                    and o == owner
                    and category == "send"
                    and str(extra).lower() == low
                ):
                    return arr
            return None

        def _send_pan_curve(
            owner_kind: str, owner: str, target: str
        ) -> np.ndarray | None:
            curve = _param_curve(owner_kind, owner, "send_pan", target)
            if curve is not None:
                return curve
            low = str(target).lower()
            for (k, o, category, extra), arr in param_curves.items():
                if (
                    k == owner_kind
                    and o == owner
                    and category == "send_pan"
                    and str(extra).lower() == low
                ):
                    return arr
            return None

        def _apply_send_gain(
            src: AudioBuffer,
            owner_kind: str,
            owner: str,
            route: SendRoute,
        ) -> AudioBuffer:
            curve = _send_curve(owner_kind, owner, route.target)
            if curve is not None:
                c64 = curve.astype(np.float64)
                gain = np.where(
                    np.isfinite(c64) & (c64 > -120.0), np.power(10.0, c64 / 20.0), 0.0
                )
                out = AudioBuffer(
                    (src.data.astype(np.float64) * gain[np.newaxis, :]).astype(
                        np.float32
                    )
                )
            elif not np.isfinite(route.gain_db) or route.gain_db <= -120.0:
                return AudioBuffer.silence(src.num_samples)
            elif abs(route.gain_db) > 1e-12:
                out = src.apply_gain_db(route.gain_db)
            else:
                out = src
            pan_curve = _send_pan_curve(owner_kind, owner, route.target)
            if pan_curve is not None:
                out = apply_pan_curve(out, pan_curve)
            elif route.pan is not None:
                out = out.apply_pan(route.pan)
            return out

        def _effective_sends(
            owner_kind: str, owner: str, configured: Any
        ) -> dict[str, SendRoute]:
            out = _normalize_sends(configured)
            existing_lower = {k.lower(): k for k in out}
            for key in param_curves:
                k, o, category, extra = key
                if k == owner_kind and o == owner and category in ("send", "send_pan"):
                    target = str(extra)
                    if target.lower() not in existing_lower:
                        out[target] = SendRoute(target=target, gain_db=0.0)
                        existing_lower[target.lower()] = target
            return out

        def _apply_trim_param(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_trim_db: float,
        ) -> AudioBuffer:
            curve = _param_curve(owner_kind, owner, "trim_db")
            if curve is None and owner_kind == "track":
                curve = _param_curve("track", owner, "gain_db")
            if curve is not None:
                return apply_gain_db_curve(buf, curve)
            if abs(float(static_trim_db)) > 1e-12:
                return buf.apply_gain_db(float(static_trim_db))
            return buf

        def _apply_fader_param(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_fader_db: float,
        ) -> AudioBuffer:
            curve = _param_curve(owner_kind, owner, "fader_db")
            if curve is None and owner_kind == "bus":
                curve = _param_curve("bus", owner, "gain_db")
            vcas = self._vca_groups_for(owner_kind, owner)
            if not vcas:
                if curve is not None:
                    return apply_gain_db_curve(buf, curve)
                if abs(float(static_fader_db)) > 1e-12:
                    return buf.apply_gain_db(float(static_fader_db))
                return buf
            combined: float | np.ndarray = (
                curve.astype(np.float64)
                if curve is not None
                else float(static_fader_db)
            )
            for vca in vcas:
                v_curve = _param_curve("vca", vca.name, "fader_db")
                v_val: float | np.ndarray = (
                    v_curve.astype(np.float64)
                    if v_curve is not None
                    else float(vca.fader_db)
                )
                if vca.volume_automation is not None and vca.volume_automation.points:
                    v_auto = vca.volume_automation.evaluate(
                        tl, total, default=0.0
                    ).astype(np.float64)
                    v_val = v_val + v_auto
                combined = combined + v_val
            if isinstance(combined, np.ndarray):
                return apply_gain_db_curve(buf, combined)
            if abs(float(combined)) > 1e-12:
                return buf.apply_gain_db(float(combined))
            return buf

        def _accum_inplace(dst: np.ndarray, src: AudioBuffer) -> None:
            n = min(dst.shape[1], src.num_samples)
            if n > 0:
                dst[:, :n] += src.data[:, :n]

        def _resolve_sidechain_trigger(route: SidechainRoute) -> AudioBuffer | None:
            if route.trigger in sidechain_trigger_accum and route.trigger_tap is None:
                return sidechain_trigger_accum[route.trigger]
            kind, val = self._parse_trigger_spec(
                route.trigger,
                trigger_tap=route.trigger_tap,
                default_track_tap="post_fx",
            )
            if (
                kind == "post_fx"
                and route.trigger_tap is None
                and not str(route.trigger).lower().startswith(("post_fx:", "post:"))
                and str(val) in rendered_stems
            ):
                return rendered_stems[str(val)]
            return self._trigger_buffer(
                route.trigger,
                total,
                source_cache=source_cache,
                tl=tl,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                trigger_tap=route.trigger_tap,
                default_track_tap="post_fx",
            )

        # Pre-evaluate VCA group modulation curves before processing member tracks/buses.
        if self.vca_groups:
            _refresh_curves_for({("vca", v_name) for v_name in self.vca_groups})

        # Process Tracks and Buses in unified cycle-checked DAG topological order.
        for node_kind, node_name in render_order:
            if node_kind == "track":
                if node_name not in active_tracks:
                    continue
                track = self.tracks[node_name]
                _refresh_curves_for({("track", node_name)})
                has_synth_mod = any(
                    k == "track" and o == node_name and cat == "synth"
                    for (k, o, cat, _) in param_curves
                )
                used_frozen_source = False
                used_frozen_fx = False
                if track.is_frozen and track.frozen_audio is not None:
                    fs = track.freeze_state
                    cur_fp = track_freeze_fingerprint(self, track, fs.mode) if fs is not None else None
                    if fs is not None and (fs.fingerprint is None or cur_fp == fs.fingerprint):
                        aligned = track.frozen_audio.pad_or_trim(total)
                        used_frozen_source = True
                        used_frozen_fx = fs.mode == "pre_fader"
                        if not used_frozen_fx:
                            source_cache[node_name] = aligned
                    else:
                        track.freeze_state = None
                if not used_frozen_source:
                    if node_name in source_cache and not has_synth_mod:
                        aligned = source_cache[node_name]
                    else:
                        aligned = self._assemble_track_source(
                            track, tl, total, param_curves
                        )
                        if not has_synth_mod:
                            source_cache[node_name] = aligned
                if not used_frozen_fx:
                    # Pre-insert input trim (trim_db; legacy track gain_db aliases here).
                    aligned = _apply_trim_param(
                        aligned, "track", node_name, track.trim_db
                    )
                    if track.fx is not None:
                        aligned = track.fx.process(
                            aligned,
                            param_curves=self._fx_curves_for(
                                fx_curves, "track", node_name
                            ),
                            timeline=tl,
                        ).pad_or_trim(total)
                    if track.phase_invert:
                        aligned = AudioBuffer(-aligned.data)
                rendered_post_fx[node_name] = aligned.pad_or_trim(total)
                # Pre-fader tap: post-inserts/FX/phase, before post-insert fader/width/pan/volume.
                pre_fader = aligned
                track_sends = _effective_sends("track", node_name, track.sends)
                needs_unpanned_post_fader = any(
                    (not s.pre_fader)
                    and (
                        s.pan is not None
                        or _send_pan_curve("track", node_name, s.target) is not None
                    )
                    for s in track_sends.values()
                )
                faded = _apply_fader_param(aligned, "track", node_name, track.fader_db)
                post_fader_unpanned: AudioBuffer | None = None
                if needs_unpanned_post_fader:
                    post_fader_unpanned = _apply_width_only(
                        faded,
                        "track",
                        node_name,
                        track.width,
                        width_automation=track.width_automation,
                    )
                aligned = _apply_width_pan(
                    faded,
                    "track",
                    node_name,
                    track.width,
                    track.pan,
                    pan_automation=track.pan_automation,
                    width_automation=track.width_automation,
                )
                if track.volume_automation is not None:
                    aligned = apply_volume_automation(
                        aligned, track.volume_automation, tl
                    )
                    if post_fader_unpanned is not None:
                        post_fader_unpanned = apply_volume_automation(
                            post_fader_unpanned, track.volume_automation, tl
                        )
                sections = self.playlist.sections
                for ac in self._merged_clips(track):
                    if not isinstance(ac, AutomationClip) or ac.mute:
                        continue
                    clip_start = float(ac.start_beat)
                    clip_end = float(ac.end_beat)
                    spans = sections.active_spans(clip_start, clip_end)
                    if not spans or not ac.lane.points:
                        continue
                    legacy_cat = self._legacy_clip_category(node_name, ac.target)
                    if legacy_cat is None:
                        continue
                    if len(spans) == 1 and spans[0] == (clip_start, clip_end):
                        lane = ac.lane.slice(0.0, float(ac.length_beats), tl).shift(
                            clip_start
                        )
                        if not lane.points:
                            continue
                        if legacy_cat == "volume":
                            aligned = apply_volume_automation(aligned, lane, tl)
                            if post_fader_unpanned is not None:
                                post_fader_unpanned = apply_volume_automation(
                                    post_fader_unpanned, lane, tl
                                )
                        elif legacy_cat == "pan":
                            aligned = apply_pan_automation(aligned, lane, tl)
                    else:
                        if not ac.lane.points:
                            continue
                        out_data = aligned.data.copy()
                        unpanned_data = (
                            post_fader_unpanned.data.copy()
                            if post_fader_unpanned is not None
                            else None
                        )
                        n_samp = aligned.num_samples
                        for span_lo, span_hi in spans:
                            s0 = max(0, min(n_samp, tl.beats_to_samples(span_lo)))
                            s1 = max(s0, min(n_samp, tl.beats_to_samples(span_hi)))
                            if s1 <= s0:
                                continue
                            span_lane = ac.lane.slice(
                                span_lo - clip_start, span_hi - clip_start, tl
                            ).shift(span_lo)
                            if not span_lane.points:
                                continue
                            if legacy_cat == "volume":
                                db_curve = span_lane.evaluate(tl, n_samp, default=0.0)
                                lin = (10.0 ** (db_curve[s0:s1] / 20.0)).astype(
                                    np.float32
                                )
                                out_data[:, s0:s1] *= lin[np.newaxis, :]
                                if unpanned_data is not None:
                                    unpanned_data[:, s0:s1] *= lin[np.newaxis, :]
                            elif legacy_cat == "pan":
                                pan_curve = np.clip(
                                    span_lane.evaluate(tl, n_samp, default=0.0),
                                    -1.0,
                                    1.0,
                                )[s0:s1]
                                angles = (pan_curve + 1.0) * (np.pi / 4.0)
                                gl = (np.cos(angles) * np.sqrt(2.0)).astype(np.float32)
                                gr = (np.sin(angles) * np.sqrt(2.0)).astype(np.float32)
                                out_data[0, s0:s1] *= gl
                                out_data[1, s0:s1] *= gr
                        aligned = AudioBuffer(out_data)
                        if unpanned_data is not None:
                            post_fader_unpanned = AudioBuffer(unpanned_data)

                effective_sends = _effective_sends("track", node_name, track.sends)
                has_pre_fader_send = any(
                    send.pre_fader for send in effective_sends.values()
                )
                aligned = aligned.pad_or_trim(total)
                pre_fader_aligned = (
                    pre_fader.pad_or_trim(total) if has_pre_fader_send else None
                )
                if post_fader_unpanned is not None:
                    post_fader_unpanned = post_fader_unpanned.pad_or_trim(total)
                for route in self.sidechains:
                    if self._resolve_sidechain_target_node(route.target) == (
                        "track",
                        node_name,
                    ):
                        trig = _resolve_sidechain_trigger(route)
                        if trig is not None:
                            aligned = self._apply_sidechain_route(
                                aligned, trig, route, total
                            )
                            if pre_fader_aligned is not None:
                                pre_fader_aligned = self._apply_sidechain_route(
                                    pre_fader_aligned, trig, route, total
                                )
                            if post_fader_unpanned is not None:
                                post_fader_unpanned = self._apply_sidechain_route(
                                    post_fader_unpanned, trig, route, total
                                )

                rendered_stems[node_name] = aligned
                is_audible = audible_tracks is None or node_name in audible_tracks

                for send in track_sends.values():
                    target_bus = self.buses.get(send.target)
                    if target_bus is None:
                        raise ValueError(
                            f"Track '{node_name}' sends to unknown Bus '{send.target}'."
                        )
                    if self._is_effectively_muted("bus", send.target):
                        continue
                    has_indep_pan = (
                        send.pan is not None
                        or _send_pan_curve("track", node_name, send.target) is not None
                    )
                    if send.pre_fader:
                        src = pre_fader_aligned
                    elif has_indep_pan and post_fader_unpanned is not None:
                        src = post_fader_unpanned
                    else:
                        src = aligned
                    scaled = _apply_send_gain(src, "track", node_name, send)
                    if send.sidechain_only:
                        cur = sidechain_trigger_accum_arr.get(send.target)
                        if cur is None:
                            cur = np.zeros((CHANNELS, total), dtype=np.float32)
                            sidechain_trigger_accum_arr[send.target] = cur
                        _accum_inplace(cur, scaled)
                        sidechain_trigger_accum[send.target] = AudioBuffer(cur)
                    elif send.target in active_buses and (
                        is_audible
                        or (audible_buses is not None and send.target not in audible_buses)
                    ):
                        _accum_inplace(bus_accum[send.target], scaled)

                if (
                    track.bus != "master"
                    and track.bus in self.buses
                    and not self.buses[track.bus].is_aux
                ):
                    if track.bus in active_buses and (
                        is_audible
                        or (audible_buses is not None and track.bus not in audible_buses)
                    ):
                        _accum_inplace(bus_accum[track.bus], aligned)
                elif track.bus == "master":
                    if node_name in tracks_to_master:
                        _accum_inplace(mix_raw_arr, aligned)
                else:
                    target_bus = self.buses.get(track.bus)
                    if target_bus is None:
                        raise ValueError(
                            f"Track '{node_name}' routes to unknown Bus '{track.bus}'."
                        )
                    if target_bus.is_aux:
                        raise ValueError(
                            f"Track '{node_name}' cannot route main output to Aux bus '{track.bus}'."
                        )
                    if track.bus in active_buses:
                        _accum_inplace(bus_accum[track.bus], aligned)
            else:
                b_name = node_name
                bus = self.buses[b_name]
                b_buf = AudioBuffer._from_trusted(bus_accum.pop(b_name))
                if b_name not in active_buses or self._is_effectively_muted(
                    "bus", b_name
                ):
                    continue
                b_is_audible = audible_buses is None or b_name in audible_buses
                _refresh_curves_for({("bus", b_name)})
                # Bus strip aligned with Track: trim_db -> FX -> phase_invert -> pre-fader tap -> fader_db -> width/pan -> volume automation.
                b_buf = _apply_trim_param(b_buf, "bus", b_name, bus.trim_db)
                if bus.fx is not None:
                    b_buf = bus.fx.process(
                        b_buf,
                        param_curves=self._fx_curves_for(fx_curves, "bus", b_name),
                        timeline=tl,
                        sidechain_trigger=sidechain_trigger_accum.get(b_name),
                    ).pad_or_trim(total)
                if bus.phase_invert:
                    b_buf = AudioBuffer(-b_buf.data)
                bus_pre_fader = b_buf
                bus_sends = _effective_sends("bus", b_name, bus.sends)
                bus_needs_unpanned_post_fader = any(
                    (not s.pre_fader)
                    and (
                        s.pan is not None
                        or _send_pan_curve("bus", b_name, s.target) is not None
                    )
                    for s in bus_sends.values()
                )
                b_faded = _apply_fader_param(b_buf, "bus", b_name, bus.fader_db)
                bus_post_fader_unpanned: AudioBuffer | None = None
                if bus_needs_unpanned_post_fader:
                    bus_post_fader_unpanned = _apply_width_only(
                        b_faded,
                        "bus",
                        b_name,
                        bus.width,
                        width_automation=bus.width_automation,
                    )
                b_buf = _apply_width_pan(
                    b_faded,
                    "bus",
                    b_name,
                    bus.width,
                    bus.pan,
                    pan_automation=bus.pan_automation,
                    width_automation=bus.width_automation,
                )
                if bus.volume_automation is not None:
                    b_buf = apply_volume_automation(b_buf, bus.volume_automation, tl)
                    if bus_post_fader_unpanned is not None:
                        bus_post_fader_unpanned = apply_volume_automation(
                            bus_post_fader_unpanned, bus.volume_automation, tl
                        )

                for route in self.sidechains:
                    if self._resolve_sidechain_target_node(route.target) == (
                        "bus",
                        b_name,
                    ):
                        trig = _resolve_sidechain_trigger(route)
                        if trig is not None:
                            b_buf = self._apply_sidechain_route(
                                b_buf, trig, route, total
                            )
                            if bus_post_fader_unpanned is not None:
                                bus_post_fader_unpanned = self._apply_sidechain_route(
                                    bus_post_fader_unpanned, trig, route, total
                                )

                rendered_buses[b_name] = b_buf

                for send in bus_sends.values():
                    if send.target == "master":
                        continue
                    target_bus = self.buses.get(send.target)
                    if target_bus is None:
                        raise ValueError(
                            f"Bus '{b_name}' sends to unknown Bus '{send.target}'."
                        )
                    if self._is_effectively_muted("bus", send.target):
                        continue
                    has_indep_pan = (
                        send.pan is not None
                        or _send_pan_curve("bus", b_name, send.target) is not None
                    )
                    if send.pre_fader:
                        src = bus_pre_fader
                    elif has_indep_pan and bus_post_fader_unpanned is not None:
                        src = bus_post_fader_unpanned
                    else:
                        src = b_buf
                    scaled = _apply_send_gain(src, "bus", b_name, send)
                    if send.sidechain_only:
                        cur = sidechain_trigger_accum_arr.get(send.target)
                        if cur is None:
                            cur = np.zeros((CHANNELS, total), dtype=np.float32)
                            sidechain_trigger_accum_arr[send.target] = cur
                        _accum_inplace(cur, scaled)
                        sidechain_trigger_accum[send.target] = AudioBuffer(cur)
                    elif send.target in active_buses and (
                        b_is_audible
                        or (audible_buses is not None and send.target not in audible_buses)
                    ):
                        _accum_inplace(bus_accum[send.target], scaled)

                out_target = bus.output_bus
                if out_target is None or out_target == "master":
                    if b_name in buses_to_master:
                        _accum_inplace(mix_raw_arr, b_buf)
                elif out_target in active_buses and (
                    b_is_audible
                    or (audible_buses is not None and out_target not in audible_buses)
                ):
                    _accum_inplace(bus_accum[out_target], b_buf)

        # 5a. Refresh master/post_master curves and apply optional Pre-Master Bus FX
        mix_raw = AudioBuffer._from_trusted(mix_raw_arr)
        _refresh_curves_for({("master", "master"), ("post_master", "post_master")})
        if out_curves is not None:
            out_curves["param"] = param_curves
            out_curves["fx"] = fx_curves
        if self.master_fx is not None:
            mix_raw = self.master_fx.process(
                mix_raw,
                param_curves=self._fx_curves_for(fx_curves, "master", "master"),
                timeline=tl,
            ).pad_or_trim(total)

        return mix_raw, rendered_stems, rendered_buses

    def _resolve_preview_range(
        self,
        *,
        section: str | None,
        bars: tuple[float, float] | None,
        beats: tuple[float, float] | None,
        tl: Timeline,
    ) -> tuple[float, float]:
        """Validate and resolve preview range selectors into ``(start_beat, end_beat)``."""
        provided = sum(x is not None for x in (section, bars, beats))
        if provided > 1:
            raise ValueError(
                "render_preview() accepts at most one of 'section', 'bars', or 'beats'"
            )
        if section is not None:
            sec = self.playlist.sections.get(section)
            start_beat = float(sec.start_beat)
            end_beat = float(sec.end_beat)
        elif bars is not None:
            if len(bars) != 2:
                raise ValueError(
                    f"render_preview() bars must be a (start, end) pair, got {bars!r}"
                )
            b0, b1 = float(bars[0]), float(bars[1])
            if b0 < 0.0:
                raise ValueError(f"render_preview() bars start must be >= 0, got {b0}")
            if b1 <= b0:
                raise ValueError(
                    f"render_preview() bars requires end > start, got ({b0}, {b1})"
                )
            start_beat = float(tl._bars_to_beats(b0))
            end_beat = float(tl._bars_to_beats(b1))
        elif beats is not None:
            if len(beats) != 2:
                raise ValueError(
                    f"render_preview() beats must be a (start, end) pair, got {beats!r}"
                )
            start_beat, end_beat = float(beats[0]), float(beats[1])
            if start_beat < 0.0:
                raise ValueError(
                    f"render_preview() beats start must be >= 0, got {start_beat}"
                )
            if end_beat <= start_beat:
                raise ValueError(
                    f"render_preview() beats requires end > start, got ({start_beat}, {end_beat})"
                )
        else:
            start_beat = 0.0
            end_beat = float(tl._bars_to_beats(self.bars))
            if end_beat <= start_beat:
                raise ValueError(
                    f"Session has non-positive duration ({self.bars} bars)"
                )
        return start_beat, end_beat

    def _rebase_tempo_points(
        self, ws: float, we: float
    ) -> tuple[float, list[tuple[float, float]]]:
        """Rebase ``(self.bpm, self.tempo_points)`` onto ``[ws, we]`` starting at beat 0."""
        if not self.tempo_points:
            return float(self.bpm), []
        pts = sorted((float(b), float(v)) for b, v in self.tempo_points)
        if pts[0][0] > 0.0:
            pts.insert(0, (0.0, float(self.bpm)))

        def _bpm_at(beat: float, *, side: Literal["left", "right"]) -> float:
            if beat <= pts[0][0]:
                if side == "right":
                    last = 0
                    while last + 1 < len(pts) and pts[last + 1][0] <= beat:
                        last += 1
                    return pts[last][1]
                return pts[0][1]
            if beat >= pts[-1][0]:
                return pts[-1][1]
            # Handle exact knot matches (including step tempo changes where b0 == b1).
            exact = [i for i, (b, _) in enumerate(pts) if abs(b - beat) <= 1e-12]
            if exact:
                return pts[exact[-1] if side == "right" else exact[0]][1]
            for i in range(len(pts) - 1):
                b0, v0 = pts[i]
                b1, v1 = pts[i + 1]
                if b0 < beat < b1:
                    frac = (beat - b0) / (b1 - b0)
                    return v0 + frac * (v1 - v0)
            return pts[-1][1]

        bpm_start = _bpm_at(ws, side="right")
        bpm_end = _bpm_at(we, side="left")
        rebased: list[tuple[float, float]] = [(0.0, bpm_start)]
        for b, v in pts:
            if ws < b < we:
                rebased.append((b - ws, v))
        rebased.append((we - ws, bpm_end))
        if all(abs(v - bpm_start) <= 1e-9 for _, v in rebased):
            return bpm_start, []
        return bpm_start, rebased

    def _resolve_preview_routing(
        self,
        tracks: Sequence[str] | None,
        tl: Timeline,
    ) -> tuple[set[str], set[str], set[str], set[str]]:
        """Resolve ``(audible_tracks, needed_tracks, audible_buses, needed_buses)``."""
        if tracks is None:
            any_solo = any(
                self._is_effectively_soloed("track", name) for name in self.tracks
            )
            audible_tracks = {
                name
                for name in self.tracks
                if not self._is_effectively_muted("track", name)
                and (not any_solo or self._is_effectively_soloed("track", name))
            }
            needed_tracks = set(audible_tracks)
            audible_buses = {
                name
                for name in self.buses
                if not self._is_effectively_muted("bus", name)
            }
            needed_buses = set(audible_buses)
            return audible_tracks, needed_tracks, audible_buses, needed_buses

        selected_list = [tracks] if isinstance(tracks, str) else [str(n) for n in tracks]
        for name in selected_list:
            if name not in self.tracks:
                available = ", ".join(self.tracks) or "(none)"
                raise KeyError(
                    f"Unknown track '{name}' in render_preview(tracks=...). "
                    f"Available: {available}"
                )

        audible_tracks = {
            name
            for name in selected_list
            if not self._is_effectively_muted("track", name)
        }
        mod_entries = self._collect_modulation_entries(tl)

        # Collect sends driven by modulation/automation routes as well as static sends.
        mod_sends: dict[tuple[str, str], set[str]] = {}
        env_triggers: dict[tuple[str, str], set[str]] = {}
        for ctx_kind, ctx_owner, route in mod_entries:
            if not route.enabled:
                continue
            try:
                okind, owner, cat, extra = self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                )
            except ValueError:
                continue
            if cat == "send" and str(extra) in self.buses:
                mod_sends.setdefault((okind, owner), set()).add(str(extra))
            if (
                isinstance(route.source, EnvelopeFollower)
                and isinstance(route.trigger, str)
                and route.trigger in self.tracks
            ):
                env_triggers.setdefault((okind, owner), set()).add(route.trigger)

        # 1. Reachable audible buses from audible_tracks.
        audible_buses: set[str] = set()
        queue: list[str] = []
        for tname in audible_tracks:
            t = self.tracks[tname]
            if (
                t.bus != "master"
                and t.bus in self.buses
                and not self.buses[t.bus].is_aux
                and not self.buses[t.bus].mute
                and t.bus not in audible_buses
            ):
                audible_buses.add(t.bus)
                queue.append(t.bus)
            for send in _normalize_sends(t.sends).values():
                if (
                    not send.sidechain_only
                    and send.target in self.buses
                    and not self.buses[send.target].mute
                    and send.target not in audible_buses
                ):
                    audible_buses.add(send.target)
                    queue.append(send.target)
            for target_b in mod_sends.get(("track", tname), ()):
                if not self.buses[target_b].mute and target_b not in audible_buses:
                    audible_buses.add(target_b)
                    queue.append(target_b)

        while queue:
            bname = queue.pop()
            b = self.buses[bname]
            if (
                b.output_bus is not None
                and b.output_bus != "master"
                and b.output_bus in self.buses
                and not self.buses[b.output_bus].mute
                and b.output_bus not in audible_buses
            ):
                audible_buses.add(b.output_bus)
                queue.append(b.output_bus)
            for send in _normalize_sends(b.sends).values():
                if (
                    not send.sidechain_only
                    and send.target in self.buses
                    and not self.buses[send.target].mute
                    and send.target not in audible_buses
                ):
                    audible_buses.add(send.target)
                    queue.append(send.target)
            for target_b in mod_sends.get(("bus", bname), ()):
                if not self.buses[target_b].mute and target_b not in audible_buses:
                    audible_buses.add(target_b)
                    queue.append(target_b)

        # 2. Fixed-point closure for sidechain triggers (track/bus), sidechain_only sends,
        #    and EnvelopeFollower triggers.
        needed_tracks = set(audible_tracks)
        needed_buses = set(audible_buses)

        def _add_feeders_of_bus(bus_name: str) -> bool:
            changed_local = False
            for tname, t in self.tracks.items():
                if t.mute or tname in needed_tracks:
                    continue
                feeds = (
                    (t.bus == bus_name and not self.buses[bus_name].is_aux)
                    or any(
                        s.target == bus_name and not s.sidechain_only
                        for s in _normalize_sends(t.sends).values()
                    )
                    or bus_name in mod_sends.get(("track", tname), ())
                )
                if feeds:
                    needed_tracks.add(tname)
                    changed_local = True
            for bname, b in self.buses.items():
                if b.mute or bname in needed_buses:
                    continue
                feeds = (
                    b.output_bus == bus_name
                    or any(
                        s.target == bus_name and not s.sidechain_only
                        for s in _normalize_sends(b.sends).values()
                    )
                    or bus_name in mod_sends.get(("bus", bname), ())
                )
                if feeds:
                    needed_buses.add(bname)
                    changed_local = True
            return changed_local

        changed = True
        while changed:
            changed = False
            for route in self.sidechains:
                if route.target in needed_tracks or route.target in needed_buses:
                    if (
                        route.trigger in self.tracks
                        and not self.tracks[route.trigger].mute
                        and route.trigger not in needed_tracks
                    ):
                        needed_tracks.add(route.trigger)
                        changed = True
                    if (
                        route.trigger in self.buses
                        and not self.buses[route.trigger].mute
                        and route.trigger not in needed_buses
                    ):
                        needed_buses.add(route.trigger)
                        changed = True
            # Trigger-only buses need their feeding tracks/buses rendered.
            for bname in list(needed_buses):
                if bname not in audible_buses and _add_feeders_of_bus(bname):
                    changed = True
            # sidechain_only sends into any needed bus.
            for tname, t in self.tracks.items():
                if t.mute or tname in needed_tracks:
                    continue
                if any(
                    s.sidechain_only and s.target in needed_buses
                    for s in _normalize_sends(t.sends).values()
                ):
                    needed_tracks.add(tname)
                    changed = True
            for bname, b in self.buses.items():
                if b.mute or bname in needed_buses:
                    continue
                if any(
                    s.sidechain_only and s.target in needed_buses
                    for s in _normalize_sends(b.sends).values()
                ):
                    needed_buses.add(bname)
                    changed = True
            # EnvelopeFollower track triggers for any needed track/bus.
            for tname in list(needed_tracks):
                for trig in env_triggers.get(("track", tname), ()):
                    if not self.tracks[trig].mute and trig not in needed_tracks:
                        needed_tracks.add(trig)
                        changed = True
            for bname in list(needed_buses):
                for trig in env_triggers.get(("bus", bname), ()):
                    if not self.tracks[trig].mute and trig not in needed_tracks:
                        needed_tracks.add(trig)
                        changed = True

        return audible_tracks, needed_tracks, audible_buses, needed_buses

    def _slice_automation_lane(
        self,
        lane: AutomationLane | None,
        ws: float,
        we: float,
        tl_orig: Timeline,
    ) -> AutomationLane | None:
        if lane is None:
            return None
        sliced = lane.slice(ws, we, tl_orig)
        if tl_orig.tempo_points and sliced._smooth_source is not None:
            # Avoid evaluating original-beat sliced source against a rebased tempo map.
            sliced._smooth_source = None
            sliced._smooth_points_snapshot = None
        return sliced

    def _window_modulation_route(
        self,
        route: ModulationRoute,
        *,
        ctx_kind: str | None,
        ctx_owner: str | None,
        tl_orig: Timeline,
        render_start_sample: int,
        req_end_sample: int,
        window_total_samples: int,
        needed_tracks: set[str],
        needed_buses: set[str],
        post_master_fx: FXChain | None = None,
        pre_eval_mod_curves: Mapping[str, np.ndarray] | None = None,
        dynamic_mod_names: set[str] | None = None,
    ) -> ModulationRoute | None:
        """Return a windowed copy of ``route`` if its target is active, else ``None``."""
        if not route.enabled:
            return None
        try:
            owner_kind, owner, _, _ = self._resolve_target(
                route.target,
                default_owner_kind=ctx_kind,
                default_owner=ctx_owner,
                post_master_fx=post_master_fx,
            )
        except ValueError:
            return None
        if owner_kind == "track" and owner not in needed_tracks:
            return None
        if owner_kind == "bus" and owner not in needed_buses:
            return None
        if owner_kind == "vca" and owner not in self.vca_groups:
            return None

        new_sample_range: tuple[int, int] | None = None
        if route.sample_range is not None:
            s0 = max(
                0, min(window_total_samples, int(route.sample_range[0]) - render_start_sample)
            )
            s1 = max(
                0, min(window_total_samples, int(route.sample_range[1]) - render_start_sample)
            )
            new_sample_range = (s0, s1)

        src = route.source
        if isinstance(src, EnvelopeFollower):
            trig = route.trigger
            if isinstance(trig, AudioBuffer):
                s0 = max(0, min(trig.num_samples, render_start_sample))
                s1 = max(s0, min(trig.num_samples, req_end_sample))
                trig = AudioBuffer(trig.data[:, s0:s1].copy()).pad_or_trim(
                    window_total_samples
                )
            return replace(route, trigger=trig, sample_range=new_sample_range)

        if isinstance(src, (MacroKnob, ADSRModulator)):
            return replace(route, sample_range=new_sample_range)

        if isinstance(src, (int, float, np.integer, np.floating)):
            return replace(route, sample_range=new_sample_range)

        # Check if source references a registered Session modulator (by object or name).
        reg_mod_name: str | None = None
        if isinstance(src, str) and src in self.modulators:
            reg_mod_name = src
        else:
            for mname, mobj in self.modulators.items():
                if src is mobj:
                    reg_mod_name = mname
                    break

        if reg_mod_name is not None:
            if dynamic_mod_names is not None and reg_mod_name in dynamic_mod_names:
                return replace(route, sample_range=new_sample_range)
            if pre_eval_mod_curves is not None and reg_mod_name in pre_eval_mod_curves:
                src_obj = self.modulators[reg_mod_name]
                effective_mode = route.mode
                if effective_mode is None:
                    effective_mode = (
                        "replace"
                        if isinstance(src_obj, (AutomationLane, MacroKnob))
                        else "add"
                    )
                return replace(
                    route,
                    source=pre_eval_mod_curves[reg_mod_name].copy(),
                    mode=effective_mode,
                    sample_range=new_sample_range,
                )

        # Preserve exact phase/values across the active window by evaluating on tl_orig
        # and slicing [render_start_sample : req_end_sample]. Resolve mode before replacing
        # an AutomationLane with a numpy array so default "replace" semantics are preserved.
        effective_mode = route.mode
        if effective_mode is None:
            effective_mode = (
                "replace" if isinstance(src, (AutomationLane, MacroKnob)) else "add"
            )
        if isinstance(src, np.ndarray):
            arr = np.asarray(src, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                win_arr = np.zeros(window_total_samples, dtype=np.float32)
            else:
                if arr.size < req_end_sample:
                    arr = np.pad(arr, (0, req_end_sample - arr.size), mode="edge")
                win_arr = arr[render_start_sample:req_end_sample].copy()
            return replace(
                route,
                source=win_arr,
                mode=effective_mode,
                sample_range=new_sample_range,
            )

        ctrl = evaluate_modulator(
            src,
            tl_orig,
            req_end_sample,
            trigger=None,
            target=route.target,
        )
        ctrl_arr = np.asarray(ctrl, dtype=np.float32).reshape(-1)
        if ctrl_arr.size < req_end_sample:
            ctrl_arr = np.pad(ctrl_arr, (0, req_end_sample - ctrl_arr.size))
        win_arr = ctrl_arr[render_start_sample:req_end_sample].copy()
        return replace(
            route,
            source=win_arr,
            mode=effective_mode,
            sample_range=new_sample_range,
        )

    def _pre_evaluate_static_modulators(
        self,
        *,
        tl_orig: Timeline,
        render_start_sample: int,
        req_end_sample: int,
        needed_tracks: set[str],
        needed_buses: set[str],
        post_master_fx: FXChain | None = None,
    ) -> tuple[dict[str, np.ndarray], set[str]]:
        """Pre-evaluate timeline-only registered modulators on ``tl_orig`` and slice to the window.

        Returns ``(pre_eval_mod_curves, dynamic_mod_names)`` where dynamic modulators
        (``EnvelopeFollower``, ``ADSRModulator``, ``MacroKnob``, and any downstream
        modulators driven by them) are deferred to live evaluation in ``win_session``.
        """
        if not self.modulators:
            return {}, set()

        mod_id_to_name = {id(m): nm for nm, m in self.modulators.items()}

        def _mod_name(ref: Any) -> str | None:
            if isinstance(ref, str) and ref in self.modulators:
                return ref
            return mod_id_to_name.get(id(ref))

        dynamic_mods: set[str] = {
            nm
            for nm, m in self.modulators.items()
            if isinstance(m, (EnvelopeFollower, ADSRModulator, MacroKnob))
        }

        all_mod_routes: list[ModulatorRoute] = []
        raw_sources: list[tuple[str | None, str | None, ModulationRoute]] = [
            (None, None, r) for r in self.modulations
        ]
        for tname in needed_tracks:
            for r in self.tracks[tname].modulations:
                raw_sources.append(("track", tname, r))
        for bname in needed_buses:
            for r in self.buses[bname].modulations:
                raw_sources.append(("bus", bname, r))

        for ctx_kind, ctx_owner, route in raw_sources:
            if not route.enabled or route.source is None:
                continue
            try:
                okind, owner, _, extra = self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                    post_master_fx=post_master_fx,
                )
            except ValueError:
                continue
            if okind != "mod":
                continue
            all_mod_routes.append(
                ModulatorRoute(
                    source=route.source,
                    target=owner,
                    param=str(extra),
                    depth=float(route.depth),
                    base=route.base,
                    mode=route.mode,
                    enabled=route.enabled,
                    min_value=route.min_value,
                    max_value=route.max_value,
                    target_key=route.target,
                )
            )
            if isinstance(route.source, (EnvelopeFollower, ADSRModulator, MacroKnob)):
                dynamic_mods.add(owner)

        # Propagate dynamic status downstream through mod-to-mod routes.
        changed = True
        while changed:
            changed = False
            for mr in all_mod_routes:
                src_name = _mod_name(mr.source)
                if src_name in dynamic_mods and mr.target not in dynamic_mods:
                    dynamic_mods.add(mr.target)
                    changed = True

        static_registry = {
            nm: m for nm, m in self.modulators.items() if nm not in dynamic_mods
        }
        if not static_registry:
            return {}, dynamic_mods

        static_routes = [
            mr for mr in all_mod_routes if mr.target in static_registry
        ]
        full_curves = evaluate_modulation_graph(
            static_registry,
            static_routes,
            tl_orig,
            req_end_sample,
        )
        sliced_curves: dict[str, np.ndarray] = {}
        for nm, arr in full_curves.items():
            ctrl_arr = np.asarray(arr, dtype=np.float32).reshape(-1)
            if ctrl_arr.size < req_end_sample:
                ctrl_arr = np.pad(ctrl_arr, (0, req_end_sample - ctrl_arr.size))
            sliced_curves[nm] = ctrl_arr[render_start_sample:req_end_sample].copy()
        return sliced_curves, dynamic_mods

    def _build_preview_session(
        self,
        *,
        tl_orig: Timeline,
        render_start_beat: float,
        render_end_beat: float,
        render_start_sample: int,
        req_end_sample: int,
        window_total_samples: int,
        needed_tracks: set[str],
        needed_buses: set[str],
        clear_solo: bool,
        post_master_fx: FXChain | None = None,
    ) -> Session:
        """Build a non-destructive windowed Session for ``[render_start_beat, render_end_beat)``."""
        win_bpm, win_tempo_points = self._rebase_tempo_points(
            render_start_beat, render_end_beat
        )
        win_beats = render_end_beat - render_start_beat
        win_bars = win_beats / float(self.beats_per_bar)

        pre_eval_mod_curves, dynamic_mod_names = self._pre_evaluate_static_modulators(
            tl_orig=tl_orig,
            render_start_sample=render_start_sample,
            req_end_sample=req_end_sample,
            needed_tracks=needed_tracks,
            needed_buses=needed_buses,
            post_master_fx=post_master_fx,
        )

        # Build a temporary Playlist with merged clips for needed_tracks (plus universal
        # AutomationClips from all tracks), propagating Track.follow_chords and keeping
        # spanning clips with any unmuted overlap so Playlist.slice_range() and the
        # windowed session apply consistent interval-level muting regardless of preroll.
        temp_pl = Playlist(
            sections=self.playlist.sections,
            chord_lane=self.playlist.chord_lane,
            key_map=self.playlist.key_map,
        )
        for tname, track in self.tracks.items():
            merged = self._merged_clips(track)
            if not merged:
                continue
            selected_clips: list[Clip] = []
            for clip in merged:
                if clip.mute:
                    continue
                clip_start = float(clip.start_beat)
                clip_end = (
                    float(clip.end_beat_for(tl_orig))
                    if isinstance(clip, AudioClip)
                    else float(clip.end_beat)
                )
                if not self.playlist.sections.has_unmuted_overlap(clip_start, clip_end):
                    continue
                if isinstance(clip, AutomationClip):
                    if tname in needed_tracks:
                        selected_clips.append(clip)
                    elif self._legacy_clip_category(tname, clip.target) is None:
                        # Universal AutomationClip hosted on another track may target
                        # an active track/bus/master/post_master/modulator.
                        try:
                            okind, owner, _, _ = self._resolve_target(
                                clip.target,
                                default_owner_kind="track",
                                default_owner=tname,
                                post_master_fx=post_master_fx,
                            )
                        except ValueError:
                            continue
                        if (
                            (okind == "track" and owner in needed_tracks)
                            or (okind == "bus" and owner in needed_buses)
                            or okind in ("master", "post_master", "mod")
                        ):
                            selected_clips.append(clip)
                elif tname in needed_tracks and not track.is_frozen:
                    if (
                        isinstance(clip, PatternClip)
                        and track.follow_chords
                        and not clip.follow_chords
                    ):
                        selected_clips.append(replace(clip, follow_chords=True))
                    else:
                        selected_clips.append(clip)
            if selected_clips:
                temp_pl.clips_by_track[tname] = selected_clips

        sliced_pl = temp_pl.slice_range(render_start_beat, render_end_beat, tl_orig)

        win_tracks: dict[str, Track] = {}
        for tname in needed_tracks:
            t = self.tracks[tname]
            frozen_hit = False
            frozen_with_fx = False
            if t.is_frozen and t.frozen_audio is not None and t.freeze_state is not None:
                cur_fp = track_freeze_fingerprint(self, t, t.freeze_state.mode)
                if t.freeze_state.fingerprint is None or cur_fp == t.freeze_state.fingerprint:
                    frozen_hit = True
                    frozen_with_fx = t.freeze_state.mode == "pre_fader"
                else:
                    self._invalidate_track_freeze(t)

            sliced_audio: AudioBuffer | None = None
            new_offset = 0
            sliced_freeze_state: TrackFreezeState | None = None
            if frozen_hit and t.frozen_audio is not None and t.freeze_mode is not None:
                sliced_frozen = slice_frozen_buffer(
                    t.frozen_audio, render_start_sample, window_total_samples
                )
                sliced_freeze_state = TrackFreezeState(
                    mode=t.freeze_mode,
                    audio=sliced_frozen,
                    num_samples=int(sliced_frozen.num_samples),
                )
            elif t.audio is not None and t.audio.num_samples > 0:
                rel_offset = int(t.offset_samples) - render_start_sample
                if (
                    rel_offset < window_total_samples
                    and rel_offset + t.audio.num_samples > 0
                ):
                    src_start = max(0, -rel_offset)
                    dst_start = max(0, rel_offset)
                    count = min(
                        t.audio.num_samples - src_start,
                        window_total_samples - dst_start,
                    )
                    if count > 0:
                        sliced_audio = AudioBuffer(
                            t.audio.data[:, src_start : src_start + count].copy()
                        )
                        new_offset = dst_start

            t_mods: list[ModulationRoute] = []
            for r in t.modulations:
                if frozen_hit:
                    try:
                        _, _, rcat, _ = self._resolve_target(
                            r.target,
                            default_owner_kind="track",
                            default_owner=tname,
                        )
                    except ValueError:
                        rcat = ""
                    if rcat == "synth" or (
                        frozen_with_fx and rcat in ("fx", "trim_db", "gain_db")
                    ):
                        continue
                wr = self._window_modulation_route(
                    r,
                    ctx_kind="track",
                    ctx_owner=tname,
                    tl_orig=tl_orig,
                    render_start_sample=render_start_sample,
                    req_end_sample=req_end_sample,
                    window_total_samples=window_total_samples,
                    needed_tracks=needed_tracks,
                    needed_buses=needed_buses,
                    post_master_fx=post_master_fx,
                    pre_eval_mod_curves=pre_eval_mod_curves,
                    dynamic_mod_names=dynamic_mod_names,
                )
                if wr is not None:
                    t_mods.append(wr)

            # Filter sends to buses present in needed_buses.
            filtered_sends = [
                s
                for s in _normalize_sends(t.sends).values()
                if s.target in needed_buses
            ]

            win_clips = list(sliced_pl.clips_by_track.get(tname, []))
            if frozen_hit:
                win_clips = [c for c in win_clips if isinstance(c, AutomationClip)]
                sliced_pl.clips_by_track[tname] = win_clips

            # Clone via dataclasses.replace() so non-windowed fields (e.g. trim_db,
            # fader_db, midi_fx, phase_invert, tuning) are preserved. Pass gain_db=None so
            # replace() does not read the deprecated Track.gain_db property into the
            # gain_db InitVar. Because Track._playlist has init=False, the clone starts
            # detached (_playlist=None) and assigning clips never mutates self.playlist.
            win_track = replace(
                t,
                gain_db=None,
                audio=sliced_audio,
                trim_db=0.0 if frozen_with_fx else float(t.trim_db),
                phase_invert=False if frozen_with_fx else t.phase_invert,
                offset_samples=new_offset,
                fx=None if frozen_with_fx else t.fx,
                bus=t.bus if t.bus in needed_buses else "master",
                sends=filtered_sends,
                volume_automation=self._slice_automation_lane(
                    t.volume_automation, render_start_beat, render_end_beat, tl_orig
                ),
                pan_automation=self._slice_automation_lane(
                    t.pan_automation, render_start_beat, render_end_beat, tl_orig
                ),
                width_automation=self._slice_automation_lane(
                    t.width_automation, render_start_beat, render_end_beat, tl_orig
                ),
                mute=False,
                solo=False if clear_solo else t.solo,
                modulations=t_mods,
                instrument=None if (frozen_hit or sliced_freeze_state is not None) else t.instrument,
                clips=win_clips,
                follow_chords=False,
            )
            win_track.freeze_state = sliced_freeze_state
            win_tracks[tname] = win_track

        win_buses: dict[str, Bus] = {}
        for bname in needed_buses:
            b = self.buses[bname]
            b_mods: list[ModulationRoute] = []
            for r in b.modulations:
                wr = self._window_modulation_route(
                    r,
                    ctx_kind="bus",
                    ctx_owner=bname,
                    tl_orig=tl_orig,
                    render_start_sample=render_start_sample,
                    req_end_sample=req_end_sample,
                    window_total_samples=window_total_samples,
                    needed_tracks=needed_tracks,
                    needed_buses=needed_buses,
                    post_master_fx=post_master_fx,
                    pre_eval_mod_curves=pre_eval_mod_curves,
                    dynamic_mod_names=dynamic_mod_names,
                )
                if wr is not None:
                    b_mods.append(wr)

            filtered_b_sends = [
                s
                for s in _normalize_sends(b.sends).values()
                if s.target in needed_buses or s.target == "master"
            ]
            out_bus = (
                b.output_bus
                if b.output_bus in needed_buses or b.output_bus in (None, "master")
                else None
            )
            win_buses[bname] = replace(
                b,
                gain_db=None,
                sends=filtered_b_sends,
                volume_automation=self._slice_automation_lane(
                    b.volume_automation, render_start_beat, render_end_beat, tl_orig
                ),
                pan_automation=self._slice_automation_lane(
                    b.pan_automation, render_start_beat, render_end_beat, tl_orig
                ),
                width_automation=self._slice_automation_lane(
                    b.width_automation, render_start_beat, render_end_beat, tl_orig
                ),
                mute=False,
                solo=False if clear_solo else b.solo,
                output_bus=out_bus,
                modulations=b_mods,
            )

        win_session_mods: list[ModulationRoute] = []
        for r in self.modulations:
            wr = self._window_modulation_route(
                r,
                ctx_kind=None,
                ctx_owner=None,
                tl_orig=tl_orig,
                render_start_sample=render_start_sample,
                req_end_sample=req_end_sample,
                window_total_samples=window_total_samples,
                needed_tracks=needed_tracks,
                needed_buses=needed_buses,
                post_master_fx=post_master_fx,
                pre_eval_mod_curves=pre_eval_mod_curves,
                dynamic_mod_names=dynamic_mod_names,
            )
            if wr is not None:
                win_session_mods.append(wr)

        # Keep any universal AutomationClips from tracks outside needed_tracks by
        # promoting them into session modulations if they were sliced into sliced_pl.
        win_sidechains = [
            s
            for s in self.sidechains
            if (s.target in needed_tracks or s.target in needed_buses)
            and (s.trigger in needed_tracks or s.trigger in needed_buses)
        ]

        # Ensure sliced_pl only lists tracks that exist in win_tracks (universal
        # AutomationClips from excluded tracks are handled below).
        excluded_auto_clips: list[tuple[str, AutomationClip]] = []
        for tname in list(sliced_pl.clips_by_track):
            if tname not in win_tracks:
                for clip in sliced_pl.clips_by_track.pop(tname):
                    if isinstance(clip, AutomationClip):
                        excluded_auto_clips.append((tname, clip))

        win_meter_map: MeterMap | None = None
        if self.meter_map is not None:
            start_bar, _ = self.meter_map.beats_to_bar_beat(render_start_beat)
            active_mc = self.meter_map.meter_at_beat(render_start_beat)
            shifted_changes: list[MeterChange] = [
                MeterChange(
                    bar=0,
                    numerator=active_mc.numerator,
                    denominator=active_mc.denominator,
                    accent_grouping=active_mc.accent_grouping,
                )
            ]
            for mc in self.meter_map.changes:
                if mc.bar > start_bar:
                    shifted_changes.append(
                        MeterChange(
                            bar=mc.bar - start_bar,
                            numerator=mc.numerator,
                            denominator=mc.denominator,
                            accent_grouping=mc.accent_grouping,
                        )
                    )
            win_meter_map = MeterMap(changes=tuple(shifted_changes))

        win_vcas: dict[str, VCAGroup] = {
            vname: VCAGroup(
                name=v.name,
                members=list(v.members),
                fader_db=v.fader_db,
                mute=False,
                solo=False if clear_solo else v.solo,
                volume_automation=self._slice_automation_lane(
                    v.volume_automation, render_start_beat, render_end_beat, tl_orig
                ),
            )
            for vname, v in self.vca_groups.items()
        }
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )
        win_session = replace(
            self,
            tuning_system=None,
            bpm=win_bpm,
            bars=win_bars,
            tempo_points=win_tempo_points,
            meter_map=win_meter_map,
            tracks=win_tracks,
            buses=win_buses,
            vca_groups=win_vcas,
            sidechains=win_sidechains,
            modulations=win_session_mods,
            modulators=dict(self.modulators),
            post_master_fx=effective_post,
            playlist=sliced_pl,
        )

        if excluded_auto_clips:
            tl_win = win_session.timeline
            win_sections = win_session.playlist.sections
            for _, ac in excluded_auto_clips:
                spans = win_sections.active_spans(
                    float(ac.start_beat), float(ac.end_beat)
                )
                if not spans or not ac.lane.points:
                    continue
                _, _, cat, _ = win_session._resolve_target(
                    ac.target.strip(), post_master_fx=effective_post
                )
                clip_mode: Literal["add", "replace"] = (
                    "add" if cat in ("gain_db", "trim_db", "fader_db") else "replace"
                )
                clip_start = float(ac.start_beat)
                for span_lo, span_hi in spans:
                    lane = ac.lane.slice(
                        span_lo - clip_start, span_hi - clip_start, tl_win
                    ).shift(span_lo)
                    if not lane.points:
                        continue
                    win_session.modulations.append(
                        ModulationRoute(
                            target=ac.target.strip(),
                            source=lane,
                            depth=1.0,
                            mode=clip_mode,
                            sample_range=(
                                tl_win.beats_to_samples(span_lo),
                                tl_win.beats_to_samples(span_hi),
                            ),
                        )
                    )

        return win_session

    @staticmethod
    def _resolve_master_options(
        master_look: str | MasterLook | FXChain | None,
        master_chain: FXChain | None,
    ) -> tuple[MasterLook | None, FXChain | None]:
        """Resolve and validate ``master_look`` / ``master_chain`` consistently."""
        if master_chain is not None and master_look is not None:
            raise ValueError("Pass either 'master_look' or 'master_chain', not both.")
        if master_chain is not None and not isinstance(master_chain, FXChain):
            raise TypeError(
                f"master_chain must be an FXChain or None, got {type(master_chain).__name__}"
            )
        if isinstance(master_look, FXChain):
            return None, master_look
        return resolve_master_look(master_look), master_chain

    @staticmethod
    def _slice_preview_curve(
        curve: np.ndarray | None, start: int, length: int
    ) -> np.ndarray | None:
        if curve is None:
            return None
        arr = np.asarray(curve, dtype=np.float64).reshape(-1)
        if arr.size == 0 or length <= 0:
            return arr[:0]
        end = start + length
        if arr.size < end:
            arr = np.pad(arr, (0, end - arr.size), mode="edge")
        return arr[start:end].copy()

    def render_preview(
        self,
        *,
        section: str | None = None,
        bars: tuple[float, float] | None = None,
        beats: tuple[float, float] | None = None,
        preroll_beats: float = 4.0,
        tracks: Sequence[str] | None = None,
        master: bool = False,
        out_path: str | Path | None = None,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        post_master_fx: FXChain | None = None,
    ) -> PreviewResult:
        """Render a fast windowed preview with optional pre-roll and track subsetting.

        Accepts at most one range selector (``section``, ``bars=(start, end)``,
        or ``beats=(start, end)``; defaults to the full session). Renders
        ``preroll_beats`` before the window start (clamped to beat 0.0) so reverb
        tails, delays, and sidechain envelopes are warmed up, then trims the
        pre-roll samples from the returned audio.

        When ``tracks`` is provided, only those tracks and any transitive
        sidechain/envelope trigger tracks they depend on are rendered; unselected
        trigger tracks are never mixed into the output.

        Skips ``master_bus()`` by default (``master=False``) and writes nothing
        to disk by default (``out_path=None``). When ``master=True``, runs the
        same :class:`MasterPipeline` as :meth:`render` (including
        ``master_look`` / ``master_chain``, session master strip settings and
        window-sliced master modulations, ``post_master_fx``, and 8x ``VHQ``
        true-peak/LUFS re-limiting). When ``out_path`` is set, writes only that
        single WAV file atomically without touching ``stems/``, ``bus_stems/``,
        or ``mix.wav``.
        """
        preroll = float(preroll_beats)
        if preroll < 0.0:
            raise ValueError(
                f"render_preview() preroll_beats must be >= 0, got {preroll}"
            )
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )
        resolved_look, effective_master_chain = self._resolve_master_options(
            master_look, master_chain
        )
        tl_orig = self.timeline
        self._bus_order(tl_orig)

        req_start_beat, req_end_beat = self._resolve_preview_range(
            section=section, bars=bars, beats=beats, tl=tl_orig
        )
        audible_tracks, needed_tracks, audible_buses, needed_buses = (
            self._resolve_preview_routing(tracks, tl_orig)
        )

        render_start_beat = max(0.0, req_start_beat - preroll)
        actual_preroll_beats = req_start_beat - render_start_beat
        render_start_sample = tl_orig.beats_to_samples(render_start_beat)
        req_start_sample = tl_orig.beats_to_samples(req_start_beat)
        req_end_sample = tl_orig.beats_to_samples(req_end_beat)
        preroll_samples = max(0, req_start_sample - render_start_sample)
        target_samples = max(0, req_end_sample - req_start_sample)
        window_total_samples = preroll_samples + target_samples

        if target_samples == 0 or not audible_tracks:
            preview_audio = AudioBuffer.silence(target_samples)
        else:
            self._ensure_frozen_tracks_fresh(needed_tracks)
            win_session = self._build_preview_session(
                tl_orig=tl_orig,
                render_start_beat=render_start_beat,
                render_end_beat=req_end_beat,
                render_start_sample=render_start_sample,
                req_end_sample=req_end_sample,
                window_total_samples=window_total_samples,
                needed_tracks=needed_tracks,
                needed_buses=needed_buses,
                clear_solo=tracks is not None,
                post_master_fx=effective_post,
            )
            tl_win = win_session.timeline
            win_mod_entries = win_session._collect_modulation_entries(
                tl_win, post_master_fx=effective_post
            )
            win_bus_order = win_session._bus_order(tl_win, entries=win_mod_entries)
            captured_curves: dict[str, Any] = {}
            mix_raw, _, _ = win_session._render_mix_graph(
                tl_win,
                window_total_samples,
                bus_order=win_bus_order,
                mod_entries=win_mod_entries,
                audible_tracks=audible_tracks,
                needed_tracks=needed_tracks,
                audible_buses=audible_buses,
                needed_buses=needed_buses,
                post_master_fx=effective_post,
                out_curves=captured_curves,
            )
            trimmed = AudioBuffer(
                mix_raw.data[
                    :, preroll_samples : preroll_samples + target_samples
                ].copy()
            ).pad_or_trim(target_samples)

            param_curves: dict[tuple[Any, ...], np.ndarray] = captured_curves.get(
                "param", {}
            )
            fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = (
                captured_curves.get("fx", {})
            )
            width_curve = self._slice_preview_curve(
                param_curves.get(("master", "master", "width", None)),
                preroll_samples,
                target_samples,
            )
            gain_db_curve = self._slice_preview_curve(
                param_curves.get(("master", "master", "gain_db", None)),
                preroll_samples,
                target_samples,
            )
            raw_post_curves = self._fx_curves_for(
                fx_curves, "post_master", "post_master"
            )
            post_fx_curves: dict[int, dict[str, np.ndarray]] | None = None
            if raw_post_curves:
                post_fx_curves = {
                    stage_idx: {
                        pname: sliced
                        for pname, pcurve in stage_map.items()
                        if (
                            sliced := self._slice_preview_curve(
                                pcurve, preroll_samples, target_samples
                            )
                        )
                        is not None
                    }
                    for stage_idx, stage_map in raw_post_curves.items()
                }
            tl_post: Timeline | None = None
            if effective_post is not None:
                post_bpm, post_tp = self._rebase_tempo_points(
                    req_start_beat, req_end_beat
                )
                tl_post = Timeline(
                    bpm=post_bpm,
                    beats_per_bar=self.beats_per_bar,
                    tempo_points=post_tp,
                )
            pipeline = MasterPipeline(
                target_lufs=target_lufs,
                ceiling_dbtp=ceiling_dbtp,
                master_look=resolved_look,
                master_chain=effective_master_chain,
                master_width=self.master_width,
                master_gain_db=self.master_gain_db,
                post_master_fx=effective_post,
                bypass_mastering=not master,
            )
            custom_master_bus = (
                master_bus if master_bus is not _DEFAULT_MASTER_BUS else None
            )
            preview_audio = pipeline.process(
                trimmed,
                width_curve=width_curve,
                gain_db_curve=gain_db_curve,
                post_fx_curves=post_fx_curves,
                timeline=tl_post,
                master_bus_fn=custom_master_bus,
            )

        final_out_path: Path | None = None
        if out_path is not None:
            target_path = Path(out_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_fd, tmp_name = tempfile.mkstemp(
                prefix=f".{target_path.stem}-",
                suffix=target_path.suffix or ".wav",
                dir=str(target_path.parent),
            )
            os.close(tmp_fd)
            tmp_path = Path(tmp_name)
            try:
                preview_audio.save_wav(tmp_path)
                if target_path.exists():
                    tmp_path.chmod(stat.S_IMODE(target_path.stat().st_mode))
                os.replace(tmp_path, target_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            final_out_path = target_path

        ordered_tracks = [n for n in self.tracks if n in audible_tracks]
        return PreviewResult(
            audio=preview_audio,
            out_path=final_out_path,
            start_beat=req_start_beat,
            end_beat=req_end_beat,
            preroll_beats=actual_preroll_beats,
            tracks=ordered_tracks,
            mastered=bool(master),
        )

    @overload
    def render(
        self,
        out_dir: str | Path,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        bypass_mastering: bool = False,
        post_master_fx: FXChain | None = None,
        save_bus_stems: bool | Sequence[str] = False,
        write_report: bool = False,
        write_stem_diagnostics: bool = False,
        report_curve_mode: CurveMode = "full",
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        mix_subtype: str = "PCM_24",
        stem_subtype: str = "PCM_24",
        wav_subtype: str | None = None,
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
        clip_guard: ClipGuard = "warn",
        exports: ExportConfig | Sequence[ExportConfig] | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        include_metadata: bool = True,
        dry_run: Literal[False] = False,
    ) -> RenderBundle: ...

    @overload
    def render(
        self,
        out_dir: str | Path | None = None,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        bypass_mastering: bool = False,
        post_master_fx: FXChain | None = None,
        save_bus_stems: bool | Sequence[str] = False,
        write_report: bool = False,
        write_stem_diagnostics: bool = False,
        report_curve_mode: CurveMode = "full",
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        mix_subtype: str = "PCM_24",
        stem_subtype: str = "PCM_24",
        wav_subtype: str | None = None,
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
        clip_guard: ClipGuard = "warn",
        exports: ExportConfig | Sequence[ExportConfig] | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        include_metadata: bool = True,
        dry_run: Literal[True],
    ) -> ValidationReport: ...

    def render(
        self,
        out_dir: str | Path | None = None,
        *,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        bypass_mastering: bool = False,
        post_master_fx: FXChain | None = None,
        save_bus_stems: bool | Sequence[str] = False,
        write_report: bool = False,
        write_stem_diagnostics: bool = False,
        report_curve_mode: CurveMode = "full",
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        mix_subtype: str = "PCM_24",
        stem_subtype: str = "PCM_24",
        wav_subtype: str | None = None,
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
        clip_guard: ClipGuard = "warn",
        exports: ExportConfig | Sequence[ExportConfig] | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        include_metadata: bool = True,
        dry_run: bool = False,
    ) -> RenderBundle | ValidationReport:
        """Render all tracks, buses, aux returns, automation, sidechains, and master bus.

        Runs ``self.validate(...)`` before any DSP, Faust compilation, or file staging.
        When ``dry_run=True``, returns the :class:`ValidationReport` immediately without
        rendering audio or touching ``out_dir``.

        ``master_chain`` (or passing an ``FXChain`` via ``master_look``) supplies a
        custom pre-limiter mastering chain (e.g. from ``build_master_look_chain`` or
        ``build_master_chain``). ``bypass_mastering=True`` skips ``master_bus``
        completely while keeping ``master_fx``, stems, reports, and atomic staging.
        ``post_master_fx`` (kwarg overrides the ``Session.post_master_fx`` field) runs
        *after* LUFS/true-peak mastering -- e.g. ``FXChain().hard_cut(...)`` to gate
        reverb/limiter tails to exact digital silence. The final mix is checked again
        and attenuated if a post-master stage or master strip modulation raises the
        true peak above the ceiling (unless ``bypass_mastering=True``).
        ``mix_subtype`` (or legacy alias ``wav_subtype``) and ``stem_subtype`` control
        the WAV encoding subtype, while ``dither``, ``dither_seed``, and ``clip_guard``
        control integer PCM dithering and clip handling.
        ``exports`` and ``metadata`` enable multi-format export (WAV, FLAC, OGG, MP3,
        M4A) with embedded tags.
        ``save_bus_stems`` writes submix/aux returns to ``<out_dir>/bus_stems/``.
        Outputs are staged in a temporary directory and atomically ``os.replace``-d
        into place with rollback on failure.
        """
        effective_mix_subtype = wav_subtype if wav_subtype is not None else mix_subtype
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )

        validation = self.validate(
            master_look=master_look,
            master_chain=master_chain,
            post_master_fx=effective_post,
            report_curve_mode=report_curve_mode,
            export_m4a=export_m4a,
            m4a_bitrate=m4a_bitrate,
            m4a_codec=m4a_codec,
            m4a_max_peak_dbfs=m4a_max_peak_dbfs,
            dither=dither,
            clip_guard=clip_guard,
            exports=exports,
            metadata=metadata,
            include_metadata=include_metadata,
        )
        if dry_run:
            return validation
        validation.raise_for_errors()
        norm_dither = normalize_dither_mode(dither)
        if out_dir is None:
            raise ValueError("out_dir is required when dry_run=False")

        use_multi_export = exports is not None or metadata is not None
        mix_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
        stem_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
        bus_export_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
        if use_multi_export:
            mix_export_plan, stem_export_plan, bus_export_plan = (
                self._resolve_export_plan(
                    exports=exports,
                    export_m4a=export_m4a,
                    m4a_bitrate=m4a_bitrate,
                    m4a_codec=m4a_codec,
                    m4a_max_peak_dbfs=m4a_max_peak_dbfs,
                    mix_subtype=effective_mix_subtype,
                    stem_subtype=stem_subtype,
                    clip_guard=clip_guard,
                    dither=norm_dither,
                    dither_seed=dither_seed,
                    metadata=metadata,
                    include_metadata=include_metadata,
                )
            )
            for _, _, cfg, _ in (*mix_export_plan, *stem_export_plan, *bus_export_plan):
                if cfg.format == ExportFormat.M4A:
                    validate_m4a_export(
                        bitrate=str(cfg.resolved_quality or m4a_bitrate),
                        codec=cfg.m4a_codec,
                        max_peak_dbfs=cfg.m4a_max_peak_dbfs,
                    )

        # Validate master_look/master_chain and bus DAG before mutating out_dir
        resolved_look, effective_master_chain = self._resolve_master_options(
            master_look, master_chain
        )
        tl = self.timeline
        mod_entries = self._collect_modulation_entries(
            tl, post_master_fx=effective_post
        )
        bus_order = self._bus_order(tl, entries=mod_entries)

        out_root = Path(out_dir)
        stems_dir = out_root / "stems"
        self._ensure_frozen_tracks_fresh()
        total = self.total_samples

        captured_curves: dict[str, Any] = {}
        mix_raw, rendered_stems, rendered_buses = self._render_mix_graph(
            tl,
            total,
            bus_order=bus_order,
            mod_entries=mod_entries,
            post_master_fx=effective_post,
            out_curves=captured_curves,
        )
        param_curves: dict[tuple[Any, ...], np.ndarray] = captured_curves.get(
            "param", {}
        )
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = (
            captured_curves.get("fx", {})
        )

        # 5b. Iterative LUFS & 8x True-Peak Mastering + Master Strip + Post-Master FX
        pipeline = MasterPipeline(
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            master_look=resolved_look,
            master_chain=effective_master_chain,
            master_width=self.master_width,
            master_gain_db=self.master_gain_db,
            post_master_fx=effective_post,
            bypass_mastering=bypass_mastering,
        )
        custom_master_bus = (
            master_bus if master_bus is not _DEFAULT_MASTER_BUS else None
        )
        mix_mastered, master_true_peak = pipeline.process_with_true_peak(
            mix_raw,
            width_curve=param_curves.get(("master", "master", "width", None)),
            gain_db_curve=param_curves.get(("master", "master", "gain_db", None)),
            post_fx_curves=self._fx_curves_for(
                fx_curves, "post_master", "post_master"
            ),
            timeline=tl,
            master_bus_fn=custom_master_bus,
            warning_stacklevel=4,
        )

        # Stage track stems, optional bus stems, mix outputs, and optional
        # report.json concurrently after mastering and post-master checks
        # succeed, keeping backups until all outputs are published.
        out_root.mkdir(parents=True, exist_ok=True)
        bus_stems_dir: Path | None = out_root / "bus_stems" if save_bus_stems else None
        final_report_path: Path | None = (
            out_root / "report.json" if write_report else None
        )
        prev_report_data: dict[str, Any] | None = None
        if final_report_path is not None and final_report_path.exists():
            try:
                loaded_prev = json.loads(
                    final_report_path.read_text(encoding="utf-8")
                )
                if isinstance(loaded_prev, dict):
                    prev_report_data = loaded_prev
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                prev_report_data = None

        # Mark mix_mastered read-only (zero-copy) so concurrent exporters share
        # any cached (N, 2) transpose safely.
        mix_mastered = mix_mastered.as_readonly()

        primary_m4a_cfg: ExportConfig | None = None
        if use_multi_export:
            final_exports: dict[str, Path] = {
                key: out_root / filename for key, filename, _, _ in mix_export_plan
            }
            wav_paths = [
                out_root / filename
                for _, filename, cfg, _ in mix_export_plan
                if cfg.format == ExportFormat.WAV
            ]
            m4a_entries = [
                (out_root / filename, cfg)
                for _, filename, cfg, _ in mix_export_plan
                if cfg.format == ExportFormat.M4A
            ]
            final_mix_path = (
                wav_paths[0]
                if wav_paths
                else (out_root / mix_export_plan[0][1])
            )
            final_m4a_path: Path | None = m4a_entries[0][0] if m4a_entries else None
            primary_m4a_cfg = m4a_entries[0][1] if m4a_entries else None
        else:
            final_mix_path = out_root / "mix.wav"
            final_m4a_path = out_root / "mix.m4a" if export_m4a else None
            final_exports = {"wav": final_mix_path}
            if final_m4a_path is not None:
                final_exports["m4a"] = final_m4a_path

        if final_m4a_path is not None:
            resolved_m4a_max_peak = (
                primary_m4a_cfg.m4a_max_peak_dbfs
                if primary_m4a_cfg is not None
                else m4a_max_peak_dbfs
            )
            resolved_m4a_sr = (
                primary_m4a_cfg.sample_rate
                if primary_m4a_cfg is not None
                else mix_mastered.sample_rate
            )
            m4a_trim_db: float | None = compute_m4a_peak_trim_db(
                mix_mastered,
                resolved_m4a_max_peak,
                sample_rate=resolved_m4a_sr,
            )
        else:
            m4a_trim_db = None
        report_obj: AudioAnalysisReport | None = None
        report_diff_obj: ReportDiff | None = None
        final_report_diff_path: Path | None = None
        final_stem_exports: dict[str, dict[str, Path]] = {}
        stem_reports_obj: dict[str, StemDiagnostics] = {}
        masking_matrix_obj: list[StemMaskingEntry] = []
        final_stem_diag_path: Path | None = (
            out_root / "stem_diagnostics.json" if write_stem_diagnostics else None
        )

        with tempfile.TemporaryDirectory(
            prefix=".render-stage-", dir=out_root
        ) as staging_root:
            stage_path = Path(staging_root)
            staged_stems_dir = stage_path / "stems"
            staged_stems_dir.mkdir()
            stem_filenames = _safe_stem_filename_map(list(rendered_stems), "stem-")

            staged_bus_dir: Path | None = None
            selected_bus_names: list[str] = []
            bus_filenames: dict[str, str] = {}
            if save_bus_stems and bus_stems_dir is not None:
                if isinstance(save_bus_stems, str):
                    selected = {save_bus_stems}
                elif isinstance(save_bus_stems, Sequence):
                    selected = {str(n) for n in save_bus_stems}
                else:
                    selected = set(rendered_buses)
                staged_bus_dir = stage_path / "bus_stems"
                staged_bus_dir.mkdir()
                selected_bus_names = [
                    b_name for b_name in rendered_buses if b_name in selected
                ]
                bus_filenames = _safe_stem_filename_map(selected_bus_names, "bus-")

            staged_report: Path | None = (
                stage_path / "report.json" if final_report_path is not None else None
            )
            staged_report_diff: Path | None = None
            staged_stem_diag: Path | None = (
                stage_path / "stem_diagnostics.json"
                if final_stem_diag_path is not None
                else None
            )

            export_tasks: list[Callable[[], Any]] = []
            # Mix files to publish: list of (staged_path, final_path)
            staged_mix_files: list[tuple[Path, Path]] = []
            tmp_mix_path: Path | None = None

            if not use_multi_export:
                use_default_wav_opts = (
                    clip_guard == "warn"
                    and norm_dither == "auto"
                    and dither_seed == 0
                )
                for s_name, stem in rendered_stems.items():
                    fname = stem_filenames[s_name]
                    stem_path = _resolve_contained_stem_path(staged_stems_dir, fname)
                    final_stem_exports[s_name] = {"wav": stems_dir / fname}
                    if use_default_wav_opts and stem_subtype == "PCM_24":
                        export_tasks.append(
                            lambda b=stem, p=stem_path: b.save_wav(p)
                        )
                    else:
                        export_tasks.append(
                            lambda b=stem, p=stem_path: b.save_wav(
                                p,
                                subtype=stem_subtype,
                                clip_guard=clip_guard,
                                dither=norm_dither,
                                dither_seed=dither_seed,
                            )
                        )
                if staged_bus_dir is not None:
                    for b_name in selected_bus_names:
                        b_buf = rendered_buses[b_name]
                        bus_path = _resolve_contained_stem_path(
                            staged_bus_dir, bus_filenames[b_name]
                        )
                        if use_default_wav_opts and stem_subtype == "PCM_24":
                            export_tasks.append(
                                lambda b=b_buf, p=bus_path: b.save_wav(p)
                            )
                        else:
                            export_tasks.append(
                                lambda b=b_buf, p=bus_path: b.save_wav(
                                    p,
                                    subtype=stem_subtype,
                                    clip_guard=clip_guard,
                                    dither=norm_dither,
                                    dither_seed=dither_seed,
                                )
                            )
                tmp_fd, tmp_name = tempfile.mkstemp(
                    prefix=".mix-", suffix=".wav", dir=str(out_root)
                )
                os.close(tmp_fd)
                tmp_mix_path = Path(tmp_name)
                staged_mix_files.append((tmp_mix_path, final_mix_path))
                if use_default_wav_opts and effective_mix_subtype == "PCM_24":
                    export_tasks.append(
                        lambda p=tmp_mix_path: mix_mastered.save_wav(p)
                    )
                else:
                    export_tasks.append(
                        lambda p=tmp_mix_path: mix_mastered.save_wav(
                            p,
                            subtype=effective_mix_subtype,
                            clip_guard=clip_guard,
                            dither=norm_dither,
                            dither_seed=dither_seed,
                        )
                    )
                if final_m4a_path is not None:
                    staged_m4a = stage_path / "mix.m4a"
                    staged_mix_files.append((staged_m4a, final_m4a_path))
                    export_tasks.append(
                        lambda p=staged_m4a: mix_mastered.save_m4a(
                            p,
                            bitrate=m4a_bitrate,
                            codec=m4a_codec,
                            max_peak_dbfs=m4a_max_peak_dbfs,
                        )
                    )
            else:
                for s_name, stem in rendered_stems.items():
                    base_stem = Path(stem_filenames[s_name]).stem
                    per_stem: dict[str, Path] = {}
                    for fmt_key, suffix, cfg, eff_meta in stem_export_plan:
                        fname = f"{base_stem}{suffix}"
                        stem_path = _resolve_contained_stem_path(
                            staged_stems_dir, fname
                        )
                        per_stem[fmt_key] = stems_dir / fname
                        export_tasks.append(
                            lambda b=stem, p=stem_path, c=cfg, m=eff_meta: b.export(
                                p, config=c, metadata=m
                            )
                        )
                    final_stem_exports[s_name] = per_stem

                if staged_bus_dir is not None:
                    for b_name in selected_bus_names:
                        b_buf = rendered_buses[b_name]
                        base_bus = Path(bus_filenames[b_name]).stem
                        for _, suffix, cfg, eff_meta in bus_export_plan:
                            fname = f"{base_bus}{suffix}"
                            bus_path = _resolve_contained_stem_path(
                                staged_bus_dir, fname
                            )
                            export_tasks.append(
                                lambda b=b_buf, p=bus_path, c=cfg, m=eff_meta: b.export(
                                    p, config=c, metadata=m
                                )
                            )

                for _, filename, cfg, eff_meta in mix_export_plan:
                    staged_file = stage_path / filename
                    final_file = out_root / filename
                    staged_mix_files.append((staged_file, final_file))
                    export_tasks.append(
                        lambda p=staged_file, c=cfg, m=eff_meta: mix_mastered.export(
                            p, config=c, metadata=m
                        )
                    )

            def _stage_report() -> tuple[
                AudioAnalysisReport, ReportDiff | None, Path | None
            ]:
                rep = analyze_audio(
                    mix_mastered, true_peak_dbtp=master_true_peak
                )
                if m4a_trim_db is not None:
                    rep = replace(rep, m4a_trim_db=m4a_trim_db)
                assert staged_report is not None
                staged_report.write_text(
                    rep.to_json(curve_mode=report_curve_mode) + "\n",
                    encoding="utf-8",
                )
                diff_obj: ReportDiff | None = None
                diff_stage_path: Path | None = None
                if prev_report_data is not None:
                    try:
                        diff_obj = compare_reports(prev_report_data, rep)
                        diff_stage_path = stage_path / "report_diff.json"
                        diff_stage_path.write_text(
                            diff_obj.to_json() + "\n",
                            encoding="utf-8",
                        )
                    except (OSError, ValueError, TypeError, KeyError):
                        diff_obj = None
                        diff_stage_path = None
                return rep, diff_obj, diff_stage_path

            def _stage_stem_diagnostics() -> tuple[
                dict[str, StemDiagnostics], list[StemMaskingEntry]
            ]:
                s_reps, m_mat = analyze_stems(rendered_stems, bus_stems=rendered_buses)
                payload = {
                    "third_octave_centers_hz": list(ISO_THIRD_OCTAVE_CENTERS_HZ),
                    "stems": {k: v.to_dict() for k, v in s_reps.items()},
                    "masking_matrix": [m.to_dict() for m in m_mat],
                }
                assert staged_stem_diag is not None
                staged_stem_diag.write_text(
                    json.dumps(payload, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                return s_reps, m_mat

            try:
                total_tasks = (
                    len(export_tasks)
                    + (1 if staged_report is not None else 0)
                    + (1 if staged_stem_diag is not None else 0)
                )
                if total_tasks <= 1:
                    for task in export_tasks:
                        task()
                    if staged_report is not None:
                        report_obj, report_diff_obj, staged_report_diff = (
                            _stage_report()
                        )
                    if staged_stem_diag is not None:
                        stem_reports_obj, masking_matrix_obj = _stage_stem_diagnostics()
                else:
                    max_workers = min(total_tasks, min(8, os.cpu_count() or 4))
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        futures: list[Future[Any]] = [
                            pool.submit(task) for task in export_tasks
                        ]
                        report_future: (
                            Future[
                                tuple[
                                    AudioAnalysisReport,
                                    ReportDiff | None,
                                    Path | None,
                                ]
                            ]
                            | None
                        ) = (
                            pool.submit(_stage_report)
                            if staged_report is not None
                            else None
                        )
                        stem_diag_future: (
                            Future[
                                tuple[
                                    dict[str, StemDiagnostics],
                                    list[StemMaskingEntry],
                                ]
                            ]
                            | None
                        ) = (
                            pool.submit(_stage_stem_diagnostics)
                            if staged_stem_diag is not None
                            else None
                        )
                        all_futures: list[Future[Any]] = list(futures)
                        if report_future is not None:
                            all_futures.append(report_future)
                        if stem_diag_future is not None:
                            all_futures.append(stem_diag_future)
                        try:
                            for fut in futures:
                                fut.result()
                            if report_future is not None:
                                (
                                    report_obj,
                                    report_diff_obj,
                                    staged_report_diff,
                                ) = report_future.result()
                            if stem_diag_future is not None:
                                (
                                    stem_reports_obj,
                                    masking_matrix_obj,
                                ) = stem_diag_future.result()
                        except BaseException:
                            for fut in all_futures:
                                fut.cancel()
                            raise

                if report_diff_obj is not None and staged_report_diff is not None:
                    final_report_diff_path = out_root / "report_diff.json"

                if stems_dir.exists():
                    staged_stems_dir.chmod(stat.S_IMODE(stems_dir.stat().st_mode))
                if (
                    staged_bus_dir is not None
                    and bus_stems_dir is not None
                    and bus_stems_dir.exists()
                ):
                    staged_bus_dir.chmod(stat.S_IMODE(bus_stems_dir.stat().st_mode))
                for staged_file, final_file in staged_mix_files:
                    if final_file.exists():
                        staged_file.chmod(stat.S_IMODE(final_file.stat().st_mode))
                    else:
                        staged_file.chmod(0o600)
                if (
                    staged_report is not None
                    and final_report_path is not None
                    and final_report_path.exists()
                ):
                    staged_report.chmod(stat.S_IMODE(final_report_path.stat().st_mode))
                if (
                    staged_stem_diag is not None
                    and final_stem_diag_path is not None
                    and final_stem_diag_path.exists()
                ):
                    staged_stem_diag.chmod(
                        stat.S_IMODE(final_stem_diag_path.stat().st_mode)
                    )

                backups: list[tuple[Path, Path | None]] = []
                try:
                    # 1. Publish track stems
                    old_stems = stage_path / "previous_stems"
                    if stems_dir.exists():
                        os.replace(stems_dir, old_stems)
                        backups.append((stems_dir, old_stems))
                    else:
                        backups.append((stems_dir, None))
                    os.replace(staged_stems_dir, stems_dir)

                    # 2. Publish bus stems (if requested)
                    if staged_bus_dir is not None and bus_stems_dir is not None:
                        old_bus = stage_path / "previous_bus_stems"
                        if bus_stems_dir.exists():
                            os.replace(bus_stems_dir, old_bus)
                            backups.append((bus_stems_dir, old_bus))
                        else:
                            backups.append((bus_stems_dir, None))
                        os.replace(staged_bus_dir, bus_stems_dir)

                    # 3. Publish mix outputs
                    for idx, (staged_file, final_file) in enumerate(staged_mix_files):
                        old_file = stage_path / f"previous_mix_{idx}_{final_file.name}"
                        if final_file.exists():
                            os.replace(final_file, old_file)
                            backups.append((final_file, old_file))
                        else:
                            backups.append((final_file, None))
                        os.replace(staged_file, final_file)

                    # 4. Publish report.json and optional report_diff.json (if requested)
                    if staged_report is not None and final_report_path is not None:
                        old_report = stage_path / "previous_report.json"
                        if final_report_path.exists():
                            os.replace(final_report_path, old_report)
                            backups.append((final_report_path, old_report))
                        else:
                            backups.append((final_report_path, None))
                        os.replace(staged_report, final_report_path)

                        if (
                            staged_report_diff is not None
                            and final_report_diff_path is not None
                        ):
                            old_report_diff = stage_path / "previous_report_diff.json"
                            if final_report_diff_path.exists():
                                os.replace(final_report_diff_path, old_report_diff)
                                backups.append(
                                    (final_report_diff_path, old_report_diff)
                                )
                            else:
                                backups.append((final_report_diff_path, None))
                            os.replace(staged_report_diff, final_report_diff_path)

                    # 5. Publish stem_diagnostics.json (if requested)
                    if (
                        staged_stem_diag is not None
                        and final_stem_diag_path is not None
                    ):
                        old_stem_diag = stage_path / "previous_stem_diagnostics.json"
                        if final_stem_diag_path.exists():
                            os.replace(final_stem_diag_path, old_stem_diag)
                            backups.append((final_stem_diag_path, old_stem_diag))
                        else:
                            backups.append((final_stem_diag_path, None))
                        os.replace(staged_stem_diag, final_stem_diag_path)
                except BaseException:
                    for dst, bkp in reversed(backups):
                        if dst.exists():
                            if dst.is_dir():
                                shutil.rmtree(dst, ignore_errors=True)
                            else:
                                dst.unlink(missing_ok=True)
                        if bkp is not None and bkp.exists():
                            os.replace(bkp, dst)
                    raise
            finally:
                if tmp_mix_path is not None:
                    tmp_mix_path.unlink(missing_ok=True)
        mix_path = final_mix_path

        return RenderBundle(
            mix=mix_mastered,
            stems=rendered_stems,
            mix_path=mix_path,
            stems_dir=stems_dir,
            bus_stems=rendered_buses,
            bus_stems_dir=bus_stems_dir,
            report=report_obj,
            report_path=final_report_path,
            mix_m4a_path=final_m4a_path,
            report_diff=report_diff_obj,
            report_diff_path=final_report_diff_path,
            exports=final_exports,
            stem_exports=final_stem_exports,
            stem_reports=stem_reports_obj,
            masking_matrix=masking_matrix_obj,
            stem_diagnostics_path=final_stem_diag_path,
        )

    def _resolve_export_plan(
        self,
        *,
        exports: ExportConfig | Sequence[ExportConfig] | None,
        export_m4a: bool,
        m4a_bitrate: str,
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        mix_subtype: str = "PCM_24",
        stem_subtype: str = "PCM_24",
        clip_guard: ClipGuard = "warn",
        dither: DitherMode = "auto",
        dither_seed: int | None = 0,
        metadata: ExportMetadata | Mapping[str, Any] | None,
        include_metadata: bool,
    ) -> tuple[
        list[tuple[str, str, ExportConfig, ExportMetadata | None]],
        list[tuple[str, str, ExportConfig, ExportMetadata | None]],
        list[tuple[str, str, ExportConfig, ExportMetadata | None]],
    ]:
        """Validate and resolve mix, stem, and bus export plans fail-fast."""
        base_meta = ExportMetadata.coerce(metadata)
        if include_metadata:
            base_meta = (
                base_meta.merged_with_defaults(title=self.title, bpm=self.bpm)
                if base_meta is not None
                else ExportMetadata(title=self.title, bpm=self.bpm)
            )

        def _merge_cfg_meta(cfg: ExportConfig) -> ExportMetadata | None:
            if cfg.metadata is None:
                return base_meta
            if base_meta is None:
                return cfg.metadata
            return ExportMetadata(
                title=cfg.metadata.title
                if cfg.metadata.title is not None
                else base_meta.title,
                artist=cfg.metadata.artist
                if cfg.metadata.artist is not None
                else base_meta.artist,
                album=cfg.metadata.album
                if cfg.metadata.album is not None
                else base_meta.album,
                comment=cfg.metadata.comment
                if cfg.metadata.comment is not None
                else base_meta.comment,
                bpm=cfg.metadata.bpm if cfg.metadata.bpm is not None else base_meta.bpm,
            )

        def _apply_defaults(cfg: ExportConfig, *, default_subtype: str) -> ExportConfig:
            fmt = ExportFormat.parse(cfg.format)
            bit_depth = cfg.bit_depth
            if (
                bit_depth is None
                and fmt in (ExportFormat.WAV, ExportFormat.FLAC, ExportFormat.AIFF)
                and not (
                    fmt == ExportFormat.FLAC
                    and default_subtype.strip().upper() in ("FLOAT", "DOUBLE")
                )
            ):
                bit_depth = default_subtype
            eff_quality = (
                m4a_bitrate
                if fmt == ExportFormat.M4A and cfg.quality is None
                else cfg.quality
            )
            eff_clip_guard = (
                clip_guard if cfg.clip_guard is None else cfg.clip_guard
            )
            eff_dither = (
                dither if cfg.dither is None else cfg.dither
            )
            eff_seed = (
                dither_seed
                if cfg.dither_seed is None
                or (cfg.dither_seed == 0 and dither_seed is not None and dither_seed != 0)
                else cfg.dither_seed
            )
            if fmt == ExportFormat.M4A:
                eff_codec = m4a_codec if cfg.m4a_codec is None else cfg.m4a_codec
                eff_max_peak = (
                    m4a_max_peak_dbfs
                    if cfg.m4a_max_peak_dbfs is None
                    else cfg.m4a_max_peak_dbfs
                )
            else:
                eff_codec = cfg.m4a_codec
                eff_max_peak = cfg.m4a_max_peak_dbfs
            return replace(
                cfg,
                bit_depth=bit_depth,
                quality=eff_quality,
                clip_guard=eff_clip_guard,
                dither=eff_dither,
                dither_seed=eff_seed,
                m4a_codec=eff_codec,
                m4a_max_peak_dbfs=eff_max_peak,
            )

        if exports is None:
            configs: list[ExportConfig] = [
                ExportConfig(
                    format=ExportFormat.WAV,
                    bit_depth=mix_subtype,
                    clip_guard=clip_guard,
                    dither=dither,
                    dither_seed=dither_seed,
                )
            ]
        elif isinstance(exports, ExportConfig):
            configs = [exports]
        elif isinstance(exports, Sequence) and not isinstance(exports, (str, bytes)):
            if len(exports) == 0:
                raise ValueError("exports must contain at least one ExportConfig.")
            configs = []
            for item in exports:
                if not isinstance(item, ExportConfig):
                    raise TypeError(
                        f"Each item in exports must be an ExportConfig, got {type(item).__name__}."
                    )
                configs.append(item)
        else:
            raise ValueError(
                f"exports must be an ExportConfig, sequence of ExportConfig, or None; "
                f"got {type(exports).__name__}."
            )

        if export_m4a:
            has_default_m4a = any(
                c.format == ExportFormat.M4A
                and (c.filename is None or c.filename == "mix.m4a")
                for c in configs
            )
            if not has_default_m4a:
                configs.append(
                    ExportConfig(
                        format=ExportFormat.M4A,
                        quality=m4a_bitrate,
                        clip_guard=clip_guard,
                        m4a_codec=m4a_codec,
                        m4a_max_peak_dbfs=m4a_max_peak_dbfs,
                    )
                )

        mix_configs = [_apply_defaults(cfg, default_subtype=mix_subtype) for cfg in configs]

        def _disambig_tag(cfg: ExportConfig) -> str:
            parts = [f"{cfg.sample_rate}hz"]
            if cfg.resolved_subtype is not None:
                parts.append(cfg.resolved_subtype.lower())
            elif cfg.resolved_quality is not None:
                parts.append(re.sub(r"[^a-z0-9]+", "", str(cfg.resolved_quality).lower()))
            return "_".join(parts)

        unnamed_fmt_counts: dict[ExportFormat, int] = {}
        for cfg in mix_configs:
            if cfg.filename is None:
                fmt = ExportFormat.parse(cfg.format)
                unnamed_fmt_counts[fmt] = unnamed_fmt_counts.get(fmt, 0) + 1

        reserved_names = {"stems", "bus_stems", "report.json"}
        seen_filenames: set[str] = set()
        seen_keys: set[str] = set()
        mix_plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []

        for cfg in mix_configs:
            fmt = ExportFormat.parse(cfg.format)
            if cfg.filename is not None:
                filename = cfg.filename
                key = filename
            elif unnamed_fmt_counts[fmt] == 1:
                filename = f"mix.{fmt.value}"
                key = fmt.value
            else:
                tag = _disambig_tag(cfg)
                filename = f"mix_{tag}.{fmt.value}"
                key = filename

            if filename in reserved_names:
                raise ValueError(
                    f"Export filename {filename!r} collides with a reserved render output."
                )
            if filename in seen_filenames:
                raise ValueError(
                    f"Duplicate export filename {filename!r}. Specify distinct filename=... values."
                )
            seen_filenames.add(filename)
            if key in seen_keys:
                key = filename
            seen_keys.add(key)
            mix_plan.append((key, filename, cfg, _merge_cfg_meta(cfg)))

        def _build_stem_plan(
            selected_cfgs: list[ExportConfig],
        ) -> list[tuple[str, str, ExportConfig, ExportMetadata | None]]:
            if not selected_cfgs:
                default_cfg = ExportConfig(
                    format=ExportFormat.WAV,
                    bit_depth=stem_subtype,
                    clip_guard=clip_guard,
                    dither=dither,
                    dither_seed=dither_seed,
                )
                return [("wav", ".wav", default_cfg, base_meta)]
            resolved_cfgs = [
                _apply_defaults(c, default_subtype=stem_subtype) for c in selected_cfgs
            ]
            fmt_counts: dict[ExportFormat, int] = {}
            for c in resolved_cfgs:
                fmt = ExportFormat.parse(c.format)
                fmt_counts[fmt] = fmt_counts.get(fmt, 0) + 1
            plan: list[tuple[str, str, ExportConfig, ExportMetadata | None]] = []
            seen_suffixes: set[str] = set()
            for c in resolved_cfgs:
                fmt = ExportFormat.parse(c.format)
                if fmt_counts[fmt] == 1:
                    suffix = f".{fmt.value}"
                    key = fmt.value
                else:
                    tag = _disambig_tag(c)
                    suffix = f"_{tag}.{fmt.value}"
                    key = f"{fmt.value}_{tag}"
                if suffix in seen_suffixes:
                    raise ValueError(
                        f"Duplicate stem export suffix {suffix!r} in exports configuration."
                    )
                seen_suffixes.add(suffix)
                plan.append((key, suffix, c, _merge_cfg_meta(c)))
            return plan

        stem_cfgs = [c for c in configs if c.include_stems]
        bus_cfgs = [c for c in configs if c.include_bus_stems or c.include_stems]
        return mix_plan, _build_stem_plan(stem_cfgs), _build_stem_plan(bus_cfgs)

    def export_dawproject(
        self,
        path: str | Path,
        *,
        metadata: Mapping[str, str] | None = None,
        include_vibewhl_sidecar: bool = True,
    ) -> Any:
        """Export this Session to a ``.dawproject`` v1.0 archive and return an ``InterchangeReport``."""
        from vibewhl.assembly._hooks import get_dawproject_handlers

        export_dawproject, _ = get_dawproject_handlers()
        return export_dawproject(
            self,
            path,
            metadata=metadata,
            include_vibewhl_sidecar=include_vibewhl_sidecar,
        )

    @classmethod
    def from_dawproject(
        cls,
        path: str | Path,
        *,
        placeholder_instrument: Callable[[], Any] | None = None,
    ) -> tuple[Session, Any]:
        """Import a ``.dawproject`` v1.0 archive into a new ``Session`` and ``InterchangeReport``."""
        from vibewhl.assembly._hooks import get_dawproject_handlers

        _, import_dawproject = get_dawproject_handlers()
        return import_dawproject(path, placeholder_instrument=placeholder_instrument)


def _session_get_tuning_system(
    self: Session,
) -> TuningProtocol | Callable[[int], float] | None:
    return self.tuning


def _session_set_tuning_system(self: Session, value: Any | None) -> None:
    warnings.warn(
        "Session.tuning_system is deprecated; use 'tuning' instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    self.tuning = value


Session.tuning_system = property(
    _session_get_tuning_system, _session_set_tuning_system
)  # type: ignore[assignment]
