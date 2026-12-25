"""Typed dependency-inversion hook registries for Layer 1 (`vibewhl.core`) modules.

Allows leaf modules in ``vibewhl.core`` to invoke sibling or higher-layer
implementations (streaming I/O, export, audio-to-MIDI transcription, MIDI FX,
sample library, DrumSynth, genre palettes) via statically typed ``Protocol``
callbacks registered by the owning package—with zero ``importlib.import_module``
or upward runtime imports inside ``vibewhl.core``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from vibewhl.core.errors import DSPExecutionError

if TYPE_CHECKING:
    from vibewhl.core.buffer import AudioBuffer
    from vibewhl.core.dither import DitherMode
    from vibewhl.core.export import (
        ClipGuard,
        ExportConfig,
        ExportFormat,
        ExportMetadata,
        ExportResult,
    )
    from vibewhl.core.midi_fx import MidiFXChain
    from vibewhl.core.pattern import Pattern
    from vibewhl.core.presets import Preset
    from vibewhl.core.timeline import Timeline


class StreamReadAllFn(Protocol):
    """Typed callback for reading an audio file through ``AudioStreamReader``."""

    def __call__(
        self,
        path: Path,
        *,
        target_sample_rate: int = ...,
        allow_ffmpeg: bool = False,
    ) -> AudioBuffer: ...


IsM4AOrAACFn = Callable[[Path], bool]


class ExportBufferFn(Protocol):
    """Typed callback for ``vibewhl.core.export.export_buffer``."""

    def __call__(
        self,
        buf: AudioBuffer,
        path: str | Path,
        *,
        format: ExportFormat | str | None = None,
        sample_rate: int = ...,
        bit_depth: int | str | None = None,
        quality: str | float | None = None,
        bitrate: str | int | None = None,
        dither: DitherMode | bool | None = None,
        dither_seed: Any = ...,
        clip_guard: ClipGuard | None = None,
        m4a_codec: str | None = None,
        m4a_max_peak_dbfs: float | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        config: ExportConfig | None = None,
    ) -> ExportResult: ...


class AudioToMidiFn(Protocol):
    """Typed callback for ``vibewhl.core.transcription.audio_to_midi``."""

    def __call__(
        self,
        source: AudioBuffer | str | Path,
        *,
        mode: Literal["melody", "drums", "harmony"] = "melody",
        timeline: Timeline | None = None,
        bpm: float | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> Pattern: ...


class MidiFXChainFactoryFn(Protocol):
    """Typed factory returning a new ``MidiFXChain`` instance."""

    def __call__(self, *, seed: int = 0) -> MidiFXChain: ...


class SampleEntryProtocol(Protocol):
    """Structural protocol for resolved sample-library metadata entries."""

    @property
    def id(self) -> str: ...

    @property
    def bpm(self) -> float | None: ...


LoadSampleFn = Callable[[str], "AudioBuffer"]
ResolveSampleFn = Callable[[str], SampleEntryProtocol]
ParseBpmFromNameFn = Callable[[str], float | None]
RenderDrumsynthFn = Callable[[Path], "AudioBuffer"]


class GenrePaletteProtocol(Protocol):
    """Structural protocol for genre reference palette objects."""

    @property
    def name(self) -> str: ...

    @property
    def target_lufs(self) -> float: ...

    @property
    def target_lra_range(self) -> tuple[float, float]: ...

    @property
    def target_third_octave_db(self) -> Sequence[float]: ...

    @property
    def target_spectral_tilt_db_per_oct(self) -> float: ...

    @property
    def target_stereo_width_range(self) -> tuple[float, float]: ...


GetGenrePaletteFn = Callable[[str], GenrePaletteProtocol]


class ResolveAssetPathFn(Protocol):
    """Typed callback for resolving a filesystem asset path via the runtime resolver."""

    def __call__(
        self,
        raw_path: str | Path,
        *,
        asset_type: str = "audio",
        source_surface: str = "",
        must_exist: bool = True,
    ) -> Path | None: ...


class RecordAssetTraceFn(Protocol):
    """Typed callback for recording an asset trace/audit event."""

    def __call__(
        self,
        original_path: str | Path,
        resolved_path: str | Path | None,
        *,
        asset_type: str = "audio",
        status: Literal["ok", "remapped", "missing"] = "ok",
        source_surface: str = "",
    ) -> None: ...


IsAssetAuditModeFn = Callable[[], bool]
PresetKeysFn = Callable[[], frozenset[str]]


class BuildInstrumentFromPresetFn(Protocol):
    """Typed callback for ``vibewhl.assembly.presets.build_instrument_from_preset``."""

    def __call__(
        self,
        preset: Preset,
        *,
        allow_custom_dsp: bool = False,
        allow_external_paths: bool = False,
        allowed_root: str | Path | None = None,
        allow_ffmpeg: bool = False,
    ) -> Any: ...


_STREAM_READ_ALL: StreamReadAllFn | None = None
_IS_M4A_OR_AAC: IsM4AOrAACFn | None = None
_EXPORT_BUFFER: ExportBufferFn | None = None
_AUDIO_TO_MIDI: AudioToMidiFn | None = None
_DETECT_TEMPO: Callable[..., Any] | None = None
_CHORD_LANE_FACTORY: Callable[..., Any] | None = None
_PATTERN_TO_CHORD_LANE: Callable[..., Any] | None = None
_MIDI_FX_FACTORY: MidiFXChainFactoryFn | None = None
_MIDI_FX_RACK_FACTORY: Callable[..., Any] | None = None
_LOAD_SAMPLE: LoadSampleFn | None = None
_RESOLVE_SAMPLE: ResolveSampleFn | None = None
_PARSE_BPM_FROM_NAME: ParseBpmFromNameFn | None = None
_RENDER_DRUMSYNTH: RenderDrumsynthFn | None = None
_GET_GENRE_PALETTE: GetGenrePaletteFn | None = None
_RESOLVE_ASSET_PATH: ResolveAssetPathFn | None = None
_RECORD_ASSET_TRACE: RecordAssetTraceFn | None = None
_IS_ASSET_AUDIT_MODE: IsAssetAuditModeFn | None = None
_DRUM_PRESET_KEYS: PresetKeysFn | None = None
_SPECTRAL_PRESET_KEYS: PresetKeysFn | None = None
_BUILD_INSTRUMENT_FROM_PRESET: BuildInstrumentFromPresetFn | None = None
_HOOK_BOOTSTRAPPER: Callable[[str], None] | None = None


def register_hook_bootstrapper(bootstrapper: Callable[[str], None] | None) -> None:
    """Register a lazy hook bootstrapper callback for on-demand subpackage registration."""
    global _HOOK_BOOTSTRAPPER
    _HOOK_BOOTSTRAPPER = bootstrapper


def _ensure_hooks_bootstrapped(domain: str) -> None:
    """Trigger lazy hook registration for ``domain`` (``core``, ``fx``, ``instruments``, ``assembly``)."""
    if _HOOK_BOOTSTRAPPER is not None:
        _HOOK_BOOTSTRAPPER(domain)
        return
    logger_bootstrap = getattr(logging.getLogger("vibewhl"), "_hook_bootstrapper", None)
    if callable(logger_bootstrap):
        logger_bootstrap(domain)
        return
    try:
        import importlib.metadata

        eps = importlib.metadata.entry_points(group="vibewhl.hook_bootstrappers")
    except Exception:  # noqa: BLE001
        return
    for ep in eps:
        fn = ep.load()
        if callable(fn):
            fn(domain)


def register_stream_reader_handlers(
    read_all: StreamReadAllFn,
    is_m4a_or_aac: IsM4AOrAACFn,
) -> None:
    """Register streaming audio reader callbacks (populated by ``vibewhl.core``)."""
    global _STREAM_READ_ALL, _IS_M4A_OR_AAC
    _STREAM_READ_ALL = read_all
    _IS_M4A_OR_AAC = is_m4a_or_aac


def get_stream_reader_handlers() -> tuple[StreamReadAllFn, IsM4AOrAACFn]:
    """Return ``(read_all, is_m4a_or_aac)`` streaming callbacks."""
    if _STREAM_READ_ALL is None or _IS_M4A_OR_AAC is None:
        _ensure_hooks_bootstrapped("core")
    if _STREAM_READ_ALL is None or _IS_M4A_OR_AAC is None:
        raise RuntimeError(
            "Streaming audio reader handlers are not registered; import vibewhl.core first."
        )
    return _STREAM_READ_ALL, _IS_M4A_OR_AAC


def register_export_handler(export_buffer: ExportBufferFn) -> None:
    """Register the ``export_buffer`` callback (populated by ``vibewhl.core``)."""
    global _EXPORT_BUFFER
    _EXPORT_BUFFER = export_buffer


def get_export_handler() -> ExportBufferFn:
    """Return the registered ``export_buffer`` callback."""
    if _EXPORT_BUFFER is None:
        _ensure_hooks_bootstrapped("core")
    if _EXPORT_BUFFER is None:
        raise RuntimeError(
            "Export handler is not registered; import vibewhl.core first."
        )
    return _EXPORT_BUFFER


def register_audio_to_midi_handler(audio_to_midi: AudioToMidiFn) -> None:
    """Register the ``audio_to_midi`` callback (populated by ``vibewhl.core``)."""
    global _AUDIO_TO_MIDI
    _AUDIO_TO_MIDI = audio_to_midi


def get_audio_to_midi_handler() -> AudioToMidiFn:
    """Return the registered ``audio_to_midi`` callback."""
    if _AUDIO_TO_MIDI is None:
        _ensure_hooks_bootstrapped("core")
    if _AUDIO_TO_MIDI is None:
        raise RuntimeError(
            "audio_to_midi handler is not registered; import vibewhl.core first."
        )
    return _AUDIO_TO_MIDI


def register_detect_tempo_handler(handler: Callable[..., Any]) -> None:
    """Register the lazy ``detect_tempo`` callback (populated by ``vibewhl.core``)."""
    global _DETECT_TEMPO
    _DETECT_TEMPO = handler


def get_detect_tempo_handler() -> Callable[..., Any]:
    """Return the registered ``detect_tempo`` callback."""
    if _DETECT_TEMPO is None:
        _ensure_hooks_bootstrapped("core")
    if _DETECT_TEMPO is None:
        raise DSPExecutionError(
            "detect_tempo handler is not registered; import vibewhl.core first."
        )
    return _DETECT_TEMPO


def register_chord_lane_factory(factory: Callable[..., Any]) -> None:
    """Register the lazy ``ChordLane`` factory (populated by ``vibewhl.core``)."""
    global _CHORD_LANE_FACTORY
    _CHORD_LANE_FACTORY = factory


def get_chord_lane_factory() -> Callable[..., Any]:
    """Return the registered ``ChordLane`` factory."""
    if _CHORD_LANE_FACTORY is None:
        _ensure_hooks_bootstrapped("core")
    if _CHORD_LANE_FACTORY is None:
        raise DSPExecutionError(
            "ChordLane factory is not registered; import vibewhl.core first."
        )
    return _CHORD_LANE_FACTORY


def register_pattern_to_chord_lane_handler(handler: Callable[..., Any]) -> None:
    """Register the lazy ``ChordLane.from_pattern`` callback (populated by ``vibewhl.core``)."""
    global _PATTERN_TO_CHORD_LANE
    _PATTERN_TO_CHORD_LANE = handler


def get_pattern_to_chord_lane_handler() -> Callable[..., Any]:
    """Return the registered ``ChordLane.from_pattern`` callback."""
    if _PATTERN_TO_CHORD_LANE is None:
        _ensure_hooks_bootstrapped("core")
    if _PATTERN_TO_CHORD_LANE is None:
        raise DSPExecutionError(
            "pattern_to_chord_lane handler is not registered; import vibewhl.core first."
        )
    return _PATTERN_TO_CHORD_LANE


def register_midi_fx_factory(factory: MidiFXChainFactoryFn) -> None:
    """Register the ``MidiFXChain`` factory (populated by ``vibewhl.core``)."""
    global _MIDI_FX_FACTORY
    _MIDI_FX_FACTORY = factory


def get_midi_fx_factory() -> MidiFXChainFactoryFn:
    """Return the registered ``MidiFXChain`` factory."""
    if _MIDI_FX_FACTORY is None:
        _ensure_hooks_bootstrapped("core")
    if _MIDI_FX_FACTORY is None:
        raise RuntimeError(
            "MidiFXChain factory is not registered; import vibewhl.core first."
        )
    return _MIDI_FX_FACTORY


def register_midi_fx_rack_factory(factory: Callable[..., Any]) -> None:
    """Register the ``MidiFXRack`` factory (populated by ``vibewhl.core``)."""
    global _MIDI_FX_RACK_FACTORY
    _MIDI_FX_RACK_FACTORY = factory


def get_midi_fx_rack_factory() -> Callable[..., Any]:
    """Return the registered ``MidiFXRack`` factory."""
    if _MIDI_FX_RACK_FACTORY is None:
        _ensure_hooks_bootstrapped("core")
    if _MIDI_FX_RACK_FACTORY is None:
        raise DSPExecutionError(
            "MidiFXRack factory is not registered; import vibewhl.core first."
        )
    return _MIDI_FX_RACK_FACTORY


def register_sample_library_handlers(
    load_sample: LoadSampleFn,
    resolve_sample: ResolveSampleFn,
    parse_bpm_from_name: ParseBpmFromNameFn,
) -> None:
    """Register sample-library callbacks (populated by ``vibewhl.instruments``)."""
    global _LOAD_SAMPLE, _RESOLVE_SAMPLE, _PARSE_BPM_FROM_NAME
    _LOAD_SAMPLE = load_sample
    _RESOLVE_SAMPLE = resolve_sample
    _PARSE_BPM_FROM_NAME = parse_bpm_from_name


def get_sample_library_handlers() -> tuple[
    LoadSampleFn, ResolveSampleFn, ParseBpmFromNameFn
]:
    """Return ``(load_sample, resolve_sample, parse_bpm_from_name)`` callbacks."""
    if _LOAD_SAMPLE is None or _RESOLVE_SAMPLE is None or _PARSE_BPM_FROM_NAME is None:
        _ensure_hooks_bootstrapped("instruments")
    if _LOAD_SAMPLE is None or _RESOLVE_SAMPLE is None or _PARSE_BPM_FROM_NAME is None:
        raise RuntimeError(
            "Sample library handlers are not registered; import vibewhl.instruments first."
        )
    return _LOAD_SAMPLE, _RESOLVE_SAMPLE, _PARSE_BPM_FROM_NAME


def register_drumsynth_renderer(render_drumsynth: RenderDrumsynthFn) -> None:
    """Register the ``render_drumsynth`` callback (populated by ``vibewhl.instruments``)."""
    global _RENDER_DRUMSYNTH
    _RENDER_DRUMSYNTH = render_drumsynth


def get_drumsynth_renderer() -> RenderDrumsynthFn:
    """Return the registered ``render_drumsynth`` callback."""
    if _RENDER_DRUMSYNTH is None:
        _ensure_hooks_bootstrapped("instruments")
    if _RENDER_DRUMSYNTH is None:
        raise RuntimeError(
            "DrumSynth renderer is not registered; import vibewhl.instruments first."
        )
    return _RENDER_DRUMSYNTH


def register_genre_palette_resolver(get_genre_palette: GetGenrePaletteFn) -> None:
    """Register the ``get_genre_palette`` callback (populated by ``vibewhl.instruments``)."""
    global _GET_GENRE_PALETTE
    _GET_GENRE_PALETTE = get_genre_palette


def get_genre_palette_resolver() -> GetGenrePaletteFn:
    """Return the registered ``get_genre_palette`` callback."""
    if _GET_GENRE_PALETTE is None:
        _ensure_hooks_bootstrapped("instruments")
    if _GET_GENRE_PALETTE is None:
        raise RuntimeError(
            "Genre palette resolver is not registered; import vibewhl.instruments first."
        )
    return _GET_GENRE_PALETTE


def register_asset_resolver_handlers(
    resolve_asset_path: ResolveAssetPathFn,
    record_asset_trace: RecordAssetTraceFn,
    is_asset_audit_mode: IsAssetAuditModeFn,
) -> None:
    """Register runtime asset resolver callbacks (populated by ``vibewhl.core``)."""
    global _RESOLVE_ASSET_PATH, _RECORD_ASSET_TRACE, _IS_ASSET_AUDIT_MODE
    _RESOLVE_ASSET_PATH = resolve_asset_path
    _RECORD_ASSET_TRACE = record_asset_trace
    _IS_ASSET_AUDIT_MODE = is_asset_audit_mode


def get_asset_resolver_handlers() -> tuple[
    ResolveAssetPathFn, RecordAssetTraceFn, IsAssetAuditModeFn
]:
    """Return ``(resolve_asset_path, record_asset_trace, is_asset_audit_mode)`` callbacks."""
    if (
        _RESOLVE_ASSET_PATH is None
        or _RECORD_ASSET_TRACE is None
        or _IS_ASSET_AUDIT_MODE is None
    ):
        _ensure_hooks_bootstrapped("core")
    if (
        _RESOLVE_ASSET_PATH is None
        or _RECORD_ASSET_TRACE is None
        or _IS_ASSET_AUDIT_MODE is None
    ):
        from vibewhl.core._asset_resolver import (
            is_asset_audit_mode,
            record_asset_trace,
            resolve_asset_path,
        )

        register_asset_resolver_handlers(
            resolve_asset_path, record_asset_trace, is_asset_audit_mode
        )
    assert _RESOLVE_ASSET_PATH is not None
    assert _RECORD_ASSET_TRACE is not None
    assert _IS_ASSET_AUDIT_MODE is not None
    return _RESOLVE_ASSET_PATH, _RECORD_ASSET_TRACE, _IS_ASSET_AUDIT_MODE


def register_preset_key_providers(
    drum_preset_keys: PresetKeysFn,
    spectral_preset_keys: PresetKeysFn,
) -> None:
    """Register bundled drum/spectral preset key providers (populated by ``vibewhl.instruments``)."""
    global _DRUM_PRESET_KEYS, _SPECTRAL_PRESET_KEYS
    _DRUM_PRESET_KEYS = drum_preset_keys
    _SPECTRAL_PRESET_KEYS = spectral_preset_keys


def get_preset_key_providers() -> tuple[PresetKeysFn, PresetKeysFn]:
    """Return ``(drum_preset_keys, spectral_preset_keys)`` providers."""
    if _DRUM_PRESET_KEYS is None or _SPECTRAL_PRESET_KEYS is None:
        _ensure_hooks_bootstrapped("instruments")
    if _DRUM_PRESET_KEYS is None or _SPECTRAL_PRESET_KEYS is None:
        raise DSPExecutionError(
            "Preset key providers are not registered; import vibewhl.instruments first."
        )
    return _DRUM_PRESET_KEYS, _SPECTRAL_PRESET_KEYS


def register_build_instrument_from_preset_handler(
    builder: BuildInstrumentFromPresetFn,
) -> None:
    """Register ``build_instrument_from_preset`` callback (populated by ``vibewhl.assembly``)."""
    global _BUILD_INSTRUMENT_FROM_PRESET
    _BUILD_INSTRUMENT_FROM_PRESET = builder


def get_build_instrument_from_preset_handler() -> BuildInstrumentFromPresetFn:
    """Return the registered ``build_instrument_from_preset`` callback."""
    if _BUILD_INSTRUMENT_FROM_PRESET is None:
        _ensure_hooks_bootstrapped("assembly")
    if _BUILD_INSTRUMENT_FROM_PRESET is None:
        raise DSPExecutionError(
            "build_instrument_from_preset handler is not registered; import vibewhl.assembly first."
        )
    return _BUILD_INSTRUMENT_FROM_PRESET
