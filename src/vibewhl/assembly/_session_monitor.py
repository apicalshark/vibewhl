"""Non-printing Control Room bus, Cue Mixes, PFL/AFL Listen bus, and Reference A/B mixin for Session."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from vibewhl.core.analysis import compare_to_reference
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.delivery import (
    DeliveryPreset,
    resolve_delivery_preset,
    validate_lossy_codec,
)
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    validate_finite_float,
)
from vibewhl.core.routing_types import SendRoute
from vibewhl.fx.chain import FXChain
from vibewhl.fx.control_room import (
    HeadphoneCalBand,
    apply_control_room_dsp,
    validate_channel_mode,
    validate_speaker_profile,
)
from vibewhl.fx.effect_rack import normalize_fx_chain

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object

ListenMode = Literal["pfl", "afl"]
_VALID_LISTEN_MODES: frozenset[str] = frozenset({"pfl", "afl"})
SpatialFolddownMode = Literal["none", "stereo", "binaural", "mono"]
_VALID_SPATIAL_FOLDDOWN_MODES: frozenset[str] = frozenset(
    {"none", "stereo", "binaural", "mono"}
)


@dataclass
class ControlRoomConfig:
    """Monitoring-only Control Room chain (never printed by ``Session.render``)."""

    fx: FXChain | None = None
    dim_db: float = 0.0
    mono: bool = False
    enabled: bool = True
    speaker_profile: str = "nearfield"
    headphone_cal: tuple[HeadphoneCalBand, ...] | None = None
    crossfeed: bool = False
    crossfeed_cutoff_hz: float = 700.0
    crossfeed_feed_db: float = -4.5
    channel_mode: str = "stereo"
    codec_preview: str | None = None
    codec_bitrate: str | int = "128k"
    codec_artifacts_only: bool = False
    loudness_target: str | DeliveryPreset | None = None
    loudness_allow_boost: bool = False
    spatial_folddown: SpatialFolddownMode = "none"
    gain_match: bool = False

    def __post_init__(self) -> None:
        self.dim_db = validate_finite_float("ControlRoomConfig.dim_db", self.dim_db)
        self.mono = bool(self.mono)
        self.enabled = bool(self.enabled)
        self.speaker_profile = validate_speaker_profile(self.speaker_profile)
        self.channel_mode = validate_channel_mode(self.channel_mode)
        self.crossfeed = bool(self.crossfeed)
        self.crossfeed_cutoff_hz = validate_finite_float(
            "ControlRoomConfig.crossfeed_cutoff_hz", self.crossfeed_cutoff_hz
        )
        self.crossfeed_feed_db = validate_finite_float(
            "ControlRoomConfig.crossfeed_feed_db", self.crossfeed_feed_db
        )
        if self.headphone_cal is not None:
            self.headphone_cal = tuple(self.headphone_cal)
        if self.codec_preview is not None:
            self.codec_preview = validate_lossy_codec(self.codec_preview)
        self.codec_artifacts_only = bool(self.codec_artifacts_only)
        if self.loudness_target is not None:
            self.loudness_target = resolve_delivery_preset(self.loudness_target)
        self.loudness_allow_boost = bool(self.loudness_allow_boost)
        sf_norm = str(self.spatial_folddown).strip().lower()
        if sf_norm not in _VALID_SPATIAL_FOLDDOWN_MODES:
            raise ParameterValidationError(
                f"ControlRoomConfig.spatial_folddown must be one of {sorted(_VALID_SPATIAL_FOLDDOWN_MODES)}, got {self.spatial_folddown!r}",
                parameter="spatial_folddown",
                value=self.spatial_folddown,
            )
        self.spatial_folddown = sf_norm  # type: ignore[assignment]
        self.gain_match = bool(self.gain_match)


@dataclass
class CueMix:
    """Non-printing performer headphone / studio cue mix reusing ``SendRoute`` tap modes."""

    name: str
    sends: dict[str, SendRoute] = field(default_factory=dict)
    fader_db: float = 0.0
    fx: FXChain | None = None
    muted: bool = False

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ParameterValidationError(
                "CueMix.name must be a non-empty string",
                parameter="name",
                value=self.name,
            )
        self.fader_db = validate_finite_float("CueMix.fader_db", self.fader_db)
        self.muted = bool(self.muted)
        if self.fx is not None:
            self.fx = normalize_fx_chain(self.fx)


@dataclass
class ListenConfig:
    """Non-printing PFL/AFL listen bus configuration."""

    target: str | None = None
    mode: ListenMode = "afl"
    dim_others_db: float = -120.0

    def __post_init__(self) -> None:
        norm = str(self.mode).strip().lower()
        if norm not in _VALID_LISTEN_MODES:
            raise ParameterValidationError(
                f"ListenConfig.mode must be 'pfl' or 'afl', got {self.mode!r}",
                parameter="mode",
                value=self.mode,
            )
        self.mode = norm  # type: ignore[assignment]
        self.dim_others_db = validate_finite_float(
            "ListenConfig.dim_others_db", self.dim_others_db
        )


@dataclass(frozen=True)
class ReferenceABResult:
    """Loudness-matched Reference A/B comparison result."""

    mix: AudioBuffer
    reference: AudioBuffer
    reference_matched: AudioBuffer
    mix_lufs: float
    reference_lufs: float
    gain_offset_db: float
    loudness_matched: bool
    comparison: Any


def _normalize_cue_sends(
    sends: Mapping[str, float | SendRoute] | Sequence[SendRoute] | None,
) -> dict[str, SendRoute]:
    out: dict[str, SendRoute] = {}
    if sends is None:
        return out
    if isinstance(sends, Mapping):
        for src_name, val in sends.items():
            if isinstance(val, SendRoute):
                out[str(src_name)] = val
            else:
                out[str(src_name)] = SendRoute(
                    target=str(src_name), gain_db=float(val), tap="post_fader"
                )
    else:
        for route in sends:
            out[str(route.target)] = route
    return out


class _SessionMonitorMixin(_SessionMixinHost):
    """Non-printing Control Room monitoring, Cue Mixes, PFL/AFL listen bus, and Reference A/B."""

    def _ensure_monitor_state(self) -> ControlRoomConfig:
        cfg = getattr(self, "_control_room", None)
        if cfg is None:
            cfg = ControlRoomConfig()
            object.__setattr__(self, "_control_room", cfg)
        return cfg

    def _ensure_cue_mixes(self) -> dict[str, CueMix]:
        cues = getattr(self, "_cue_mixes", None)
        if cues is None:
            cues = {}
            object.__setattr__(self, "_cue_mixes", cues)
        return cues

    def _ensure_listen_config(self) -> ListenConfig:
        cfg = getattr(self, "_listen_config", None)
        if cfg is None:
            cfg = ListenConfig()
            object.__setattr__(self, "_listen_config", cfg)
        return cfg

    @property
    def control_room(self) -> ControlRoomConfig:
        """Non-printing Control Room monitoring configuration."""
        return self._ensure_monitor_state()

    @property
    def control_room_fx(self) -> FXChain | None:
        return self._ensure_monitor_state().fx

    @control_room_fx.setter
    def control_room_fx(self, value: Any) -> None:
        self._ensure_monitor_state().fx = normalize_fx_chain(value)

    def set_control_room(
        self,
        config: ControlRoomConfig | None = None,
        *,
        fx: Any = None,
        dim_db: float | None = None,
        mono: bool | None = None,
        enabled: bool | None = None,
        speaker_profile: str | None = None,
        headphone_cal: Sequence[HeadphoneCalBand] | None = None,
        crossfeed: bool | None = None,
        crossfeed_cutoff_hz: float | None = None,
        crossfeed_feed_db: float | None = None,
        channel_mode: str | None = None,
        codec_preview: str | None = None,
        codec_bitrate: str | int | None = None,
        codec_artifacts_only: bool | None = None,
        loudness_target: str | DeliveryPreset | None = None,
        loudness_allow_boost: bool | None = None,
        spatial_folddown: str | None = None,
        gain_match: bool | None = None,
    ) -> Any:
        """Configure the non-printing Control Room monitoring bus."""
        if config is not None:
            if not isinstance(config, ControlRoomConfig):
                raise ParameterValidationError(
                    f"config must be a ControlRoomConfig or None, got {type(config).__name__}",
                    parameter="config",
                    value=config,
                )
            object.__setattr__(self, "_control_room", config)
            cfg = config
        else:
            cfg = self._ensure_monitor_state()
        if fx is not None:
            cfg.fx = normalize_fx_chain(fx)
        if dim_db is not None:
            cfg.dim_db = validate_finite_float("dim_db", dim_db)
        if mono is not None:
            cfg.mono = bool(mono)
        if enabled is not None:
            cfg.enabled = bool(enabled)
        if speaker_profile is not None:
            cfg.speaker_profile = validate_speaker_profile(speaker_profile)
        if headphone_cal is not None:
            cfg.headphone_cal = tuple(headphone_cal)
        if crossfeed is not None:
            cfg.crossfeed = bool(crossfeed)
        if crossfeed_cutoff_hz is not None:
            cfg.crossfeed_cutoff_hz = validate_finite_float(
                "crossfeed_cutoff_hz", crossfeed_cutoff_hz
            )
        if crossfeed_feed_db is not None:
            cfg.crossfeed_feed_db = validate_finite_float(
                "crossfeed_feed_db", crossfeed_feed_db
            )
        if channel_mode is not None:
            cfg.channel_mode = validate_channel_mode(channel_mode)
        if codec_preview is not None:
            cfg.codec_preview = (
                None
                if str(codec_preview).strip().lower() in ("", "none", "off")
                else validate_lossy_codec(codec_preview)
            )
        if codec_bitrate is not None:
            cfg.codec_bitrate = codec_bitrate
        if codec_artifacts_only is not None:
            cfg.codec_artifacts_only = bool(codec_artifacts_only)
        if loudness_target is not None:
            if isinstance(loudness_target, str) and loudness_target.strip().lower() in (
                "",
                "none",
                "off",
            ):
                cfg.loudness_target = None
            else:
                cfg.loudness_target = resolve_delivery_preset(loudness_target)
        if loudness_allow_boost is not None:
            cfg.loudness_allow_boost = bool(loudness_allow_boost)
        if spatial_folddown is not None:
            sf_norm = str(spatial_folddown).strip().lower()
            if sf_norm not in _VALID_SPATIAL_FOLDDOWN_MODES:
                raise ParameterValidationError(
                    f"spatial_folddown must be one of {sorted(_VALID_SPATIAL_FOLDDOWN_MODES)}, got {spatial_folddown!r}",
                    parameter="spatial_folddown",
                    value=spatial_folddown,
                )
            cfg.spatial_folddown = sf_norm  # type: ignore[assignment]
        if gain_match is not None:
            cfg.gain_match = bool(gain_match)
        return self

    def monitor(
        self,
        buf: Any = None,
        *,
        allow_ffmpeg: bool = False,
        gain_match: bool | None = None,
        **render_kwargs: Any,
    ) -> AudioBuffer:
        """Audition a rendered mix (or multichannel spatial buffer) through the non-printing Control Room bus."""
        cfg = self._ensure_monitor_state()
        if buf is not None:
            out = buf
        else:
            prev = self.render_preview(**render_kwargs)
            out = prev.audio if hasattr(prev, "audio") else prev

        from vibewhl.core.multichannel import ChannelLayout, MultichannelBuffer

        if isinstance(out, MultichannelBuffer):
            from vibewhl.fx.ambisonics import (
                decode_foa_binaural,
                decode_foa_surround,
                downmix_surround_to_stereo,
            )

            fold = cfg.spatial_folddown if cfg.spatial_folddown != "none" else "stereo"
            if out.layout in (ChannelLayout.FOA_AMBIX, ChannelLayout.FOA_FUMA):
                if fold == "binaural":
                    out = decode_foa_binaural(out)
                else:
                    out = downmix_surround_to_stereo(
                        decode_foa_surround(out, layout=ChannelLayout.SURROUND_5_1)
                    )
            elif out.layout in (
                ChannelLayout.SURROUND_5_1,
                ChannelLayout.SURROUND_7_1,
            ):
                out = downmix_surround_to_stereo(out)
            else:
                ch_l = out.channel(0)
                ch_r = out.channel(1 if out.num_channels > 1 else 0)
                out = AudioBuffer(np.vstack([ch_l, ch_r]))
            if fold == "mono":
                m = (0.5 * (out.data[0] + out.data[1])).astype(np.float32)
                out = AudioBuffer(np.vstack([m, m]))
        elif cfg.spatial_folddown == "mono" and isinstance(out, AudioBuffer):
            m = (0.5 * (out.data[0] + out.data[1])).astype(np.float32)
            out = AudioBuffer(np.vstack([m, m]))

        if not cfg.enabled:
            return out
        return apply_control_room_dsp(
            out,
            speaker_profile=cfg.speaker_profile,
            headphone_cal=cfg.headphone_cal,
            crossfeed=cfg.crossfeed,
            crossfeed_cutoff_hz=cfg.crossfeed_cutoff_hz,
            crossfeed_feed_db=cfg.crossfeed_feed_db,
            channel_mode=cfg.channel_mode,
            mono=cfg.mono,
            dim_db=cfg.dim_db,
            fx=cfg.fx,
            loudness_target=cfg.loudness_target,
            loudness_allow_boost=cfg.loudness_allow_boost,
            codec_preview=cfg.codec_preview,
            codec_bitrate=cfg.codec_bitrate,
            codec_artifacts_only=cfg.codec_artifacts_only,
            allow_ffmpeg=allow_ffmpeg,
            gain_match=cfg.gain_match if gain_match is None else bool(gain_match),
        )

    # ------------------------------------------------------------------
    # Cue Mixes (non-printing performer / headphone mixes)
    # ------------------------------------------------------------------

    @property
    def cue_mixes(self) -> dict[str, CueMix]:
        """Mapping of named non-printing CueMix configurations."""
        return dict(self._ensure_cue_mixes())

    def add_cue_mix(
        self,
        name: str,
        *,
        sends: Mapping[str, float | SendRoute] | Sequence[SendRoute] | None = None,
        fader_db: float = 0.0,
        fx: Any = None,
        muted: bool = False,
    ) -> CueMix:
        """Register or update a non-printing studio cue mix."""
        cue = CueMix(
            name=name,
            sends=_normalize_cue_sends(sends),
            fader_db=fader_db,
            fx=normalize_fx_chain(fx) if fx is not None else None,
            muted=muted,
        )
        self._ensure_cue_mixes()[cue.name] = cue
        return cue

    def remove_cue_mix(self, name: str) -> Any:
        """Remove a registered cue mix by name."""
        cues = self._ensure_cue_mixes()
        if name not in cues:
            raise LookupValidationError(
                f"Unknown cue mix {name!r}; available: {sorted(cues)}"
            )
        del cues[name]
        return self

    def _resolve_monitor_duration(
        self, duration_beats: float | None = None
    ) -> tuple[float, int]:
        """Resolve monitoring/cue render duration from explicit beats or session bars."""
        tl = self.timeline
        if duration_beats is not None:
            total_beats = float(duration_beats)
        else:
            bars = getattr(self, "bars", None)
            if bars is not None:
                total_beats = float(tl.bars_to_beats(bars))
            else:
                total_beats = float(getattr(self, "duration_beats", None) or 4.0)
        total_samples = max(1, tl.beats_to_samples(total_beats))
        return total_beats, total_samples

    def _capture_mix_graph_taps(
        self,
        track_names: set[str],
        *,
        total_samples: int,
    ) -> dict[str, dict[str, AudioBuffer]]:
        """Render requested tracks through the core mix graph and return PDC-aligned taps."""
        tracks = getattr(self, "tracks", {})
        for tn in track_names:
            if tn not in tracks:
                raise LookupValidationError(
                    f"Unknown track {tn!r}; available: {sorted(tracks)}"
                )
        if not track_names:
            return {}
        taps: dict[str, dict[str, AudioBuffer]] = {}
        self._render_mix_graph(
            self.timeline,
            total_samples,
            bus_order=list(getattr(self, "buses", {}).keys()),
            audible_tracks=set(track_names),
            tap_capture=taps,
        )
        return taps

    def _tap_track_audio(
        self, track_name: str, tap: str, *, duration_beats: float | None = None
    ) -> AudioBuffer:
        """Render a single track tapped at ``pre_fx``, ``pre_fader``, or ``post_fader``."""
        _, total_samples = self._resolve_monitor_duration(duration_beats)
        taps = self._capture_mix_graph_taps({track_name}, total_samples=total_samples)
        tdict = taps.get(track_name)
        if not tdict or tap not in tdict:
            return AudioBuffer.silence(total_samples)
        return tdict[tap].pad_or_trim(total_samples)

    def render_cue(
        self,
        name: str,
        *,
        duration_beats: float | None = None,
    ) -> AudioBuffer:
        """Render a named non-printing CueMix reusing ``SendRoute`` tap modes."""
        cues = self._ensure_cue_mixes()
        if name not in cues:
            raise LookupValidationError(
                f"Unknown cue mix {name!r}; available: {sorted(cues)}"
            )
        cue = cues[name]
        tl = self.timeline
        _, total_samples = self._resolve_monitor_duration(duration_beats)
        if cue.muted or not cue.sends:
            return AudioBuffer.silence(total_samples)

        active_sends = [
            (src_name, route) for src_name, route in cue.sends.items() if not route.mute
        ]
        if not active_sends:
            return AudioBuffer.silence(total_samples)

        taps = self._capture_mix_graph_taps(
            {src_name for src_name, _ in active_sends},
            total_samples=total_samples,
        )
        acc = np.zeros((2, total_samples), dtype=np.float32)
        for src_name, route in active_sends:
            tap_mode = str(route.tap or "post_fader")
            tdict = taps.get(src_name)
            tapped = (
                tdict[tap_mode]
                if tdict and tap_mode in tdict
                else AudioBuffer.silence(total_samples)
            )
            if abs(float(route.gain_db)) > 1e-9:
                tapped = tapped.apply_gain_db(float(route.gain_db))
            take = min(tapped.num_samples, total_samples)
            if take > 0:
                acc[:, :take] += tapped.data[:, :take]

        out = AudioBuffer(acc)
        if cue.fx is not None:
            from vibewhl.assembly._session_pdc import (
                fx_latency_samples,
                trim_latency_buffer,
            )

            cue_lat = (
                fx_latency_samples(cue.fx)
                if getattr(self, "delay_compensation", True)
                else 0
            )
            if cue_lat > 0:
                padded = out.pad_or_trim(total_samples + cue_lat)
                out = trim_latency_buffer(
                    cue.fx.process(padded, timeline=tl), cue_lat, total_samples
                )
            else:
                out = cue.fx.process(out, timeline=tl).pad_or_trim(total_samples)
        if abs(float(cue.fader_db)) > 1e-9:
            out = out.apply_gain_db(float(cue.fader_db))
        return out

    # ------------------------------------------------------------------
    # PFL / AFL Listen Bus (non-printing)
    # ------------------------------------------------------------------

    @property
    def listen_config(self) -> ListenConfig:
        """Current non-printing PFL/AFL listen bus configuration."""
        return self._ensure_listen_config()

    def set_listen(
        self,
        target: str | None,
        *,
        mode: ListenMode = "afl",
        dim_others_db: float = -120.0,
    ) -> Any:
        """Configure the non-printing PFL/AFL listen bus target and mode."""
        if target is not None:
            tracks = getattr(self, "tracks", {})
            if target not in tracks:
                raise LookupValidationError(
                    f"Unknown listen target track {target!r}; available: {sorted(tracks)}"
                )
        cfg = ListenConfig(target=target, mode=mode, dim_others_db=dim_others_db)
        object.__setattr__(self, "_listen_config", cfg)
        return self

    def clear_listen(self) -> Any:
        """Clear the active PFL/AFL listen bus target."""
        return self.set_listen(None)

    def listen(
        self,
        target: str | None = None,
        *,
        mode: ListenMode | None = None,
        duration_beats: float | None = None,
        apply_control_room: bool = True,
    ) -> AudioBuffer:
        """Render the non-printing PFL/AFL listen bus for ``target`` (or active listen target)."""
        cfg = self._ensure_listen_config()
        eff_target = target if target is not None else cfg.target
        eff_mode: str = str(mode).strip().lower() if mode is not None else cfg.mode
        if eff_mode not in _VALID_LISTEN_MODES:
            raise ParameterValidationError(
                f"listen mode must be 'pfl' or 'afl', got {eff_mode!r}",
                parameter="mode",
                value=eff_mode,
            )
        if eff_target is None:
            raise ParameterValidationError(
                "No listen target specified. Pass target=... or call session.set_listen(...).",
                parameter="target",
                value=None,
            )
        tap = "pre_fader" if eff_mode == "pfl" else "post_fader"
        _, total_samples = self._resolve_monitor_duration(duration_beats)
        tracks = getattr(self, "tracks", {})
        if eff_target not in tracks:
            raise LookupValidationError(
                f"Unknown track {eff_target!r}; available: {sorted(tracks)}"
            )
        need_dim = cfg.dim_others_db > -100.0
        requested = set(tracks.keys()) if need_dim else {eff_target}
        taps = self._capture_mix_graph_taps(requested, total_samples=total_samples)
        tdict = taps.get(eff_target)
        solo_buf = (
            tdict[tap].pad_or_trim(total_samples)
            if tdict and tap in tdict
            else AudioBuffer.silence(total_samples)
        )
        out = solo_buf
        if need_dim:
            # Blend dimmed full mix behind the listened track (SIP / Listen Dim)
            dim_acc = np.zeros_like(solo_buf.data)
            for other_name in tracks:
                if other_name == eff_target:
                    continue
                odict = taps.get(other_name)
                if not odict or "post_fader" not in odict:
                    continue
                other_buf = odict["post_fader"]
                take = min(other_buf.num_samples, dim_acc.shape[1])
                if take > 0:
                    dim_acc[:, :take] += other_buf.data[:, :take]
            dim_gain = float(10.0 ** (cfg.dim_others_db / 20.0))
            out = AudioBuffer((solo_buf.data + dim_acc * dim_gain).astype(np.float32))
        if apply_control_room:
            return self.monitor(out)
        return out

    # ------------------------------------------------------------------
    # Reference A/B
    # ------------------------------------------------------------------

    @property
    def reference_audio(self) -> AudioBuffer | None:
        return getattr(self, "_reference_audio", None)

    @property
    def reference_name(self) -> str | None:
        return getattr(self, "_reference_name", None)

    def set_reference(
        self,
        audio: AudioBuffer | str | Path,
        *,
        name: str = "reference",
    ) -> Any:
        """Attach a reference track for loudness-matched A/B comparison."""
        buf = audio if isinstance(audio, AudioBuffer) else AudioBuffer.load_wav(audio)
        object.__setattr__(self, "_reference_audio", buf)
        object.__setattr__(self, "_reference_name", str(name))
        return self

    def compare_ab(
        self,
        mix: AudioBuffer | None = None,
        *,
        reference: AudioBuffer | str | Path | None = None,
        match_loudness: bool = True,
        **render_kwargs: Any,
    ) -> ReferenceABResult:
        """Loudness-matched A/B comparison between ``mix`` (or rendered session) and ``reference``."""
        if mix is not None:
            mix_buf = mix
        else:
            prev = self.render_preview(**render_kwargs)
            mix_buf = prev.audio if hasattr(prev, "audio") else prev
        ref_buf: AudioBuffer | None
        if reference is not None:
            ref_buf = (
                reference
                if isinstance(reference, AudioBuffer)
                else AudioBuffer.load_wav(reference)
            )
        else:
            ref_buf = self.reference_audio
        if ref_buf is None:
            raise ParameterValidationError(
                "No reference audio provided. Pass reference=... or call session.set_reference(...).",
                parameter="reference",
                value=None,
                hint="Pass reference=AudioBuffer/path to compare_ab() or call session.set_reference(...).",
            )

        from vibewhl.core.analysis import _analyze_ab_metrics

        mix_rep = _analyze_ab_metrics(
            mix_buf, include_phase_hotspots=True, use_cache=False
        )
        ref_rep = _analyze_ab_metrics(
            ref_buf, include_phase_hotspots=False, use_cache=True
        )
        mix_lufs = float(mix_rep.integrated_lufs)
        ref_lufs = float(ref_rep.integrated_lufs)

        gain_offset_db = 0.0
        matched = False
        ref_matched = ref_buf
        ref_rep_matched = ref_rep
        if (
            match_loudness
            and np.isfinite(mix_lufs)
            and np.isfinite(ref_lufs)
            and mix_lufs > -70.0
            and ref_lufs > -70.0
        ):
            gain_offset_db = float(np.clip(mix_lufs - ref_lufs, -36.0, 36.0))
            ref_matched = ref_buf.apply_gain_db(gain_offset_db)
            matched = True
            ref_rep_matched = replace(
                ref_rep,
                integrated_lufs=ref_lufs + gain_offset_db,
                rms_dbfs=(
                    ref_rep.rms_dbfs + gain_offset_db
                    if ref_rep.rms_dbfs > -119.5
                    else ref_rep.rms_dbfs
                ),
                third_octave_mean_db=[
                    (v + gain_offset_db if v > -119.5 else v)
                    for v in ref_rep.third_octave_mean_db
                ],
            )

        comp = replace(
            compare_to_reference(mix_rep, reference=ref_rep_matched),
            target_label="reference_buffer",
        )
        return ReferenceABResult(
            mix=mix_buf,
            reference=ref_buf,
            reference_matched=ref_matched,
            mix_lufs=round(mix_lufs, 3),
            reference_lufs=round(ref_lufs, 3),
            gain_offset_db=round(gain_offset_db, 3),
            loudness_matched=matched,
            comparison=comp,
        )

    def null_test(
        self,
        mix: AudioBuffer | None = None,
        *,
        reference: AudioBuffer | str | Path | None = None,
        align: bool = False,
        max_shift_ms: float = 20.0,
        polarity_check: bool = True,
        sub_sample: bool = True,
        gain_match: Literal["none", "rms", "lufs"] = "none",
        residual_out: str | Path | None = None,
        **render_kwargs: Any,
    ) -> Any:
        """Run a null test between ``mix`` (or rendered session) and ``reference``."""
        from vibewhl.core._null_test import null_test as _core_null_test

        if mix is not None:
            mix_buf = mix
        else:
            prev = self.render_preview(**render_kwargs)
            mix_buf = prev.audio if hasattr(prev, "audio") else prev
        ref_buf: AudioBuffer | None
        if reference is not None:
            ref_buf = (
                reference
                if isinstance(reference, AudioBuffer)
                else AudioBuffer.load_wav(reference)
            )
        else:
            ref_buf = self.reference_audio
        if ref_buf is None:
            raise ParameterValidationError(
                "No reference audio provided. Pass reference=... or call session.set_reference(...).",
                parameter="reference",
                value=None,
                hint="Pass reference=AudioBuffer/path to null_test() or call session.set_reference(...).",
            )
        return _core_null_test(
            mix_buf,
            ref_buf,
            align=align,
            max_shift_ms=max_shift_ms,
            polarity_check=polarity_check,
            sub_sample=sub_sample,
            gain_match=gain_match,
            residual_out=residual_out,
        )
