"""High-level 3D SpatialScene assembly for Ambisonics, binaural HRTF, and 5.1/7.1 surround rendering."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from vibewhl.core._denormal import safe_sosfilt
from vibewhl.core._wav_chunks import AdmMetadata, AdmTrackSpec
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.export import export_adm_bwf as _export_adm_bwf_file
from vibewhl.core.multichannel import (
    ChannelLayout,
    MultichannelBuffer,
    validate_multichannel_buffer,
)
from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationReport

if TYPE_CHECKING:
    from vibewhl.core.automation import AutomationLane
from vibewhl.fx.ambisonics import (
    convolve_foa_bformat,
    decode_foa_binaural,
    decode_foa_surround,
    downmix_surround_to_stereo,
    encode_foa_ambix,
    rotate_foa_ambix,
)

SpatialRole = Literal["bed", "object"]


@dataclass
class SpatialSource:
    """Single positioned audio source inside a :class:`SpatialScene`."""

    name: str
    audio: AudioBuffer
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    distance_m: float = 1.0
    gain_db: float = 0.0
    muted: bool = False
    role: SpatialRole = "object"
    lfe_send: float = 0.0
    azimuth_lane: AutomationLane | None = None
    elevation_lane: AutomationLane | None = None
    distance_lane: AutomationLane | None = None
    timeline: Timeline | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        if not self.name:
            raise ParameterValidationError(
                "SpatialSource.name must be non-empty",
                parameter="name",
                value=self.name,
            )
        self.audio = validate_audio_buffer(self.audio, parameter="audio")
        self.azimuth_deg = validate_finite_float("azimuth_deg", self.azimuth_deg)
        self.elevation_deg = validate_finite_float("elevation_deg", self.elevation_deg)
        self.distance_m = validate_finite_float("distance_m", self.distance_m)
        if self.distance_m < 0.1:
            raise ParameterValidationError(
                f"SpatialSource.distance_m must be >= 0.1, got {self.distance_m}",
                parameter="distance_m",
                value=self.distance_m,
            )
        self.gain_db = validate_finite_float("gain_db", self.gain_db)
        self.muted = bool(self.muted)
        role_norm = str(self.role).strip().lower()
        if role_norm not in ("bed", "object"):
            raise ParameterValidationError(
                f"SpatialSource.role must be 'bed' or 'object', got {self.role!r}",
                parameter="role",
                value=self.role,
            )
        self.role = role_norm  # type: ignore[assignment]
        self.lfe_send = validate_finite_float("lfe_send", self.lfe_send)
        if not (0.0 <= self.lfe_send <= 1.0):
            raise ParameterValidationError(
                f"SpatialSource.lfe_send must be in [0.0, 1.0], got {self.lfe_send}",
                parameter="lfe_send",
                value=self.lfe_send,
            )

    @property
    def has_trajectory(self) -> bool:
        return (
            self.azimuth_lane is not None
            or self.elevation_lane is not None
            or self.distance_lane is not None
        )


class SpatialScene:
    """Scene-graph renderer combining positioned audio sources into FOA, binaural, or 5.1/7.1 surround."""

    def __init__(
        self,
        *,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        room_ir: MultichannelBuffer | None = None,
        room_mix: float = 0.35,
    ) -> None:
        self._sources: dict[str, SpatialSource] = {}
        self.yaw_deg: float = validate_finite_float("yaw_deg", yaw_deg)
        self.pitch_deg: float = validate_finite_float("pitch_deg", pitch_deg)
        self.roll_deg: float = validate_finite_float("roll_deg", roll_deg)
        if room_ir is not None:
            room_ir = validate_multichannel_buffer(room_ir, parameter="room_ir")
        self.room_ir: MultichannelBuffer | None = room_ir
        self.room_mix: float = validate_finite_float("room_mix", room_mix)
        if not (0.0 <= self.room_mix <= 1.0):
            raise ParameterValidationError(
                f"SpatialScene.room_mix must be in [0.0, 1.0], got {self.room_mix}",
                parameter="room_mix",
                value=self.room_mix,
            )

    @property
    def sources(self) -> dict[str, SpatialSource]:
        return dict(self._sources)

    def add_source(
        self,
        name: str,
        audio: AudioBuffer,
        *,
        azimuth_deg: float = 0.0,
        elevation_deg: float = 0.0,
        distance_m: float = 1.0,
        gain_db: float = 0.0,
        muted: bool = False,
        role: SpatialRole = "object",
        lfe_send: float = 0.0,
        azimuth_lane: AutomationLane | None = None,
        elevation_lane: AutomationLane | None = None,
        distance_lane: AutomationLane | None = None,
        timeline: Timeline | None = None,
        overwrite: bool = False,
    ) -> SpatialSource:
        """Add a positioned source in the scene (raises on duplicate name unless ``overwrite=True``)."""
        src = SpatialSource(
            name=name,
            audio=audio,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            distance_m=distance_m,
            gain_db=gain_db,
            muted=muted,
            role=role,
            lfe_send=lfe_send,
            azimuth_lane=azimuth_lane,
            elevation_lane=elevation_lane,
            distance_lane=distance_lane,
            timeline=timeline,
        )
        if src.name in self._sources and not overwrite:
            raise ParameterValidationError(
                f"Spatial source {src.name!r} already exists; pass overwrite=True to replace it.",
                parameter="name",
                value=src.name,
            )
        self._sources[src.name] = src
        return src

    def remove_source(self, name: str) -> SpatialScene:
        """Remove a source by name."""
        if name not in self._sources:
            raise LookupValidationError(
                f"Unknown spatial source {name!r}; available: {sorted(self._sources)}"
            )
        del self._sources[name]
        return self

    def render_foa(self) -> MultichannelBuffer:
        """Encode all active sources into a summed FOA AmbiX soundfield, with optional rotation and B-format IR."""
        active = [
            s for s in self._sources.values() if not s.muted and s.audio.num_samples > 0
        ]
        if not active:
            return MultichannelBuffer.silence(ChannelLayout.FOA_AMBIX, 0)
        max_len = max(s.audio.num_samples for s in active)
        acc = np.zeros((4, max_len), dtype=np.float32)
        for src in active:
            buf = (
                src.audio.apply_gain_db(src.gain_db)
                if abs(src.gain_db) > 1e-9
                else src.audio
            )
            if src.has_trajectory:
                n = buf.num_samples
                tl = src.timeline if src.timeline is not None else Timeline(bpm=120.0)
                mono = 0.5 * (
                    buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64)
                )
                az_deg = (
                    src.azimuth_lane.evaluate(tl, n, default=src.azimuth_deg)
                    if src.azimuth_lane is not None
                    else np.full(n, src.azimuth_deg, dtype=np.float64)
                )
                el_deg = (
                    src.elevation_lane.evaluate(tl, n, default=src.elevation_deg)
                    if src.elevation_lane is not None
                    else np.full(n, src.elevation_deg, dtype=np.float64)
                )
                dist_m = (
                    src.distance_lane.evaluate(tl, n, default=src.distance_m)
                    if src.distance_lane is not None
                    else np.full(n, src.distance_m, dtype=np.float64)
                )
                atten = 1.0 / np.maximum(1.0, np.maximum(0.1, dist_m))
                az_rad = -np.radians(az_deg)
                el_rad = np.radians(np.clip(el_deg, -90.0, 90.0))
                cos_el = np.cos(el_rad)
                acc[0, :n] += (mono * atten).astype(np.float32)
                acc[1, :n] += (mono * np.sin(az_rad) * cos_el * atten).astype(
                    np.float32
                )
                acc[2, :n] += (mono * np.sin(el_rad) * atten).astype(np.float32)
                acc[3, :n] += (mono * np.cos(az_rad) * cos_el * atten).astype(
                    np.float32
                )
            else:
                foa = encode_foa_ambix(
                    buf,
                    azimuth_deg=src.azimuth_deg,
                    elevation_deg=src.elevation_deg,
                    distance_m=src.distance_m,
                )
                acc[:, : foa.num_samples] += foa.data
        scene_foa = MultichannelBuffer(acc, layout=ChannelLayout.FOA_AMBIX)
        if (
            abs(self.yaw_deg) > 1e-9
            or abs(self.pitch_deg) > 1e-9
            or abs(self.roll_deg) > 1e-9
        ):
            scene_foa = rotate_foa_ambix(
                scene_foa,
                yaw_deg=self.yaw_deg,
                pitch_deg=self.pitch_deg,
                roll_deg=self.roll_deg,
            )
        if self.room_ir is not None and self.room_mix > 0.0:
            scene_foa = convolve_foa_bformat(scene_foa, self.room_ir, mix=self.room_mix)
        return scene_foa

    def render_binaural(self, *, sofa_path: str | Path | None = None) -> AudioBuffer:
        """Render the scene to binaural stereo via measured SOFA HRTF or Woodworth fallback."""
        return decode_foa_binaural(self.render_foa(), sofa_path=sofa_path)

    def render_surround(
        self,
        *,
        layout: ChannelLayout | str = ChannelLayout.SURROUND_5_1,
        lfe_cutoff_hz: float = 80.0,
        lfe_gain_db: float = 0.0,
    ) -> MultichannelBuffer:
        """Render the scene to 5.1 or 7.1 surround with LFE bass management and per-source LFE sends."""
        surr = decode_foa_surround(
            self.render_foa(),
            layout=layout,
            lfe_cutoff_hz=lfe_cutoff_hz,
            lfe_gain_db=lfe_gain_db,
        )
        lfe_sources = [
            s
            for s in self._sources.values()
            if not s.muted and s.lfe_send > 0.0 and s.audio.num_samples > 0
        ]
        if lfe_sources and surr.num_samples > 0 and surr.num_channels >= 4:
            from scipy import signal

            sos_lp2 = signal.butter(
                2, float(lfe_cutoff_hz), btype="lowpass", fs=SAMPLE_RATE, output="sos"
            )
            sos_lr4 = np.vstack((sos_lp2, sos_lp2))
            data = surr.data.copy()
            lfe_gain = 10.0 ** (float(lfe_gain_db) / 20.0)
            for src in lfe_sources:
                buf = (
                    src.audio.apply_gain_db(src.gain_db)
                    if abs(src.gain_db) > 1e-9
                    else src.audio
                )
                mono = 0.5 * (
                    buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64)
                )
                n_s = min(len(mono), data.shape[1])
                lp = safe_sosfilt(sos_lr4, mono[:n_s]) * float(src.lfe_send) * lfe_gain
                data[3, :n_s] += lp.astype(np.float32)
            return MultichannelBuffer(data, layout=surr.layout)
        return surr

    def export_adm_bwf(
        self,
        path: str | Path,
        *,
        programme_name: str = "vibewhl_spatial",
        rf64: bool = False,
        bit_depth: int | str = 24,
        keyframe_hz: float = 10.0,
    ) -> Path:
        """Export this SpatialScene to an ADM BWF WAV/RF64 file with ``chna`` and ``axml`` chunks."""
        active = [
            s for s in self._sources.values() if not s.muted and s.audio.num_samples > 0
        ]
        if not active:
            mc = MultichannelBuffer.silence(ChannelLayout.FOA_AMBIX, 0)
            adm = AdmMetadata(
                programme_name=programme_name,
                duration_s=0.0,
                tracks=(),
                sample_rate=SAMPLE_RATE,
            )
            return _export_adm_bwf_file(
                mc, path, adm=adm, rf64=rf64, bit_depth=bit_depth
            )

        max_len = max(s.audio.num_samples for s in active)
        duration_s = float(max_len) / float(SAMPLE_RATE)
        channels = np.zeros((len(active), max_len), dtype=np.float32)
        track_specs: list[AdmTrackSpec] = []

        for idx, src in enumerate(active):
            buf = (
                src.audio.apply_gain_db(src.gain_db)
                if abs(src.gain_db) > 1e-9
                else src.audio
            )
            mono = 0.5 * (buf.data[0] + buf.data[1])
            channels[idx, : len(mono)] = mono

            keyframes: list[tuple[float, float, float, float]] = []
            if src.has_trajectory and max_len > 0:
                tl = src.timeline if src.timeline is not None else Timeline(bpm=120.0)
                step_s = max(0.02, 1.0 / max(1.0, float(keyframe_hz)))
                n_kf = max(2, int(duration_s / step_s) + 1)
                az_c = (
                    src.azimuth_lane.evaluate(tl, max_len, default=src.azimuth_deg)
                    if src.azimuth_lane is not None
                    else np.full(max_len, src.azimuth_deg, dtype=np.float64)
                )
                el_c = (
                    src.elevation_lane.evaluate(tl, max_len, default=src.elevation_deg)
                    if src.elevation_lane is not None
                    else np.full(max_len, src.elevation_deg, dtype=np.float64)
                )
                d_c = (
                    src.distance_lane.evaluate(tl, max_len, default=src.distance_m)
                    if src.distance_lane is not None
                    else np.full(max_len, src.distance_m, dtype=np.float64)
                )
                for k in range(n_kf):
                    s_idx = min(
                        max_len - 1, round(k * (max_len - 1) / max(1, n_kf - 1))
                    )
                    keyframes.append(
                        (
                            float(s_idx) / float(SAMPLE_RATE),
                            float(az_c[s_idx]),
                            float(el_c[s_idx]),
                            float(d_c[s_idx]),
                        )
                    )
            track_specs.append(
                AdmTrackSpec(
                    track_index=idx + 1,
                    name=src.name,
                    role=src.role,
                    azimuth_deg=src.azimuth_deg,
                    elevation_deg=src.elevation_deg,
                    distance_m=src.distance_m,
                    gain_db=src.gain_db,
                    lfe_send=src.lfe_send,
                    keyframes=tuple(keyframes),
                )
            )

        class _RawMultiBuffer:
            def __init__(self, arr: np.ndarray, sr: int) -> None:
                self.data = arr
                self.sample_rate = sr

        adm = AdmMetadata(
            programme_name=programme_name,
            duration_s=duration_s,
            tracks=tuple(track_specs),
            sample_rate=SAMPLE_RATE,
        )
        return _export_adm_bwf_file(
            _RawMultiBuffer(channels, SAMPLE_RATE),
            path,
            adm=adm,
            rf64=rf64,
            bit_depth=bit_depth,
            sample_rate=SAMPLE_RATE,
        )

    def render_stereo_downmix(
        self,
        *,
        layout: ChannelLayout | str = ChannelLayout.SURROUND_5_1,
        lfe_cutoff_hz: float = 80.0,
        lfe_gain_db: float = 0.0,
    ) -> AudioBuffer:
        """Render the scene to 5.1/7.1 surround and apply ITU-R BS.775 stereo downmix."""
        surr = self.render_surround(
            layout=layout, lfe_cutoff_hz=lfe_cutoff_hz, lfe_gain_db=lfe_gain_db
        )
        return downmix_surround_to_stereo(surr)

    def inspect(self) -> dict[str, Any]:
        """Return a read-only JSON-safe dictionary snapshot of this SpatialScene."""
        return {
            "yaw_deg": float(self.yaw_deg),
            "pitch_deg": float(self.pitch_deg),
            "roll_deg": float(self.roll_deg),
            "room_mix": float(self.room_mix),
            "has_room_ir": self.room_ir is not None,
            "room_ir_layout": (
                self.room_ir.layout.value if self.room_ir is not None else None
            ),
            "room_ir_samples": (
                int(self.room_ir.num_samples) if self.room_ir is not None else 0
            ),
            "source_count": len(self._sources),
            "sources": {
                name: {
                    "name": s.name,
                    "azimuth_deg": float(s.azimuth_deg),
                    "elevation_deg": float(s.elevation_deg),
                    "distance_m": float(s.distance_m),
                    "gain_db": float(s.gain_db),
                    "muted": bool(s.muted),
                    "num_samples": int(s.audio.num_samples),
                }
                for name, s in self._sources.items()
            },
        }

    def validate(self, *, location: str = "spatial_scene") -> ValidationReport:
        """Preflight-validate scene orientation, room IR, and positioned sources."""
        report = ValidationReport()
        for fname in ("yaw_deg", "pitch_deg", "roll_deg"):
            val = getattr(self, fname)
            try:
                validate_finite_float(fname, val)
            except ParameterValidationError as exc:
                report.add_error(
                    code="invalid_spatial_orientation",
                    location=f"{location}.{fname}",
                    message=str(exc),
                    hint=f"Set SpatialScene.{fname} to a finite angle in degrees.",
                )
        try:
            rm = validate_finite_float("room_mix", self.room_mix)
            if not (0.0 <= rm <= 1.0):
                report.add_error(
                    code="invalid_room_mix",
                    location=f"{location}.room_mix",
                    message=f"SpatialScene.room_mix must be in [0.0, 1.0], got {rm}.",
                    hint="Set room_mix to a float between 0.0 and 1.0.",
                )
        except ParameterValidationError as exc:
            report.add_error(
                code="invalid_room_mix",
                location=f"{location}.room_mix",
                message=str(exc),
                hint="Set room_mix to a finite float in [0.0, 1.0].",
            )
        if self.room_ir is not None:
            if not isinstance(self.room_ir, MultichannelBuffer):
                report.add_error(
                    code="invalid_room_ir",
                    location=f"{location}.room_ir",
                    message=f"SpatialScene.room_ir must be a MultichannelBuffer, got {type(self.room_ir).__name__}.",
                    hint="Pass a 4-channel FOA AmbiX/FuMa MultichannelBuffer or None.",
                )
            elif self.room_ir.layout not in (
                ChannelLayout.FOA_AMBIX,
                ChannelLayout.FOA_FUMA,
            ):
                report.add_error(
                    code="invalid_room_ir_layout",
                    location=f"{location}.room_ir",
                    message=f"SpatialScene.room_ir requires FOA_AMBIX or FOA_FUMA layout, got {self.room_ir.layout.value}.",
                    hint="Convert or load room_ir with ChannelLayout.FOA_AMBIX or FOA_FUMA.",
                )
        for sname, src in self._sources.items():
            sloc = f"{location}.sources[{sname!r}]"
            if not isinstance(src.audio, AudioBuffer):
                report.add_error(
                    code="invalid_source_audio",
                    location=f"{sloc}.audio",
                    message=f"SpatialSource '{sname}' audio must be an AudioBuffer, got {type(src.audio).__name__}.",
                    hint="Wrap raw NumPy arrays with AudioBuffer(arr).",
                )
            if not np.isfinite(src.distance_m) or src.distance_m < 0.1:
                report.add_error(
                    code="invalid_source_distance",
                    location=f"{sloc}.distance_m",
                    message=f"SpatialSource '{sname}' distance_m must be >= 0.1, got {src.distance_m}.",
                    hint="Set distance_m >= 0.1 meters.",
                )
        return report

    def to_dict(self) -> dict[str, Any]:
        """Serialize SpatialScene geometry and source metadata to a JSON-safe dictionary."""
        return {
            "yaw_deg": float(self.yaw_deg),
            "pitch_deg": float(self.pitch_deg),
            "roll_deg": float(self.roll_deg),
            "room_mix": float(self.room_mix),
            "sources": [
                {
                    "name": s.name,
                    "azimuth_deg": float(s.azimuth_deg),
                    "elevation_deg": float(s.elevation_deg),
                    "distance_m": float(s.distance_m),
                    "gain_db": float(s.gain_db),
                    "muted": bool(s.muted),
                    "role": s.role,
                    "lfe_send": float(s.lfe_send),
                    "num_samples": int(s.audio.num_samples),
                }
                for s in self._sources.values()
            ],
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        sources_audio: Mapping[str, AudioBuffer] | None = None,
        room_ir: MultichannelBuffer | None = None,
    ) -> SpatialScene:
        """Reconstruct a :class:`SpatialScene` from :meth:`to_dict` output."""
        if not isinstance(data, Mapping):
            raise TypeValidationError(
                f"SpatialScene.from_dict expects a mapping, got {type(data).__name__}."
            )
        scene = cls(
            yaw_deg=float(data.get("yaw_deg", 0.0)),
            pitch_deg=float(data.get("pitch_deg", 0.0)),
            roll_deg=float(data.get("roll_deg", 0.0)),
            room_ir=room_ir,
            room_mix=float(data.get("room_mix", 0.35)),
        )
        raw_sources = data.get("sources", [])
        if isinstance(raw_sources, Mapping):
            src_entries = list(raw_sources.values())
        elif isinstance(raw_sources, list):
            src_entries = raw_sources
        else:
            raise TypeValidationError("SpatialScene.sources must be a list or mapping.")
        for entry in src_entries:
            if not isinstance(entry, Mapping):
                raise TypeValidationError(
                    "SpatialScene source entry must be a mapping."
                )
            sname = str(entry.get("name", ""))
            if sources_audio is not None and sname in sources_audio:
                audio = sources_audio[sname]
            else:
                audio = AudioBuffer.silence(max(0, int(entry.get("num_samples", 0))))
            scene.add_source(
                sname,
                audio,
                azimuth_deg=float(entry.get("azimuth_deg", 0.0)),
                elevation_deg=float(entry.get("elevation_deg", 0.0)),
                distance_m=float(entry.get("distance_m", 1.0)),
                gain_db=float(entry.get("gain_db", 0.0)),
                muted=bool(entry.get("muted", False)),
                role=str(entry.get("role", "object")),  # type: ignore[arg-type]
                lfe_send=float(entry.get("lfe_send", 0.0)),
            )
        return scene


__all__ = ["SpatialScene", "SpatialSource"]
