"""High-level 3D SpatialScene assembly for Ambisonics, binaural HRTF, and 5.1/7.1 surround rendering."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vibewhl.core.buffer import AudioBuffer, validate_audio_buffer
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.multichannel import (
    ChannelLayout,
    MultichannelBuffer,
    validate_multichannel_buffer,
)
from vibewhl.core.validation import ValidationReport
from vibewhl.fx.ambisonics import (
    convolve_foa_bformat,
    decode_foa_binaural,
    decode_foa_surround,
    downmix_surround_to_stereo,
    encode_foa_ambix,
    rotate_foa_ambix,
)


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
        """Render the scene to 5.1 or 7.1 surround with LFE bass management."""
        return decode_foa_surround(
            self.render_foa(),
            layout=layout,
            lfe_cutoff_hz=lfe_cutoff_hz,
            lfe_gain_db=lfe_gain_db,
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
            )
        return scene


__all__ = ["SpatialScene", "SpatialSource"]
