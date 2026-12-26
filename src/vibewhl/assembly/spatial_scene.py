"""High-level 3D SpatialScene assembly for Ambisonics, binaural HRTF, and 5.1/7.1 surround rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    validate_finite_float,
)
from vibewhl.core.multichannel import ChannelLayout, MultichannelBuffer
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
        self.room_ir: MultichannelBuffer | None = room_ir
        self.room_mix: float = validate_finite_float("room_mix", room_mix)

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
    ) -> SpatialSource:
        """Add or replace a positioned source in the scene."""
        src = SpatialSource(
            name=name,
            audio=audio,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            distance_m=distance_m,
            gain_db=gain_db,
            muted=muted,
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


__all__ = ["SpatialScene", "SpatialSource"]
