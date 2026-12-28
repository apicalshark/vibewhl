"""Opt-in 3D spatial mixing, FOA/binaural/surround rendering, and ADM BWF export mixin for Session."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from vibewhl.assembly.spatial_scene import SpatialRole, SpatialScene
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.errors import LookupValidationError, ParameterValidationError
from vibewhl.core.multichannel import ChannelLayout, MultichannelBuffer

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
    from vibewhl.core.automation import AutomationLane
else:
    _SessionMixinHost = object

SpatialRenderFormat = Literal["foa", "binaural", "surround", "stereo_downmix"]
_VALID_SPATIAL_FORMATS: frozenset[str] = frozenset(
    {"foa", "binaural", "surround", "stereo_downmix"}
)


class _SessionSpatialMixin(_SessionMixinHost):
    """Opt-in spatial track placement, FOA/binaural/surround rendering, and ADM BWF export."""

    def _ensure_spatial_placements(self) -> dict[str, dict[str, Any]]:
        placements = getattr(self, "_spatial_placements", None)
        if placements is None:
            placements = {}
            object.__setattr__(self, "_spatial_placements", placements)
        return placements

    def set_track_spatial(
        self,
        track_name: str,
        *,
        azimuth_deg: float = 0.0,
        elevation_deg: float = 0.0,
        distance_m: float = 1.0,
        role: SpatialRole = "object",
        lfe_send: float = 0.0,
        azimuth_lane: AutomationLane | None = None,
        elevation_lane: AutomationLane | None = None,
        distance_lane: AutomationLane | None = None,
    ) -> Any:
        """Configure 3D spatial placement and optional trajectory lanes for a track."""
        tracks = getattr(self, "tracks", {})
        if track_name not in tracks:
            raise LookupValidationError(
                f"Unknown track {track_name!r}; available: {sorted(tracks)}"
            )
        role_norm = str(role).strip().lower()
        if role_norm not in ("bed", "object"):
            raise ParameterValidationError(
                f"role must be 'bed' or 'object', got {role!r}",
                parameter="role",
                value=role,
            )
        if not (0.0 <= float(lfe_send) <= 1.0):
            raise ParameterValidationError(
                f"lfe_send must be in [0.0, 1.0], got {lfe_send}",
                parameter="lfe_send",
                value=lfe_send,
            )
        self._ensure_spatial_placements()[track_name] = {
            "azimuth_deg": float(azimuth_deg),
            "elevation_deg": float(elevation_deg),
            "distance_m": float(distance_m),
            "role": role_norm,
            "lfe_send": float(lfe_send),
            "azimuth_lane": azimuth_lane,
            "elevation_lane": elevation_lane,
            "distance_lane": distance_lane,
        }
        return self

    def get_track_spatial(self, track_name: str) -> dict[str, Any]:
        """Return the spatial placement dictionary for ``track_name`` (or default front placement)."""
        placements = self._ensure_spatial_placements()
        if track_name in placements:
            return dict(placements[track_name])
        return {
            "azimuth_deg": 0.0,
            "elevation_deg": 0.0,
            "distance_m": 1.0,
            "role": "object",
            "lfe_send": 0.0,
            "azimuth_lane": None,
            "elevation_lane": None,
            "distance_lane": None,
        }

    def build_spatial_scene(
        self,
        *,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        room_ir: MultichannelBuffer | None = None,
        room_mix: float = 0.35,
        duration_beats: float | None = None,
    ) -> SpatialScene:
        """Render session track stems and assemble them into a :class:`SpatialScene`."""
        import tempfile

        with tempfile.TemporaryDirectory(prefix="vibewhl_spatial_") as tmp_dir:
            bundle = self.render(tmp_dir, bypass_mastering=True)
        stems: dict[str, AudioBuffer] = getattr(bundle, "stems", {}) or {}
        tl = getattr(self, "timeline", None)
        max_samples: int | None = None
        if duration_beats is not None and tl is not None:
            max_samples = max(1, int(tl.beats_to_samples(float(duration_beats))))
        placements = self._ensure_spatial_placements()
        scene = SpatialScene(
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            room_ir=room_ir,
            room_mix=room_mix,
        )
        for trk_name, stem_buf in stems.items():
            if max_samples is not None and stem_buf.num_samples > max_samples:
                stem_buf = AudioBuffer(stem_buf.data[:, :max_samples].copy())
            cfg = placements.get(trk_name, {})
            scene.add_source(
                trk_name,
                stem_buf,
                azimuth_deg=float(cfg.get("azimuth_deg", 0.0)),
                elevation_deg=float(cfg.get("elevation_deg", 0.0)),
                distance_m=float(cfg.get("distance_m", 1.0)),
                role=cfg.get("role", "object"),
                lfe_send=float(cfg.get("lfe_send", 0.0)),
                azimuth_lane=cfg.get("azimuth_lane"),
                elevation_lane=cfg.get("elevation_lane"),
                distance_lane=cfg.get("distance_lane"),
                timeline=tl,
            )
        return scene

    def render_spatial(
        self,
        *,
        format: SpatialRenderFormat = "binaural",
        layout: ChannelLayout | str = ChannelLayout.SURROUND_5_1,
        sofa_path: str | Path | None = None,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        room_ir: MultichannelBuffer | None = None,
        room_mix: float = 0.35,
        lfe_cutoff_hz: float = 80.0,
        lfe_gain_db: float = 0.0,
        duration_beats: float | None = None,
    ) -> AudioBuffer | MultichannelBuffer:
        """Render the Session to FOA AmbiX, binaural stereo, 5.1/7.1 surround, or stereo downmix."""
        fmt = str(format).strip().lower()
        if fmt not in _VALID_SPATIAL_FORMATS:
            raise ParameterValidationError(
                f"render_spatial format must be one of {sorted(_VALID_SPATIAL_FORMATS)}, got {format!r}",
                parameter="format",
                value=format,
            )
        scene = self.build_spatial_scene(
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            room_ir=room_ir,
            room_mix=room_mix,
            duration_beats=duration_beats,
        )
        if fmt == "foa":
            return scene.render_foa()
        if fmt == "binaural":
            return scene.render_binaural(sofa_path=sofa_path)
        if fmt == "surround":
            return scene.render_surround(
                layout=layout,
                lfe_cutoff_hz=lfe_cutoff_hz,
                lfe_gain_db=lfe_gain_db,
            )
        return scene.render_stereo_downmix(
            layout=layout,
            lfe_cutoff_hz=lfe_cutoff_hz,
            lfe_gain_db=lfe_gain_db,
        )

    def export_adm_bwf(
        self,
        path: str | Path,
        *,
        programme_name: str = "vibewhl_spatial",
        rf64: bool = False,
        bit_depth: int | str = 24,
        duration_beats: float | None = None,
        keyframe_hz: float = 10.0,
    ) -> Path:
        """Render the Session spatial scene and export an ITU-R BS.2076 ADM BWF file."""
        scene = self.build_spatial_scene(duration_beats=duration_beats)
        return scene.export_adm_bwf(
            path,
            programme_name=programme_name,
            rf64=rf64,
            bit_depth=bit_depth,
            keyframe_hz=keyframe_hz,
        )


def validate_spatial_placements(session: Any, report: Any) -> None:
    """Validate 3D spatial placements attached to a Session."""
    import math
    from collections.abc import Mapping

    spatial_map = getattr(session, "_spatial_placements", None)
    if not isinstance(spatial_map, Mapping):
        return
    for sp_track, sp_cfg in spatial_map.items():
        if sp_track not in session.tracks:
            report.add_error(
                code="unknown_spatial_track",
                location=f"spatial_placements.{sp_track}",
                message=f"Spatial placement references unknown track '{sp_track}'.",
                hint="Remove the stale spatial placement or add the track first.",
            )
            continue
        if not isinstance(sp_cfg, Mapping):
            report.add_error(
                code="invalid_spatial_placement",
                location=f"spatial_placements.{sp_track}",
                message=f"Spatial placement for track '{sp_track}' must be a mapping.",
            )
            continue
        role_val = str(sp_cfg.get("role", "object")).strip().lower()
        if role_val not in ("bed", "object"):
            report.add_error(
                code="invalid_spatial_role",
                location=f"spatial_placements.{sp_track}.role",
                message=f"Invalid spatial role {sp_cfg.get('role')!r} for track '{sp_track}'.",
                hint="Use 'object' or 'bed'.",
            )
        for coord_key in ("azimuth_deg", "elevation_deg", "distance_m", "lfe_send"):
            raw_v = sp_cfg.get(coord_key, 0.0 if coord_key != "distance_m" else 1.0)
            try:
                fv = float(raw_v)
            except (TypeError, ValueError):
                fv = float("nan")
            if not math.isfinite(fv):
                report.add_error(
                    code="invalid_spatial_coordinate",
                    location=f"spatial_placements.{sp_track}.{coord_key}",
                    message=f"Spatial {coord_key} for track '{sp_track}' must be finite, got {raw_v!r}.",
                )
            elif coord_key == "distance_m" and fv <= 0.0:
                report.add_error(
                    code="invalid_spatial_distance",
                    location=f"spatial_placements.{sp_track}.distance_m",
                    message=f"Spatial distance_m for track '{sp_track}' must be > 0, got {fv}.",
                )
            elif coord_key == "lfe_send" and not (0.0 <= fv <= 1.0):
                report.add_error(
                    code="invalid_spatial_lfe_send",
                    location=f"spatial_placements.{sp_track}.lfe_send",
                    message=f"Spatial lfe_send for track '{sp_track}' must be in [0.0, 1.0], got {fv}.",
                )


def serialize_spatial_placements_view(
    session: Any, json_safe: Any
) -> dict[str, dict[str, Any]]:
    """Serialize Session._spatial_placements for Session.inspect()."""
    return {
        str(tname): {
            "azimuth_deg": json_safe(sp.get("azimuth_deg", 0.0)),
            "elevation_deg": json_safe(sp.get("elevation_deg", 0.0)),
            "distance_m": json_safe(sp.get("distance_m", 1.0)),
            "role": str(sp.get("role", "object")),
            "lfe_send": json_safe(sp.get("lfe_send", 0.0)),
            "has_azimuth_lane": sp.get("azimuth_lane") is not None,
            "has_elevation_lane": sp.get("elevation_lane") is not None,
            "has_distance_lane": sp.get("distance_lane") is not None,
        }
        for tname, sp in getattr(session, "_spatial_placements", {}).items()
        if isinstance(sp, dict)
    }


def remove_spatial_placement(session: Any, track_name: str) -> None:
    """Remove any spatial placement entry for ``track_name``."""
    spatial = getattr(session, "_spatial_placements", None)
    if isinstance(spatial, dict):
        spatial.pop(track_name, None)


def rename_spatial_placement(session: Any, old_name: str, new_name: str) -> None:
    """Rename any spatial placement entry from ``old_name`` to ``new_name``."""
    spatial = getattr(session, "_spatial_placements", None)
    if isinstance(spatial, dict) and old_name in spatial:
        rebuilt: dict[str, dict[str, Any]] = {}
        for sk, sv in spatial.items():
            rebuilt[new_name if sk == old_name else sk] = sv
        object.__setattr__(session, "_spatial_placements", rebuilt)


__all__ = [
    "SpatialRenderFormat",
    "_SessionSpatialMixin",
    "remove_spatial_placement",
    "rename_spatial_placement",
    "serialize_spatial_placements_view",
    "validate_spatial_placements",
]
