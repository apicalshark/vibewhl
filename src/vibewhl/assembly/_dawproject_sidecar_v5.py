"""DAWproject sidecar v5 serialization, validation, and field-coverage helpers.

Persists the 17 Session, Track, and NoteEvent fields added in sidecar v5 while
maintaining full backward compatibility with sidecar versions 1–4 and ADR 0025
explicit drop reporting.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._session_monitor import ControlRoomConfig, CueMix, ListenConfig
from vibewhl.core.articulation import ArticulationMap
from vibewhl.core.buffer import validate_pan_law
from vibewhl.core.errors import ParameterValidationError, TypeValidationError
from vibewhl.core.interchange import InterchangeReport
from vibewhl.core.playlist import PatternClip
from vibewhl.core.routing_types import SendRoute
from vibewhl.fx.control_room import HeadphoneCalBand
from vibewhl.theory.tuning import KeyboardMapping, TuningSystem

if TYPE_CHECKING:
    from vibewhl.assembly.session import Session

# Explicit ADR 0025 interchange field-coverage manifests for Session, Track, and NoteEvent.
# Enforced by automated contract tests in tests/test_architecture_contracts.py.
DAWPROJECT_SESSION_FIELD_COVERAGE: dict[str, str] = {
    "bpm": "xml",
    "bars": "xml+sidecar",
    "beats_per_bar": "xml",
    "title": "xml",
    "tempo_points": "xml",
    "meter_map": "xml",
    "tuning": "sidecar",
    "tracks": "xml+sidecar",
    "buses": "xml+sidecar",
    "vca_groups": "sidecar",
    "link_groups": "sidecar",
    "folders": "sidecar",
    "grooves": "sidecar",
    "groove_track": "sidecar",
    "mix_variants": "sidecar",
    "render_matrix": "sidecar",
    "sidechains": "dropped",
    "master_fx": "xml+sidecar",
    "master_gain_db": "xml",
    "master_width": "dropped",
    "pan_law": "sidecar",
    "modulations": "sidecar",
    "modulators": "sidecar",
    "post_master_fx": "sidecar",
    "playlist": "xml+sidecar",
    "cache_dir": "transient",
    "delay_compensation": "sidecar",
    "_render_midi_cache": "transient",
    "_render_trim_leading_samples": "transient",
    "_mix_snapshots": "sidecar",
    "_control_room": "sidecar",
    "_cue_mixes": "sidecar",
    "_listen_config": "sidecar",
    "_reference_audio": "transient",
    "_reference_name": "transient",
    "_mute_overrides": "transient",
    "_last_validated_freeze_fingerprints": "transient",
    "_spatial_placements": "sidecar",
}

DAWPROJECT_TRACK_FIELD_COVERAGE: dict[str, str] = {
    "name": "xml",
    "audio": "xml",
    "trim_db": "xml+sidecar",
    "pan": "xml",
    "pan_mode": "sidecar",
    "pan_law": "sidecar",
    "pan_l": "sidecar",
    "pan_r": "sidecar",
    "width": "dropped",
    "phase_invert": "dropped",
    "offset_samples": "xml",
    "delay_ms": "dropped",
    "fx": "xml+sidecar",
    "bus": "xml",
    "sends": "xml+sidecar",
    "volume_automation": "xml",
    "pan_automation": "xml",
    "mute": "xml",
    "solo": "xml",
    "solo_safe": "sidecar",
    "width_automation": "dropped",
    "mute_automation": "xml",
    "modulations": "sidecar",
    "instrument": "sidecar",
    "clips": "xml+sidecar",
    "follow_chords": "dropped",
    "follow_key": "sidecar",
    "key_mode": "sidecar",
    "fader_db": "xml+sidecar",
    "midi_fx": "sidecar",
    "articulation_map": "sidecar",
    "tuning": "sidecar",
    "overlap_mode": "sidecar",
    "folder": "sidecar",
    "groove": "sidecar",
    "groove_sync": "sidecar",
    "groove_timing_amount": "sidecar",
    "groove_velocity_amount": "sidecar",
    "_playlist": "transient",
    "freeze_state": "transient",
}

DAWPROJECT_NOTE_FIELD_COVERAGE: dict[str, str] = {
    "pitch": "xml",
    "start_beat": "xml",
    "duration_beats": "xml",
    "velocity": "xml",
    "channel": "xml",
    "fine_pitch_cents": "dropped",
    "pan": "dropped",
    "slide": "dropped",
    "porta": "dropped",
    "chance": "dropped",
    "velocity_range": "dropped",
    "mod_x": "xml",
    "mod_y": "xml",
    "expression": "dropped",
    "articulation": "sidecar",
}

_VALID_PAN_MODES: frozenset[str] = frozenset({"balance", "dual"})
_VALID_OVERLAP_MODES: frozenset[str] = frozenset({"crossfade", "sum"})
_VALID_KEY_MODES: frozenset[str] = frozenset({"snap", "transpose"})


def _req_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeValidationError(f"Sidecar {label} must be a finite number.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ParameterValidationError(
            f"Sidecar {label} must be finite, got {value!r}."
        )
    return fval


def _req_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise TypeValidationError(f"Sidecar {label} must be a boolean.")
    return value


def _serialize_tuning(
    tuning: Any,
    *,
    label: str,
    report: InterchangeReport | None,
) -> dict[str, Any] | None:
    if tuning is None:
        return None
    if isinstance(tuning, TuningSystem):
        kbm_payload: dict[str, Any] | None = None
        if tuning.kbm is not None:
            kbm = tuning.kbm
            kbm_payload = {
                "map_size": int(kbm.map_size),
                "first_midi": int(kbm.first_midi),
                "last_midi": int(kbm.last_midi),
                "middle_midi": int(kbm.middle_midi),
                "reference_midi": int(kbm.reference_midi),
                "reference_hz": float(kbm.reference_hz),
                "formal_octave": int(kbm.formal_octave),
                "mapping": [None if m is None else int(m) for m in kbm.mapping],
            }
        return {
            "kind": "tuning_system",
            "name": str(tuning.name),
            "cents": [float(c) for c in tuning.cents],
            "root_midi": int(tuning.root_midi),
            "reference_midi": int(tuning.reference_midi),
            "reference_hz": float(tuning.reference_hz),
            "kbm": kbm_payload,
            "description": str(tuning.description),
            "unmapped_policy": str(tuning.unmapped_policy),
        }
    if report is not None:
        report.add_dropped(
            "tuning",
            label,
            f"Custom callable or non-serializable tuning ({type(tuning).__name__}) cannot be serialized to sidecar.",
        )
    return None


def _deserialize_tuning(raw: Any, label: str) -> TuningSystem | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeValidationError(f"Sidecar {label} must be an object.")
    if raw.get("kind") != "tuning_system":
        raise ParameterValidationError(
            f"Unsupported sidecar tuning kind {raw.get('kind')!r} at {label}."
        )
    raw_cents = raw.get("cents")
    if not isinstance(raw_cents, list) or not raw_cents:
        raise ParameterValidationError(
            f"Sidecar {label}.cents must be a non-empty list."
        )
    cents = tuple(
        _req_finite(c, f"{label}.cents[{i}]") for i, c in enumerate(raw_cents)
    )
    kbm_obj: KeyboardMapping | None = None
    raw_kbm = raw.get("kbm")
    if raw_kbm is not None:
        if not isinstance(raw_kbm, Mapping):
            raise TypeValidationError(f"Sidecar {label}.kbm must be an object.")
        raw_mapping = raw_kbm.get("mapping", [])
        if not isinstance(raw_mapping, list):
            raise TypeValidationError(f"Sidecar {label}.kbm.mapping must be a list.")
        mapping_tuple = tuple(None if m is None else int(m) for m in raw_mapping)
        kbm_obj = KeyboardMapping(
            map_size=int(raw_kbm.get("map_size", 0)),
            first_midi=int(raw_kbm.get("first_midi", 0)),
            last_midi=int(raw_kbm.get("last_midi", 127)),
            middle_midi=int(raw_kbm.get("middle_midi", 60)),
            reference_midi=int(raw_kbm.get("reference_midi", 69)),
            reference_hz=_req_finite(
                raw_kbm.get("reference_hz", 440.0), f"{label}.kbm.reference_hz"
            ),
            formal_octave=int(raw_kbm.get("formal_octave", 0)),
            mapping=mapping_tuple,
        )
    unmapped_policy = str(raw.get("unmapped_policy", "error"))
    return TuningSystem(
        name=str(raw.get("name", "custom")),
        cents=cents,
        root_midi=int(raw.get("root_midi", 60)),
        reference_midi=int(raw.get("reference_midi", 69)),
        reference_hz=_req_finite(
            raw.get("reference_hz", 440.0), f"{label}.reference_hz"
        ),
        kbm=kbm_obj,
        description=str(raw.get("description", "")),
        unmapped_policy=unmapped_policy,  # type: ignore[arg-type]
    )


def _serialize_fx_chain_for_monitor(
    chain: Any,
    *,
    label: str,
    report: InterchangeReport | None,
) -> dict[str, Any] | None:
    if chain is None or not hasattr(chain, "stages") or len(chain.stages) == 0:
        return None
    from vibewhl.fx.presets import preset_from_fx_chain

    try:
        return preset_from_fx_chain(chain, name=label).model_dump(mode="json")
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        if report is not None:
            report.add_dropped(
                "effects",
                label,
                f"Failed to serialize FXChain '{label}' to sidecar: {exc}",
            )
        return None


def _deserialize_fx_chain_for_monitor(raw: Any, label: str) -> Any:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeValidationError(f"Sidecar {label} must be an object.")
    from vibewhl.core.presets import Preset
    from vibewhl.fx.presets import build_fx_chain_from_preset

    return build_fx_chain_from_preset(Preset.model_validate(dict(raw)))


def _serialize_delivery_preset(preset: Any) -> dict[str, Any] | str | None:
    if preset is None:
        return None
    if isinstance(preset, str):
        return preset
    from vibewhl.core.delivery import DELIVERY_PRESETS, DeliveryPreset

    if isinstance(preset, DeliveryPreset):
        if preset.name in DELIVERY_PRESETS and DELIVERY_PRESETS[preset.name] == preset:
            return str(preset.name)
        return {
            "name": str(preset.name),
            "target_lufs": float(preset.target_lufs),
            "ceiling_dbtp": float(preset.ceiling_dbtp),
            "tolerance_lufs": float(preset.tolerance_lufs),
            "description": str(preset.description),
            "dialogue_gated": bool(preset.dialogue_gated),
            "max_lra_lu": preset.max_lra_lu,
            "min_lra_lu": preset.min_lra_lu,
            "max_noise_floor_dbfs": preset.max_noise_floor_dbfs,
            "min_rms_dbfs": preset.min_rms_dbfs,
            "max_rms_dbfs": preset.max_rms_dbfs,
            "max_short_term_lufs": preset.max_short_term_lufs,
            "max_momentary_lufs": preset.max_momentary_lufs,
        }
    return str(preset)


def _deserialize_delivery_preset(raw: Any, label: str) -> Any:
    if raw is None:
        return None
    if isinstance(raw, str):
        from vibewhl.core.delivery import resolve_delivery_preset

        return resolve_delivery_preset(raw)
    if isinstance(raw, Mapping):
        from vibewhl.core.delivery import DeliveryPreset

        return DeliveryPreset(
            name=str(raw.get("name", "custom")),
            target_lufs=_req_finite(raw.get("target_lufs"), f"{label}.target_lufs"),
            ceiling_dbtp=_req_finite(raw.get("ceiling_dbtp"), f"{label}.ceiling_dbtp"),
            tolerance_lufs=_req_finite(
                raw.get("tolerance_lufs", 0.5), f"{label}.tolerance_lufs"
            ),
            description=str(raw.get("description", "")),
            dialogue_gated=_req_bool(
                raw.get("dialogue_gated", False), f"{label}.dialogue_gated"
            ),
            max_lra_lu=(
                None
                if raw.get("max_lra_lu") is None
                else _req_finite(raw.get("max_lra_lu"), f"{label}.max_lra_lu")
            ),
            min_lra_lu=(
                None
                if raw.get("min_lra_lu") is None
                else _req_finite(raw.get("min_lra_lu"), f"{label}.min_lra_lu")
            ),
            max_noise_floor_dbfs=(
                None
                if raw.get("max_noise_floor_dbfs") is None
                else _req_finite(
                    raw.get("max_noise_floor_dbfs"), f"{label}.max_noise_floor_dbfs"
                )
            ),
            min_rms_dbfs=(
                None
                if raw.get("min_rms_dbfs") is None
                else _req_finite(raw.get("min_rms_dbfs"), f"{label}.min_rms_dbfs")
            ),
            max_rms_dbfs=(
                None
                if raw.get("max_rms_dbfs") is None
                else _req_finite(raw.get("max_rms_dbfs"), f"{label}.max_rms_dbfs")
            ),
            max_short_term_lufs=(
                None
                if raw.get("max_short_term_lufs") is None
                else _req_finite(
                    raw.get("max_short_term_lufs"), f"{label}.max_short_term_lufs"
                )
            ),
            max_momentary_lufs=(
                None
                if raw.get("max_momentary_lufs") is None
                else _req_finite(
                    raw.get("max_momentary_lufs"), f"{label}.max_momentary_lufs"
                )
            ),
        )
    raise TypeValidationError(
        f"Sidecar {label} must be a preset name, object, or None."
    )


def _serialize_spatial_lane(lane: Any) -> dict[str, Any] | None:
    if lane is None:
        return None
    return {
        "curve": str(getattr(lane, "curve", "smooth")),
        "points": [
            {
                "beat": float(p.beat),
                "value": float(p.value),
                "curve": None if p.curve is None else str(p.curve),
                "tension": float(getattr(p, "tension", 0.0)),
            }
            for p in lane.points
        ],
    }


def _deserialize_spatial_lane(raw: Any, label: str) -> Any:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeValidationError(f"Sidecar {label} must be an object or None.")
    from vibewhl.core.automation import AutomationLane, AutomationPoint

    raw_pts = raw.get("points", [])
    if not isinstance(raw_pts, list):
        raise TypeValidationError(f"Sidecar {label}.points must be a list.")
    pts = [
        AutomationPoint(
            beat=_req_finite(p.get("beat"), f"{label}.points[{i}].beat"),
            value=_req_finite(p.get("value"), f"{label}.points[{i}].value"),
            curve=None if p.get("curve") is None else str(p["curve"]),  # type: ignore[arg-type]
            tension=_req_finite(p.get("tension", 0.0), f"{label}.points[{i}].tension"),
        )
        for i, p in enumerate(raw_pts)
        if isinstance(p, Mapping)
    ]
    return AutomationLane(
        points=pts,
        curve=str(raw.get("curve", "smooth")),  # type: ignore[arg-type]
    )


def _is_non_default_control_room(cfg: ControlRoomConfig | None) -> bool:
    if cfg is None:
        return False
    return (
        (cfg.fx is not None and len(cfg.fx.stages) > 0)
        or abs(float(cfg.dim_db)) > 1e-9
        or bool(cfg.mono)
        or not bool(cfg.enabled)
        or str(cfg.speaker_profile) != "nearfield"
        or cfg.headphone_cal is not None
        or bool(cfg.crossfeed)
        or abs(float(cfg.crossfeed_cutoff_hz) - 700.0) > 1e-9
        or abs(float(cfg.crossfeed_feed_db) - (-4.5)) > 1e-9
        or str(cfg.channel_mode) != "stereo"
        or cfg.codec_preview is not None
        or str(cfg.codec_bitrate) != "128k"
        or bool(cfg.codec_artifacts_only)
        or cfg.loudness_target is not None
        or bool(cfg.loudness_allow_boost)
        or str(cfg.spatial_folddown) != "none"
        or bool(cfg.gain_match)
    )


def _is_non_default_listen_config(cfg: ListenConfig | None) -> bool:
    if cfg is None:
        return False
    return (
        cfg.target is not None
        or str(cfg.mode) != "afl"
        or abs(float(cfg.dim_others_db) - (-120.0)) > 1e-9
    )


def serialize_sidecar_v5_session_fields(
    session: Session,
    *,
    report: InterchangeReport | None = None,
) -> dict[str, Any]:
    """Serialize v5 Session-level fields into the ``session`` sidecar block."""
    out: dict[str, Any] = {
        "bars": float(session.bars),
        "pan_law": str(session.pan_law),
        "delay_compensation": bool(session.delay_compensation),
    }
    tuning_payload = _serialize_tuning(
        session.tuning, label="session.tuning", report=report
    )
    if tuning_payload is not None:
        out["tuning"] = tuning_payload

    cr = getattr(session, "_control_room", None)
    if isinstance(cr, ControlRoomConfig):
        out["control_room"] = {
            "dim_db": float(cr.dim_db),
            "mono": bool(cr.mono),
            "enabled": bool(cr.enabled),
            "speaker_profile": str(cr.speaker_profile),
            "headphone_cal": (
                None
                if cr.headphone_cal is None
                else [
                    {
                        "freq_hz": float(b.freq_hz),
                        "gain_db": float(b.gain_db),
                        "q": float(b.q),
                    }
                    for b in cr.headphone_cal
                ]
            ),
            "crossfeed": bool(cr.crossfeed),
            "crossfeed_cutoff_hz": float(cr.crossfeed_cutoff_hz),
            "crossfeed_feed_db": float(cr.crossfeed_feed_db),
            "channel_mode": str(cr.channel_mode),
            "codec_preview": cr.codec_preview,
            "codec_bitrate": cr.codec_bitrate,
            "codec_artifacts_only": bool(cr.codec_artifacts_only),
            "loudness_target": _serialize_delivery_preset(cr.loudness_target),
            "loudness_allow_boost": bool(cr.loudness_allow_boost),
            "spatial_folddown": str(cr.spatial_folddown),
            "gain_match": bool(cr.gain_match),
            "fx": _serialize_fx_chain_for_monitor(
                cr.fx, label="session.control_room.fx", report=report
            ),
        }

    cues = getattr(session, "_cue_mixes", None)
    if isinstance(cues, Mapping) and cues:
        cue_payload: dict[str, Any] = {}
        for cname, cue in cues.items():
            if not isinstance(cue, CueMix):
                continue
            cue_payload[str(cname)] = {
                "name": str(cue.name),
                "fader_db": float(cue.fader_db),
                "muted": bool(cue.muted),
                "sends": {
                    str(s_name): {
                        "target": str(sr.target),
                        "gain_db": float(sr.gain_db),
                        "tap": str(sr.tap),
                        "mute": bool(sr.mute),
                    }
                    for s_name, sr in cue.sends.items()
                },
                "fx": _serialize_fx_chain_for_monitor(
                    cue.fx, label=f"session.cue_mixes[{cname!r}].fx", report=report
                ),
            }
        if cue_payload:
            out["cue_mixes"] = cue_payload

    listen = getattr(session, "_listen_config", None)
    if isinstance(listen, ListenConfig):
        out["listen_config"] = {
            "target": listen.target,
            "mode": str(listen.mode),
            "dim_others_db": float(listen.dim_others_db),
        }

    folders = getattr(session, "folders", None)
    if isinstance(folders, Mapping) and folders:
        out["folders"] = {
            str(fname): {
                "name": str(f.name),
                "kind": str(f.kind),
                "parent": f.parent,
                "children": list(f.children),
                "bus": f.bus,
                "gain_db": float(f.gain_db),
                "pan": float(f.pan),
                "muted": bool(f.muted),
                "solo": bool(f.solo),
                "color": f.color,
                "fx": _serialize_fx_chain_for_monitor(
                    f.fx, label=f"session.folders[{fname!r}].fx", report=report
                ),
            }
            for fname, f in folders.items()
        }

    spatial = getattr(session, "_spatial_placements", None)
    if isinstance(spatial, Mapping) and spatial:
        out["spatial_placements"] = {
            str(tname): {
                "azimuth_deg": float(pl_cfg.get("azimuth_deg", 0.0)),
                "elevation_deg": float(pl_cfg.get("elevation_deg", 0.0)),
                "distance_m": float(pl_cfg.get("distance_m", 1.0)),
                "role": str(pl_cfg.get("role", "object")),
                "lfe_send": float(pl_cfg.get("lfe_send", 0.0)),
                "azimuth_lane": _serialize_spatial_lane(pl_cfg.get("azimuth_lane")),
                "elevation_lane": _serialize_spatial_lane(pl_cfg.get("elevation_lane")),
                "distance_lane": _serialize_spatial_lane(pl_cfg.get("distance_lane")),
            }
            for tname, pl_cfg in spatial.items()
            if isinstance(pl_cfg, Mapping)
        }

    pl = getattr(session, "playlist", None)
    comp_groups = getattr(pl, "comp_groups", None) if pl is not None else None
    if isinstance(comp_groups, Mapping) and comp_groups:
        out["comp_groups"] = {
            str(gname): grp.to_dict()
            for gname, grp in comp_groups.items()
            if callable(getattr(grp, "to_dict", None))
        }

    grooves = getattr(session, "grooves", None)
    if isinstance(grooves, Mapping) and grooves:
        from vibewhl.assembly._session_groove import serialize_groove_template

        out["grooves"] = {
            str(gname): serialize_groove_template(g) for gname, g in grooves.items()
        }
    groove_track = getattr(session, "groove_track", None)
    if groove_track is not None:
        out["groove_track"] = str(groove_track)

    from vibewhl.assembly._session_render_matrix import serialize_render_matrix_sidecar

    rm_payload = serialize_render_matrix_sidecar(session)
    if rm_payload:
        out.update(rm_payload)

    return out


def serialize_sidecar_v5_track_fields(
    session: Session,
    *,
    report: InterchangeReport | None = None,
) -> dict[str, dict[str, Any]]:
    """Serialize v5 Track-level fields into the ``tracks`` sidecar block."""
    out: dict[str, dict[str, Any]] = {}
    for track_name, track in session.tracks.items():
        entry: dict[str, Any] = {
            "trim_db": float(track.trim_db),
            "fader_db": float(track.fader_db),
            "overlap_mode": str(track.overlap_mode),
            "pan_mode": str(track.pan_mode),
            "pan_l": float(track.pan_l),
            "pan_r": float(track.pan_r),
            "pan_law": None if track.pan_law is None else str(track.pan_law),
            "solo_safe": bool(track.solo_safe),
            "follow_key": bool(track.follow_key),
            "key_mode": str(track.key_mode),
            "folder": track.folder,
            "groove_sync": bool(track.groove_sync),
            "groove_timing_amount": float(track.groove_timing_amount),
            "groove_velocity_amount": float(track.groove_velocity_amount),
        }
        if track.groove is not None:
            if isinstance(track.groove, str):
                entry["groove"] = track.groove
            else:
                from vibewhl.assembly._session_groove import serialize_groove_template

                entry["groove"] = serialize_groove_template(track.groove)
        if track.articulation_map is not None:
            entry["articulation_map"] = track.articulation_map.to_dict()
        tuning_payload = _serialize_tuning(
            track.tuning, label=f"{track_name}.tuning", report=report
        )
        if tuning_payload is not None:
            entry["tuning"] = tuning_payload
        out[track_name] = entry
    return out


def serialize_sidecar_v5_note_articulations(
    session: Session,
) -> dict[str, list[dict[str, Any]]]:
    """Serialize per-note ``NoteEvent.articulation`` metadata keyed by track and PatternClip."""
    out: dict[str, list[dict[str, Any]]] = {}
    for track_name, track in session.tracks.items():
        clips = session._merged_clips(track)
        clip_entries: list[dict[str, Any]] = []
        for clip in clips:
            if not isinstance(clip, PatternClip):
                continue
            pat = clip.pattern
            if (
                clip.track_lane is not None
                and pat.tracks
                and clip.track_lane in pat.tracks
            ):
                raw_notes = list(pat.tracks[clip.track_lane])
            else:
                raw_notes = list(pat.notes)
            note_entries: list[dict[str, Any]] = []
            for n in raw_notes:
                if n.articulation is not None:
                    pitch = max(0, min(127, int(n.pitch) + int(clip.transpose)))
                    note_entries.append(
                        {
                            "start_beat": float(n.start_beat),
                            "pitch": pitch,
                            "channel": int(n.channel),
                            "articulation": str(n.articulation),
                        }
                    )
            if note_entries:
                clip_entries.append(
                    {
                        "start_beat": float(clip.start_beat),
                        "notes": note_entries,
                    }
                )
        if clip_entries:
            out[track_name] = clip_entries
    return out


def parse_sidecar_v5_extensions(data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and parse v5 Session, Track, and NoteEvent sidecar fields."""
    session_meta = data.get("session")
    session_v5: dict[str, Any] = {}
    if isinstance(session_meta, Mapping):
        if "pan_law" in session_meta:
            raw_pl = session_meta["pan_law"]
            if not isinstance(raw_pl, str):
                raise TypeValidationError("Sidecar session.pan_law must be a string.")
            session_v5["pan_law"] = validate_pan_law(raw_pl)
        if "delay_compensation" in session_meta:
            session_v5["delay_compensation"] = _req_bool(
                session_meta["delay_compensation"], "session.delay_compensation"
            )
        if "tuning" in session_meta:
            session_v5["tuning"] = _deserialize_tuning(
                session_meta["tuning"], "session.tuning"
            )
        if "control_room" in session_meta and session_meta["control_room"] is not None:
            raw_cr = session_meta["control_room"]
            if not isinstance(raw_cr, Mapping):
                raise TypeValidationError(
                    "Sidecar session.control_room must be an object."
                )
            hp_cal: tuple[HeadphoneCalBand, ...] | None = None
            raw_hp = raw_cr.get("headphone_cal")
            if raw_hp is not None:
                if not isinstance(raw_hp, list):
                    raise TypeValidationError(
                        "Sidecar session.control_room.headphone_cal must be a list."
                    )
                bands: list[HeadphoneCalBand] = []
                for idx, b in enumerate(raw_hp):
                    if not isinstance(b, Mapping):
                        raise TypeValidationError(
                            f"Sidecar headphone_cal[{idx}] must be an object."
                        )
                    bands.append(
                        HeadphoneCalBand(
                            freq_hz=_req_finite(
                                b.get("freq_hz"), f"headphone_cal[{idx}].freq_hz"
                            ),
                            gain_db=_req_finite(
                                b.get("gain_db"), f"headphone_cal[{idx}].gain_db"
                            ),
                            q=_req_finite(b.get("q", 1.0), f"headphone_cal[{idx}].q"),
                        )
                    )
                hp_cal = tuple(bands)
            session_v5["control_room"] = ControlRoomConfig(
                fx=_deserialize_fx_chain_for_monitor(
                    raw_cr.get("fx"), "session.control_room.fx"
                ),
                dim_db=_req_finite(
                    raw_cr.get("dim_db", 0.0), "session.control_room.dim_db"
                ),
                mono=_req_bool(raw_cr.get("mono", False), "session.control_room.mono"),
                enabled=_req_bool(
                    raw_cr.get("enabled", True), "session.control_room.enabled"
                ),
                speaker_profile=str(raw_cr.get("speaker_profile", "nearfield")),
                headphone_cal=hp_cal,
                crossfeed=_req_bool(
                    raw_cr.get("crossfeed", False), "session.control_room.crossfeed"
                ),
                crossfeed_cutoff_hz=_req_finite(
                    raw_cr.get("crossfeed_cutoff_hz", 700.0),
                    "session.control_room.crossfeed_cutoff_hz",
                ),
                crossfeed_feed_db=_req_finite(
                    raw_cr.get("crossfeed_feed_db", -4.5),
                    "session.control_room.crossfeed_feed_db",
                ),
                channel_mode=str(raw_cr.get("channel_mode", "stereo")),
                codec_preview=(
                    None
                    if raw_cr.get("codec_preview") is None
                    else str(raw_cr.get("codec_preview"))
                ),
                codec_bitrate=raw_cr.get("codec_bitrate", "128k"),
                codec_artifacts_only=_req_bool(
                    raw_cr.get("codec_artifacts_only", False),
                    "session.control_room.codec_artifacts_only",
                ),
                loudness_target=_deserialize_delivery_preset(
                    raw_cr.get("loudness_target"),
                    "session.control_room.loudness_target",
                ),
                loudness_allow_boost=_req_bool(
                    raw_cr.get("loudness_allow_boost", False),
                    "session.control_room.loudness_allow_boost",
                ),
                spatial_folddown=str(raw_cr.get("spatial_folddown", "none")),  # type: ignore[arg-type]
                gain_match=_req_bool(
                    raw_cr.get("gain_match", False),
                    "session.control_room.gain_match",
                ),
            )
        if "cue_mixes" in session_meta and session_meta["cue_mixes"] is not None:
            raw_cues = session_meta["cue_mixes"]
            if not isinstance(raw_cues, Mapping):
                raise TypeValidationError(
                    "Sidecar session.cue_mixes must be an object."
                )
            parsed_cues: dict[str, CueMix] = {}
            for cname, raw_cue in raw_cues.items():
                if not isinstance(cname, str) or not isinstance(raw_cue, Mapping):
                    raise TypeValidationError(
                        f"Sidecar session.cue_mixes[{cname!r}] must be an object."
                    )
                raw_sends = raw_cue.get("sends", {})
                if not isinstance(raw_sends, Mapping):
                    raise TypeValidationError(
                        f"Sidecar session.cue_mixes[{cname!r}].sends must be an object."
                    )
                parsed_sends: dict[str, SendRoute] = {}
                for s_name, s_info in raw_sends.items():
                    if not isinstance(s_info, Mapping):
                        raise TypeValidationError(
                            f"Sidecar cue send {cname!r}.{s_name!r} must be an object."
                        )
                    parsed_sends[str(s_name)] = SendRoute(
                        target=str(s_info.get("target", s_name)),
                        gain_db=_req_finite(
                            s_info.get("gain_db", 0.0),
                            f"cue_mixes[{cname!r}].sends[{s_name!r}].gain_db",
                        ),
                        tap=str(s_info.get("tap", "post_fader")),  # type: ignore[arg-type]
                        mute=_req_bool(
                            s_info.get("mute", False),
                            f"cue_mixes[{cname!r}].sends[{s_name!r}].mute",
                        ),
                    )
                parsed_cues[cname] = CueMix(
                    name=str(raw_cue.get("name", cname)),
                    sends=parsed_sends,
                    fader_db=_req_finite(
                        raw_cue.get("fader_db", 0.0),
                        f"cue_mixes[{cname!r}].fader_db",
                    ),
                    fx=_deserialize_fx_chain_for_monitor(
                        raw_cue.get("fx"), f"session.cue_mixes[{cname!r}].fx"
                    ),
                    muted=_req_bool(
                        raw_cue.get("muted", False),
                        f"cue_mixes[{cname!r}].muted",
                    ),
                )
            session_v5["cue_mixes"] = parsed_cues
        if (
            "listen_config" in session_meta
            and session_meta["listen_config"] is not None
        ):
            raw_lc = session_meta["listen_config"]
            if not isinstance(raw_lc, Mapping):
                raise TypeValidationError(
                    "Sidecar session.listen_config must be an object."
                )
            tgt = raw_lc.get("target")
            if tgt is not None and not isinstance(tgt, str):
                raise TypeValidationError(
                    "Sidecar session.listen_config.target must be a string or None."
                )
            session_v5["listen_config"] = ListenConfig(
                target=tgt,
                mode=str(raw_lc.get("mode", "afl")),  # type: ignore[arg-type]
                dim_others_db=_req_finite(
                    raw_lc.get("dim_others_db", -120.0),
                    "session.listen_config.dim_others_db",
                ),
            )
        if "folders" in session_meta and session_meta["folders"] is not None:
            from vibewhl.assembly._session_models import FolderTrack

            raw_folders = session_meta["folders"]
            if not isinstance(raw_folders, Mapping):
                raise TypeValidationError("Sidecar session.folders must be an object.")
            parsed_folders: dict[str, FolderTrack] = {}
            for fname, fdata in raw_folders.items():
                if not isinstance(fdata, Mapping):
                    raise TypeValidationError(
                        f"Sidecar session.folders[{fname!r}] must be an object."
                    )
                parsed_folders[str(fname)] = FolderTrack(
                    name=str(fdata.get("name", fname)),
                    kind=str(fdata.get("kind", "organizational")),  # type: ignore[arg-type]
                    parent=fdata.get("parent"),
                    children=[str(c) for c in fdata.get("children", [])],
                    bus=fdata.get("bus"),
                    gain_db=_req_finite(
                        fdata.get("gain_db", 0.0),
                        f"session.folders[{fname!r}].gain_db",
                    ),
                    pan=_req_finite(
                        fdata.get("pan", 0.0),
                        f"session.folders[{fname!r}].pan",
                    ),
                    muted=_req_bool(
                        fdata.get("muted", False),
                        f"session.folders[{fname!r}].muted",
                    ),
                    solo=_req_bool(
                        fdata.get("solo", False),
                        f"session.folders[{fname!r}].solo",
                    ),
                    color=fdata.get("color"),
                    fx=_deserialize_fx_chain_for_monitor(
                        fdata.get("fx"), f"session.folders[{fname!r}].fx"
                    ),
                )
            session_v5["folders"] = parsed_folders
        if (
            "spatial_placements" in session_meta
            and session_meta["spatial_placements"] is not None
        ):
            raw_sp = session_meta["spatial_placements"]
            if not isinstance(raw_sp, Mapping):
                raise TypeValidationError(
                    "Sidecar session.spatial_placements must be an object."
                )
            parsed_sp: dict[str, dict[str, Any]] = {}
            for tname, sp_data in raw_sp.items():
                if not isinstance(tname, str) or not isinstance(sp_data, Mapping):
                    raise TypeValidationError(
                        f"Sidecar session.spatial_placements[{tname!r}] must be an object."
                    )
                role_norm = str(sp_data.get("role", "object")).strip().lower()
                if role_norm not in ("bed", "object"):
                    raise ParameterValidationError(
                        f"Invalid sidecar spatial role {role_norm!r} for track {tname!r}."
                    )
                lfe_val = _req_finite(
                    sp_data.get("lfe_send", 0.0),
                    f"session.spatial_placements[{tname!r}].lfe_send",
                )
                if not (0.0 <= lfe_val <= 1.0):
                    raise ParameterValidationError(
                        f"Sidecar session.spatial_placements[{tname!r}].lfe_send must be in [0, 1], got {lfe_val}."
                    )
                parsed_sp[tname] = {
                    "azimuth_deg": _req_finite(
                        sp_data.get("azimuth_deg", 0.0),
                        f"session.spatial_placements[{tname!r}].azimuth_deg",
                    ),
                    "elevation_deg": _req_finite(
                        sp_data.get("elevation_deg", 0.0),
                        f"session.spatial_placements[{tname!r}].elevation_deg",
                    ),
                    "distance_m": _req_finite(
                        sp_data.get("distance_m", 1.0),
                        f"session.spatial_placements[{tname!r}].distance_m",
                    ),
                    "role": role_norm,
                    "lfe_send": lfe_val,
                    "azimuth_lane": _deserialize_spatial_lane(
                        sp_data.get("azimuth_lane"),
                        f"session.spatial_placements[{tname!r}].azimuth_lane",
                    ),
                    "elevation_lane": _deserialize_spatial_lane(
                        sp_data.get("elevation_lane"),
                        f"session.spatial_placements[{tname!r}].elevation_lane",
                    ),
                    "distance_lane": _deserialize_spatial_lane(
                        sp_data.get("distance_lane"),
                        f"session.spatial_placements[{tname!r}].distance_lane",
                    ),
                }
            session_v5["spatial_placements"] = parsed_sp
        if "comp_groups" in session_meta and session_meta["comp_groups"] is not None:
            from vibewhl.core.comping import PhaseLockedCompGroup

            raw_cg = session_meta["comp_groups"]
            if not isinstance(raw_cg, Mapping):
                raise TypeValidationError(
                    "Sidecar session.comp_groups must be an object."
                )
            parsed_cg: dict[str, PhaseLockedCompGroup] = {}
            for gname, gdata in raw_cg.items():
                if not isinstance(gdata, Mapping):
                    raise TypeValidationError(
                        f"Sidecar session.comp_groups[{gname!r}] must be an object."
                    )
                parsed_cg[str(gname)] = PhaseLockedCompGroup.from_dict(gdata)
            session_v5["comp_groups"] = parsed_cg
        if "grooves" in session_meta and session_meta["grooves"] is not None:
            from vibewhl.assembly._session_groove import deserialize_groove_template

            raw_grooves = session_meta["grooves"]
            if not isinstance(raw_grooves, Mapping):
                raise TypeValidationError("Sidecar session.grooves must be an object.")
            session_v5["grooves"] = {
                str(gname): deserialize_groove_template(
                    gdata, f"session.grooves[{gname!r}]"
                )
                for gname, gdata in raw_grooves.items()
            }
        if "groove_track" in session_meta:
            raw_gt = session_meta["groove_track"]
            if raw_gt is not None and not isinstance(raw_gt, str):
                raise TypeValidationError(
                    "Sidecar session.groove_track must be a string or None."
                )
            session_v5["groove_track"] = raw_gt
        if "mix_variants" in session_meta:
            raw_mv = session_meta["mix_variants"]
            if not isinstance(raw_mv, Mapping):
                raise TypeValidationError(
                    "Sidecar session.mix_variants must be an object."
                )
            session_v5["mix_variants"] = dict(raw_mv)
        if "render_matrix" in session_meta:
            raw_rm = session_meta["render_matrix"]
            if not isinstance(raw_rm, Mapping):
                raise TypeValidationError(
                    "Sidecar session.render_matrix must be an object."
                )
            session_v5["render_matrix"] = dict(raw_rm)

    track_v5: dict[str, dict[str, Any]] = {}
    raw_tracks = data.get("tracks")
    if isinstance(raw_tracks, Mapping):
        for t_name, entry in raw_tracks.items():
            if not isinstance(t_name, str) or not isinstance(entry, Mapping):
                continue
            extras: dict[str, Any] = {}
            if "overlap_mode" in entry:
                om = str(entry["overlap_mode"])
                if om not in _VALID_OVERLAP_MODES:
                    raise ParameterValidationError(
                        f"Invalid sidecar overlap_mode {om!r} for track {t_name!r}."
                    )
                extras["overlap_mode"] = om
            if "pan_mode" in entry:
                pm = str(entry["pan_mode"])
                if pm not in _VALID_PAN_MODES:
                    raise ParameterValidationError(
                        f"Invalid sidecar pan_mode {pm!r} for track {t_name!r}."
                    )
                extras["pan_mode"] = pm
            if "pan_l" in entry:
                pl = _req_finite(entry["pan_l"], f"tracks[{t_name!r}].pan_l")
                if not (-1.0 <= pl <= 1.0):
                    raise ParameterValidationError(
                        f"Sidecar tracks[{t_name!r}].pan_l must be in [-1, 1], got {pl}."
                    )
                extras["pan_l"] = pl
            if "pan_r" in entry:
                pr = _req_finite(entry["pan_r"], f"tracks[{t_name!r}].pan_r")
                if not (-1.0 <= pr <= 1.0):
                    raise ParameterValidationError(
                        f"Sidecar tracks[{t_name!r}].pan_r must be in [-1, 1], got {pr}."
                    )
                extras["pan_r"] = pr
            if "pan_law" in entry:
                raw_tpl = entry["pan_law"]
                if raw_tpl is None:
                    extras["pan_law"] = None
                elif isinstance(raw_tpl, str):
                    extras["pan_law"] = validate_pan_law(raw_tpl)
                else:
                    raise TypeValidationError(
                        f"Sidecar tracks[{t_name!r}].pan_law must be a string or None."
                    )
            if "solo_safe" in entry:
                extras["solo_safe"] = _req_bool(
                    entry["solo_safe"], f"tracks[{t_name!r}].solo_safe"
                )
            if "follow_key" in entry:
                extras["follow_key"] = _req_bool(
                    entry["follow_key"], f"tracks[{t_name!r}].follow_key"
                )
            if "key_mode" in entry:
                km = str(entry["key_mode"])
                if km not in _VALID_KEY_MODES:
                    raise ParameterValidationError(
                        f"Invalid sidecar key_mode {km!r} for track {t_name!r}."
                    )
                extras["key_mode"] = km
            if "articulation_map" in entry and entry["articulation_map"] is not None:
                extras["articulation_map"] = ArticulationMap.from_dict(
                    entry["articulation_map"]
                )
            if "tuning" in entry and entry["tuning"] is not None:
                extras["tuning"] = _deserialize_tuning(
                    entry["tuning"], f"tracks[{t_name!r}].tuning"
                )
            if "folder" in entry:
                raw_fld = entry["folder"]
                if raw_fld is not None and not isinstance(raw_fld, str):
                    raise TypeValidationError(
                        f"Sidecar tracks[{t_name!r}].folder must be a string or None."
                    )
                extras["folder"] = raw_fld
            if "groove" in entry:
                raw_g = entry["groove"]
                if raw_g is None or isinstance(raw_g, str):
                    extras["groove"] = raw_g
                elif isinstance(raw_g, Mapping):
                    from vibewhl.assembly._session_groove import (
                        deserialize_groove_template,
                    )

                    extras["groove"] = deserialize_groove_template(
                        raw_g, f"tracks[{t_name!r}].groove"
                    )
                else:
                    raise TypeValidationError(
                        f"Sidecar tracks[{t_name!r}].groove must be a string, object, or None."
                    )
            if "groove_sync" in entry:
                extras["groove_sync"] = _req_bool(
                    entry["groove_sync"], f"tracks[{t_name!r}].groove_sync"
                )
            if "groove_timing_amount" in entry:
                extras["groove_timing_amount"] = _req_finite(
                    entry["groove_timing_amount"],
                    f"tracks[{t_name!r}].groove_timing_amount",
                )
            if "groove_velocity_amount" in entry:
                extras["groove_velocity_amount"] = _req_finite(
                    entry["groove_velocity_amount"],
                    f"tracks[{t_name!r}].groove_velocity_amount",
                )
            if extras:
                track_v5[t_name] = extras

    note_articulations: dict[str, list[dict[str, Any]]] = {}
    raw_note_arts = data.get("note_articulations")
    if raw_note_arts is not None:
        if not isinstance(raw_note_arts, Mapping):
            raise TypeValidationError(
                "Sidecar 'note_articulations' field must be an object."
            )
        for t_name, clip_list in raw_note_arts.items():
            if not isinstance(t_name, str) or not isinstance(clip_list, list):
                raise TypeValidationError(
                    f"Sidecar note_articulations[{t_name!r}] must be a list."
                )
            parsed_clips: list[dict[str, Any]] = []
            for c_idx, c_item in enumerate(clip_list):
                if not isinstance(c_item, Mapping):
                    raise TypeValidationError(
                        f"Sidecar note_articulations[{t_name!r}][{c_idx}] must be an object."
                    )
                c_start = _req_finite(
                    c_item.get("start_beat"),
                    f"note_articulations[{t_name!r}][{c_idx}].start_beat",
                )
                raw_notes = c_item.get("notes", [])
                if not isinstance(raw_notes, list):
                    raise TypeValidationError(
                        f"Sidecar note_articulations[{t_name!r}][{c_idx}].notes must be a list."
                    )
                parsed_notes: list[dict[str, Any]] = []
                for n_idx, n_item in enumerate(raw_notes):
                    if not isinstance(n_item, Mapping):
                        raise TypeValidationError(
                            f"Sidecar note_articulations[{t_name!r}][{c_idx}].notes[{n_idx}] must be an object."
                        )
                    art = n_item.get("articulation")
                    if not isinstance(art, str) or not art.strip():
                        raise ParameterValidationError(
                            f"Sidecar note_articulations[{t_name!r}][{c_idx}].notes[{n_idx}].articulation must be a non-empty string."
                        )
                    parsed_notes.append(
                        {
                            "start_beat": _req_finite(
                                n_item.get("start_beat"),
                                f"note_articulations[{t_name!r}][{c_idx}].notes[{n_idx}].start_beat",
                            ),
                            "pitch": int(n_item.get("pitch", 0)),
                            "channel": int(n_item.get("channel", 0)),
                            "articulation": art,
                        }
                    )
                parsed_clips.append({"start_beat": c_start, "notes": parsed_notes})
            note_articulations[t_name] = parsed_clips

    return {
        "session_v5": session_v5,
        "track_v5": track_v5,
        "note_articulations": note_articulations,
    }


def apply_sidecar_v5_extensions(
    session: Session,
    parsed_sidecar: Mapping[str, Any],
    report: InterchangeReport,
) -> None:
    """Apply validated v5 sidecar extensions onto an imported ``Session``."""
    session_v5 = parsed_sidecar.get("session_v5", {})
    if isinstance(session_v5, Mapping):
        if "pan_law" in session_v5:
            session.pan_law = session_v5["pan_law"]
            report.add_converted("sidecar:session:pan_law")
        if "delay_compensation" in session_v5:
            session.delay_compensation = bool(session_v5["delay_compensation"])
            report.add_converted("sidecar:session:delay_compensation")
        if "tuning" in session_v5 and session_v5["tuning"] is not None:
            session.tuning = session_v5["tuning"]
            report.add_converted("sidecar:session:tuning")
        if "control_room" in session_v5 and session_v5["control_room"] is not None:
            object.__setattr__(session, "_control_room", session_v5["control_room"])
            report.add_converted("sidecar:session:control_room")
        if session_v5.get("cue_mixes"):
            object.__setattr__(session, "_cue_mixes", dict(session_v5["cue_mixes"]))
            report.add_converted(
                f"sidecar:session:cue_mixes:{len(session_v5['cue_mixes'])}"
            )
        if "listen_config" in session_v5 and session_v5["listen_config"] is not None:
            object.__setattr__(session, "_listen_config", session_v5["listen_config"])
            report.add_converted("sidecar:session:listen_config")
        if session_v5.get("folders"):
            session.folders = dict(session_v5["folders"])
            report.add_converted(
                f"sidecar:session:folders:{len(session_v5['folders'])}"
            )
        if session_v5.get("spatial_placements"):
            object.__setattr__(
                session,
                "_spatial_placements",
                dict(session_v5["spatial_placements"]),
            )
            report.add_converted(
                f"sidecar:session:spatial_placements:{len(session_v5['spatial_placements'])}"
            )
        if session_v5.get("comp_groups"):
            from vibewhl.core.playlist import Playlist

            if getattr(session, "playlist", None) is None:
                session.playlist = Playlist()
            assert session.playlist is not None
            for gname, grp in session_v5["comp_groups"].items():
                session.playlist.comp_groups[str(gname)] = grp
            report.add_converted(
                f"sidecar:session:comp_groups:{len(session_v5['comp_groups'])}"
            )
        if session_v5.get("grooves"):
            session.grooves = dict(session_v5["grooves"])
            report.add_converted(
                f"sidecar:session:grooves:{len(session_v5['grooves'])}"
            )
        if "groove_track" in session_v5:
            session.groove_track = session_v5["groove_track"]
            if session.groove_track is not None:
                report.add_converted("sidecar:session:groove_track")
        if session_v5.get("mix_variants") or session_v5.get("render_matrix"):
            from vibewhl.assembly._session_render_matrix import (
                deserialize_render_matrix_sidecar,
            )

            deserialize_render_matrix_sidecar(session_v5, session)
            if session.mix_variants:
                report.add_converted(
                    f"sidecar:session:mix_variants:{len(session.mix_variants)}"
                )
            if session.render_matrix:
                report.add_converted(
                    f"sidecar:session:render_matrix:{len(session.render_matrix)}"
                )

    track_v5 = parsed_sidecar.get("track_v5", {})
    if isinstance(track_v5, Mapping):
        for t_name, extras in track_v5.items():
            if t_name not in session.tracks or not isinstance(extras, Mapping):
                continue
            trk = session.tracks[t_name]
            for attr in (
                "overlap_mode",
                "pan_mode",
                "pan_l",
                "pan_r",
                "pan_law",
                "solo_safe",
                "follow_key",
                "key_mode",
                "articulation_map",
                "tuning",
                "folder",
                "groove",
                "groove_sync",
                "groove_timing_amount",
                "groove_velocity_amount",
            ):
                if attr in extras:
                    setattr(trk, attr, extras[attr])
            report.add_converted(f"sidecar:track_v5:{t_name}")

    note_arts = parsed_sidecar.get("note_articulations", {})
    if isinstance(note_arts, Mapping):
        for t_name, clip_entries in note_arts.items():
            if t_name not in session.tracks or not isinstance(clip_entries, list):
                continue
            trk_clips = [
                c
                for c in session.playlist.clips_by_track.get(t_name, [])
                if isinstance(c, PatternClip)
            ]
            restored_count = 0
            for c_entry in clip_entries:
                if not isinstance(c_entry, Mapping):
                    continue
                c_start = float(c_entry.get("start_beat", -1.0))
                target_clip = next(
                    (c for c in trk_clips if abs(float(c.start_beat) - c_start) < 1e-4),
                    None,
                )
                if target_clip is None:
                    continue
                by_key: dict[tuple[float, int, int], list[str]] = {}
                for n_entry in c_entry.get("notes", []):
                    key = (
                        round(float(n_entry["start_beat"]), 4),
                        int(n_entry["pitch"]),
                        int(n_entry["channel"]),
                    )
                    by_key.setdefault(key, []).append(str(n_entry["articulation"]))
                updated_notes = []
                for note in target_clip.pattern.notes:
                    key = (
                        round(float(note.start_beat), 4),
                        int(note.pitch),
                        int(note.channel),
                    )
                    arts = by_key.get(key)
                    if arts:
                        updated_notes.append(
                            note.model_copy(update={"articulation": arts.pop(0)})
                        )
                        restored_count += 1
                    else:
                        updated_notes.append(note)
                target_clip.pattern.notes = updated_notes
            if restored_count:
                report.add_converted(
                    f"sidecar:note_articulations:{t_name}:{restored_count}"
                )


def report_sidecar_v5_dropped_fields(
    session: Session,
    report: InterchangeReport,
) -> None:
    """Emit ADR 0025 ``InterchangeIssue`` drops for active v5 fields when sidecar is disabled."""
    if str(session.pan_law) != "-3db_compensated":
        report.add_dropped(
            "mixer",
            "session.pan_law",
            f"Session pan_law ({session.pan_law!r}) requires include_vibewhl_sidecar=True to round-trip.",
        )
    if not bool(session.delay_compensation):
        report.add_dropped(
            "mixer",
            "session.delay_compensation",
            "Session delay_compensation=False requires include_vibewhl_sidecar=True to round-trip.",
        )
    if session.tuning is not None:
        report.add_dropped(
            "tuning",
            "session.tuning",
            "Session microtonal tuning requires include_vibewhl_sidecar=True to round-trip.",
        )
    if _is_non_default_control_room(getattr(session, "_control_room", None)):
        report.add_dropped(
            "monitor",
            "session.control_room",
            "Control Room monitoring configuration requires include_vibewhl_sidecar=True to round-trip.",
        )
    cues = getattr(session, "_cue_mixes", None)
    if isinstance(cues, Mapping) and cues:
        report.add_dropped(
            "monitor",
            "session.cue_mixes",
            f"Cue mixes ({len(cues)}) require include_vibewhl_sidecar=True to round-trip.",
        )
    if _is_non_default_listen_config(getattr(session, "_listen_config", None)):
        report.add_dropped(
            "monitor",
            "session.listen_config",
            "PFL/AFL listen configuration requires include_vibewhl_sidecar=True to round-trip.",
        )
    if getattr(session, "folders", None):
        report.add_dropped(
            "folders",
            "session.folders",
            f"FolderTrack hierarchy ({len(session.folders)}) requires include_vibewhl_sidecar=True to round-trip.",
        )
    if getattr(session, "link_groups", None):
        report.add_dropped(
            "mixer",
            "session.link_groups",
            f"MixLinkGroup entries ({len(session.link_groups)}) require include_vibewhl_sidecar=True to round-trip.",
        )
    spatial_drop = getattr(session, "_spatial_placements", None)
    if isinstance(spatial_drop, Mapping) and spatial_drop:
        report.add_dropped(
            "spatial",
            "session._spatial_placements",
            f"3D spatial track placements ({len(spatial_drop)}) require include_vibewhl_sidecar=True to round-trip.",
        )
    pl_drop = getattr(session, "playlist", None)
    if pl_drop is not None and getattr(pl_drop, "comp_groups", None):
        report.add_dropped(
            "comping",
            "session.playlist.comp_groups",
            f"PhaseLockedCompGroup entries ({len(pl_drop.comp_groups)}) require include_vibewhl_sidecar=True to round-trip.",
        )
    if getattr(session, "grooves", None):
        report.add_dropped(
            "groove",
            "session.grooves",
            f"Session Groove Pool ({len(session.grooves)}) requires include_vibewhl_sidecar=True to round-trip.",
        )
    if getattr(session, "groove_track", None) is not None:
        report.add_dropped(
            "groove",
            "session.groove_track",
            f"Session groove_track ({session.groove_track!r}) requires include_vibewhl_sidecar=True to round-trip.",
        )
    if getattr(session, "mix_variants", None):
        report.add_dropped(
            "render_matrix",
            "session.mix_variants",
            f"Session mix_variants ({len(session.mix_variants)}) require include_vibewhl_sidecar=True to round-trip.",
        )
    if getattr(session, "render_matrix", None):
        report.add_dropped(
            "render_matrix",
            "session.render_matrix",
            f"Session render_matrix ({len(session.render_matrix)} regions) requires include_vibewhl_sidecar=True to round-trip.",
        )

    for track_name, track in session.tracks.items():
        if track.articulation_map is not None:
            report.add_dropped(
                "articulation",
                f"{track_name}.articulation_map",
                "Track articulation_map requires include_vibewhl_sidecar=True to round-trip.",
            )
        if str(track.overlap_mode) != "crossfade":
            report.add_dropped(
                "track",
                f"{track_name}.overlap_mode",
                f"Track overlap_mode ({track.overlap_mode!r}) requires include_vibewhl_sidecar=True to round-trip.",
            )
        if str(track.pan_mode) != "balance":
            report.add_dropped(
                "mixer",
                f"{track_name}.pan_mode",
                f"Track pan_mode ({track.pan_mode!r}) requires include_vibewhl_sidecar=True to round-trip.",
            )
        if abs(float(track.pan_l) - (-1.0)) > 1e-6:
            report.add_dropped(
                "mixer",
                f"{track_name}.pan_l",
                f"Track dual-pan pan_l ({track.pan_l:g}) requires include_vibewhl_sidecar=True to round-trip.",
            )
        if abs(float(track.pan_r) - 1.0) > 1e-6:
            report.add_dropped(
                "mixer",
                f"{track_name}.pan_r",
                f"Track dual-pan pan_r ({track.pan_r:g}) requires include_vibewhl_sidecar=True to round-trip.",
            )
        if track.pan_law is not None:
            report.add_dropped(
                "mixer",
                f"{track_name}.pan_law",
                f"Track pan_law ({track.pan_law!r}) requires include_vibewhl_sidecar=True to round-trip.",
            )
        if bool(track.solo_safe):
            report.add_dropped(
                "mixer",
                f"{track_name}.solo_safe",
                "Track solo_safe flag requires include_vibewhl_sidecar=True to round-trip.",
            )
        if bool(track.follow_key):
            report.add_dropped(
                "track",
                f"{track_name}.follow_key",
                "Track follow_key mode requires include_vibewhl_sidecar=True to round-trip.",
            )
        if str(track.key_mode) != "snap":
            report.add_dropped(
                "track",
                f"{track_name}.key_mode",
                f"Track key_mode ({track.key_mode!r}) requires include_vibewhl_sidecar=True to round-trip.",
            )
        if track.tuning is not None:
            report.add_dropped(
                "tuning",
                f"{track_name}.tuning",
                "Track microtonal tuning requires include_vibewhl_sidecar=True to round-trip.",
            )
        if track.folder is not None:
            report.add_dropped(
                "folders",
                f"{track_name}.folder",
                f"Track folder assignment ({track.folder!r}) requires include_vibewhl_sidecar=True to round-trip.",
            )
        if track.groove is not None:
            report.add_dropped(
                "groove",
                f"{track_name}.groove",
                "Track groove assignment requires include_vibewhl_sidecar=True to round-trip.",
            )
        if bool(track.groove_sync):
            report.add_dropped(
                "groove",
                f"{track_name}.groove_sync",
                "Track groove_sync flag requires include_vibewhl_sidecar=True to round-trip.",
            )
        for clip in session._merged_clips(track):
            if not isinstance(clip, PatternClip):
                continue
            pat = clip.pattern
            raw_notes = (
                list(pat.tracks[clip.track_lane])
                if (
                    clip.track_lane is not None
                    and pat.tracks
                    and clip.track_lane in pat.tracks
                )
                else list(pat.notes)
            )
            for n in raw_notes:
                if n.articulation is not None:
                    report.add_dropped(
                        "notes",
                        f"{track_name}:note@{clip.start_beat + float(n.start_beat):.2f}",
                        f"Per-note articulation ({n.articulation!r}) requires include_vibewhl_sidecar=True to round-trip.",
                    )
