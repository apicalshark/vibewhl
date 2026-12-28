"""Track freeze fingerprinting & field classification helpers."""

from __future__ import annotations

from typing import Any

from vibewhl.assembly._session_freeze_sidechain import (
    serialize_incoming_sidechain_sends,
)
from vibewhl.assembly._session_models import Track
from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.freeze import (
    FREEZE_CACHE_VERSION,
    FreezeMode,
    _hash_audio_buffer,
    _hash_json,
    _normalize_path_fields,
    _serialize_value,
    serialize_clip,
    serialize_instrument_state,
    serialize_midi_fx,
)
from vibewhl.core.playlist import AudioClip, AutomationClip, PatternClip

# Explicit partition of every Track dataclass field for freeze fingerprinting
# (enforced by tests/test_architecture_contracts.py).
TRACK_FREEZE_FIELD_CLASSIFICATION: dict[str, str] = {
    "name": "source_only",
    "audio": "source_only",
    "trim_db": "pre_fader",
    "pan": "post_strip_live",
    "pan_mode": "post_strip_live",
    "pan_law": "post_strip_live",
    "pan_l": "post_strip_live",
    "pan_r": "post_strip_live",
    "width": "post_strip_live",
    "phase_invert": "pre_fader",
    "offset_samples": "source_only",
    "delay_ms": "post_strip_live",
    "fx": "pre_fader",
    "bus": "post_strip_live",
    "sends": "post_strip_live",
    "volume_automation": "post_strip_live",
    "pan_automation": "post_strip_live",
    "mute": "post_strip_live",
    "solo": "post_strip_live",
    "solo_safe": "post_strip_live",
    "width_automation": "post_strip_live",
    "mute_automation": "post_strip_live",
    "modulations": "source_only",
    "instrument": "source_only",
    "clips": "source_only",
    "follow_chords": "source_only",
    "follow_key": "source_only",
    "key_mode": "source_only",
    "fader_db": "post_strip_live",
    "midi_fx": "source_only",
    "articulation_map": "source_only",
    "tuning": "source_only",
    "overlap_mode": "source_only",
    "folder": "post_strip_live",
    "groove": "source_only",
    "groove_sync": "source_only",
    "groove_timing_amount": "source_only",
    "groove_velocity_amount": "source_only",
    "_playlist": "internal_state",
    "freeze_state": "internal_state",
}


def timeline_signature(session: Any) -> str:
    """Compute a deterministic SHA-256 signature of session timeline & tuning state."""
    tl = session.timeline
    meter_changes = (
        [
            {
                "bar": int(mc.bar),
                "numerator": int(mc.numerator),
                "denominator": int(mc.denominator),
                "beats_per_bar": _serialize_value(float(mc.beats_per_bar)),
                "accent_grouping": list(mc.accent_grouping)
                if mc.accent_grouping is not None
                else None,
            }
            for mc in tl.meter_map.changes
        ]
        if tl.meter_map is not None
        else []
    )
    payload = {
        "version": FREEZE_CACHE_VERSION,
        "sample_rate": SAMPLE_RATE,
        "bpm": _serialize_value(session.bpm),
        "bars": _serialize_value(session.bars),
        "beats_per_bar": int(session.beats_per_bar),
        "total_samples": int(session.total_samples),
        "tempo_points": [
            [_serialize_value(p[0]), _serialize_value(p[1])]
            for p in session.tempo_points
        ],
        "meter_map": meter_changes,
        "tuning": _serialize_value(session._tuning_for_inspect(session.tuning)),
    }
    return _hash_json(payload)


def track_freeze_fingerprint(
    session: Any,
    track: Track,
    mode: FreezeMode,
    *,
    _visited: frozenset[str] = frozenset(),
) -> str:
    """Compute a deterministic SHA-256 fingerprint for a track's frozen audio."""
    clips = session._merged_clips(track)
    source_clips = [
        serialize_clip(c) for c in clips if isinstance(c, (PatternClip, AudioClip))
    ]
    uses_chords = bool(track.follow_chords) or any(
        isinstance(c, PatternClip) and bool(c.follow_chords) for c in clips
    )
    chord_lane = (
        [
            {
                "start_beat": _serialize_value(b.start_beat),
                "duration_beats": _serialize_value(b.duration_beats),
                "chord": b.chord.symbol if hasattr(b.chord, "symbol") else str(b.chord),
            }
            for b in session.playlist.chord_lane.blocks
        ]
        if uses_chords
        else []
    )
    key_map_markers = [
        {
            "start_beat": _serialize_value(m.start_beat),
            "tonic": str(m.tonic),
            "mode": str(m.mode),
            "label": str(getattr(m, "label", "")),
            "tuning": _serialize_value(getattr(m, "tuning", None)),
        }
        for m in getattr(session.playlist.key_map, "markers", ())
    ]
    muted_sections = [
        {
            "start_beat": _serialize_value(s.start_beat),
            "length_beats": _serialize_value(s.length_beats),
            "mute": bool(s.mute),
        }
        for s in session.playlist.sections.sections
        if s.mute
    ]

    relevant_categories = (
        {"synth"} if mode == "source_only" else {"synth", "trim_db", "gain_db", "fx"}
    )
    mod_registry: dict[str, Any] = dict(getattr(session, "modulators", None) or {})
    mod_by_id: dict[int, str] = {
        id(mod_obj): mname for mname, mod_obj in mod_registry.items()
    }

    def _resolve_mod_source(src: Any) -> tuple[str | None, Any]:
        if isinstance(src, str) and src in mod_registry:
            return src, mod_registry[src]
        if id(src) in mod_by_id:
            return mod_by_id[id(src)], src
        return None, src

    def _record_trigger_dep(route_obj: Any) -> None:
        if route_obj.trigger is None:
            return
        t_kind, t_val = session._parse_trigger_spec(
            route_obj.trigger, trigger_tap=route_obj.trigger_tap
        )
        if t_kind in ("pre_fx", "post_fx"):
            trig_name = str(t_val)
            if trig_name != track.name and trig_name in session.tracks:
                dep_mode: FreezeMode = (
                    "pre_fader" if t_kind == "post_fx" else "source_only"
                )
                if trigger_track_modes.get(trig_name) != "pre_fader":
                    trigger_track_modes[trig_name] = dep_mode

    relevant_mods: list[dict[str, Any]] = []
    trigger_track_modes: dict[str, FreezeMode] = {}
    mod_routes_by_target: dict[str, list[tuple[Any, Any]]] = {}
    seed_mod_names: list[str] = []

    for ctx_kind, ctx_owner, route in session._collect_modulation_entries(
        session.timeline
    ):
        if not route.enabled:
            continue
        try:
            okind, owner, cat, extra = session._resolve_target(
                route.target,
                default_owner_kind=ctx_kind,
                default_owner=ctx_owner,
            )
        except ValueError:
            continue
        if okind == "mod":
            mod_routes_by_target.setdefault(str(owner), []).append((route, extra))
        elif okind == "track" and owner == track.name and cat in relevant_categories:
            src_mod_name, resolved_src = _resolve_mod_source(route.source)
            mod_entry: dict[str, Any] = {
                "target": route.target,
                "category": cat,
                "extra": _serialize_value(extra),
                "source": _serialize_value(resolved_src),
                "depth": _serialize_value(route.depth),
                "base": _serialize_value(route.base),
                "mode": route.mode,
                "min_value": _serialize_value(route.min_value),
                "max_value": _serialize_value(route.max_value),
                "trigger": _serialize_value(route.trigger),
                "trigger_tap": route.trigger_tap,
            }
            if src_mod_name is not None:
                mod_entry["source_name"] = src_mod_name
                seed_mod_names.append(src_mod_name)
            relevant_mods.append(mod_entry)
            _record_trigger_dep(route)

    # Cycle-safe transitive closure over upstream okind == "mod" routes reachable from this track.
    upstream_modulators: dict[str, Any] = {}
    upstream_mod_routes: list[dict[str, Any]] = []
    visited_mods: set[str] = set()
    queue_mods: list[str] = list(seed_mod_names)
    while queue_mods:
        mname = queue_mods.pop(0)
        if mname in visited_mods:
            continue
        visited_mods.add(mname)
        if mname in mod_registry:
            upstream_modulators[mname] = _serialize_value(mod_registry[mname])
        for up_route, up_extra in mod_routes_by_target.get(mname, ()):
            up_src_name, up_resolved_src = _resolve_mod_source(up_route.source)
            up_entry: dict[str, Any] = {
                "target": up_route.target,
                "target_mod": mname,
                "param": _serialize_value(up_extra),
                "source": _serialize_value(up_resolved_src),
                "depth": _serialize_value(up_route.depth),
                "base": _serialize_value(up_route.base),
                "mode": up_route.mode,
                "min_value": _serialize_value(up_route.min_value),
                "max_value": _serialize_value(up_route.max_value),
                "trigger": _serialize_value(up_route.trigger),
                "trigger_tap": up_route.trigger_tap,
            }
            if up_src_name is not None:
                up_entry["source_name"] = up_src_name
                if up_src_name not in visited_mods:
                    queue_mods.append(up_src_name)
            upstream_mod_routes.append(up_entry)
            _record_trigger_dep(up_route)

    relevant_auto_clips = [
        serialize_clip(c) for c in clips if isinstance(c, AutomationClip)
    ]

    inst_details = (
        session._instrument_details(track) if track.instrument is not None else None
    )
    payload: dict[str, Any] = {
        "version": FREEZE_CACHE_VERSION,
        "mode": mode,
        "timeline_signature": timeline_signature(session),
        "audio": _hash_audio_buffer(track.audio),
        "offset_samples": int(track.offset_samples),
        "tuning": (
            _serialize_value(session._tuning_for_inspect(track.tuning))
            if track.tuning is not None
            else None
        ),
        "instrument": serialize_instrument_state(
            track.instrument, details=inst_details
        ),
        "follow_chords": bool(track.follow_chords),
        "follow_key": bool(track.follow_key),
        "key_mode": str(track.key_mode),
        "articulation_map": _serialize_value(track.articulation_map),
        "overlap_mode": str(track.overlap_mode),
        "chord_lane": chord_lane,
        "key_map": key_map_markers,
        "muted_sections": muted_sections,
        "midi_fx": serialize_midi_fx(track.midi_fx),
        "clips": source_clips,
        "take_lane": _serialize_value(session.playlist.take_lane_for(track.name)),
        "modulations": relevant_mods,
        "upstream_modulators": upstream_modulators,
        "upstream_mod_routes": upstream_mod_routes,
    }
    if mode == "pre_fader":
        sc_sends_payload, sc_dep_modes = serialize_incoming_sidechain_sends(
            session, track.name
        )
        for dep_name, dep_m in sc_dep_modes.items():
            if trigger_track_modes.get(dep_name) != "pre_fader":
                trigger_track_modes[dep_name] = dep_m
    else:
        sc_sends_payload = []

    if trigger_track_modes:
        next_visited = _visited | {track.name}
        trigger_fps: dict[str, str] = {}
        for trig_name in sorted(trigger_track_modes):
            if trig_name in next_visited:
                trigger_fps[trig_name] = "<cycle>"
                continue
            trig_track = session.tracks[trig_name]
            dep_m = trigger_track_modes[trig_name]
            if (
                trig_track.is_frozen
                and trig_track.frozen_audio is not None
                and trig_track.freeze_state is not None
                and (
                    dep_m == "source_only"
                    or trig_track.freeze_state.mode == "pre_fader"
                )
            ):
                trigger_fps[trig_name] = (
                    f"frozen:{_hash_audio_buffer(trig_track.frozen_audio)}:"
                    f"{track_freeze_fingerprint(session, trig_track, dep_m, _visited=next_visited)}"
                )
            else:
                trigger_fps[trig_name] = track_freeze_fingerprint(
                    session, trig_track, dep_m, _visited=next_visited
                )
        payload["trigger_tracks"] = trigger_fps
    if mode == "pre_fader":
        fx_payload = (
            _normalize_path_fields(_serialize_value(track.fx))
            if track.fx is not None
            else None
        )
        payload.update(
            {
                "trim_db": _serialize_value(track.trim_db),
                "phase_invert": bool(track.phase_invert),
                "delay_compensation": bool(
                    getattr(session, "delay_compensation", True)
                ),
                "fx": fx_payload,
                "automation_clips": relevant_auto_clips,
                "incoming_sidechain_sends": sc_sends_payload,
            }
        )
    return _hash_json(payload)
