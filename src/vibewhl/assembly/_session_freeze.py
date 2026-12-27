from vibewhl.core.errors import LookupValidationError, ParameterValidationError

"""Session mixin: _SessionFreezeMixin."""

import heapq
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._session_freeze_sidechain import (
    assemble_freeze_sidechain_trigger,
    collect_incoming_sidechain_sends,
    serialize_incoming_sidechain_sends,
)
from vibewhl.assembly._session_models import Track
from vibewhl.core.automation import apply_gain_db_curve
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.freeze import (
    FREEZE_CACHE_VERSION,
    FreezeMode,
    TrackFreezeState,
    _hash_audio_buffer,
    _hash_json,
    _normalize_path_fields,
    _serialize_value,
    load_cached_freeze,
    save_cached_freeze,
    serialize_clip,
    serialize_instrument_state,
    serialize_midi_fx,
    validate_freeze_mode,
)
from vibewhl.core.playlist import AudioClip, AutomationClip, PatternClip
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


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
        "tuning": _serialize_value(
            session._tuning_for_inspect(
                session.tuning if session.tuning is not None else session.tuning_system
            )
        ),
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
                "fx": fx_payload,
                "automation_clips": relevant_auto_clips,
                "incoming_sidechain_sends": sc_sends_payload,
            }
        )
    return _hash_json(payload)


def find_pre_fader_trigger_deps(
    session: Any,
    track_name: str,
) -> list[str]:
    """Return upstream track names referenced by ``track_name``'s pre-fader FX/trim modulations."""
    deps: list[str] = []
    seen: set[str] = set()
    tl = session.timeline
    for ctx_kind, ctx_owner, route in session._collect_modulation_entries(tl):
        if not route.enabled or route.trigger is None:
            continue
        try:
            okind, owner, cat, _ = session._resolve_target(
                route.target,
                default_owner_kind=ctx_kind,
                default_owner=ctx_owner,
            )
        except ValueError:
            continue
        if (
            okind != "track"
            or owner != track_name
            or cat not in ("fx", "trim_db", "gain_db")
        ):
            continue
        kind, val = session._parse_trigger_spec(
            route.trigger, trigger_tap=route.trigger_tap
        )
        if kind in ("pre_fx", "post_fx"):
            trig_track_name = str(val)
            if (
                trig_track_name != track_name
                and trig_track_name in session.tracks
                and trig_track_name not in seen
            ):
                seen.add(trig_track_name)
                deps.append(trig_track_name)
    for sender_name, _send in collect_incoming_sidechain_sends(
        session, track_name, reject_bus_senders=True
    ):
        if sender_name not in seen:
            seen.add(sender_name)
            deps.append(sender_name)
    return deps


def find_unfrozen_pre_fader_trigger_deps(
    session: Any,
    track_name: str,
) -> list[str]:
    """Return unfrozen upstream track names referenced by ``track_name``'s pre-fader FX/trim modulations."""
    return [
        tname
        for tname in find_pre_fader_trigger_deps(session, track_name)
        if not session.tracks[tname].is_frozen
    ]


def _order_tracks_for_freeze(
    session: Any,
    track_modes: Sequence[tuple[str, FreezeMode]],
    *,
    operation: str = "freeze_tracks",
) -> list[tuple[str, FreezeMode]]:
    """Topologically order tracks by pre-fader trigger dependencies.

    Preserves caller order as tie-breaker and raises a descriptive ``ValueError``
    on dependency cycles or unfrozen external trigger dependencies.
    """
    # Deduplicate while preserving first-seen caller order
    ordered: list[tuple[str, FreezeMode]] = []
    seen: set[str] = set()
    for name, mode in track_modes:
        if name not in seen:
            seen.add(name)
            ordered.append((name, mode))

    if len(ordered) <= 1:
        for name, mode in ordered:
            if mode == "pre_fader":
                unfrozen_ext = find_unfrozen_pre_fader_trigger_deps(session, name)
                if unfrozen_ext:
                    deps_s = ", ".join(repr(d) for d in unfrozen_ext)
                    raise ParameterValidationError(
                        f"Cannot {operation}() track '{name}' in 'pre_fader' mode because its FX/trim "
                        f"chain depends on trigger audio from unfrozen external track(s): {deps_s}. "
                        "Include or freeze the trigger track(s) first or use mode='source_only'."
                    )
        return ordered

    index_map = {name: idx for idx, (name, _) in enumerate(ordered)}
    mode_map = dict(ordered)
    batch_set = set(index_map)
    indegree: dict[str, int] = {name: 0 for name, _ in ordered}
    dependents: dict[str, list[str]] = {name: [] for name, _ in ordered}

    for name, mode in ordered:
        if mode != "pre_fader":
            continue
        deps = find_pre_fader_trigger_deps(session, name)
        external_unfrozen = [
            d for d in deps if d not in batch_set and not session.tracks[d].is_frozen
        ]
        if external_unfrozen:
            deps_s = ", ".join(repr(d) for d in external_unfrozen)
            raise ParameterValidationError(
                f"Cannot {operation}() track '{name}' in 'pre_fader' mode because its FX/trim "
                f"chain depends on trigger audio from unfrozen external track(s): {deps_s}. "
                "Include or freeze the trigger track(s) first or use mode='source_only'."
            )
        for dep in deps:
            if dep in batch_set:
                dependents[dep].append(name)
                indegree[name] += 1

    heap: list[tuple[int, str]] = [
        (index_map[name], name) for name, deg in indegree.items() if deg == 0
    ]
    heapq.heapify(heap)
    result: list[tuple[str, FreezeMode]] = []

    while heap:
        _, cur = heapq.heappop(heap)
        result.append((cur, mode_map[cur]))
        for nxt in dependents[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, (index_map[nxt], nxt))

    if len(result) != len(ordered):
        cyclic = [name for name, deg in indegree.items() if deg > 0]
        cycle_s = ", ".join(repr(n) for n in cyclic)
        raise ParameterValidationError(
            f"Cannot {operation}() in 'pre_fader' mode due to a cyclic pre-fader "
            f"trigger dependency involving track(s): {cycle_s}."
        )
    return result


def _filter_unbaked_automation_clips(
    session: Any,
    track_name: str,
    clips: Sequence[Any],
    baked_categories: Sequence[str],
) -> list[AutomationClip]:
    """Return AutomationClips from ``clips`` whose target was not baked by bounce."""
    cat_set = set(baked_categories)
    kept: list[AutomationClip] = []
    for c in clips:
        if not isinstance(c, AutomationClip):
            continue
        try:
            okind, owner, cat, _ = session._resolve_target(
                c.target,
                default_owner_kind="track",
                default_owner=track_name,
            )
        except ValueError:
            kept.append(c)
            continue
        if okind == "track" and owner == track_name and cat in cat_set:
            continue
        kept.append(c)
    return kept


def prune_track_modulations(
    session: Any,
    track_name: str,
    categories: Sequence[str],
) -> None:
    """Remove modulation routes targeting ``track_name`` in the given categories."""
    cat_set = set(categories)

    def _keep(
        routes: list[Any],
        *,
        default_owner_kind: str | None = None,
        default_owner: str | None = None,
    ) -> list[Any]:
        kept: list[Any] = []
        for r in routes:
            try:
                okind, owner, cat, _ = session._resolve_target(
                    r.target,
                    default_owner_kind=default_owner_kind,
                    default_owner=default_owner,
                )
            except ValueError:
                kept.append(r)
                continue
            if okind == "track" and owner == track_name and cat in cat_set:
                continue
            kept.append(r)
        return kept

    session.modulations = _keep(session.modulations)
    for tname, t in session.tracks.items():
        t.modulations = _keep(
            t.modulations, default_owner_kind="track", default_owner=tname
        )
    for bname, b in session.buses.items():
        b.modulations = _keep(
            b.modulations, default_owner_kind="bus", default_owner=bname
        )


class _SessionFreezeMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def _render_track_for_freeze(
        self,
        track: Track,
        mode: FreezeMode,
        *,
        tail_beats: float = 0.0,
    ) -> AudioBuffer:
        """Render a single track up to the requested freeze boundary ('source_only' or 'pre_fader')."""
        tl = self.timeline
        tail = float(tail_beats)
        if tail > 0.0:
            r_beats = tl.bars_to_beats(self.bars) + tail
            render_beats: float | None = r_beats
            render_samples = tl.beats_to_samples(r_beats)
        else:
            render_beats = None
            render_samples = self.total_samples
        if render_samples <= 0:
            return AudioBuffer.silence(0)

        source_cache: dict[str, AudioBuffer] = {}
        for tname, other in self.tracks.items():
            if other.is_frozen and other.frozen_audio is not None:
                source_cache[tname] = other.frozen_audio.pad_or_trim(render_samples)

        param_curves, fx_curves = self._build_curves(
            tl,
            render_samples,
            source_cache=source_cache,
            target_nodes={("track", track.name)},
        )
        aligned = self._assemble_track_source(
            track,
            tl,
            render_samples,
            param_curves,
            total_beats=render_beats,
        ).pad_or_trim(render_samples)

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
            sc_trigger = assemble_freeze_sidechain_trigger(
                self, track.name, tl, render_samples
            )
            aligned = track.fx.process(
                aligned,
                param_curves=self._fx_curves_for(fx_curves, "track", track.name),
                timeline=tl,
                sidechain_trigger=sc_trigger,
            ).pad_or_trim(render_samples)

        if track.phase_invert:
            aligned = AudioBuffer(-aligned.data)

        return aligned.pad_or_trim(render_samples)

    def _commit_bounced_track_in_place(
        self,
        track_name: str,
        *,
        include_fx: bool,
        audio: AudioBuffer | None = None,
        replacement_clip: AudioClip | None = None,
    ) -> Track:
        """Commit a bounced buffer or AudioClip onto ``track_name`` in place."""
        track = self.tracks[track_name]
        baked_categories: tuple[str, ...] = (
            ("synth", "fx", "trim_db", "gain_db") if include_fx else ("synth",)
        )
        unbaked_auto_clips = _filter_unbaked_automation_clips(
            self, track_name, self._merged_clips(track), baked_categories
        )
        prune_track_modulations(self, track_name, baked_categories)
        self._invalidate_track_freeze(track)
        track.audio = audio
        track.offset_samples = 0
        track.instrument = None
        track.midi_fx = None
        track.follow_chords = False
        track.follow_key = False
        new_clips: list[Any] = (
            [replacement_clip, *unbaked_auto_clips]
            if replacement_clip is not None
            else list(unbaked_auto_clips)
        )
        track.clips = list(new_clips)
        if track._playlist is None and track_name in self.playlist.clips_by_track:
            self.playlist.clips_by_track[track_name] = list(unbaked_auto_clips)
        if include_fx:
            track.fx = None
            track.trim_db = 0.0
            track.phase_invert = False
        return track

    def _ensure_frozen_tracks_fresh(
        self,
        track_names: Iterable[str] | None = None,
    ) -> None:
        """Warn and refresh any frozen tracks whose timeline length or tempo/meter changed."""
        names = list(self.tracks.keys()) if track_names is None else list(track_names)
        cur_total = self.total_samples
        cur_tl_sig = timeline_signature(self)
        stale: list[tuple[str, FreezeMode]] = []
        for name in names:
            track = self.tracks.get(name)
            if track is None or track.freeze_state is None:
                continue
            fs = track.freeze_state
            tl_changed = fs.num_samples != cur_total or (
                fs.timeline_signature is not None
                and fs.timeline_signature != cur_tl_sig
            )
            if tl_changed:
                stale.append((name, fs.mode))

        if not stale:
            return

        ordered = _order_tracks_for_freeze(
            self, stale, operation="_ensure_frozen_tracks_fresh"
        )
        for name, _mode in ordered:
            track = self.tracks[name]
            cur_fs = track.freeze_state
            if cur_fs is None:
                continue
            warnings.warn(
                f"Frozen track '{name}' (mode={cur_fs.mode!r}, {cur_fs.num_samples} samples) "
                f"is out of sync with the current Session timeline ({cur_total} samples); "
                "refreshing frozen buffer automatically.",
                UserWarning,
                stacklevel=3,
            )
            self.freeze_track(
                name,
                mode=cur_fs.mode,
                cache_dir=cur_fs.cache_dir,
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
            raise LookupValidationError(f"Unknown track '{name}'")
        if mode is not None and include_fx is not None:
            norm_mode = validate_freeze_mode(mode)
            expected = "pre_fader" if include_fx else "source_only"
            if norm_mode != expected:
                raise ParameterValidationError(
                    f"Conflicting freeze_track() arguments: mode={mode!r} vs include_fx={include_fx!r}"
                )
        elif include_fx is not None:
            norm_mode = "pre_fader" if include_fx else "source_only"
        else:
            norm_mode = validate_freeze_mode(
                mode if mode is not None else "source_only"
            )
        track = self.tracks[name]
        from vibewhl.assembly._session_multiout import is_live_multiout_track

        if is_live_multiout_track(track):
            raise ParameterValidationError(
                f"Cannot freeze live multi-out track '{name}': freezing collapses "
                "per-stem multi-out bus routing into a single stereo buffer.",
                parameter="track",
                value=name,
                location=f"track:{name}",
                hint="Freeze individual destination buses or disable per-pad/layer multi-out routing first.",
            )

        if norm_mode == "pre_fader":
            unfrozen_deps = find_unfrozen_pre_fader_trigger_deps(self, name)
            if unfrozen_deps:
                deps_s = ", ".join(repr(d) for d in unfrozen_deps)
                raise ParameterValidationError(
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
        norm_mode = validate_freeze_mode(mode)
        target_names = list(self.tracks.keys()) if names is None else list(names)
        for n in target_names:
            if n not in self.tracks:
                raise LookupValidationError(f"Unknown track '{n}'")
        ordered = _order_tracks_for_freeze(
            self,
            [(n, norm_mode) for n in target_names],
            operation="freeze_tracks",
        )
        frozen_by_name = {
            n: self.freeze_track(n, mode=m, cache_dir=cache_dir, force=force)
            for n, m in ordered
        }
        return [frozen_by_name[n] for n in target_names]

    def unfreeze_track(self, name: str) -> Track:
        """Clear frozen audio state on ``name`` and restore live synthesis/FX processing."""
        if name not in self.tracks:
            raise LookupValidationError(f"Unknown track '{name}'")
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
                raise LookupValidationError(f"Unknown track '{n}'")
        return [self.unfreeze_track(n) for n in target_names]

    def _compute_track_freeze_hash(self, track: Track, *, include_fx: bool) -> str:
        """Compute a deterministic SHA-256 content hash for ``track`` via ``track_freeze_fingerprint``."""
        mode: FreezeMode = "pre_fader" if include_fx else "source_only"
        return track_freeze_fingerprint(self, track, mode)

    @staticmethod
    def _invalidate_track_freeze(track: Track) -> None:
        """Clear cached freeze state on ``track`` without mutating its live source/FX."""
        track.freeze_state = None
