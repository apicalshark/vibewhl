"""Session mixin: _SessionFreezeMixin."""

import copy
import math
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._session_models import (
    Track,
    _snapshot_sends,
)
from vibewhl.core.automation import (
    apply_gain_db_curve,
)
from vibewhl.core.buffer import (
    SAMPLE_RATE,
    AudioBuffer,
)
from vibewhl.core.freeze import (
    FREEZE_CACHE_VERSION,
    FreezeMode,
    TrackFreezeState,
    _hash_audio_buffer,
    _hash_json,
    _serialize_value,
    load_cached_freeze,
    save_cached_freeze,
    serialize_clip,
    serialize_instrument_state,
    serialize_midi_fx,
    validate_freeze_mode,
)
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    PatternClip,
)
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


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
    relevant_mods: list[dict[str, Any]] = []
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
        if okind == "track" and owner == track.name and cat in relevant_categories:
            relevant_mods.append(
                {
                    "target": route.target,
                    "category": cat,
                    "extra": _serialize_value(extra),
                    "source": _serialize_value(route.source),
                    "depth": _serialize_value(route.depth),
                    "base": _serialize_value(route.base),
                    "mode": route.mode,
                    "min_value": _serialize_value(route.min_value),
                    "max_value": _serialize_value(route.max_value),
                    "trigger": _serialize_value(route.trigger),
                    "trigger_tap": route.trigger_tap,
                }
            )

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
        "instrument": serialize_instrument_state(
            track.instrument, details=inst_details
        ),
        "follow_chords": bool(track.follow_chords),
        "chord_lane": chord_lane,
        "muted_sections": muted_sections,
        "midi_fx": serialize_midi_fx(track.midi_fx),
        "clips": source_clips,
        "modulations": relevant_mods,
    }
    if mode == "pre_fader":
        fx_payload = (
            {
                "stages": session._fx_stage_names(track.fx),
                "details": _serialize_value(session._fx_stage_details(track.fx)),
            }
            if track.fx is not None
            else None
        )
        payload.update(
            {
                "trim_db": _serialize_value(track.trim_db),
                "phase_invert": bool(track.phase_invert),
                "fx": fx_payload,
                "automation_clips": relevant_auto_clips,
            }
        )
    return _hash_json(payload)


def find_unfrozen_pre_fader_trigger_deps(
    session: Any,
    track_name: str,
) -> list[str]:
    """Return unfrozen upstream track names referenced by ``track_name``'s pre-fader FX/trim modulations."""
    unfrozen: list[str] = []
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
                and not session.tracks[trig_track_name].is_frozen
                and trig_track_name not in seen
            ):
                seen.add(trig_track_name)
                unfrozen.append(trig_track_name)
    return unfrozen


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
            tl_changed = fs.num_samples != cur_total or (
                fs.timeline_signature is not None
                and fs.timeline_signature != cur_tl_sig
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
            norm_mode = validate_freeze_mode(
                mode if mode is not None else "source_only"
            )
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
            track.clips = list(remaining_clips)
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

        target_name = (
            str(new_name).strip() if new_name is not None else f"{name}_bounced"
        )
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

    @classmethod
    def _fingerprint_value(cls, value: Any, *, _depth: int = 0) -> Any:
        """Delegate to the single canonical deterministic serializer in ``vibewhl.core.freeze``."""
        return _serialize_value(value, _depth=_depth)

    def _compute_track_freeze_hash(self, track: Track, *, include_fx: bool) -> str:
        """Compute a deterministic SHA-256 content hash for ``track`` via ``track_freeze_fingerprint``."""
        mode: FreezeMode = "pre_fader" if include_fx else "source_only"
        return track_freeze_fingerprint(self, track, mode)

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
