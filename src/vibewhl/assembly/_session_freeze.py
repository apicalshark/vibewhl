"""Session mixin: _SessionFreezeMixin."""

import copy
import hashlib
import json
import math
import warnings
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from vibewhl.assembly._session_models import (
    Track,
    _snapshot_sends,
)
from vibewhl.core.automation import (
    apply_gain_db_curve,
)
from vibewhl.core.buffer import (
    AudioBuffer,
)
from vibewhl.core.freeze import (
    FreezeMode,
    TrackFreezeState,
    find_unfrozen_pre_fader_trigger_deps,
    load_cached_freeze,
    prune_track_modulations,
    save_cached_freeze,
    timeline_signature,
    track_freeze_fingerprint,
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
        cur_tl_sig = timeline_signature(cast(Any, self))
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
            unfrozen_deps = find_unfrozen_pre_fader_trigger_deps(cast(Any, self), name)
            if unfrozen_deps:
                deps_s = ", ".join(repr(d) for d in unfrozen_deps)
                raise ValueError(
                    f"Cannot freeze track '{name}' in 'pre_fader' mode because its FX/trim "
                    f"chain depends on trigger audio from unfrozen track(s): {deps_s}. "
                    "Freeze the trigger track(s) first or use mode='source_only'."
                )

        total = self.total_samples
        tl_sig = timeline_signature(cast(Any, self))
        fingerprint = track_freeze_fingerprint(cast(Any, self), track, norm_mode)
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
            unfrozen_deps = find_unfrozen_pre_fader_trigger_deps(cast(Any, self), name)
            if unfrozen_deps:
                deps_s = ", ".join(repr(d) for d in unfrozen_deps)
                raise ValueError(
                    f"Cannot bounce track '{name}' in 'pre_fader' mode because its FX/trim "
                    f"chain depends on trigger audio from unfrozen track(s): {deps_s}. "
                    "Freeze the trigger track(s) first or use mode='source_only'."
                )

        total = self.total_samples
        tl_sig = timeline_signature(cast(Any, self))
        fs = track.freeze_state
        if (
            fs is not None
            and fs.mode == norm_mode
            and fs.num_samples == total
            and (fs.timeline_signature is None or fs.timeline_signature == tl_sig)
            and (
                fs.fingerprint is None
                or fs.fingerprint
                == track_freeze_fingerprint(cast(Any, self), track, norm_mode)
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
                    cast(Any, self), name, ("synth", "fx", "trim_db", "gain_db")
                )
            else:
                prune_track_modulations(cast(Any, self), name, ("synth",))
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
        """Convert an arbitrary Python/DSP object into a deterministic JSON-serializable fingerprint."""
        if _depth > 6:
            return type(value).__qualname__
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, (float, np.floating)):
            fval = float(value)
            return repr(fval) if not math.isfinite(fval) else fval
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, AudioBuffer):
            digest = hashlib.sha256(value.data.tobytes()).hexdigest()
            return {"__audio_buffer__": [list(value.data.shape), digest]}
        if isinstance(value, np.ndarray):
            digest = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            return {"__ndarray__": [list(value.shape), str(value.dtype), digest]}
        if isinstance(value, Mapping):
            return {
                str(k): cls._fingerprint_value(v, _depth=_depth + 1)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        if isinstance(value, (list, tuple)):
            return [cls._fingerprint_value(v, _depth=_depth + 1) for v in value]
        if isinstance(value, (set, frozenset)):
            items = [cls._fingerprint_value(v, _depth=_depth + 1) for v in value]
            return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
        if isinstance(value, Enum):
            return f"{type(value).__qualname__}.{value.name}"
        if callable(value) and not hasattr(value, "__dict__"):
            return f"{type(value).__qualname__}:{getattr(value, '__qualname__', repr(value))}"
        obj_dict = getattr(value, "__dict__", None)
        if isinstance(obj_dict, Mapping):
            _ignored_counter_names = {
                "calls",
                "count",
                "render_count",
                "call_count",
                "render_calls",
                "invocations",
            }
            fields: dict[str, Any] = {}
            for k in sorted(obj_dict):
                ks = str(k)
                if ks.startswith("_"):
                    continue
                if ks in _ignored_counter_names or ks.endswith(
                    ("_count", "_calls", "_invocations")
                ):
                    continue
                v = obj_dict[k]
                if callable(v) and not hasattr(v, "__dict__"):
                    continue
                fields[ks] = cls._fingerprint_value(v, _depth=_depth + 1)
            return {
                "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
                "fields": fields,
            }
        return f"{type(value).__qualname__}:{value!r}"

    def _compute_track_freeze_hash(self, track: Track, *, include_fx: bool) -> str:
        """Compute a deterministic SHA-256 content hash for ``track``."""
        tl = self.timeline
        clips_payload: list[dict[str, Any]] = []
        uses_chords = bool(track.follow_chords)
        for clip in self._merged_clips(track):
            sec_muted = self.playlist.sections.is_muted_at(float(clip.start_beat))
            if isinstance(clip, PatternClip):
                if clip.follow_chords:
                    uses_chords = True
                pat = clip.pattern
                clips_payload.append(
                    {
                        "type": "PatternClip",
                        "start_beat": float(clip.start_beat),
                        "length_beats": (
                            None
                            if clip.length_beats is None
                            else float(clip.length_beats)
                        ),
                        "offset_beats": float(clip.offset_beats),
                        "transpose": int(clip.transpose),
                        "gain_db": float(clip.gain_db),
                        "mute": bool(clip.mute),
                        "section_muted": bool(sec_muted),
                        "follow_chords": bool(clip.follow_chords),
                        "seed": clip.seed,
                        "groove": self._fingerprint_value(clip.groove),
                        "groove_amount": float(clip.groove_amount),
                        "groove_quantize": float(clip.groove_quantize),
                        "midi_fx": self._fingerprint_value(clip.midi_fx),
                        "pattern": {
                            "name": pat.name,
                            "length_beats": (
                                None
                                if pat.length_beats is None
                                else float(pat.length_beats)
                            ),
                            "notes": [self._fingerprint_value(n) for n in pat.notes],
                            "cc_events": [
                                self._fingerprint_value(c) for c in pat.cc_events
                            ],
                            "pitch_bends": [
                                self._fingerprint_value(b) for b in pat.pitch_bends
                            ],
                        },
                    }
                )
            elif isinstance(clip, AudioClip):
                clips_payload.append(
                    {
                        "type": "AudioClip",
                        "start_beat": float(clip.start_beat),
                        "trim_start_sec": float(clip.trim_start_sec),
                        "trim_end_sec": (
                            None
                            if clip.trim_end_sec is None
                            else float(clip.trim_end_sec)
                        ),
                        "gain_db": float(clip.gain_db),
                        "pan": float(clip.pan),
                        "fade_in_ms": float(clip.fade_in_ms),
                        "fade_out_ms": float(clip.fade_out_ms),
                        "declick": bool(clip.declick),
                        "stretch_rate": float(clip.stretch_rate),
                        "reverse": bool(clip.reverse),
                        "warp_markers": (
                            None
                            if clip.warp_markers is None
                            else [[float(a), float(b)] for a, b in clip.warp_markers]
                        ),
                        "mute": bool(clip.mute),
                        "section_muted": bool(sec_muted),
                        "length_beats": (
                            None
                            if clip.length_beats is None
                            else float(clip.length_beats)
                        ),
                        "source": self._fingerprint_value(clip.source),
                    }
                )

        chord_lane_payload: list[dict[str, Any]] = []
        if uses_chords:
            for blk in self.playlist.chord_lane.blocks:
                chord_lane_payload.append(
                    {
                        "start_beat": float(blk.start_beat),
                        "duration_beats": float(blk.duration_beats),
                        "chord": (
                            blk.chord.symbol
                            if hasattr(blk.chord, "symbol")
                            else str(blk.chord)
                        ),
                    }
                )

        midi_fx_payload: list[dict[str, Any]] = []
        if track.midi_fx is not None:
            for st in getattr(track.midi_fx, "_stages", ()):
                midi_fx_payload.append(
                    {
                        "name": getattr(st, "name", type(st).__name__),
                        "enabled": bool(getattr(st, "enabled", True)),
                        "params": self._fingerprint_value(getattr(st, "params", {})),
                    }
                )

        tuning_obj = self.tuning if self.tuning is not None else self.tuning_system
        payload: dict[str, Any] = {
            "version": 1,
            "include_fx": bool(include_fx),
            "timeline": {
                "bpm": float(self.bpm),
                "bars": float(self.bars),
                "beats_per_bar": int(self.beats_per_bar),
                "tempo_points": [[float(b), float(v)] for b, v in self.tempo_points],
                "meter_map": (
                    [
                        [
                            int(mc.bar),
                            int(mc.numerator),
                            int(mc.denominator),
                            list(mc.accent_grouping)
                            if mc.accent_grouping is not None
                            else None,
                        ]
                        for mc in tl.meter_map.changes
                    ]
                    if tl.meter_map is not None
                    else None
                ),
            },
            "offset_samples": int(track.offset_samples),
            "audio": (
                None if track.audio is None else self._fingerprint_value(track.audio)
            ),
            "clips": clips_payload,
            "follow_chords": bool(track.follow_chords),
            "chord_lane": chord_lane_payload,
            "tuning": {
                "inspect": self._tuning_for_inspect(tuning_obj),
                "fingerprint": (
                    None if tuning_obj is None else self._fingerprint_value(tuning_obj)
                ),
            },
            "instrument": (
                None
                if track.instrument is None
                else self._fingerprint_value(track.instrument)
            ),
            "midi_fx": midi_fx_payload,
        }
        if include_fx:
            payload["trim_db"] = float(track.trim_db)
            payload["phase_invert"] = bool(track.phase_invert)
            payload["fx"] = self._fx_stage_details(track.fx)

        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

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
