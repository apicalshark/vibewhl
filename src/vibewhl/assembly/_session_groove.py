"""Session Groove Pool and Groove Track management mixin & helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vibewhl.core.errors import (
    LookupValidationError,
    ParameterValidationError,
    TypeValidationError,
    validate_finite_float,
)
from vibewhl.core.playlist import AudioClip, PatternClip
from vibewhl.core.validation import ValidationIssue
from vibewhl.theory.events import NoteEvent
from vibewhl.theory.groove import (
    GROOVE_PRESETS,
    GrooveTemplate,
    apply_groove,
    extract_groove,
)

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


def cascade_groove_track_edit(
    session: Any, old_name: str, new_name: str | None
) -> None:
    """Update ``session.groove_track`` when a track is removed or renamed."""
    if getattr(session, "groove_track", None) == old_name:
        session.groove_track = new_name


def validate_session_grooves(
    session: Any, report: Any | None = None
) -> list[ValidationIssue]:
    """Validate Session Groove Pool, Groove Track, and track/clip groove references."""
    issues: list[ValidationIssue] = []
    grooves: dict[str, GrooveTemplate] = getattr(session, "grooves", {}) or {}
    for gname, gval in grooves.items():
        if not isinstance(gname, str) or not gname.strip():
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_groove_name",
                    location="session.grooves",
                    message=f"Groove Pool key must be a non-empty string, got {gname!r}.",
                )
            )
        if not isinstance(gval, GrooveTemplate):
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="invalid_groove_template",
                    location=f"session.grooves.{gname}",
                    message=f"Groove Pool entry {gname!r} must be a GrooveTemplate, got {type(gval).__name__}.",
                )
            )

    gt = getattr(session, "groove_track", None)
    if gt is not None and gt not in session.tracks:
        issues.append(
            ValidationIssue(
                severity="error",
                code="unknown_groove_track",
                location="session.groove_track",
                message=f"Session.groove_track {gt!r} does not reference an existing track.",
                hint="Set groove_track to an existing track name or None.",
            )
        )

    for tname, track in session.tracks.items():
        tg = getattr(track, "groove", None)
        if isinstance(tg, str) and tg not in grooves and tg not in GROOVE_PRESETS:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="unknown_track_groove",
                    location=f"track:{tname}.groove",
                    message=f"Track '{tname}' references unknown groove {tg!r}.",
                    hint="Register the groove via Session.add_groove() or use a built-in GROOVE_PRESETS name.",
                )
            )
        if bool(getattr(track, "groove_sync", False)):
            if gt is None:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="groove_sync_without_groove_track",
                        location=f"track:{tname}.groove_sync",
                        message=f"Track '{tname}' has groove_sync=True but Session.groove_track is None.",
                        hint="Call session.set_groove_track('<source_track>') to activate groove syncing.",
                    )
                )
            elif gt == tname:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="groove_sync_self",
                        location=f"track:{tname}.groove_sync",
                        message=f"Track '{tname}' is itself the Session.groove_track; groove_sync has no effect.",
                    )
                )
        for clip in session._merged_clips(track):
            cg = getattr(clip, "groove", None)
            if isinstance(cg, str) and cg not in grooves and cg not in GROOVE_PRESETS:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="unknown_clip_groove",
                        location=f"track:{tname}.clips",
                        message=f"Clip on track '{tname}' references unknown groove {cg!r}.",
                        hint="Register the groove via Session.add_groove() or use a built-in GROOVE_PRESETS name.",
                    )
                )
    if report is not None:
        report.issues.extend(issues)
    return issues


def assemble_track_audio_clips(
    session: Any,
    track: Any,
    audio_clips: Sequence[AudioClip],
    tl: Any,
    total: int,
    total_beats_eff: float,
    sections: Any,
) -> Any:
    """Assemble a track's AudioClips with Session Groove Pool and Groove Track applied."""
    from vibewhl.core.playlist import assemble_audio_clips

    track_groove = (
        session.resolve_track_groove(track)
        if hasattr(session, "resolve_track_groove")
        else None
    )
    return assemble_audio_clips(
        audio_clips,
        tl,
        total,
        overlap_mode=track.overlap_mode,
        section_muted=lambda c: (
            not sections.has_unmuted_overlap(
                float(c.start_beat),
                min(float(c.end_beat_for(tl)), total_beats_eff),
            )
        ),
        groove_pool=getattr(session, "grooves", None),
        default_groove=track_groove,
        default_groove_timing=float(getattr(track, "groove_timing_amount", 1.0)),
        default_groove_velocity=float(getattr(track, "groove_velocity_amount", 0.0)),
    )


class _SessionGrooveMixin(_SessionMixinHost):
    """Groove Pool registry and Groove Track extraction/syncing on ``Session``."""

    def add_groove(
        self,
        name: str,
        groove: GrooveTemplate | str,
        *,
        overwrite: bool = True,
    ) -> GrooveTemplate:
        """Register a named :class:`GrooveTemplate` in the Session Groove Pool."""
        if not isinstance(name, str):
            raise TypeValidationError(
                f"Groove name must be a string, got {type(name).__name__}",
                parameter="name",
                expected_type="str",
                actual_type=type(name).__name__,
            )
        key = name.strip()
        if not key:
            raise ParameterValidationError(
                "Groove name must be a non-empty string",
                parameter="name",
                value=name,
            )
        if not overwrite and key in self.grooves:
            raise ParameterValidationError(
                f"Groove '{key}' already exists in Session Groove Pool",
                parameter="name",
                value=key,
            )
        if isinstance(groove, str):
            if groove in self.grooves:
                tpl = self.grooves[groove]
            elif groove in GROOVE_PRESETS:
                tpl = GROOVE_PRESETS[groove]
            else:
                raise LookupValidationError(
                    f"Unknown groove preset {groove!r}. Available presets: {sorted(GROOVE_PRESETS)}"
                )
        elif isinstance(groove, GrooveTemplate):
            tpl = groove
        else:
            raise TypeValidationError(
                f"groove must be a GrooveTemplate or preset name (str), got {type(groove).__name__}",
                parameter="groove",
                expected_type="GrooveTemplate | str",
                actual_type=type(groove).__name__,
            )
        self.grooves[key] = tpl
        return tpl

    def remove_groove(self, name: str) -> GrooveTemplate:
        """Remove and return a named groove from the Session Groove Pool, clearing dangling references."""
        if not isinstance(name, str):
            raise TypeValidationError(
                f"Groove name must be a string, got {type(name).__name__}",
                parameter="name",
                expected_type="str",
                actual_type=type(name).__name__,
            )
        if name not in self.grooves:
            raise LookupValidationError(
                f"Unknown groove '{name}' in Session Groove Pool"
            )
        removed = self.grooves.pop(name)
        for track in self.tracks.values():
            if isinstance(getattr(track, "groove", None), str) and track.groove == name:
                track.groove = None
            for clip in self._merged_clips(track):
                if (
                    isinstance(clip, (PatternClip, AudioClip))
                    and isinstance(clip.groove, str)
                    and clip.groove == name
                ):
                    clip.groove = None
        return removed

    def get_groove(self, name: str) -> GrooveTemplate:
        """Look up a groove by name in the Session Groove Pool, falling back to ``GROOVE_PRESETS``."""
        if not isinstance(name, str):
            raise TypeValidationError(
                f"Groove name must be a string, got {type(name).__name__}",
                parameter="name",
                expected_type="str",
                actual_type=type(name).__name__,
            )
        if name in self.grooves:
            return self.grooves[name]
        if name in GROOVE_PRESETS:
            return GROOVE_PRESETS[name]
        raise LookupValidationError(
            f"Unknown groove {name!r}; not in Session Groove Pool or built-in presets"
        )

    def list_grooves(self) -> list[str]:
        """Return sorted names of all grooves registered in the Session Groove Pool."""
        return sorted(self.grooves.keys())

    def set_groove_track(self, track_name: str | None) -> Any:
        """Designate a source track as the Session's Groove Track (or ``None`` to clear)."""
        if track_name is None:
            self.groove_track = None
            return self
        if not isinstance(track_name, str):
            raise TypeValidationError(
                f"track_name must be a string or None, got {type(track_name).__name__}",
                parameter="track_name",
                expected_type="str | None",
                actual_type=type(track_name).__name__,
            )
        if track_name not in self.tracks:
            raise LookupValidationError(f"Unknown track '{track_name}'")
        self.groove_track = track_name
        return self

    def extract_groove_from_track(
        self,
        track_name: str,
        *,
        name: str | None = None,
        grid_beats: float = 0.25,
        add_to_pool: bool = False,
    ) -> GrooveTemplate:
        """Extract a :class:`GrooveTemplate` from a track's MIDI clips or audio content."""
        if not isinstance(track_name, str):
            raise TypeValidationError(
                f"track_name must be a string, got {type(track_name).__name__}",
                parameter="track_name",
                expected_type="str",
                actual_type=type(track_name).__name__,
            )
        if track_name not in self.tracks:
            raise LookupValidationError(f"Unknown track '{track_name}'")
        gb = validate_finite_float("grid_beats", grid_beats, min_value=1e-4)
        gname = name or f"track:{track_name}"

        render_cache: dict[tuple[str, float, str], GrooveTemplate] | None = getattr(
            self, "_render_groove_cache", None
        )
        render_lock: Any = getattr(self, "_render_groove_cache_lock", None)
        cache_key = (track_name, float(gb), gname)
        if render_cache is not None and not add_to_pool:
            if render_lock is not None:
                with render_lock:
                    cached = render_cache.get(cache_key)
            else:
                cached = render_cache.get(cache_key)
            if cached is not None:
                return cached

        track = self.tracks[track_name]
        tl = self.timeline
        merged = self._merged_clips(track)

        # 1. If the track has an explicit groove assigned, prefer it when no raw clips exist,
        #    otherwise extract directly from MIDI clips first, then audio clips / track.audio.
        midi_notes: list[NoteEvent] = []
        for clip in merged:
            if isinstance(clip, PatternClip) and not clip.mute:
                from vibewhl.core.playlist import expand_pattern_clip

                n, _, _ = expand_pattern_clip(
                    clip,
                    track_name=track.name,
                    meter_map=tl.meter_map,
                    groove_pool=self.grooves,
                )
                midi_notes.extend(n)

        if midi_notes:
            tpl = extract_groove(
                midi_notes,
                name=gname,
                grid_beats=gb,
                beats_per_bar=int(self.beats_per_bar),
            )
        else:
            audio_clips = [c for c in merged if isinstance(c, AudioClip) and not c.mute]
            if audio_clips:
                from vibewhl.core.playlist import assemble_audio_clips
                from vibewhl.core.transcription import extract_groove_from_audio

                buf = assemble_audio_clips(
                    audio_clips,
                    tl,
                    self.total_samples,
                    overlap_mode=track.overlap_mode,
                    groove_pool=self.grooves,
                )
                tpl = extract_groove_from_audio(
                    buf,
                    name=gname,
                    timeline=tl,
                    grid_beats=gb,
                    beats_per_bar=int(self.beats_per_bar),
                )
            elif track.audio is not None:
                from vibewhl.core.transcription import extract_groove_from_audio

                tpl = extract_groove_from_audio(
                    track.audio,
                    name=gname,
                    timeline=tl,
                    grid_beats=gb,
                    beats_per_bar=int(self.beats_per_bar),
                )
            elif track.groove is not None:
                tpl = (
                    self.get_groove(track.groove)
                    if isinstance(track.groove, str)
                    else track.groove
                )
            else:
                tpl = extract_groove(
                    [],
                    name=gname,
                    grid_beats=gb,
                    beats_per_bar=int(self.beats_per_bar),
                )

        if render_cache is not None:
            if render_lock is not None:
                with render_lock:
                    render_cache[cache_key] = tpl
            else:
                render_cache[cache_key] = tpl
        if add_to_pool:
            self.add_groove(gname, tpl)
        return tpl

    def resolve_track_groove(self, track: Any) -> GrooveTemplate | None:
        """Resolve the effective :class:`GrooveTemplate` for ``track`` (explicit or via Groove Track)."""
        tg = getattr(track, "groove", None)
        if tg is not None:
            return self.get_groove(tg) if isinstance(tg, str) else tg
        if (
            bool(getattr(track, "groove_sync", False))
            and self.groove_track is not None
            and self.groove_track != track.name
            and self.groove_track in self.tracks
        ):
            src_track = self.tracks[self.groove_track]
            if src_track.groove is not None:
                return (
                    self.get_groove(src_track.groove)
                    if isinstance(src_track.groove, str)
                    else src_track.groove
                )
            return self.extract_groove_from_track(self.groove_track)
        return None

    def _apply_track_groove_to_notes(
        self,
        track: Any,
        notes: Sequence[NoteEvent],
        tl: Any,
    ) -> list[NoteEvent]:
        """Apply a track's resolved Groove Pool / Groove Track feel to ``notes``."""
        if not notes:
            return list(notes)
        tpl = self.resolve_track_groove(track)
        if tpl is None:
            return list(notes)
        t_amt = float(getattr(track, "groove_timing_amount", 1.0))
        v_amt = float(getattr(track, "groove_velocity_amount", 1.0))
        out = apply_groove(
            notes,
            tpl,
            beats_per_bar=int(self.beats_per_bar),
            meter_map=getattr(tl, "meter_map", None),
            timing_amount=t_amt,
            velocity_amount=v_amt,
            random_amount=0.0,
        )
        out.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
        return out


def serialize_groove_template(groove: Any) -> dict[str, Any]:
    """Serialize a ``GrooveTemplate`` to a JSON-safe dict for sidecar persistence."""
    if isinstance(groove, GrooveTemplate):
        return groove.to_dict()
    raise TypeValidationError(
        f"Expected GrooveTemplate for serialization, got {type(groove).__name__}.",
        expected_type="GrooveTemplate",
        actual_type=type(groove).__name__,
    )


def deserialize_groove_template(raw: Any, label: str = "groove") -> GrooveTemplate:
    """Deserialize a ``GrooveTemplate`` from a sidecar dict."""
    from collections.abc import Mapping

    if not isinstance(raw, Mapping):
        raise TypeValidationError(
            f"Sidecar {label} must be an object.",
            expected_type="Mapping",
            actual_type=type(raw).__name__,
        )
    data = dict(raw)
    if "name" not in data:
        data["name"] = "custom"
    return GrooveTemplate.from_dict(data)


def serialize_grooves_view(session: Any) -> dict[str, Any]:
    """Serialize the session Groove Pool for ``Session.inspect()``."""
    from collections.abc import Mapping

    pool = getattr(session, "grooves", None)
    if not isinstance(pool, Mapping) or not pool:
        return {}
    return {
        str(name): {
            "name": str(g.name),
            "grid_beats": float(g.grid_beats),
            "steps": (
                len(g.timing_offsets_beats)
                if g.timing_offsets_beats is not None
                else int(getattr(g, "steps_per_cycle", 16))
            ),
            "swing_8th": float(getattr(g, "swing_8th", 0.0)),
            "swing_16th": float(getattr(g, "swing_16th", 0.0)),
        }
        for name, g in pool.items()
    }
