"""Session track bounce-in-place and permanent track bounce mixin."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

from vibewhl.assembly._session_freeze import (
    _filter_unbaked_automation_clips,
    find_unfrozen_pre_fader_trigger_deps,
    timeline_signature,
    track_freeze_fingerprint,
)
from vibewhl.assembly._session_models import Track, _snapshot_sends
from vibewhl.core.buffer import AudioBuffer
from vibewhl.core.freeze import FreezeMode, validate_freeze_mode
from vibewhl.core.playlist import AudioClip

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionBounceMixin(_SessionMixinHost):
    """Mixin implementing permanent track bounce and bounce-in-place operations."""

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
            return self._commit_bounced_track_in_place(
                name,
                include_fx=(norm_mode == "pre_fader"),
                audio=rendered,
            )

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

        if include_fx:
            unfrozen_deps = find_unfrozen_pre_fader_trigger_deps(self, track_name)
            if unfrozen_deps:
                deps_s = ", ".join(repr(d) for d in unfrozen_deps)
                raise ValueError(
                    f"Cannot bounce_in_place track '{track_name}' with include_fx=True because its FX/trim "
                    f"chain depends on trigger audio from unfrozen track(s): {deps_s}. "
                    "Freeze the trigger track(s) first or use include_fx=False."
                )

        src = self.tracks[track_name]
        bounced = self._render_track_for_freeze(
            src,
            "pre_fader" if include_fx else "source_only",
            tail_beats=tail,
        )

        clip = AudioClip(
            source=bounced,
            start_beat=0.0,
            fade_in_ms=0.0,
            fade_out_ms=0.0,
            declick=False,
        )

        if target_track is None and not keep_source:
            self._commit_bounced_track_in_place(
                track_name,
                include_fx=include_fx,
                replacement_clip=clip,
            )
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
            self._commit_bounced_track_in_place(
                track_name,
                include_fx=include_fx,
                replacement_clip=clip,
            )
            return clip

        if dest_name in self.tracks:
            self.tracks[dest_name].clips.append(clip)
        else:
            baked_categories: tuple[str, ...] = (
                ("synth", "fx", "trim_db", "gain_db") if include_fx else ("synth",)
            )
            unbaked_auto_clips = _filter_unbaked_automation_clips(
                self, track_name, self._merged_clips(src), baked_categories
            )
            self.add_track(
                dest_name,
                clips=[clip, *[copy.deepcopy(c) for c in unbaked_auto_clips]],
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
                isolate=False,
            )

        if not keep_source:
            src.mute = True

        return clip
