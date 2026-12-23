"""Preview slicing and fast preview rendering for Session."""

from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from vibewhl.core._session_models import (
    Bus,
    ModulationRoute,
    PreviewResult,
    Track,
    _normalize_sends,
)
from vibewhl.core.automation import (
    AutomationLane,
    AutomationPoint,
)
from vibewhl.core.buffer import (
    AudioBuffer,
)
from vibewhl.core.meter import MeterChange, MeterMap
from vibewhl.core.modulation import (
    EnvelopeFollower,
    MacroKnob,
    evaluate_modulator,
)
from vibewhl.core.playlist import (
    AutomationClip,
    Clip,
    PatternClip,
    Playlist,
)
from vibewhl.core.timeline import Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    master_bus,
    measure_true_peak_dbtp,
    resolve_master_look,
)

if TYPE_CHECKING:
    from vibewhl.core.session import Session


class _SessionPreviewMixin:
    """Preview slicing and fast preview rendering for Session."""

    def _resolve_preview_range(
        self,
        *,
        section: str | None,
        bars: tuple[float, float] | None,
        beats: tuple[float, float] | None,
        tl: Timeline,
    ) -> tuple[float, float]:
        """Validate and resolve preview range selectors into ``(start_beat, end_beat)``."""
        provided = sum(x is not None for x in (section, bars, beats))
        if provided > 1:
            raise ValueError(
                "render_preview() accepts at most one of 'section', 'bars', or 'beats'"
            )
        if section is not None:
            sec = self.playlist.sections.get(section)
            start_beat = float(sec.start_beat)
            end_beat = float(sec.end_beat)
        elif bars is not None:
            if len(bars) != 2:
                raise ValueError(
                    f"render_preview() bars must be a (start, end) pair, got {bars!r}"
                )
            b0, b1 = float(bars[0]), float(bars[1])
            if b0 < 0.0:
                raise ValueError(f"render_preview() bars start must be >= 0, got {b0}")
            if b1 <= b0:
                raise ValueError(
                    f"render_preview() bars requires end > start, got ({b0}, {b1})"
                )
            start_beat = float(tl._bars_to_beats(b0))
            end_beat = float(tl._bars_to_beats(b1))
        elif beats is not None:
            if len(beats) != 2:
                raise ValueError(
                    f"render_preview() beats must be a (start, end) pair, got {beats!r}"
                )
            start_beat, end_beat = float(beats[0]), float(beats[1])
            if start_beat < 0.0:
                raise ValueError(
                    f"render_preview() beats start must be >= 0, got {start_beat}"
                )
            if end_beat <= start_beat:
                raise ValueError(
                    f"render_preview() beats requires end > start, got ({start_beat}, {end_beat})"
                )
        else:
            start_beat = 0.0
            end_beat = float(tl._bars_to_beats(self.bars))
            if end_beat <= start_beat:
                raise ValueError(
                    f"Session has non-positive duration ({self.bars} bars)"
                )
        return start_beat, end_beat

    def _rebase_tempo_points(
        self, ws: float, we: float
    ) -> tuple[float, list[tuple[float, float]]]:
        """Rebase ``(self.bpm, self.tempo_points)`` onto ``[ws, we]`` starting at beat 0."""
        if not self.tempo_points:
            return float(self.bpm), []
        pts = sorted((float(b), float(v)) for b, v in self.tempo_points)
        if pts[0][0] > 0.0:
            pts.insert(0, (0.0, float(self.bpm)))

        def _bpm_at(beat: float, *, side: Literal["left", "right"]) -> float:
            if beat <= pts[0][0]:
                if side == "right":
                    last = 0
                    while last + 1 < len(pts) and pts[last + 1][0] <= beat:
                        last += 1
                    return pts[last][1]
                return pts[0][1]
            if beat >= pts[-1][0]:
                return pts[-1][1]
            # Handle exact knot matches (including step tempo changes where b0 == b1).
            exact = [i for i, (b, _) in enumerate(pts) if abs(b - beat) <= 1e-12]
            if exact:
                return pts[exact[-1] if side == "right" else exact[0]][1]
            for i in range(len(pts) - 1):
                b0, v0 = pts[i]
                b1, v1 = pts[i + 1]
                if b0 < beat < b1:
                    frac = (beat - b0) / (b1 - b0)
                    return v0 + frac * (v1 - v0)
            return pts[-1][1]

        bpm_start = _bpm_at(ws, side="right")
        bpm_end = _bpm_at(we, side="left")
        rebased: list[tuple[float, float]] = [(0.0, bpm_start)]
        for b, v in pts:
            if ws < b < we:
                rebased.append((b - ws, v))
        rebased.append((we - ws, bpm_end))
        if all(abs(v - bpm_start) <= 1e-9 for _, v in rebased):
            return bpm_start, []
        return bpm_start, rebased

    def _slice_automation_lane(
        self,
        lane: AutomationLane | None,
        ws: float,
        we: float,
        tl_orig: Timeline,
    ) -> AutomationLane | None:
        if lane is None:
            return None
        sliced = lane.slice(ws, we, tl_orig)
        if tl_orig.tempo_points and sliced.curve == "smooth":
            # Avoid evaluating original-beat smooth source against a rebased tempo map.
            sliced._smooth_source = None
            sliced._smooth_points_snapshot = None
        return sliced

    def _window_modulation_route(
        self,
        route: ModulationRoute,
        *,
        ctx_kind: str | None,
        ctx_owner: str | None,
        tl_orig: Timeline,
        render_start_sample: int,
        req_end_sample: int,
        window_total_samples: int,
        needed_tracks: set[str],
        needed_buses: set[str],
    ) -> ModulationRoute | None:
        """Return a windowed copy of ``route`` if its target is active, else ``None``."""
        if not route.enabled:
            return None
        try:
            owner_kind, owner, _, _ = self._resolve_target(
                route.target,
                default_owner_kind=ctx_kind,
                default_owner=ctx_owner,
            )
        except ValueError:
            return None
        if owner_kind == "track" and owner not in needed_tracks:
            return None
        if owner_kind == "bus" and owner not in needed_buses:
            return None

        new_sample_range: tuple[int, int] | None = None
        if route.sample_range is not None:
            s0 = max(
                0, min(window_total_samples, int(route.sample_range[0]) - render_start_sample)
            )
            s1 = max(
                0, min(window_total_samples, int(route.sample_range[1]) - render_start_sample)
            )
            new_sample_range = (s0, s1)

        src = route.source
        if isinstance(src, EnvelopeFollower):
            trig = route.trigger
            if isinstance(trig, AudioBuffer):
                s0 = max(0, min(trig.num_samples, render_start_sample))
                s1 = max(s0, min(trig.num_samples, req_end_sample))
                trig = AudioBuffer(trig.data[:, s0:s1].copy()).pad_or_trim(
                    window_total_samples
                )
            return replace(route, trigger=trig, sample_range=new_sample_range)

        if isinstance(src, MacroKnob):
            return replace(route, sample_range=new_sample_range)

        if isinstance(src, (int, float, np.integer, np.floating)):
            return replace(route, sample_range=new_sample_range)

        # Preserve exact phase/values across the active window by evaluating on tl_orig
        # and slicing [render_start_sample : req_end_sample]. Resolve mode before replacing
        # an AutomationLane with a numpy array so default "replace" semantics are preserved.
        effective_mode = route.mode
        if effective_mode is None:
            effective_mode = (
                "replace" if isinstance(src, (AutomationLane, MacroKnob)) else "add"
            )
        if isinstance(src, np.ndarray):
            arr = np.asarray(src, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                win_arr = np.zeros(window_total_samples, dtype=np.float32)
            else:
                if arr.size < req_end_sample:
                    arr = np.pad(arr, (0, req_end_sample - arr.size), mode="edge")
                win_arr = arr[render_start_sample:req_end_sample].copy()
            return replace(
                route,
                source=win_arr,
                mode=effective_mode,
                sample_range=new_sample_range,
            )

        ctrl = evaluate_modulator(
            src,
            tl_orig,
            req_end_sample,
            trigger=None,
            target=route.target,
        )
        ctrl_arr = np.asarray(ctrl, dtype=np.float32).reshape(-1)
        if ctrl_arr.size < req_end_sample:
            ctrl_arr = np.pad(ctrl_arr, (0, req_end_sample - ctrl_arr.size))
        win_arr = ctrl_arr[render_start_sample:req_end_sample].copy()
        return replace(
            route,
            source=win_arr,
            mode=effective_mode,
            sample_range=new_sample_range,
        )

    def _build_preview_session(
        self,
        *,
        tl_orig: Timeline,
        render_start_beat: float,
        render_end_beat: float,
        render_start_sample: int,
        req_end_sample: int,
        window_total_samples: int,
        needed_tracks: set[str],
        needed_buses: set[str],
        clear_solo: bool,
    ) -> Session:
        """Build a non-destructive windowed Session for ``[render_start_beat, render_end_beat)``."""
        win_bpm, win_tempo_points = self._rebase_tempo_points(
            render_start_beat, render_end_beat
        )
        win_beats = render_end_beat - render_start_beat
        win_bars = win_beats / float(self.beats_per_bar)

        # Build a temporary Playlist with merged clips for needed_tracks (plus universal
        # AutomationClips from all tracks), propagating Track.follow_chords and skipping
        # clips in muted sections before slicing via Playlist.slice_range().
        temp_pl = Playlist(
            sections=self.playlist.sections,
            chord_lane=self.playlist.chord_lane,
            key_map=self.playlist.key_map,
        )
        for tname, track in self.tracks.items():
            merged = self._merged_clips(track)
            if not merged:
                continue
            selected_clips: list[Clip] = []
            for clip in merged:
                if clip.mute or self.playlist.sections.is_muted_at(
                    float(clip.start_beat)
                ):
                    continue
                if isinstance(clip, AutomationClip):
                    if tname in needed_tracks:
                        selected_clips.append(clip)
                    elif self._legacy_clip_category(tname, clip.target) is None:
                        # Universal AutomationClip hosted on another track may target
                        # an active track/bus.
                        try:
                            okind, owner, _, _ = self._resolve_target(
                                clip.target,
                                default_owner_kind="track",
                                default_owner=tname,
                            )
                        except ValueError:
                            continue
                        if (
                            (okind == "track" and owner in needed_tracks)
                            or (okind == "bus" and owner in needed_buses)
                            or okind == "master"
                        ):
                            selected_clips.append(clip)
                elif tname in needed_tracks:
                    if (
                        isinstance(clip, PatternClip)
                        and track.follow_chords
                        and not clip.follow_chords
                    ):
                        selected_clips.append(replace(clip, follow_chords=True))
                    else:
                        selected_clips.append(clip)
            if selected_clips:
                temp_pl.clips_by_track[tname] = selected_clips

        sliced_pl = temp_pl.slice_range(render_start_beat, render_end_beat, tl_orig)

        win_tracks: dict[str, Track] = {}
        for tname in needed_tracks:
            t = self.tracks[tname]
            sliced_audio: AudioBuffer | None = None
            new_offset = 0
            if t.audio is not None and t.audio.num_samples > 0:
                rel_offset = int(t.offset_samples) - render_start_sample
                if (
                    rel_offset < window_total_samples
                    and rel_offset + t.audio.num_samples > 0
                ):
                    src_start = max(0, -rel_offset)
                    dst_start = max(0, rel_offset)
                    count = min(
                        t.audio.num_samples - src_start,
                        window_total_samples - dst_start,
                    )
                    if count > 0:
                        sliced_audio = AudioBuffer(
                            t.audio.data[:, src_start : src_start + count].copy()
                        )
                        new_offset = dst_start

            t_mods: list[ModulationRoute] = []
            for r in t.modulations:
                wr = self._window_modulation_route(
                    r,
                    ctx_kind="track",
                    ctx_owner=tname,
                    tl_orig=tl_orig,
                    render_start_sample=render_start_sample,
                    req_end_sample=req_end_sample,
                    window_total_samples=window_total_samples,
                    needed_tracks=needed_tracks,
                    needed_buses=needed_buses,
                )
                if wr is not None:
                    t_mods.append(wr)

            # Filter sends to buses present in needed_buses.
            filtered_sends = [
                s
                for s in _normalize_sends(t.sends).values()
                if s.target in needed_buses
            ]

            win_tracks[tname] = Track(
                name=t.name,
                audio=sliced_audio,
                gain_db=t.gain_db,
                pan=t.pan,
                width=t.width,
                phase_invert=t.phase_invert,
                offset_samples=new_offset,
                fx=t.fx,
                bus=t.bus if t.bus in needed_buses else "master",
                sends=filtered_sends,
                volume_automation=self._slice_automation_lane(
                    t.volume_automation, render_start_beat, render_end_beat, tl_orig
                ),
                pan_automation=self._slice_automation_lane(
                    t.pan_automation, render_start_beat, render_end_beat, tl_orig
                ),
                width_automation=self._slice_automation_lane(
                    t.width_automation, render_start_beat, render_end_beat, tl_orig
                ),
                mute=False,
                solo=False if clear_solo else t.solo,
                modulations=t_mods,
                instrument=t.instrument,
                clips=list(sliced_pl.clips_by_track.get(tname, [])),
                follow_chords=False,
                fader_db=t.fader_db,
            )

        win_buses: dict[str, Bus] = {}
        for bname in needed_buses:
            b = self.buses[bname]
            b_mods: list[ModulationRoute] = []
            for r in b.modulations:
                wr = self._window_modulation_route(
                    r,
                    ctx_kind="bus",
                    ctx_owner=bname,
                    tl_orig=tl_orig,
                    render_start_sample=render_start_sample,
                    req_end_sample=req_end_sample,
                    window_total_samples=window_total_samples,
                    needed_tracks=needed_tracks,
                    needed_buses=needed_buses,
                )
                if wr is not None:
                    b_mods.append(wr)

            filtered_b_sends = [
                s
                for s in _normalize_sends(b.sends).values()
                if s.target in needed_buses or s.target == "master"
            ]
            out_bus = (
                b.output_bus
                if b.output_bus in needed_buses or b.output_bus in (None, "master")
                else None
            )
            win_buses[bname] = Bus(
                name=b.name,
                fx=b.fx,
                gain_db=b.gain_db,
                pan=b.pan,
                width=b.width,
                sends=filtered_b_sends,
                volume_automation=self._slice_automation_lane(
                    b.volume_automation, render_start_beat, render_end_beat, tl_orig
                ),
                pan_automation=self._slice_automation_lane(
                    b.pan_automation, render_start_beat, render_end_beat, tl_orig
                ),
                width_automation=self._slice_automation_lane(
                    b.width_automation, render_start_beat, render_end_beat, tl_orig
                ),
                is_aux=b.is_aux,
                mute=False,
                output_bus=out_bus,
                modulations=b_mods,
            )

        win_session_mods: list[ModulationRoute] = []
        for r in self.modulations:
            wr = self._window_modulation_route(
                r,
                ctx_kind=None,
                ctx_owner=None,
                tl_orig=tl_orig,
                render_start_sample=render_start_sample,
                req_end_sample=req_end_sample,
                window_total_samples=window_total_samples,
                needed_tracks=needed_tracks,
                needed_buses=needed_buses,
            )
            if wr is not None:
                win_session_mods.append(wr)

        # Keep any universal AutomationClips from tracks outside needed_tracks by
        # promoting them into session modulations if they were sliced into sliced_pl.
        win_sidechains = [
            s
            for s in self.sidechains
            if (s.target in needed_tracks or s.target in needed_buses)
            and (s.trigger in needed_tracks or s.trigger in needed_buses)
        ]

        # Ensure sliced_pl only lists tracks that exist in win_tracks (universal
        # AutomationClips from excluded tracks are handled below).
        excluded_auto_clips: list[tuple[str, AutomationClip]] = []
        for tname in list(sliced_pl.clips_by_track):
            if tname not in win_tracks:
                for clip in sliced_pl.clips_by_track.pop(tname):
                    if isinstance(clip, AutomationClip):
                        excluded_auto_clips.append((tname, clip))

        win_meter_map: MeterMap | None = None
        if self.meter_map is not None:
            start_bar, _ = self.meter_map.beats_to_bar_beat(render_start_beat)
            active_mc = self.meter_map.meter_at_beat(render_start_beat)
            shifted_changes: list[MeterChange] = [
                MeterChange(
                    bar=0,
                    numerator=active_mc.numerator,
                    denominator=active_mc.denominator,
                    accent_grouping=active_mc.accent_grouping,
                )
            ]
            for mc in self.meter_map.changes:
                if mc.bar > start_bar:
                    shifted_changes.append(
                        MeterChange(
                            bar=mc.bar - start_bar,
                            numerator=mc.numerator,
                            denominator=mc.denominator,
                            accent_grouping=mc.accent_grouping,
                        )
                    )
            win_meter_map = MeterMap(changes=tuple(shifted_changes))

        win_session = type(self)(
            bpm=win_bpm,
            bars=win_bars,
            beats_per_bar=self.beats_per_bar,
            meter_map=win_meter_map,
            title=self.title,
            tempo_points=win_tempo_points,
            tracks=win_tracks,
            buses=win_buses,
            sidechains=win_sidechains,
            master_fx=self.master_fx,
            modulations=win_session_mods,
            post_master_fx=self.post_master_fx,
            playlist=sliced_pl,
        )

        if excluded_auto_clips:
            tl_win = win_session.timeline
            for _, ac in excluded_auto_clips:
                lane = ac.lane.slice(0.0, float(ac.length_beats), tl_win)
                lane.points = [
                    AutomationPoint(beat=p.beat + float(ac.start_beat), value=p.value)
                    for p in lane.points
                ]
                if not lane.points:
                    continue
                _, _, cat, _ = win_session._resolve_target(ac.target.strip())
                clip_mode: Literal["add", "replace"] = (
                    "add" if cat in ("gain_db", "fader_db") else "replace"
                )
                win_session.modulations.append(
                    ModulationRoute(
                        target=ac.target.strip(),
                        source=lane,
                        depth=1.0,
                        mode=clip_mode,
                        sample_range=(
                            tl_win.beats_to_samples(float(ac.start_beat)),
                            tl_win.beats_to_samples(
                                float(ac.start_beat) + float(ac.length_beats)
                            ),
                        ),
                    )
                )

        return win_session

    def render_preview(
        self,
        *,
        section: str | None = None,
        bars: tuple[float, float] | None = None,
        beats: tuple[float, float] | None = None,
        preroll_beats: float = 4.0,
        tracks: Sequence[str] | None = None,
        master: bool = False,
        out_path: str | Path | None = None,
        target_lufs: float = -10.5,
        ceiling_dbtp: float = -1.0,
        master_look: str | None = None,
        post_master_fx: FXChain | None = None,
    ) -> PreviewResult:
        """Render a fast windowed preview with optional pre-roll and track subsetting.

        Accepts at most one range selector (``section``, ``bars=(start, end)``,
        or ``beats=(start, end)``; defaults to the full session). Renders
        ``preroll_beats`` before the window start (clamped to beat 0.0) so reverb
        tails, delays, and sidechain envelopes are warmed up, then trims the
        pre-roll samples from the returned audio.

        When ``tracks`` is provided, only those tracks and any transitive
        sidechain/envelope trigger tracks they depend on are rendered; unselected
        trigger tracks are never mixed into the output.

        Skips ``master_bus()`` by default (``master=False``) and writes nothing
        to disk by default (``out_path=None``). When ``out_path`` is set, writes
        only that single WAV file atomically without touching ``stems/``,
        ``bus_stems/``, or ``mix.wav``.
        """
        preroll = float(preroll_beats)
        if preroll < 0.0:
            raise ValueError(
                f"render_preview() preroll_beats must be >= 0, got {preroll}"
            )
        resolved_look = resolve_master_look(master_look) if master else None
        tl_orig = self.timeline
        self._bus_order(tl_orig)

        req_start_beat, req_end_beat = self._resolve_preview_range(
            section=section, bars=bars, beats=beats, tl=tl_orig
        )
        audible_tracks, needed_tracks, audible_buses, needed_buses = (
            self._resolve_preview_routing(tracks, tl_orig)
        )

        render_start_beat = max(0.0, req_start_beat - preroll)
        actual_preroll_beats = req_start_beat - render_start_beat
        render_start_sample = tl_orig.beats_to_samples(render_start_beat)
        req_start_sample = tl_orig.beats_to_samples(req_start_beat)
        req_end_sample = tl_orig.beats_to_samples(req_end_beat)
        preroll_samples = max(0, req_start_sample - render_start_sample)
        target_samples = max(0, req_end_sample - req_start_sample)
        window_total_samples = preroll_samples + target_samples

        if target_samples == 0 or not audible_tracks:
            preview_audio = AudioBuffer.silence(target_samples)
        else:
            win_session = self._build_preview_session(
                tl_orig=tl_orig,
                render_start_beat=render_start_beat,
                render_end_beat=req_end_beat,
                render_start_sample=render_start_sample,
                req_end_sample=req_end_sample,
                window_total_samples=window_total_samples,
                needed_tracks=needed_tracks,
                needed_buses=needed_buses,
                clear_solo=tracks is not None,
            )
            tl_win = win_session.timeline
            win_bus_order = win_session._bus_order(tl_win)
            mix_raw, _, _ = win_session._render_mix_graph(
                tl_win,
                window_total_samples,
                bus_order=win_bus_order,
                audible_tracks=audible_tracks,
                needed_tracks=needed_tracks,
                audible_buses=audible_buses,
                needed_buses=needed_buses,
            )
            trimmed = AudioBuffer(
                mix_raw.data[
                    :, preroll_samples : preroll_samples + target_samples
                ].copy()
            ).pad_or_trim(target_samples)

            if master:
                preview_audio = master_bus(
                    trimmed,
                    target_lufs=target_lufs,
                    ceiling_dbtp=ceiling_dbtp,
                    look=resolved_look,
                )
                effective_post = (
                    post_master_fx
                    if post_master_fx is not None
                    else self.post_master_fx
                )
                if effective_post is not None:
                    post_bpm, post_tp = self._rebase_tempo_points(
                        req_start_beat, req_end_beat
                    )
                    tl_post = Timeline(
                        bpm=post_bpm,
                        beats_per_bar=self.beats_per_bar,
                        tempo_points=post_tp,
                    )
                    preview_audio = effective_post.process(
                        preview_audio, timeline=tl_post
                    ).pad_or_trim(target_samples)
                    post_peak = measure_true_peak_dbtp(preview_audio)
                    if post_peak > ceiling_dbtp:
                        attenuation = 10.0 ** ((ceiling_dbtp - post_peak) / 20.0)
                        preview_audio = AudioBuffer(
                            (preview_audio.data * attenuation).astype(np.float32)
                        )
            else:
                preview_audio = trimmed

        final_out_path: Path | None = None
        if out_path is not None:
            target_path = Path(out_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_fd, tmp_name = tempfile.mkstemp(
                prefix=f".{target_path.stem}-",
                suffix=target_path.suffix or ".wav",
                dir=str(target_path.parent),
            )
            os.close(tmp_fd)
            tmp_path = Path(tmp_name)
            try:
                preview_audio.save_wav(tmp_path)
                if target_path.exists():
                    tmp_path.chmod(stat.S_IMODE(target_path.stat().st_mode))
                os.replace(tmp_path, target_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            final_out_path = target_path

        ordered_tracks = [n for n in self.tracks if n in audible_tracks]
        return PreviewResult(
            audio=preview_audio,
            out_path=final_out_path,
            start_beat=req_start_beat,
            end_beat=req_end_beat,
            preroll_beats=actual_preroll_beats,
            tracks=ordered_tracks,
            mastered=bool(master),
        )

