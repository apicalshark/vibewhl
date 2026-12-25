"""Session mixin: _SessionPreviewMixin."""

import os
import stat
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from vibewhl.assembly._session_freeze import track_freeze_fingerprint
from vibewhl.assembly._session_models import (
    _DEFAULT_MASTER_BUS,
    Bus,
    ModulationRoute,
    PreviewResult,
    RenderProgressEvent,
    Track,
    VCAGroup,
    _normalize_sends,
)
from vibewhl.core.buffer import (
    AudioBuffer,
)
from vibewhl.core.freeze import (
    TrackFreezeState,
    slice_frozen_buffer,
)
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    Clip,
    PatternClip,
    Playlist,
)
from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    DeliveryPreset,
    MasterLook,
    MasterPipeline,
    master_bus,
    resolve_delivery_preset,
    resolve_master_look,
)
from vibewhl.theory.meter import MeterChange, MeterMap

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionPreviewMixin(_SessionMixinHost):
    """Internal Session mixin."""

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
        post_master_fx: FXChain | None = None,
    ) -> Any:
        """Build a non-destructive windowed Session for ``[render_start_beat, render_end_beat)``."""
        win_bpm, win_tempo_points = self._rebase_tempo_points(
            render_start_beat, render_end_beat
        )
        win_beats = render_end_beat - render_start_beat
        win_bars = win_beats / float(self.beats_per_bar)

        pre_eval_mod_curves, dynamic_mod_names = self._pre_evaluate_static_modulators(
            tl_orig=tl_orig,
            render_start_sample=render_start_sample,
            req_end_sample=req_end_sample,
            needed_tracks=needed_tracks,
            needed_buses=needed_buses,
            post_master_fx=post_master_fx,
        )

        # windowed session apply consistent interval-level muting regardless of preroll.
        temp_pl = Playlist(
            sections=self.playlist.sections,
            chord_lane=self.playlist.chord_lane,
            key_map=self.playlist.key_map,
        )
        for tname, track in self.tracks.items():
            merged = list(self._merged_clips(track))
            if tname in needed_tracks and not track.is_frozen:
                lane = self.playlist.take_lane_for(tname)
                if lane is not None:
                    merged.extend(lane.resolve_clips(timeline=tl_orig))
            if not merged:
                continue
            selected_clips: list[Clip] = []
            for clip in merged:
                if clip.mute:
                    continue
                clip_start = float(clip.start_beat)
                clip_end = (
                    float(clip.end_beat_for(tl_orig))
                    if isinstance(clip, AudioClip)
                    else float(clip.end_beat)
                )
                if not self.playlist.sections.has_unmuted_overlap(clip_start, clip_end):
                    continue
                if isinstance(clip, AutomationClip):
                    if tname in needed_tracks:
                        selected_clips.append(clip)
                    elif self._legacy_clip_category(tname, clip.target) is None:
                        # Universal AutomationClip hosted on another track may target
                        # an active track/bus/master/post_master/modulator.
                        try:
                            okind, owner, _, _ = self._resolve_target(
                                clip.target,
                                default_owner_kind="track",
                                default_owner=tname,
                                post_master_fx=post_master_fx,
                            )
                        except ValueError:
                            continue
                        if (
                            (okind == "track" and owner in needed_tracks)
                            or (okind == "bus" and owner in needed_buses)
                            or okind in ("master", "post_master", "mod")
                        ):
                            selected_clips.append(clip)
                elif tname in needed_tracks and not track.is_frozen:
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
            frozen_hit = False
            frozen_with_fx = False
            if (
                t.is_frozen
                and t.frozen_audio is not None
                and t.freeze_state is not None
            ):
                cur_fp = track_freeze_fingerprint(
                    cast(Any, self), t, t.freeze_state.mode
                )
                if (
                    t.freeze_state.fingerprint is None
                    or cur_fp == t.freeze_state.fingerprint
                ):
                    frozen_hit = True
                    frozen_with_fx = t.freeze_state.mode == "pre_fader"
                else:
                    self._invalidate_track_freeze(t)

            sliced_audio: AudioBuffer | None = None
            new_offset = 0
            sliced_freeze_state: TrackFreezeState | None = None
            if frozen_hit and t.frozen_audio is not None and t.freeze_mode is not None:
                sliced_frozen = slice_frozen_buffer(
                    t.frozen_audio, render_start_sample, window_total_samples
                )
                sliced_freeze_state = TrackFreezeState(
                    mode=t.freeze_mode,
                    audio=sliced_frozen,
                    num_samples=int(sliced_frozen.num_samples),
                )
            elif t.audio is not None and t.audio.num_samples > 0:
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
                if frozen_hit:
                    try:
                        _, _, rcat, _ = self._resolve_target(
                            r.target,
                            default_owner_kind="track",
                            default_owner=tname,
                        )
                    except ValueError:
                        rcat = ""
                    if rcat == "synth" or (
                        frozen_with_fx and rcat in ("fx", "trim_db", "gain_db")
                    ):
                        continue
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
                    post_master_fx=post_master_fx,
                    pre_eval_mod_curves=pre_eval_mod_curves,
                    dynamic_mod_names=dynamic_mod_names,
                )
                if wr is not None:
                    t_mods.append(wr)

            # Filter sends to buses present in needed_buses.
            filtered_sends = [
                s
                for s in _normalize_sends(t.sends).values()
                if s.target in needed_buses
            ]

            win_clips = list(sliced_pl.clips_by_track.get(tname, []))
            if frozen_hit:
                win_clips = [c for c in win_clips if isinstance(c, AutomationClip)]
                sliced_pl.clips_by_track[tname] = win_clips

            # Clone via dataclasses.replace() so non-windowed fields (e.g. trim_db,
            # fader_db, midi_fx, phase_invert, tuning) are preserved. Pass gain_db=None so
            # replace() does not read the deprecated Track.gain_db property into the
            # gain_db InitVar. Because Track._playlist has init=False, the clone starts
            # detached (_playlist=None) and assigning clips never mutates self.playlist.
            win_track = replace(
                t,
                gain_db=None,
                audio=sliced_audio,
                trim_db=0.0 if frozen_with_fx else float(t.trim_db),
                phase_invert=False if frozen_with_fx else t.phase_invert,
                offset_samples=new_offset,
                fx=None if frozen_with_fx else t.fx,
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
                mute_automation=self._slice_automation_lane(
                    t.mute_automation, render_start_beat, render_end_beat, tl_orig
                ),
                mute=False,
                solo=False if clear_solo else t.solo,
                modulations=t_mods,
                instrument=None
                if (frozen_hit or sliced_freeze_state is not None)
                else t.instrument,
                clips=win_clips,
                follow_chords=False,
            )
            win_track.freeze_state = sliced_freeze_state
            win_tracks[tname] = win_track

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
                    post_master_fx=post_master_fx,
                    pre_eval_mod_curves=pre_eval_mod_curves,
                    dynamic_mod_names=dynamic_mod_names,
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
            win_buses[bname] = replace(
                b,
                gain_db=None,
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
                mute_automation=self._slice_automation_lane(
                    b.mute_automation, render_start_beat, render_end_beat, tl_orig
                ),
                mute=False,
                solo=False if clear_solo else b.solo,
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
                post_master_fx=post_master_fx,
                pre_eval_mod_curves=pre_eval_mod_curves,
                dynamic_mod_names=dynamic_mod_names,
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

        win_vcas: dict[str, VCAGroup] = {
            vname: VCAGroup(
                name=v.name,
                members=list(v.members),
                fader_db=v.fader_db,
                mute=False,
                solo=False if clear_solo else v.solo,
                volume_automation=self._slice_automation_lane(
                    v.volume_automation, render_start_beat, render_end_beat, tl_orig
                ),
            )
            for vname, v in self.vca_groups.items()
        }
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )
        win_session = replace(
            cast(Any, self),
            tuning_system=None,
            bpm=win_bpm,
            bars=win_bars,
            tempo_points=win_tempo_points,
            meter_map=win_meter_map,
            tracks=win_tracks,
            buses=win_buses,
            vca_groups=win_vcas,
            sidechains=win_sidechains,
            modulations=win_session_mods,
            modulators=dict(self.modulators),
            post_master_fx=effective_post,
            playlist=sliced_pl,
        )

        if excluded_auto_clips:
            tl_win = win_session.timeline
            win_sections = win_session.playlist.sections
            for _, ac in excluded_auto_clips:
                spans = win_sections.active_spans(
                    float(ac.start_beat), float(ac.end_beat)
                )
                if not spans or not ac.lane.points:
                    continue
                _, _, cat, _ = win_session._resolve_target(
                    ac.target.strip(), post_master_fx=effective_post
                )
                clip_mode: Literal["add", "replace"] = (
                    "add" if cat in ("gain_db", "trim_db", "fader_db") else "replace"
                )
                clip_start = float(ac.start_beat)
                for span_lo, span_hi in spans:
                    lane = ac.lane.slice(
                        span_lo - clip_start, span_hi - clip_start, tl_win
                    ).shift(span_lo)
                    if not lane.points:
                        continue
                    win_session.modulations.append(
                        ModulationRoute(
                            target=ac.target.strip(),
                            source=lane,
                            depth=1.0,
                            mode=clip_mode,
                            sample_range=(
                                tl_win.beats_to_samples(span_lo),
                                tl_win.beats_to_samples(span_hi),
                            ),
                        )
                    )

        return win_session

    @staticmethod
    def _resolve_master_options(
        master_look: str | MasterLook | FXChain | None,
        master_chain: FXChain | None,
    ) -> tuple[MasterLook | None, FXChain | None]:
        """Resolve and validate ``master_look`` / ``master_chain`` consistently."""
        if master_chain is not None and master_look is not None:
            raise ValueError("Pass either 'master_look' or 'master_chain', not both.")
        if master_chain is not None and not isinstance(master_chain, FXChain):
            raise TypeError(
                f"master_chain must be an FXChain or None, got {type(master_chain).__name__}"
            )
        if isinstance(master_look, FXChain):
            return None, master_look
        return resolve_master_look(master_look), master_chain

    @staticmethod
    def _slice_preview_curve(
        curve: np.ndarray | None, start: int, length: int
    ) -> np.ndarray | None:
        if curve is None:
            return None
        arr = np.asarray(curve, dtype=np.float64).reshape(-1)
        if arr.size == 0 or length <= 0:
            return arr[:0]
        end = start + length
        if arr.size < end:
            arr = np.pad(arr, (0, end - arr.size), mode="edge")
        return arr[start:end].copy()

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
        target_lufs: float | None = None,
        ceiling_dbtp: float | None = None,
        delivery_preset: str | DeliveryPreset | None = None,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        post_master_fx: FXChain | None = None,
        click_track: bool = False,
        click_gain_db: float = -6.0,
        count_in_bars: int = 0,
        on_progress: Callable[[RenderProgressEvent], Any] | None = None,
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
        to disk by default (``out_path=None``). When ``master=True``, runs the
        same :class:`MasterPipeline` as :meth:`render` (including
        ``master_look`` / ``master_chain``, session master strip settings and
        window-sliced master modulations, ``post_master_fx``, and 8x ``VHQ``
        true-peak/LUFS re-limiting). When ``out_path`` is set, writes only that
        single WAV file atomically without touching ``stems/``, ``bus_stems/``,
        or ``mix.wav``.
        """

        def _emit_preview(
            stage: str, completed: int, total_steps: int, message: str
        ) -> None:
            if on_progress is not None:
                on_progress(
                    RenderProgressEvent(
                        stage=stage,
                        completed=completed,
                        total=total_steps,
                        message=message,
                    )
                )

        total_stages = 4 if out_path is not None else 3
        _emit_preview("validate", 0, total_stages, "Validating preview range")
        preroll = float(preroll_beats)
        if preroll < 0.0:
            raise ValueError(
                f"render_preview() preroll_beats must be >= 0, got {preroll}"
            )
        resolved_preset = (
            resolve_delivery_preset(delivery_preset)
            if delivery_preset is not None
            else None
        )
        eff_target_lufs = (
            float(target_lufs)
            if target_lufs is not None
            else (resolved_preset.target_lufs if resolved_preset is not None else -10.5)
        )
        eff_ceiling_dbtp = (
            float(ceiling_dbtp)
            if ceiling_dbtp is not None
            else (resolved_preset.ceiling_dbtp if resolved_preset is not None else -1.0)
        )
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )
        resolved_look, effective_master_chain = self._resolve_master_options(
            master_look, master_chain
        )
        self.validate(
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            delivery_preset=delivery_preset,
            master_look=master_look,
            master_chain=master_chain,
            post_master_fx=post_master_fx,
        ).raise_for_errors()
        tl_orig = self.timeline
        self._bus_order(tl_orig)

        req_start_beat, req_end_beat = self._resolve_preview_range(
            section=section, bars=bars, beats=beats, tl=tl_orig
        )
        audible_tracks, needed_tracks, audible_buses, needed_buses = (
            self._resolve_preview_routing(tracks, tl_orig)
        )

        max_pos_delay_sec = max(
            [0.0]
            + [max(0.0, float(self.tracks[n].delay_ms)) / 1000.0 for n in needed_tracks]
            + [max(0.0, float(self.buses[n].delay_ms)) / 1000.0 for n in needed_buses]
        )
        max_neg_delay_sec = max(
            [0.0]
            + [
                max(0.0, -float(self.tracks[n].delay_ms)) / 1000.0
                for n in needed_tracks
            ]
            + [max(0.0, -float(self.buses[n].delay_ms)) / 1000.0 for n in needed_buses]
        )
        pos_margin_beats = (
            tl_orig.seconds_to_beats(max_pos_delay_sec)
            if max_pos_delay_sec > 0.0
            else 0.0
        )
        neg_margin_beats = (
            tl_orig.seconds_to_beats(max_neg_delay_sec)
            if max_neg_delay_sec > 0.0
            else 0.0
        )
        render_start_beat = max(0.0, req_start_beat - preroll - pos_margin_beats)
        render_end_beat = req_end_beat + neg_margin_beats
        actual_preroll_beats = req_start_beat - render_start_beat
        render_start_sample = tl_orig.beats_to_samples(render_start_beat)
        req_start_sample = tl_orig.beats_to_samples(req_start_beat)
        req_end_sample = tl_orig.beats_to_samples(req_end_beat)
        render_end_sample = tl_orig.beats_to_samples(render_end_beat)
        preroll_samples = max(0, req_start_sample - render_start_sample)
        target_samples = max(0, req_end_sample - req_start_sample)
        postroll_samples = max(0, render_end_sample - req_end_sample)
        window_total_samples = preroll_samples + target_samples + postroll_samples

        if target_samples == 0 or (not audible_tracks and not audible_buses):
            preview_audio = AudioBuffer.silence(target_samples)
        else:
            self._ensure_frozen_tracks_fresh(needed_tracks)
            win_session = self._build_preview_session(
                tl_orig=tl_orig,
                render_start_beat=render_start_beat,
                render_end_beat=render_end_beat,
                render_start_sample=render_start_sample,
                req_end_sample=render_end_sample,
                window_total_samples=window_total_samples,
                needed_tracks=needed_tracks,
                needed_buses=needed_buses,
                clear_solo=tracks is not None,
                post_master_fx=effective_post,
            )
            tl_win = win_session.timeline
            win_mod_entries = win_session._collect_modulation_entries(
                tl_win, post_master_fx=effective_post
            )
            win_bus_order = win_session._bus_order(tl_win, entries=win_mod_entries)
            captured_curves: dict[str, Any] = {}
            _emit_preview("mix_graph", 1, total_stages, "Rendering preview mix graph")
            mix_raw, _, _ = win_session._render_mix_graph(
                tl_win,
                window_total_samples,
                bus_order=win_bus_order,
                mod_entries=win_mod_entries,
                audible_tracks=audible_tracks if tracks is not None else None,
                needed_tracks=needed_tracks if tracks is not None else None,
                audible_buses=audible_buses if tracks is not None else None,
                needed_buses=needed_buses if tracks is not None else None,
                post_master_fx=effective_post,
                out_curves=captured_curves,
            )
            trimmed = AudioBuffer(
                mix_raw.data[
                    :, preroll_samples : preroll_samples + target_samples
                ].copy()
            ).pad_or_trim(target_samples)

            param_curves: dict[tuple[Any, ...], np.ndarray] = captured_curves.get(
                "param", {}
            )
            fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = (
                captured_curves.get("fx", {})
            )
            width_curve = self._slice_preview_curve(
                param_curves.get(("master", "master", "width", None)),
                preroll_samples,
                target_samples,
            )
            gain_db_curve = self._slice_preview_curve(
                param_curves.get(("master", "master", "gain_db", None)),
                preroll_samples,
                target_samples,
            )
            raw_post_curves = self._fx_curves_for(
                fx_curves, "post_master", "post_master"
            )
            post_fx_curves: dict[int, dict[str, np.ndarray]] | None = None
            if raw_post_curves:
                post_fx_curves = {
                    stage_idx: {
                        pname: sliced
                        for pname, pcurve in stage_map.items()
                        if (
                            sliced := self._slice_preview_curve(
                                pcurve, preroll_samples, target_samples
                            )
                        )
                        is not None
                    }
                    for stage_idx, stage_map in raw_post_curves.items()
                }
            tl_post: Timeline | None = None
            if effective_post is not None:
                post_bpm, post_tp = self._rebase_tempo_points(
                    req_start_beat, req_end_beat
                )
                tl_post = Timeline(
                    bpm=post_bpm,
                    beats_per_bar=self.beats_per_bar,
                    tempo_points=post_tp,
                )
            _emit_preview("mastering", 2, total_stages, "Mastering preview")
            pipeline = MasterPipeline(
                target_lufs=eff_target_lufs,
                ceiling_dbtp=eff_ceiling_dbtp,
                master_look=resolved_look,
                master_chain=effective_master_chain,
                master_width=self.master_width,
                master_gain_db=self.master_gain_db,
                post_master_fx=effective_post,
                bypass_mastering=not master,
            )
            custom_master_bus = (
                master_bus if master_bus is not _DEFAULT_MASTER_BUS else None
            )
            preview_audio = pipeline.process(
                trimmed,
                width_curve=width_curve,
                gain_db_curve=gain_db_curve,
                post_fx_curves=post_fx_curves,
                timeline=tl_post,
                master_bus_fn=custom_master_bus,
            )

        if click_track or int(count_in_bars) > 0:
            from vibewhl.core.metronome import mix_click_track_into_audio

            preview_audio, _ = mix_click_track_into_audio(
                preview_audio,
                tl_post if tl_post is not None else self.timeline,
                max(0.0, float(req_end_beat) - float(req_start_beat)),
                meter_map=self.meter_map,
                click_track=bool(click_track),
                click_gain_db=float(click_gain_db),
                count_in_bars=int(count_in_bars),
            )
            if master:
                from vibewhl.assembly._session_render_export import (
                    _apply_post_click_ceiling_guard,
                )

                preview_audio, _ = _apply_post_click_ceiling_guard(
                    preview_audio, float(eff_ceiling_dbtp)
                )

        final_out_path: Path | None = None
        if out_path is not None:
            _emit_preview("export", 3, total_stages, "Writing preview WAV")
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

        _emit_preview("complete", total_stages, total_stages, "Preview complete")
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
