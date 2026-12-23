"""Track assembly and mix-graph rendering for Session."""

from __future__ import annotations

from typing import Any

import numpy as np

from vibewhl.core._session_models import (
    ModulationRoute,
    SendRoute,
    SidechainRoute,
    Track,
    _normalize_sends,
)
from vibewhl.core.automation import (
    AutomationLane,
    AutomationPoint,
    apply_gain_db_curve,
    apply_pan_automation,
    apply_pan_curve,
    apply_volume_automation,
    apply_width_automation,
    apply_width_curve,
)
from vibewhl.core.buffer import (
    AudioBuffer,
)
from vibewhl.core.playlist import (
    AudioClip,
    AutomationClip,
    Clip,
    PatternClip,
    expand_pattern_clip,
    render_instrument_notes,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.fx.chain import FXChain


class _SessionMixGraphMixin:
    """Track assembly and mix-graph rendering for Session."""

    def _merged_clips(self, track: Track) -> list[Clip]:
        """Return sorted clips for `track` from the single canonical Playlist store."""
        if track._playlist is self.playlist:
            out = list(self.playlist.clips_by_track.get(track.name, []))
            out.sort(key=lambda c: float(c.start_beat))
            return out
        # Fallback for standalone Track objects inserted directly into session.tracks.
        seen: set[int] = set()
        out = []
        standalone_clips = track.__dict__.get("clips", [])
        for c in [*standalone_clips, *self.playlist.clips_by_track.get(track.name, [])]:
            if id(c) not in seen:
                seen.add(id(c))
                out.append(c)
        out.sort(key=lambda c: float(c.start_beat))
        return out

    def _assemble_track_source(
        self,
        track: Track,
        tl: Timeline,
        total: int,
        param_curves: dict[tuple[Any, ...], np.ndarray] | None = None,
    ) -> AudioBuffer:
        """Sum legacy audio + instrument PatternClips + AudioClips into one fixed-size buffer."""
        if total <= 0:
            return AudioBuffer.silence(0)

        clips = self._merged_clips(track)
        pattern_clips = [c for c in clips if isinstance(c, PatternClip)]
        audio_clips = [c for c in clips if isinstance(c, AudioClip)]

        def _section_muted(clip: Clip) -> bool:
            return self.playlist.sections.is_muted_at(float(clip.start_beat))

        acc = np.zeros((2, total), dtype=np.float32)

        def _accumulate(src_buf: AudioBuffer, offset_samples: int = 0) -> None:
            if src_buf.num_samples <= 0:
                return
            off = int(offset_samples)
            if off >= total:
                return
            src_start = max(0, -off)
            dst_start = max(0, off)
            count = min(src_buf.num_samples - src_start, total - dst_start)
            if count > 0:
                acc[:, dst_start : dst_start + count] += src_buf.data[
                    :, src_start : src_start + count
                ]

        if track.audio is not None:
            _accumulate(track.audio, track.offset_samples)

        total_beats = tl.bars_to_beats(self.bars)
        live_pattern_clips = [
            c
            for c in pattern_clips
            if not c.mute
            and not _section_muted(c)
            and float(c.start_beat) < total_beats
        ]
        if live_pattern_clips:
            if track.instrument is None:
                raise ValueError(
                    f"Track '{track.name}' has PatternClips but no instrument; "
                    "pass instrument= to add_track()/add_instrument_track()"
                )
            notes: list[NoteEvent] = []
            cc_events: list[CCEvent] = []
            pitch_bends: list[PitchBendEvent] = []
            for pc in live_pattern_clips:
                follow = bool(pc.follow_chords or track.follow_chords)
                n, cc, bends = expand_pattern_clip(
                    pc,
                    chord_lane=self.playlist.chord_lane if follow else None,
                    follow_chords=follow,
                    track_name=track.name,
                    meter_map=tl.meter_map,
                )
                notes.extend(e for e in n if float(e.start_beat) < total_beats)
                cc_events.extend(cc)
                pitch_bends.extend(bends)
            if notes:
                notes.sort(key=lambda e: (e.start_beat, e.pitch, e.channel))
                if track.midi_fx is not None:
                    notes, cc_events, pitch_bends = track.midi_fx.process(
                        notes,
                        cc_events,
                        pitch_bends,
                    )
                    notes = [e for e in notes if float(e.start_beat) < total_beats]
            if notes:
                synth_automation: dict[str, Any] = {}
                if param_curves:
                    for (kind, owner, category, extra), arr in param_curves.items():
                        if (
                            kind == "track"
                            and owner == track.name
                            and category == "synth"
                        ):
                            synth_automation[str(extra)] = arr
                rendered = render_instrument_notes(
                    track.instrument,
                    notes,
                    tl,
                    total_beats,
                    cc_events=cc_events,
                    pitch_bends=pitch_bends,
                    param_automation=synth_automation or None,
                    tuning=self.tuning,
                )
                _accumulate(rendered, 0)

        for ac in audio_clips:
            if ac.mute or _section_muted(ac):
                continue
            start_sample = tl.beats_to_samples(float(ac.start_beat))
            if start_sample >= total:
                continue
            seg = ac.render_segment(tl)
            _accumulate(seg, start_sample)

        return AudioBuffer(acc)

    @staticmethod
    def _legacy_clip_category(track_name: str, raw_target: str) -> str | None:
        """Classify legacy bare volume/pan AutomationClip targets for ``track_name``.

        Only track-local legacy targets are treated as sample-rate volume/pan
        lanes. Qualified targets (``bus:...``, ``fx:...``, ``send:...``, other
        owners, ``gain_db``/``width``) flow through the universal routing path.
        """
        target = str(raw_target).strip()
        low = target.lower()
        tname = str(track_name).lower()
        if low in ("volume", "gain", "volume_db"):
            return "volume"
        if low == "pan":
            return "pan"
        if low in (
            tname,
            f"{tname}.volume",
            f"{tname}.gain",
            f"{tname}.volume_db",
            f"{tname}.pan",
        ):
            return "volume" if low != f"{tname}.pan" else "pan"
        if low in (
            f"track:{tname}.volume",
            f"track:{tname}.gain",
            f"track:{tname}.volume_db",
        ):
            return "volume"
        if low == f"track:{tname}.pan":
            return "pan"
        if not low.startswith(
            (
                "track:",
                "bus:",
                "aux:",
                "master:",
                "post_master:",
                "post_master_fx:",
                "fx:",
                "send:",
                "sends:",
            )
        ):
            if low.endswith("_volume"):
                return "volume"
            if low.endswith("_pan"):
                return "pan"
        return None

    def _render_mix_graph(
        self,
        tl: Timeline,
        total: int,
        *,
        bus_order: list[str],
        mod_entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
        audible_tracks: set[str] | None = None,
        needed_tracks: set[str] | None = None,
        audible_buses: set[str] | None = None,
        needed_buses: set[str] | None = None,
        post_master_fx: FXChain | None = None,
        out_curves: dict[str, Any] | None = None,
    ) -> tuple[AudioBuffer, dict[str, AudioBuffer], dict[str, AudioBuffer]]:
        """Render tracks, sidechains, buses/auxes, and pre-master FX into ``mix_raw``."""
        del bus_order
        if mod_entries is None:
            mod_entries = self._collect_modulation_entries(
                tl, post_master_fx=post_master_fx
            )
        render_order = self._render_order(tl, entries=mod_entries)

        # Validate sidechain targets/triggers up front.
        for sc in self.sidechains:
            if self._resolve_sidechain_target_node(sc.target) is None:
                raise ValueError(
                    f"Sidechain route targets unknown Track/Bus '{sc.target}'."
                )
            trig_kind, trig_val = self._parse_trigger_spec(
                sc.trigger, trigger_tap=sc.trigger_tap, default_track_tap="post_fx"
            )
            if trig_kind == "unknown" or (
                trig_kind in ("pre_fx", "post_fx") and str(trig_val) not in self.tracks
            ) or (trig_kind == "bus" and str(trig_val) not in self.buses):
                raise ValueError(
                    f"Sidechain route uses unknown trigger Track/Bus '{sc.trigger}'."
                )

        # Solo-in-Place across both Tracks and Buses.
        solo_tracks = {name for name, t in self.tracks.items() if t.solo}
        solo_buses = {name for name, b in self.buses.items() if b.solo}
        any_solo = bool(solo_tracks or solo_buses)
        active_tracks: set[str]
        active_buses: set[str]
        tracks_to_master: set[str]
        buses_to_master: set[str]
        if needed_tracks is not None or needed_buses is not None:
            active_tracks = (
                set(needed_tracks)
                if needed_tracks is not None
                else {n for n, t in self.tracks.items() if not t.mute}
            )
            active_buses = (
                set(needed_buses)
                if needed_buses is not None
                else {n for n, b in self.buses.items() if not b.mute}
            )
            tracks_to_master = (
                set(audible_tracks) if audible_tracks is not None else set(active_tracks)
            )
            buses_to_master = (
                set(audible_buses) if audible_buses is not None else set(active_buses)
            )
        elif not any_solo:
            active_tracks = {n for n, t in self.tracks.items() if not t.mute}
            active_buses = {n for n, b in self.buses.items() if not b.mute}
            tracks_to_master = set(active_tracks)
            buses_to_master = set(active_buses)
        else:
            fwd: dict[tuple[str, str], set[tuple[str, str]]] = {}
            rev: dict[tuple[str, str], set[tuple[str, str]]] = {}

            def _add_flow(u: tuple[str, str], v: tuple[str, str]) -> None:
                fwd.setdefault(u, set()).add(v)
                rev.setdefault(v, set()).add(u)

            for t_name, t in self.tracks.items():
                if t.mute:
                    continue
                if t.bus != "master" and t.bus in self.buses and not self.buses[t.bus].is_aux:
                    _add_flow(("track", t_name), ("bus", t.bus))
                for send in _normalize_sends(t.sends).values():
                    if not send.sidechain_only and send.target in self.buses:
                        _add_flow(("track", t_name), ("bus", send.target))
            for b_name, b in self.buses.items():
                if b.mute:
                    continue
                if b.output_bus is not None and b.output_bus != "master" and b.output_bus in self.buses:
                    _add_flow(("bus", b_name), ("bus", b.output_bus))
                for send in _normalize_sends(b.sends).values():
                    if not send.sidechain_only and send.target in self.buses:
                        _add_flow(("bus", b_name), ("bus", send.target))

            upstream_of_solo_bus: set[tuple[str, str]] = set()
            q = [("bus", bn) for bn in solo_buses if not self.buses[bn].mute]
            while q:
                cur = q.pop()
                for prev in rev.get(cur, ()):
                    if prev not in upstream_of_solo_bus:
                        upstream_of_solo_bus.add(prev)
                        q.append(prev)

            downstream_of_solo: set[tuple[str, str]] = set()
            q2 = [
                *(("track", tn) for tn in solo_tracks if not self.tracks[tn].mute),
                *(("bus", bn) for bn in solo_buses if not self.buses[bn].mute),
            ]
            while q2:
                cur = q2.pop()
                for nxt in fwd.get(cur, ()):
                    if nxt not in downstream_of_solo:
                        downstream_of_solo.add(nxt)
                        q2.append(nxt)

            active_tracks = {
                n
                for n, t in self.tracks.items()
                if not t.mute and (t.solo or ("track", n) in upstream_of_solo_bus)
            }
            active_buses = {
                n
                for n, b in self.buses.items()
                if not b.mute
                and (
                    b.solo
                    or ("bus", n) in upstream_of_solo_bus
                    or ("bus", n) in downstream_of_solo
                )
            }
            tracks_to_master = {n for n in active_tracks if self.tracks[n].solo}
            buses_to_master = {
                n
                for n in active_buses
                if self.buses[n].solo or ("bus", n) in downstream_of_solo
            }

        rendered_stems: dict[str, AudioBuffer] = {}
        rendered_post_fx: dict[str, AudioBuffer] = {}
        rendered_buses: dict[str, AudioBuffer] = {}
        source_cache: dict[str, AudioBuffer] = {}
        bus_accum: dict[str, AudioBuffer] = {
            b_name: AudioBuffer.silence(total) for b_name in self.buses
        }
        sidechain_trigger_accum: dict[str, AudioBuffer] = {}
        mix_raw = AudioBuffer.silence(total)

        param_curves: dict[tuple[Any, ...], np.ndarray] = {}
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}

        def _refresh_curves_for(nodes: set[tuple[str, str]]) -> None:
            p_c, f_c = self._build_curves(
                tl,
                total,
                source_cache=source_cache,
                entries=mod_entries,
                post_master_fx=post_master_fx,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                target_nodes=nodes,
            )
            param_curves.update(p_c)
            fx_curves.update(f_c)

        def _param_curve(
            owner_kind: str, owner: str, category: str, extra: Any = None
        ) -> np.ndarray | None:
            return param_curves.get((owner_kind, owner, category, extra))

        def _apply_width_pan(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_width: float,
            static_pan: float,
            *,
            pan_automation: AutomationLane | None = None,
            width_automation: AutomationLane | None = None,
        ) -> AudioBuffer:
            w_curve = _param_curve(owner_kind, owner, "width")
            if w_curve is not None:
                buf = apply_width_curve(buf, w_curve)
            elif width_automation is not None:
                buf = apply_width_automation(buf, width_automation, tl)
            elif abs(float(static_width) - 1.0) > 1e-6:
                buf = buf.apply_width(static_width)
            p_curve = _param_curve(owner_kind, owner, "pan")
            if p_curve is not None:
                buf = apply_pan_curve(buf, p_curve)
            elif pan_automation is not None:
                buf = apply_pan_automation(buf, pan_automation, tl)
            elif abs(float(static_pan)) > 1e-6:
                buf = buf.apply_pan(static_pan)
            return buf

        def _send_curve(owner_kind: str, owner: str, target: str) -> np.ndarray | None:
            curve = _param_curve(owner_kind, owner, "send", target)
            if curve is not None:
                return curve
            low = str(target).lower()
            for (k, o, category, extra), arr in param_curves.items():
                if (
                    k == owner_kind
                    and o == owner
                    and category == "send"
                    and str(extra).lower() == low
                ):
                    return arr
            return None

        def _apply_send_gain(
            src: AudioBuffer,
            owner_kind: str,
            owner: str,
            route: SendRoute,
        ) -> AudioBuffer:
            curve = _send_curve(owner_kind, owner, route.target)
            if curve is not None:
                c64 = curve.astype(np.float64)
                gain = np.where(
                    np.isfinite(c64) & (c64 > -120.0), np.power(10.0, c64 / 20.0), 0.0
                )
                return AudioBuffer(
                    (src.data.astype(np.float64) * gain[np.newaxis, :]).astype(
                        np.float32
                    )
                )
            if not np.isfinite(route.gain_db) or route.gain_db <= -120.0:
                return AudioBuffer.silence(src.num_samples)
            if abs(route.gain_db) > 1e-12:
                return src.apply_gain_db(route.gain_db)
            return src

        def _effective_sends(
            owner_kind: str, owner: str, configured: Any
        ) -> dict[str, SendRoute]:
            out = _normalize_sends(configured)
            existing_lower = {k.lower(): k for k in out}
            for key in param_curves:
                k, o, category, extra = key
                if k == owner_kind and o == owner and category == "send":
                    target = str(extra)
                    if target.lower() not in existing_lower:
                        out[target] = SendRoute(target=target, gain_db=0.0)
                        existing_lower[target.lower()] = target
            return out

        def _apply_trim_param(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_trim_db: float,
        ) -> AudioBuffer:
            curve = _param_curve(owner_kind, owner, "trim_db")
            if curve is None and owner_kind == "track":
                curve = _param_curve("track", owner, "gain_db")
            if curve is not None:
                return apply_gain_db_curve(buf, curve)
            if abs(float(static_trim_db)) > 1e-12:
                return buf.apply_gain_db(float(static_trim_db))
            return buf

        def _apply_fader_param(
            buf: AudioBuffer,
            owner_kind: str,
            owner: str,
            static_fader_db: float,
        ) -> AudioBuffer:
            curve = _param_curve(owner_kind, owner, "fader_db")
            if curve is None and owner_kind == "bus":
                curve = _param_curve("bus", owner, "gain_db")
            if curve is not None:
                return apply_gain_db_curve(buf, curve)
            if abs(float(static_fader_db)) > 1e-12:
                return buf.apply_gain_db(float(static_fader_db))
            return buf

        def _accum_inplace(dst: AudioBuffer, src: AudioBuffer) -> None:
            n = min(dst.num_samples, src.num_samples)
            if n > 0:
                dst.data[:, :n] += src.data[:, :n]

        def _resolve_sidechain_trigger(route: SidechainRoute) -> AudioBuffer | None:
            if route.trigger in sidechain_trigger_accum and route.trigger_tap is None:
                return sidechain_trigger_accum[route.trigger]
            kind, val = self._parse_trigger_spec(
                route.trigger,
                trigger_tap=route.trigger_tap,
                default_track_tap="post_fx",
            )
            if (
                kind == "post_fx"
                and route.trigger_tap is None
                and not str(route.trigger).lower().startswith(("post_fx:", "post:"))
                and str(val) in rendered_stems
            ):
                return rendered_stems[str(val)]
            return self._trigger_buffer(
                route.trigger,
                total,
                source_cache=source_cache,
                tl=tl,
                rendered_post_fx=rendered_post_fx,
                rendered_buses=rendered_buses,
                rendered_stems=rendered_stems,
                sidechain_trigger_accum=sidechain_trigger_accum,
                trigger_tap=route.trigger_tap,
                default_track_tap="post_fx",
            )

        # Process Tracks and Buses in unified cycle-checked DAG topological order.
        for node_kind, node_name in render_order:
            if node_kind == "track":
                if node_name not in active_tracks:
                    continue
                track = self.tracks[node_name]
                _refresh_curves_for({("track", node_name)})
                has_synth_mod = any(
                    k == "track" and o == node_name and cat == "synth"
                    for (k, o, cat, _) in param_curves
                )
                if node_name in source_cache and not has_synth_mod:
                    aligned = source_cache[node_name]
                else:
                    aligned = self._assemble_track_source(track, tl, total, param_curves)
                    if not has_synth_mod:
                        source_cache[node_name] = aligned
                # Pre-insert input trim (trim_db; legacy track gain_db aliases here).
                aligned = _apply_trim_param(aligned, "track", node_name, track.trim_db)
                if track.fx is not None:
                    aligned = track.fx.process(
                        aligned,
                        param_curves=self._fx_curves_for(fx_curves, "track", node_name),
                        timeline=tl,
                    ).pad_or_trim(total)
                if track.phase_invert:
                    aligned = AudioBuffer(-aligned.data)
                rendered_post_fx[node_name] = aligned.pad_or_trim(total)
                # Pre-fader tap: post-inserts/FX/phase, before post-insert fader/width/pan/volume.
                pre_fader = aligned
                aligned = _apply_fader_param(aligned, "track", node_name, track.fader_db)
                aligned = _apply_width_pan(
                    aligned,
                    "track",
                    node_name,
                    track.width,
                    track.pan,
                    pan_automation=track.pan_automation,
                    width_automation=track.width_automation,
                )
                if track.volume_automation is not None:
                    aligned = apply_volume_automation(
                        aligned, track.volume_automation, tl
                    )
                for ac in self._merged_clips(track):
                    if not isinstance(ac, AutomationClip) or ac.mute:
                        continue
                    if self.playlist.sections.is_muted_at(float(ac.start_beat)):
                        continue
                    lane = AutomationLane(
                        points=[
                            AutomationPoint(
                                beat=p.beat + float(ac.start_beat), value=p.value
                            )
                            for p in ac.lane.points
                            if 0.0 <= p.beat <= float(ac.length_beats)
                        ],
                        curve=ac.lane.curve,
                    )
                    if not lane.points:
                        continue
                    legacy_cat = self._legacy_clip_category(node_name, ac.target)
                    if legacy_cat == "volume":
                        aligned = apply_volume_automation(aligned, lane, tl)
                    elif legacy_cat == "pan":
                        aligned = apply_pan_automation(aligned, lane, tl)

                aligned = aligned.pad_or_trim(total)
                pre_fader_aligned = pre_fader.pad_or_trim(total)
                for route in self.sidechains:
                    if self._resolve_sidechain_target_node(route.target) == (
                        "track",
                        node_name,
                    ):
                        trig = _resolve_sidechain_trigger(route)
                        if trig is not None:
                            aligned = self._apply_sidechain_route(
                                aligned, trig, route, total
                            )
                            pre_fader_aligned = self._apply_sidechain_route(
                                pre_fader_aligned, trig, route, total
                            )

                rendered_stems[node_name] = aligned
                is_audible = audible_tracks is None or node_name in audible_tracks

                for send in _effective_sends("track", node_name, track.sends).values():
                    target_bus = self.buses.get(send.target)
                    if target_bus is None:
                        raise ValueError(
                            f"Track '{node_name}' sends to unknown Bus '{send.target}'."
                        )
                    if target_bus.mute:
                        continue
                    src = pre_fader_aligned if send.pre_fader else aligned
                    scaled = _apply_send_gain(src, "track", node_name, send)
                    if send.sidechain_only:
                        cur = sidechain_trigger_accum.get(send.target)
                        if cur is None:
                            cur = AudioBuffer.silence(total)
                            sidechain_trigger_accum[send.target] = cur
                        _accum_inplace(cur, scaled)
                    elif send.target in active_buses and (
                        is_audible
                        or (audible_buses is not None and send.target not in audible_buses)
                    ):
                        _accum_inplace(bus_accum[send.target], scaled)

                if (
                    track.bus != "master"
                    and track.bus in self.buses
                    and not self.buses[track.bus].is_aux
                ):
                    if track.bus in active_buses and (
                        is_audible
                        or (audible_buses is not None and track.bus not in audible_buses)
                    ):
                        _accum_inplace(bus_accum[track.bus], aligned)
                elif track.bus == "master":
                    if node_name in tracks_to_master:
                        _accum_inplace(mix_raw, aligned)
                else:
                    target_bus = self.buses.get(track.bus)
                    if target_bus is None:
                        raise ValueError(
                            f"Track '{node_name}' routes to unknown Bus '{track.bus}'."
                        )
                    if target_bus.is_aux:
                        raise ValueError(
                            f"Track '{node_name}' cannot route main output to Aux bus '{track.bus}'."
                        )
                    if track.bus in active_buses:
                        _accum_inplace(bus_accum[track.bus], aligned)
            else:
                b_name = node_name
                bus = self.buses[b_name]
                b_buf = bus_accum.pop(b_name)
                if b_name not in active_buses or bus.mute:
                    continue
                b_is_audible = audible_buses is None or b_name in audible_buses
                _refresh_curves_for({("bus", b_name)})
                # Bus strip aligned with Track: trim_db -> FX -> phase_invert -> pre-fader tap -> fader_db -> width/pan -> volume automation.
                b_buf = _apply_trim_param(b_buf, "bus", b_name, bus.trim_db)
                if bus.fx is not None:
                    b_buf = bus.fx.process(
                        b_buf,
                        param_curves=self._fx_curves_for(fx_curves, "bus", b_name),
                        timeline=tl,
                        sidechain_trigger=sidechain_trigger_accum.get(b_name),
                    ).pad_or_trim(total)
                if bus.phase_invert:
                    b_buf = AudioBuffer(-b_buf.data)
                bus_pre_fader = b_buf
                b_buf = _apply_fader_param(b_buf, "bus", b_name, bus.fader_db)
                b_buf = _apply_width_pan(
                    b_buf,
                    "bus",
                    b_name,
                    bus.width,
                    bus.pan,
                    pan_automation=bus.pan_automation,
                    width_automation=bus.width_automation,
                )
                if bus.volume_automation is not None:
                    b_buf = apply_volume_automation(b_buf, bus.volume_automation, tl)

                for route in self.sidechains:
                    if self._resolve_sidechain_target_node(route.target) == (
                        "bus",
                        b_name,
                    ):
                        trig = _resolve_sidechain_trigger(route)
                        if trig is not None:
                            b_buf = self._apply_sidechain_route(
                                b_buf, trig, route, total
                            )

                rendered_buses[b_name] = b_buf

                for send in _effective_sends("bus", b_name, bus.sends).values():
                    if send.target == "master":
                        continue
                    target_bus = self.buses.get(send.target)
                    if target_bus is None:
                        raise ValueError(
                            f"Bus '{b_name}' sends to unknown Bus '{send.target}'."
                        )
                    if target_bus.mute:
                        continue
                    src = bus_pre_fader if send.pre_fader else b_buf
                    scaled = _apply_send_gain(src, "bus", b_name, send)
                    if send.sidechain_only:
                        cur = sidechain_trigger_accum.get(send.target)
                        if cur is None:
                            cur = AudioBuffer.silence(total)
                            sidechain_trigger_accum[send.target] = cur
                        _accum_inplace(cur, scaled)
                    elif send.target in active_buses and (
                        b_is_audible
                        or (audible_buses is not None and send.target not in audible_buses)
                    ):
                        _accum_inplace(bus_accum[send.target], scaled)

                out_target = bus.output_bus
                if out_target is None or out_target == "master":
                    if b_name in buses_to_master:
                        _accum_inplace(mix_raw, b_buf)
                elif out_target in active_buses and (
                    b_is_audible
                    or (audible_buses is not None and out_target not in audible_buses)
                ):
                    _accum_inplace(bus_accum[out_target], b_buf)

        # 5a. Refresh master/post_master curves and apply optional Pre-Master Bus FX
        _refresh_curves_for({("master", "master"), ("post_master", "post_master")})
        if out_curves is not None:
            out_curves["param"] = param_curves
            out_curves["fx"] = fx_curves
        if self.master_fx is not None:
            mix_raw = self.master_fx.process(
                mix_raw,
                param_curves=self._fx_curves_for(fx_curves, "master", "master"),
                timeline=tl,
            ).pad_or_trim(total)

        return mix_raw, rendered_stems, rendered_buses

