"""Session mixin: _SessionValidationMixin."""

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import ValidationError as PydanticValidationError

import vibewhl.assembly._session_validation_helpers as _val_h
from vibewhl.assembly._render_plan import (
    _UNSET_MIX_SUBTYPE,
    resolve_mix_subtype_alias,
    validate_session_preflight_fields,
)
from vibewhl.assembly._session_freeze import (
    timeline_signature,
    track_freeze_fingerprint,
)
from vibewhl.assembly._session_models import (
    MixVariant,
    ModulationRoute,
    _normalize_sends,
)
from vibewhl.core._dag import topological_sort_with_cycle
from vibewhl.core.analysis import CurveMode
from vibewhl.core.buffer import AudioBuffer, ClipGuard
from vibewhl.core.dither import DitherMode
from vibewhl.core.export import ExportConfig, ExportMetadata
from vibewhl.core.modulation import (
    EnvelopeFollower,
    MacroKnob,
    MacroRouteDisabledError,
)
from vibewhl.core.playlist import (
    AutomationClip,
    PatternClip,
)
from vibewhl.core.timeline import Timeline
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    DeliveryPreset,
    MasterLook,
    resolve_master_look,
)
from vibewhl.theory._suggestions import format_unknown_name_error

if TYPE_CHECKING:
    from vibewhl.assembly._session_models import SendRoute
    from vibewhl.assembly._session_typing import _SessionMixinHost
    from vibewhl.assembly.session import Session
else:
    _SessionMixinHost = object


class _SessionValidationMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def validate(
        self,
        *,
        target_lufs: float | None = None,
        ceiling_dbtp: float | None = None,
        delivery_preset: str | DeliveryPreset | None = None,
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        post_master_fx: FXChain | None = None,
        save_bus_stems: bool | Sequence[str] = False,
        report_curve_mode: CurveMode = "full",
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        mix_subtype: str = _UNSET_MIX_SUBTYPE,
        stem_subtype: str = "PCM_24",
        wav_subtype: str | None = None,
        dither: DitherMode = "auto",
        clip_guard: ClipGuard = "warn",
        exports: ExportConfig | Sequence[ExportConfig] | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        include_metadata: bool = True,
        preserve_tail: bool = False,
        tail_mode: Literal["cut", "leave", "wrap"] | None = None,
        tail_sec: float | None = None,
        variants: Sequence[MixVariant] | None = None,
        sections: bool | Sequence[str] | None = None,
        section_preroll_beats: float = 0.0,
    ) -> ValidationReport:
        """Preflight-validate Session routing, chains, racks, instruments, and exports.

        Performs zero Faust compilation, zero audio synthesis, and zero disk writes.
        """
        mix_subtype = resolve_mix_subtype_alias(mix_subtype, wav_subtype)
        report = ValidationReport()
        timeline_valid = True
        try:
            tl = self.timeline
        except (PydanticValidationError, ValueError) as exc:
            timeline_valid = False
            report.add_error(
                code="invalid_timeline",
                location="session.timeline",
                message=f"Invalid Session timeline configuration: {exc}",
                hint="Ensure Session bpm, beats_per_bar, tempo_points, and meter_map are valid.",
            )
            tl = Timeline(bpm=120.0, beats_per_bar=4)

        validate_session_preflight_fields(
            self,
            report,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            delivery_preset=delivery_preset,
            mix_subtype=mix_subtype,
            stem_subtype=stem_subtype,
            save_bus_stems=save_bus_stems,
            preserve_tail=preserve_tail,
            tail_mode=tail_mode,
            tail_sec=tail_sec,
            variants=variants,
            sections=sections,
            section_preroll_beats=section_preroll_beats,
        )

        try:
            bars_f = float(self.bars)
        except (TypeError, ValueError):
            bars_f = 0.0
        total_beats = (
            bars_f * float(tl.beats_per_bar)
            if (math.isfinite(bars_f) and bars_f > 0.0)
            else 0.0
        )
        effective_post = (
            post_master_fx if post_master_fx is not None else self.post_master_fx
        )
        valid_post_fx: FXChain | None = (
            effective_post if isinstance(effective_post, FXChain) else None
        )

        # 1. Master FX, master look / chain, and post-master FX
        if self.master_fx is not None:
            if isinstance(self.master_fx, FXChain):
                report.extend(self.master_fx.validate(location="master_fx"))
            else:
                report.add_error(
                    code="invalid_master_fx",
                    location="master_fx",
                    message=(
                        "Session.master_fx must be an FXChain or None, "
                        f"got {type(self.master_fx).__name__}."
                    ),
                    hint="Assign an FXChain instance or None to Session.master_fx.",
                )

        if master_chain is not None and not isinstance(master_chain, FXChain):
            report.add_error(
                code="invalid_master_chain",
                location="master_chain",
                message=(
                    "master_chain must be an FXChain or None, "
                    f"got {type(master_chain).__name__}."
                ),
                hint="Pass an FXChain instance (e.g. build_master_chain() or FXChain()) or None.",
            )
        elif isinstance(master_chain, FXChain):
            report.extend(master_chain.validate(location="master_chain"))

        if master_chain is not None and master_look is not None:
            report.add_error(
                code="conflicting_master_look_and_chain",
                location="master_look",
                message="Pass either 'master_look' or 'master_chain', not both.",
                hint="Provide only one of master_look or master_chain.",
            )
        elif isinstance(master_look, FXChain):
            report.extend(master_look.validate(location="master_look"))
        elif master_look is not None:
            try:
                resolve_master_look(master_look)
            except ValueError as exc:
                report.add_error(
                    code="invalid_master_look",
                    location="master_look",
                    message=str(exc),
                    hint="Pass a valid MASTER_LOOKS key, MasterLook, FXChain, or None.",
                )

        if effective_post is not None:
            if isinstance(effective_post, FXChain):
                report.extend(effective_post.validate(location="post_master_fx"))
            else:
                report.add_error(
                    code="invalid_post_master_fx",
                    location="post_master_fx",
                    message=(
                        "post_master_fx must be an FXChain or None, "
                        f"got {type(effective_post).__name__}."
                    ),
                    hint="Pass an FXChain instance or None for post_master_fx.",
                )

        # 1b. Tuning & master mix parameter validation
        from vibewhl.assembly._session_mix_helpers import validate_session_tuning

        validate_session_tuning(report, self.tuning)
        _val_h.validate_session_mix_params_helper(self, report)
        _val_h.validate_channel_delays_and_offsets_helper(self, report)
        _val_h.validate_control_room_helper(self, report)

        non_aux_buses = sorted(name for name, b in self.buses.items() if not b.is_aux)
        all_buses = sorted(self.buses.keys())
        all_tracks = sorted(self.tracks.keys())

        # 2. Track routing, sends, and pattern instruments
        from vibewhl.assembly._session_multiout import validate_multiout_tracks

        validate_multiout_tracks(
            cast("Session", self), report, non_aux_buses, all_buses
        )
        for name, track in self.tracks.items():
            if track.bus != "master":
                if track.bus not in self.buses:
                    avail = ", ".join(["master", *non_aux_buses])
                    report.add_error(
                        code="unknown_track_bus",
                        location=f"track:{name}.bus",
                        message=format_unknown_name_error(
                            f"Track '{name}' routes to unknown bus",
                            track.bus,
                            ["master", *non_aux_buses],
                        ),
                        hint=f"Call add_bus('{track.bus}') or route to one of: {avail}.",
                    )
                elif self.buses[track.bus].is_aux:
                    avail = ", ".join(["master", *non_aux_buses])
                    report.add_error(
                        code="aux_track_bus_target",
                        location=f"track:{name}.bus",
                        message=(
                            f"Track '{name}' cannot route its main output to aux bus "
                            f"'{track.bus}'."
                        ),
                        hint=(
                            f"Send to '{track.bus}' via sends={{'{track.bus}': -6.0}} "
                            f"and set bus to one of: {avail}."
                        ),
                    )

            try:
                track_sends = _normalize_sends(track.sends)
            except (TypeError, ValueError) as exc:
                report.add_error(
                    code="invalid_track_send",
                    location=f"track:{name}.sends",
                    message=str(exc),
                    hint="Pass sends as dict[str, float | SendRoute] or list[SendRoute].",
                )
                track_sends = {}
            for send in track_sends.values():
                if send.target not in self.buses and not (
                    send.sidechain_only and send.target in self.tracks
                ):
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_track_send",
                        location=f"track:{name}.sends.{send.target}",
                        message=format_unknown_name_error(
                            f"Track '{name}' sends to unknown bus",
                            send.target,
                            all_buses,
                        ),
                        hint=(
                            f"Call add_aux('{send.target}') / add_bus('{send.target}') "
                            f"or choose from: {avail}."
                        ),
                    )

            clips = self._merged_clips(track)
            _val_h.validate_audio_clips_helper(name, clips, report)
            live_pattern_clips = [
                c
                for c in clips
                if isinstance(c, PatternClip)
                and not c.mute
                and float(c.start_beat) < total_beats
                and self.playlist.sections.has_unmuted_overlap(
                    float(c.start_beat), min(float(c.end_beat), total_beats)
                )
            ]
            if live_pattern_clips and track.instrument is None:
                report.add_error(
                    code="missing_pattern_instrument",
                    location=f"track:{name}.instrument",
                    message=(
                        f"Track '{name}' has {len(live_pattern_clips)} live PatternClip(s) "
                        "but no instrument."
                    ),
                    hint="Pass instrument= to add_track() or add_instrument_track().",
                )
            elif live_pattern_clips and track.instrument is not None:
                if hasattr(track.instrument, "validate") and callable(
                    track.instrument.validate
                ):
                    report.extend(
                        track.instrument.validate(location=f"track:{name}.instrument")
                    )
                from vibewhl.assembly._session_mix_helpers import (
                    warn_unsupported_note_expressions,
                )

                warn_unsupported_note_expressions(
                    report, name, track.instrument, live_pattern_clips
                )

            if track.midi_fx is not None:
                if hasattr(track.midi_fx, "validate") and callable(
                    track.midi_fx.validate
                ):
                    report.extend(
                        track.midi_fx.validate(location=f"track:{name}.midi_fx")
                    )
                else:
                    report.add_error(
                        code="invalid_track_midi_fx",
                        location=f"track:{name}.midi_fx",
                        message=(
                            f"Track '{name}' midi_fx must be a MidiFXChain, MidiFXRack, or None, "
                            f"got {type(track.midi_fx).__name__}."
                        ),
                        hint="Pass a MidiFXChain, MidiFXRack, or None for track midi_fx.",
                    )

            for clip_idx, clip in enumerate(clips):
                if (
                    isinstance(clip, PatternClip)
                    and not clip.mute
                    and clip.midi_fx is not None
                ):
                    if hasattr(clip.midi_fx, "validate") and callable(
                        clip.midi_fx.validate
                    ):
                        report.extend(
                            clip.midi_fx.validate(
                                location=f"track:{name}.clips[{clip_idx}].midi_fx"
                            )
                        )
                    else:
                        report.add_error(
                            code="invalid_clip_midi_fx",
                            location=f"track:{name}.clips[{clip_idx}].midi_fx",
                            message=(
                                f"PatternClip[{clip_idx}] midi_fx on track '{name}' must be a "
                                f"MidiFXChain, MidiFXRack, or None, got {type(clip.midi_fx).__name__}."
                            ),
                            hint="Pass a MidiFXChain, MidiFXRack, or None for PatternClip.midi_fx.",
                        )

            if track.fx is not None:
                if isinstance(track.fx, FXChain):
                    report.extend(track.fx.validate(location=f"track:{name}.fx"))
                else:
                    report.add_error(
                        code="invalid_track_fx",
                        location=f"track:{name}.fx",
                        message=(
                            f"Track '{name}' fx must be an FXChain or None, "
                            f"got {type(track.fx).__name__}."
                        ),
                        hint="Pass an FXChain instance or None for track fx.",
                    )

            if track.freeze_state is not None and timeline_valid:
                fs = track.freeze_state
                cur_total = self.total_samples
                cur_tl_sig = timeline_signature(cast("Session", self))
                if fs.num_samples != cur_total or (
                    fs.timeline_signature is not None
                    and fs.timeline_signature != cur_tl_sig
                ):
                    report.add_warning(
                        code="stale_frozen_track",
                        location=f"track:{name}",
                        message=(
                            f"Frozen track '{name}' (mode={fs.mode!r}, {fs.num_samples} samples) "
                            f"does not match current Session timeline ({cur_total} samples)."
                        ),
                        hint=f"Call freeze_track('{name}') to refresh or unfreeze_track('{name}').",
                    )
                elif fs.fingerprint is not None:
                    cur_fp = track_freeze_fingerprint(
                        cast("Session", self), track, fs.mode
                    )
                    validated_fps = getattr(
                        self, "_last_validated_freeze_fingerprints", None
                    )
                    if isinstance(validated_fps, dict):
                        validated_fps[name] = (id(fs), cur_fp)
                    if fs.fingerprint != cur_fp:
                        report.add_warning(
                            code="stale_frozen_track",
                            location=f"track:{name}",
                            message=(
                                f"Frozen track '{name}' (mode={fs.mode!r}) has modified source/FX "
                                "inputs since it was frozen."
                            ),
                            hint=f"Call freeze_track('{name}') to refresh or unfreeze_track('{name}').",
                        )
                if fs.cache_path is not None and not fs.cache_path.is_file():
                    report.add_warning(
                        code="missing_freeze_cache",
                        location=f"track:{name}",
                        message=(
                            f"Disk cache file '{fs.cache_path}' for frozen track '{name}' "
                            "is missing."
                        ),
                        hint=f"Call freeze_track('{name}') to regenerate the cached stem.",
                    )

        # 3. Bus output_bus and sends
        for b_name, bus in self.buses.items():
            if (
                bus.output_bus is not None
                and bus.output_bus != "master"
                and bus.output_bus not in self.buses
            ):
                avail = ", ".join(["master", *all_buses])
                report.add_error(
                    code="unknown_bus_output",
                    location=f"bus:{b_name}.output_bus",
                    message=(
                        f"Bus '{b_name}' routes to unknown Bus '{bus.output_bus}'."
                    ),
                    hint=f"Call add_bus('{bus.output_bus}') or route to one of: {avail}.",
                )
            try:
                bus_sends = _normalize_sends(bus.sends)
            except (TypeError, ValueError) as exc:
                report.add_error(
                    code="invalid_bus_send",
                    location=f"bus:{b_name}.sends",
                    message=str(exc),
                    hint="Pass sends as dict[str, float | SendRoute] or list[SendRoute].",
                )
                bus_sends = {}
            for send in bus_sends.values():
                if send.target != "master" and send.target not in self.buses:
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_bus_send",
                        location=f"bus:{b_name}.sends.{send.target}",
                        message=format_unknown_name_error(
                            f"Bus '{b_name}' sends to unknown Bus",
                            send.target,
                            ["master", *all_buses],
                        ),
                        hint=(
                            f"Call add_aux('{send.target}') / add_bus('{send.target}') "
                            f"or choose from: {avail}."
                        ),
                    )
            if bus.fx is not None:
                if isinstance(bus.fx, FXChain):
                    report.extend(bus.fx.validate(location=f"bus:{b_name}.fx"))
                else:
                    report.add_error(
                        code="invalid_bus_fx",
                        location=f"bus:{b_name}.fx",
                        message=(
                            f"Bus '{b_name}' fx must be an FXChain or None, "
                            f"got {type(bus.fx).__name__}."
                        ),
                        hint="Pass an FXChain instance or None for bus fx.",
                    )

        # 4. Sidechain routes (unknown targets/triggers and bus-to-track sidechains)
        sc_candidates = sorted(set(all_tracks) | set(all_buses))
        valid_sc_names = ", ".join(sc_candidates) or "(none)"

        # 3b. MixLinkGroup member validation
        _val_h.validate_link_groups_helper(
            self.link_groups,
            self.tracks,
            self.buses,
            sc_candidates=sc_candidates,
            valid_sc_names=valid_sc_names,
            report=report,
        )
        for idx, route in enumerate(self.sidechains):
            trig_k, trig_v = self._parse_trigger_spec(
                route.trigger,
                trigger_tap=route.trigger_tap,
                default_track_tap="post_fx",
            )
            trigger_ok = (
                trig_k in ("pre_fx", "post_fx") and str(trig_v) in self.tracks
            ) or (trig_k == "bus" and str(trig_v) in self.buses)
            if self._resolve_sidechain_target_node(route.target) is None:
                report.add_error(
                    code="unknown_sidechain_target",
                    location=f"sidechain[{idx}].target",
                    message=format_unknown_name_error(
                        "Sidechain target", route.target, sc_candidates
                    ),
                    hint=f"Use an existing Track or Bus name: {valid_sc_names}.",
                )
            if not trigger_ok:
                report.add_error(
                    code="unknown_sidechain_trigger",
                    location=f"sidechain[{idx}].trigger",
                    message=format_unknown_name_error(
                        "Sidechain trigger", route.trigger, sc_candidates
                    ),
                    hint=f"Use an existing Track or Bus name: {valid_sc_names}.",
                )

        # 5. Modulations (session, track, bus, and non-legacy AutomationClips)
        bus_mod_send_edges: list[tuple[str, str]] = []

        def _check_modulation(
            ctx_kind: str | None,
            ctx_owner: str | None,
            route: ModulationRoute,
            location: str,
        ) -> None:
            if not route.enabled:
                return
            if route.source is None:
                report.add_error(
                    code="missing_modulation_source",
                    location=f"{location}.source",
                    message=f"Modulation route for '{route.target}' has no source.",
                    hint="Provide an LFO, EnvelopeFollower, ADSRModulator, MacroKnob, or AutomationLane.",
                )
            if route.mode is not None and route.mode not in (
                "add",
                "replace",
                "multiply",
            ):
                report.add_error(
                    code="invalid_modulation_mode",
                    location=f"{location}.mode",
                    message=(
                        f"Unknown modulation mode '{route.mode}' on '{route.target}'."
                    ),
                    hint="Use one of: add, replace, multiply.",
                )
            resolved_src = (
                self.modulators.get(route.source)
                if isinstance(route.source, str)
                else route.source
            )
            if isinstance(resolved_src, EnvelopeFollower) and route.trigger is None:
                report.add_warning(
                    code="unkeyed_envelope_follower",
                    location=f"{location}.trigger",
                    message=f"EnvelopeFollower route for '{route.target}' has trigger=None and will evaluate to silence.",
                    hint="Pass trigger='<track_or_bus_name>' or an AudioBuffer to drive the EnvelopeFollower.",
                )
            import numpy as np

            if route.trigger is not None and not isinstance(
                route.trigger, (AudioBuffer, np.ndarray)
            ):
                if isinstance(route.trigger, str):
                    trig_kind, trig_name = self._parse_trigger_spec(
                        route.trigger, trigger_tap=route.trigger_tap
                    )
                    if trig_kind == "unknown":
                        avail_nodes = ", ".join(all_tracks + all_buses) or "(none)"
                        report.add_error(
                            code="unknown_modulation_trigger",
                            location=f"{location}.trigger",
                            message=(
                                f"Modulation route for '{route.target}' references unknown "
                                f"trigger '{route.trigger}'."
                            ),
                            hint=f"Pass an AudioBuffer or an existing Track/Bus name: {avail_nodes}.",
                        )
                    elif (
                        trig_kind in ("pre_fx", "post_fx")
                        and trig_name not in self.tracks
                    ):
                        avail_nodes = ", ".join(all_tracks + all_buses) or "(none)"
                        report.add_error(
                            code="unknown_modulation_trigger",
                            location=f"{location}.trigger",
                            message=(
                                f"Modulation route for '{route.target}' references unknown "
                                f"trigger Track '{trig_name}'."
                            ),
                            hint=f"Pass an AudioBuffer or an existing Track/Bus name: {avail_nodes}.",
                        )
                    elif trig_kind == "bus" and trig_name not in self.buses:
                        avail_nodes = ", ".join(all_tracks + all_buses) or "(none)"
                        report.add_error(
                            code="unknown_modulation_trigger",
                            location=f"{location}.trigger",
                            message=(
                                f"Modulation route for '{route.target}' references unknown "
                                f"trigger Bus '{trig_name}'."
                            ),
                            hint=f"Pass an AudioBuffer or an existing Track/Bus name: {avail_nodes}.",
                        )
                else:
                    report.add_error(
                        code="invalid_modulation_trigger",
                        location=f"{location}.trigger",
                        message=(
                            f"Modulation trigger for '{route.target}' must be a Track/Bus name, "
                            f"AudioBuffer, or None; got {type(route.trigger).__name__}."
                        ),
                        hint="Pass a Track/Bus name string, an AudioBuffer, or None.",
                    )
            try:
                okind, owner, cat, extra = self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                    allow_faust_compile=False,
                    post_master_fx=valid_post_fx,
                )
            except ValueError as exc:
                report.add_error(
                    code="invalid_modulation_target",
                    location=f"{location}.target",
                    message=str(exc),
                    hint="Check target owner name, FX stage index/name, and parameter name.",
                )
                return
            if isinstance(route.source, MacroKnob) and route.source.routes:
                try:
                    route.source._find_route(route.target)
                except MacroRouteDisabledError:
                    pass
                except KeyError:
                    defined = ", ".join(r.target for r in route.source.routes)
                    report.add_error(
                        code="unmapped_macro_target",
                        location=f"{location}.target",
                        message=(
                            f"MacroKnob '{route.source.name}' has no route matching "
                            f"target '{route.target}'."
                        ),
                        hint=f"Map '{route.target}' on the MacroKnob or target one of: {defined}.",
                    )
            if cat == "send":
                send_dst = str(extra)
                if send_dst not in self.buses:
                    avail = ", ".join(all_buses) or "(none)"
                    report.add_error(
                        code="unknown_modulation_send_target",
                        location=f"{location}.target",
                        message=(
                            f"Modulation target '{route.target}' references unknown send "
                            f"destination Bus '{send_dst}'."
                        ),
                        hint=(
                            f"Call add_aux('{send_dst}') / add_bus('{send_dst}') "
                            f"or target an existing Bus: {avail}."
                        ),
                    )
                elif okind == "bus":
                    bus_mod_send_edges.append((owner, send_dst))

        for idx, mod_route in enumerate(self.modulations):
            _check_modulation(None, None, mod_route, f"modulation[{idx}]")
        for tname, track in self.tracks.items():
            for idx, mod_route in enumerate(track.modulations):
                _check_modulation(
                    "track", tname, mod_route, f"track:{tname}.modulations[{idx}]"
                )
        for bname, bus in self.buses.items():
            for idx, mod_route in enumerate(bus.modulations):
                _check_modulation(
                    "bus", bname, mod_route, f"bus:{bname}.modulations[{idx}]"
                )
        for tname, track in self.tracks.items():
            for idx, ac in enumerate(self._merged_clips(track)):
                if not isinstance(ac, AutomationClip) or ac.mute:
                    continue
                if not self.playlist.sections.has_unmuted_overlap(
                    float(ac.start_beat), float(ac.end_beat)
                ):
                    continue
                target_raw = ac.target.strip()
                if self._legacy_clip_category(tname, target_raw) is not None:
                    continue
                if not ac.lane.points:
                    continue
                _check_modulation(
                    "track",
                    tname,
                    ModulationRoute(target=target_raw, source=ac.lane),
                    f"track:{tname}.clips[{idx}]",
                )

        # 6. Bus DAG cycle detection (using valid bus edges so all issues are reported together)
        if self.buses:
            names = list(self.buses)
            index = {n: i for i, n in enumerate(names)}
            adj: dict[str, set[str]] = {n: set() for n in names}
            deps: dict[str, set[str]] = {n: set() for n in names}
            self_loops: set[str] = set()

            def _add_valid_edge(src: str, dst: str) -> None:
                if src not in self.buses or dst not in self.buses:
                    return
                if src == dst:
                    self_loops.add(src)
                    return
                if dst not in adj[src]:
                    adj[src].add(dst)
                    deps[dst].add(src)

            for b_name, bus in self.buses.items():
                if bus.output_bus is not None and bus.output_bus != "master":
                    _add_valid_edge(b_name, str(bus.output_bus))
                b_sends: Iterable[SendRoute]
                try:
                    b_sends = _normalize_sends(bus.sends).values()
                except TypeError:
                    b_sends = ()
                for send in b_sends:
                    if send.target in self.buses:
                        _add_valid_edge(b_name, send.target)
            for src, dst in bus_mod_send_edges:
                _add_valid_edge(src, dst)
            for route in self.sidechains:
                if route.target in self.buses and route.trigger in self.buses:
                    _add_valid_edge(route.trigger, route.target)

            for node in sorted(self_loops, key=lambda x: index[x]):
                report.add_error(
                    code="bus_routing_cycle",
                    location=f"bus:{node}",
                    message=f"Bus routing cycle detected: {node} -> {node}.",
                    hint="Remove the self-referencing output_bus, send, or sidechain edge.",
                )

            result = topological_sort_with_cycle(
                names,
                adj,
                deps,
                priority=lambda n: 1 if self.buses[n].is_aux else 0,
            )
            if result.cycle is not None:
                cycle_desc = " -> ".join(result.cycle)
                report.add_error(
                    code="bus_routing_cycle",
                    location="buses",
                    message=f"Bus routing cycle detected: {cycle_desc}.",
                    hint="Break the cycle in Bus.output_bus, Bus.sends, or bus sidechains.",
                )

        # 6b. Unified Track/Bus/Sidechain/Modulator DAG cycle check
        _val_h.validate_take_lanes(
            self.playlist,
            report,
            track_names=self.tracks.keys(),
            tracks=self.tracks,
            link_groups=self.link_groups,
        )
        if not report.errors and timeline_valid:
            try:
                self._render_order(tl)
            except ValueError as exc:
                if "cycle" in str(exc).lower():
                    report.add_error(
                        code="routing_cycle",
                        location="routing",
                        message=str(exc),
                        hint="Break the cycle across tracks, buses, sidechains, or modulator triggers.",
                    )

        # 6c. Validate 3D spatial placements
        spatial_map = getattr(self, "_spatial_placements", None)
        if isinstance(spatial_map, Mapping):
            for sp_track, sp_cfg in spatial_map.items():
                if sp_track not in self.tracks:
                    report.add_error(
                        code="unknown_spatial_track",
                        location=f"spatial_placements.{sp_track}",
                        message=f"Spatial placement references unknown track '{sp_track}'.",
                        hint="Remove the stale spatial placement or add the track first.",
                    )
                    continue
                if not isinstance(sp_cfg, Mapping):
                    report.add_error(
                        code="invalid_spatial_placement",
                        location=f"spatial_placements.{sp_track}",
                        message=f"Spatial placement for track '{sp_track}' must be a mapping.",
                    )
                    continue
                role_val = str(sp_cfg.get("role", "object")).strip().lower()
                if role_val not in ("bed", "object"):
                    report.add_error(
                        code="invalid_spatial_role",
                        location=f"spatial_placements.{sp_track}.role",
                        message=f"Invalid spatial role {sp_cfg.get('role')!r} for track '{sp_track}'.",
                        hint="Use 'object' or 'bed'.",
                    )
                for coord_key in (
                    "azimuth_deg",
                    "elevation_deg",
                    "distance_m",
                    "lfe_send",
                ):
                    raw_v = sp_cfg.get(
                        coord_key, 0.0 if coord_key != "distance_m" else 1.0
                    )
                    try:
                        fv = float(raw_v)
                    except (TypeError, ValueError):
                        fv = float("nan")
                    if not math.isfinite(fv):
                        report.add_error(
                            code="invalid_spatial_coordinate",
                            location=f"spatial_placements.{sp_track}.{coord_key}",
                            message=f"Spatial {coord_key} for track '{sp_track}' must be finite, got {raw_v!r}.",
                        )
                    elif coord_key == "distance_m" and fv <= 0.0:
                        report.add_error(
                            code="invalid_spatial_distance",
                            location=f"spatial_placements.{sp_track}.distance_m",
                            message=f"Spatial distance_m for track '{sp_track}' must be > 0, got {fv}.",
                        )
                    elif coord_key == "lfe_send" and not (0.0 <= fv <= 1.0):
                        report.add_error(
                            code="invalid_spatial_lfe_send",
                            location=f"spatial_placements.{sp_track}.lfe_send",
                            message=f"Spatial lfe_send for track '{sp_track}' must be in [0.0, 1.0], got {fv}.",
                        )

        # 7. Export, WAV, curve, metadata, and M4A / ffmpeg preflight
        _val_h.validate_export_options_helper(
            report,
            clip_guard=clip_guard,
            dither=dither,
            report_curve_mode=report_curve_mode,
        )

        from vibewhl.assembly._render_plan import validate_session_exports

        validate_session_exports(
            self,
            report,
            export_m4a=export_m4a,
            m4a_bitrate=m4a_bitrate,
            m4a_codec=m4a_codec,
            m4a_max_peak_dbfs=m4a_max_peak_dbfs,
            exports=exports,
            metadata=metadata,
            include_metadata=include_metadata,
        )

        return report
