"""Session mixin: _SessionValidationMixin."""

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from vibewhl.assembly._session_freeze import (
    timeline_signature,
    track_freeze_fingerprint,
)
from vibewhl.assembly._session_models import (
    ModulationRoute,
    _normalize_sends,
)
from vibewhl.core._dag import topological_sort_with_cycle
from vibewhl.core._suggestions import format_unknown_name_error
from vibewhl.core.analysis import (
    CurveMode,
    _validate_curve_options,
)
from vibewhl.core.buffer import (
    AudioBuffer,
    ClipGuard,
    _validate_wav_export_options,
    validate_m4a_export,
)
from vibewhl.core.dither import DitherMode, normalize_dither_mode
from vibewhl.core.export import ExportConfig, ExportFormat, ExportMetadata
from vibewhl.core.playlist import (
    AutomationClip,
    PatternClip,
)
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import (
    MasterLook,
    resolve_master_look,
)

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
        master_look: str | MasterLook | FXChain | None = None,
        master_chain: FXChain | None = None,
        post_master_fx: FXChain | None = None,
        report_curve_mode: CurveMode = "full",
        export_m4a: bool = False,
        m4a_bitrate: str = "320k",
        m4a_codec: str = "aac",
        m4a_max_peak_dbfs: float | None = None,
        dither: DitherMode = "auto",
        clip_guard: ClipGuard = "warn",
        exports: ExportConfig | Sequence[ExportConfig] | None = None,
        metadata: ExportMetadata | Mapping[str, Any] | None = None,
        include_metadata: bool = True,
    ) -> ValidationReport:
        """Preflight-validate Session routing, chains, racks, instruments, and exports.

        Performs zero Faust compilation, zero audio synthesis, and zero disk writes.
        """
        report = ValidationReport()
        tl = self.timeline
        total_beats = float(self.bars) * float(tl.beats_per_bar)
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

        # 1b. Tuning validation
        if self.tuning is not None:
            has_note_to_hz = callable(getattr(self.tuning, "note_to_hz", None))
            if not has_note_to_hz and not callable(self.tuning):
                report.add_error(
                    code="invalid_tuning",
                    location="tuning",
                    message=(
                        "Session 'tuning' must expose a callable .note_to_hz(pitch) "
                        f"method or be a callable(pitch)->hz, got {type(self.tuning).__name__}."
                    ),
                    hint=(
                        "Pass a TuningSystem (e.g. TuningSystem.preset('24-TET')), "
                        "an object implementing TuningProtocol, a callable(midi_note)->hz, or None."
                    ),
                )

        non_aux_buses = sorted(name for name, b in self.buses.items() if not b.is_aux)
        all_buses = sorted(self.buses.keys())
        all_tracks = sorted(self.tracks.keys())

        # 2. Track routing, sends, and pattern instruments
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
            except TypeError as exc:
                report.add_error(
                    code="invalid_track_send",
                    location=f"track:{name}.sends",
                    message=str(exc),
                    hint="Pass sends as dict[str, float | SendRoute] or list[SendRoute].",
                )
                track_sends = {}
            for send in track_sends.values():
                if send.target not in self.buses:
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
                from vibewhl.instruments.protocol import note_active_expressions

                active_exprs: set[str] = set()
                for clip in live_pattern_clips:
                    if isinstance(clip, PatternClip):
                        for note in clip.pattern.notes:
                            active_exprs.update(note_active_expressions(note))
                if active_exprs:
                    sup_fn = getattr(
                        track.instrument, "supported_note_expressions", None
                    )
                    supported = set(sup_fn()) if callable(sup_fn) else set()
                    unsupported = sorted(active_exprs - supported)
                    if unsupported:
                        report.add_warning(
                            code="unsupported_note_expression",
                            location=f"track:{name}.instrument",
                            message=(
                                f"Track '{name}' ({type(track.instrument).__name__}) does not "
                                f"support active per-note expression field(s): "
                                f"{', '.join(unsupported)}."
                            ),
                            hint=(
                                "Switch to an ExpressiveInstrumentMixin engine or implement "
                                "supported_note_expressions() on this custom instrument."
                            ),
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
                            f"Track '{name}' midi_fx must be a MidiFXChain or None, "
                            f"got {type(track.midi_fx).__name__}."
                        ),
                        hint="Pass a MidiFXChain instance or None for track midi_fx.",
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
                                f"MidiFXChain or None, got {type(clip.midi_fx).__name__}."
                            ),
                            hint="Pass a MidiFXChain instance or None for PatternClip.midi_fx.",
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

            if track.freeze_state is not None:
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
                elif (
                    fs.fingerprint is not None
                    and fs.fingerprint
                    != track_freeze_fingerprint(cast("Session", self), track, fs.mode)
                ):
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
            except TypeError as exc:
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
        for idx, route in enumerate(self.sidechains):
            target_is_track = route.target in self.tracks
            target_is_bus = route.target in self.buses
            trigger_is_track = route.trigger in self.tracks
            trigger_is_bus = route.trigger in self.buses

            if not (target_is_track or target_is_bus):
                report.add_error(
                    code="unknown_sidechain_target",
                    location=f"sidechain[{idx}].target",
                    message=format_unknown_name_error(
                        "Sidechain target",
                        route.target,
                        sc_candidates,
                    ),
                    hint=f"Use an existing Track or Bus name: {valid_sc_names}.",
                )
            if not (trigger_is_track or trigger_is_bus):
                report.add_error(
                    code="unknown_sidechain_trigger",
                    location=f"sidechain[{idx}].trigger",
                    message=format_unknown_name_error(
                        "Sidechain trigger",
                        route.trigger,
                        sc_candidates,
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
            if route.trigger is not None and not isinstance(route.trigger, AudioBuffer):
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
        if not report.errors:
            try:
                self._render_order(self.timeline)
            except ValueError as exc:
                if "cycle" in str(exc).lower():
                    report.add_error(
                        code="routing_cycle",
                        location="routing",
                        message=str(exc),
                        hint="Break the cycle across tracks, buses, sidechains, or modulator triggers.",
                    )

        # 7. Export, WAV, curve, metadata, and M4A / ffmpeg preflight
        try:
            _validate_wav_export_options(clip_guard, "auto")
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_clip_guard",
                location="export.clip_guard",
                message=str(exc),
                hint="Use one of: limit, none, raise, warn.",
            )
        try:
            normalize_dither_mode(dither)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_dither_mode",
                location="export.dither",
                message=str(exc),
                hint="Use one of: auto, tpdf, none.",
            )
        try:
            _validate_curve_options(report_curve_mode)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_report_curve_mode",
                location="report.curve_mode",
                message=str(exc),
                hint="Use one of: full, downsampled, none.",
            )

        checked_m4a: set[tuple[str, str, float | None]] = set()

        def _check_m4a(
            *,
            bitrate: str,
            codec: str,
            max_peak_dbfs: float | None,
            location: str,
        ) -> None:
            key = (str(bitrate), str(codec), max_peak_dbfs)
            if key in checked_m4a:
                return
            checked_m4a.add(key)
            try:
                validate_m4a_export(
                    bitrate=bitrate,
                    codec=codec,
                    max_peak_dbfs=max_peak_dbfs,
                )
            except (ValueError, TypeError) as exc:
                report.add_error(
                    code="invalid_m4a_export_option",
                    location=location,
                    message=str(exc),
                    hint=(
                        "Pass a valid bitrate (e.g. '320k'), codec (e.g. 'aac'), "
                        "and finite max_peak_dbfs or None."
                    ),
                )
            except RuntimeError as exc:
                report.add_error(
                    code="missing_ffmpeg",
                    location=location,
                    message=str(exc),
                    hint=(
                        "Provide an optional host 'ffmpeg' binary on PATH for opt-in M4A export, "
                        "or set export_m4a=False to use zero-dependency WAV/FLAC/AIFF/OGG/MP3 export."
                    ),
                )

        if export_m4a:
            _check_m4a(
                bitrate=m4a_bitrate,
                codec=m4a_codec,
                max_peak_dbfs=m4a_max_peak_dbfs,
                location="export.m4a",
            )

        if exports is not None or metadata is not None:
            metadata_ok = True
            if metadata is not None:
                try:
                    ExportMetadata.coerce(metadata)
                except (ValueError, TypeError) as exc:
                    metadata_ok = False
                    report.add_error(
                        code="invalid_export_metadata",
                        location="export.metadata",
                        message=str(exc),
                        hint=(
                            "Pass an ExportMetadata, a mapping with supported keys "
                            "(album, artist, bpm, comment, title), or None."
                        ),
                    )

            try:
                mix_plan, stem_plan, bus_plan = self._resolve_export_plan(
                    exports=exports,
                    export_m4a=export_m4a,
                    m4a_bitrate=m4a_bitrate,
                    metadata=metadata if metadata_ok else None,
                    include_metadata=include_metadata,
                )
            except (ValueError, TypeError) as exc:
                report.add_error(
                    code="invalid_export_plan",
                    location="export.exports",
                    message=str(exc),
                    hint=(
                        "Pass an ExportConfig or non-empty sequence of ExportConfig "
                        "with unique non-reserved filenames."
                    ),
                )
                # Still inspect any ExportFormat.M4A entries so codec/ffmpeg issues report together.
                raw_cfgs: list[ExportConfig] = []
                if isinstance(exports, ExportConfig):
                    raw_cfgs = [exports]
                elif isinstance(exports, Sequence) and not isinstance(
                    exports, (str, bytes)
                ):
                    raw_cfgs = [c for c in exports if isinstance(c, ExportConfig)]
                for idx, cfg in enumerate(raw_cfgs):
                    if cfg.format == ExportFormat.M4A:
                        _check_m4a(
                            bitrate=str(cfg.resolved_quality or m4a_bitrate),
                            codec=m4a_codec,
                            max_peak_dbfs=m4a_max_peak_dbfs,
                            location=f"export.exports[{idx}]",
                        )
            else:
                for _, filename, cfg, _ in (*mix_plan, *stem_plan, *bus_plan):
                    if cfg.format == ExportFormat.M4A:
                        _check_m4a(
                            bitrate=str(cfg.resolved_quality or m4a_bitrate),
                            codec=m4a_codec,
                            max_peak_dbfs=m4a_max_peak_dbfs,
                            location=f"export.m4a({filename})",
                        )

        return report
