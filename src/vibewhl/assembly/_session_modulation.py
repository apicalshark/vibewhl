"""Session mixin: _SessionModulationMixin."""

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from vibewhl.assembly._session_models import (
    ModulationRoute,
    SidechainRoute,
    _normalize_sends,
)
from vibewhl.core.buffer import (
    AudioBuffer,
)
from vibewhl.core.modulation import (
    LFO,
    ADSRModulator,
    EnvelopeFollower,
    ExpressionModulator,
    KeytrackModulator,
    MacroKnob,
    MacroRouteDisabledError,
    ModulatorRoute,
    NoteRandomModulator,
    VelocityModulator,
    evaluate_modulation_graph_with_params,
    evaluate_modulator,
    notes_to_gate_array,
)
from vibewhl.core.playlist import (
    AutomationClip,
)
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effects import dynamic_eq
from vibewhl.fx.routing import multiband_sidechain_duck, sidechain_duck

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


_NOTE_MOD_TYPES = (
    VelocityModulator,
    KeytrackModulator,
    NoteRandomModulator,
    ExpressionModulator,
)


class _SessionModulationMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def _track_note_context(
        self, track_name: str, tl: Timeline, total: int
    ) -> tuple[list[NoteEvent], list[CCEvent], list[PitchBendEvent]]:
        """Return post-MIDI-FX ``(notes, cc_events, pitch_bends)`` for ``track_name``."""
        track = self.tracks.get(track_name)
        if track is None or total <= 0:
            return [], [], []
        return self._resolve_track_midi_events(
            track, tl, total_beats=tl.bars_to_beats(self.bars)
        )

    def _track_note_gate(
        self, track_name: str, tl: Timeline, total: int
    ) -> np.ndarray | None:
        """Build a sample-rate note gate array from post-MIDI-FX notes on ``track_name``."""
        notes, _, _ = self._track_note_context(track_name, tl, total)
        if not notes:
            return None
        return notes_to_gate_array(notes, tl, total)

    def _resolve_note_source_track(
        self,
        route_trigger: Any,
        owner_kind: str | None,
        owner: str | None,
        ctx_kind: str | None,
        ctx_owner: str | None,
        *,
        trigger_tap: str | None = None,
    ) -> str | None:
        """Resolve which track supplies note/CC/gate context for a modulation route."""
        if isinstance(route_trigger, str):
            trig_kind, trig_val = self._parse_trigger_spec(
                route_trigger, trigger_tap=trigger_tap
            )
            if trig_kind in ("pre_fx", "post_fx") and str(trig_val) in self.tracks:
                return str(trig_val)
            if route_trigger in self.tracks:
                return route_trigger
        if owner_kind == "track" and owner in self.tracks:
            return owner
        if ctx_kind == "track" and ctx_owner is not None and ctx_owner in self.tracks:
            return ctx_owner
        return None

    def _resolve_gate_for_route(
        self,
        route_trigger: Any,
        owner_kind: str | None,
        owner: str | None,
        ctx_kind: str | None,
        ctx_owner: str | None,
        tl: Timeline,
        total: int,
        *,
        trigger_tap: str | None = None,
    ) -> tuple[np.ndarray | None, Any]:
        """Resolve a gate array and cache identity for ADSR / retriggered LFO routes.

        Precedence: explicit array trigger -> explicit trigger track -> target track -> context track.
        """
        trig_kind, trig_val = self._parse_trigger_spec(
            route_trigger, trigger_tap=trigger_tap
        )
        if trig_kind == "array":
            return np.asarray(trig_val, dtype=np.float64), ("array", id(route_trigger))
        src_track = self._resolve_note_source_track(
            route_trigger,
            owner_kind,
            owner,
            ctx_kind,
            ctx_owner,
            trigger_tap=trigger_tap,
        )
        if src_track is not None:
            return self._track_note_gate(src_track, tl, total), ("track", src_track)
        return None, ("none",)

    def _parse_trigger_spec(
        self,
        trigger: Any,
        *,
        trigger_tap: str | None = None,
        default_track_tap: str = "pre_fx",
    ) -> tuple[str, Any]:
        """Classify a trigger reference into ``(kind, value)``."""
        if trigger is None:
            return "none", None
        if isinstance(trigger, AudioBuffer):
            return "buffer", trigger
        if isinstance(trigger, np.ndarray) or (
            isinstance(trigger, Sequence) and not isinstance(trigger, (str, bytes))
        ):
            return "array", trigger
        if isinstance(trigger, str):
            raw = trigger.strip()
            m = re.match(
                r"^(pre_fx|pre|post_fx|post|bus|aux|track):(.*)$",
                raw,
                flags=re.IGNORECASE,
            )
            if m:
                prefix = m.group(1).lower()
                name = m.group(2).strip()
                if prefix in ("pre_fx", "pre"):
                    return "pre_fx", name
                if prefix in ("post_fx", "post"):
                    return "post_fx", name
                if prefix in ("bus", "aux"):
                    return "bus", name
                return (trigger_tap or default_track_tap), name
            if trigger_tap == "bus":
                return "bus", raw
            if trigger_tap in ("pre_fx", "post_fx"):
                return trigger_tap, raw
            if raw in self.buses and raw not in self.tracks:
                return "bus", raw
            if raw in self.tracks:
                return default_track_tap, raw
            if raw in self.buses:
                return "bus", raw
            return "unknown", raw
        return "unknown", trigger

    def _trigger_buffer(
        self,
        trigger: Any,
        total: int,
        source_cache: dict[str, AudioBuffer] | None = None,
        tl: Timeline | None = None,
        *,
        rendered_post_fx: Mapping[str, AudioBuffer] | None = None,
        rendered_buses: Mapping[str, AudioBuffer] | None = None,
        rendered_stems: Mapping[str, AudioBuffer] | None = None,
        sidechain_trigger_accum: Mapping[str, AudioBuffer] | None = None,
        trigger_tap: str | None = None,
        default_track_tap: str = "pre_fx",
    ) -> AudioBuffer | None:
        kind, val = self._parse_trigger_spec(
            trigger, trigger_tap=trigger_tap, default_track_tap=default_track_tap
        )
        if kind in ("none", "array"):
            return None
        if kind == "buffer":
            return val.pad_or_trim(total)
        if kind == "bus":
            name = str(val)
            if sidechain_trigger_accum is not None and name in sidechain_trigger_accum:
                return sidechain_trigger_accum[name].pad_or_trim(total)
            if rendered_buses is not None and name in rendered_buses:
                return rendered_buses[name].pad_or_trim(total)
            return None
        if kind == "post_fx":
            name = str(val)
            if rendered_post_fx is not None and name in rendered_post_fx:
                return rendered_post_fx[name].pad_or_trim(total)
            if rendered_stems is not None and name in rendered_stems:
                return rendered_stems[name].pad_or_trim(total)
            return None
        if kind == "pre_fx":
            name = str(val)
            if name in self.tracks:
                if source_cache is not None and name in source_cache:
                    cached = source_cache[name]
                    if cached.num_samples == int(total):
                        return cached
                    return cached.pad_or_trim(total)
                track = self.tracks[name]
                if track.is_frozen and track.frozen_audio is not None:
                    buf = track.frozen_audio.pad_or_trim(total)
                    if source_cache is not None:
                        source_cache[name] = buf
                    return buf
                resolved_tl = tl if tl is not None else self.timeline
                buf = self._assemble_track_source(
                    track, resolved_tl, int(total)
                ).pad_or_trim(total)
                if source_cache is not None:
                    source_cache[name] = buf
                return buf
            return None
        return None

    @staticmethod
    def _apply_sidechain_route(
        target_buf: AudioBuffer,
        trigger_buf: AudioBuffer,
        route: SidechainRoute,
        total: int,
    ) -> AudioBuffer:
        if route.mode == "multiband":
            return multiband_sidechain_duck(
                target=target_buf,
                trigger=trigger_buf,
                threshold_db=route.threshold_db,
                ratio=route.ratio,
                max_depth_db=route.max_depth_db,
                attack_ms=route.attack_ms,
                release_ms=route.release_ms,
                low_hz=route.low_hz,
                high_hz=route.high_hz,
                key_hp_hz=route.key_hp_hz,
                key_lp_hz=route.key_lp_hz,
            ).pad_or_trim(total)
        if route.mode == "dynamic_eq":
            return dynamic_eq(
                target_buf,
                freq_hz=route.freq_hz,
                q=route.q,
                threshold_db=route.threshold_db,
                max_cut_db=route.max_cut_db,
                ratio=route.ratio,
                attack_ms=route.attack_ms,
                release_ms=route.release_ms,
                trigger=trigger_buf,
            ).pad_or_trim(total)
        return sidechain_duck(
            target=target_buf,
            trigger=trigger_buf,
            threshold_db=route.threshold_db,
            ratio=route.ratio,
            attack_ms=route.attack_ms,
            release_ms=route.release_ms,
        ).pad_or_trim(total)

    def _collect_modulation_entries(
        self,
        tl: Timeline,
        *,
        post_master_fx: FXChain | None = None,
    ) -> list[tuple[str | None, str | None, ModulationRoute]]:
        """Collect all session/Track/Bus modulation routes and universal AutomationClips."""
        entries: list[tuple[str | None, str | None, ModulationRoute]] = []
        for route in self.modulations:
            entries.append((None, None, route))
        for track in self.tracks.values():
            for route in track.modulations:
                entries.append(("track", track.name, route))
        for bus in self.buses.values():
            for route in bus.modulations:
                entries.append(("bus", bus.name, route))
        # Universal AutomationClip targets (legacy volume/pan handled in track loop).
        sections = self.playlist.sections
        for tname, track in self.tracks.items():
            for ac in self._merged_clips(track):
                if not isinstance(ac, AutomationClip) or ac.mute:
                    continue
                spans = sections.active_spans(float(ac.start_beat), float(ac.end_beat))
                if not spans:
                    continue
                target_raw = ac.target.strip()
                if self._legacy_clip_category(tname, target_raw) is not None:
                    continue
                if not ac.lane.points:
                    continue
                # Validate target early and choose additive dB semantics for trim/gain/fader.
                _, _, cat, _ = self._resolve_target(
                    target_raw,
                    default_owner_kind="track",
                    default_owner=tname,
                    post_master_fx=post_master_fx,
                )
                clip_mode: Literal["add", "replace"] = (
                    "add" if cat in ("gain_db", "trim_db", "fader_db") else "replace"
                )
                clip_start = float(ac.start_beat)
                for span_lo, span_hi in spans:
                    lane = ac.resolve_lane(
                        tl,
                        start_beat=span_lo - clip_start,
                        end_beat=span_hi - clip_start,
                    ).shift(span_lo)
                    if not lane.points:
                        continue
                    entries.append(
                        (
                            "track",
                            tname,
                            ModulationRoute(
                                target=target_raw,
                                source=lane,
                                depth=1.0,
                                mode=clip_mode,
                                sample_range=(
                                    tl.beats_to_samples(span_lo),
                                    tl.beats_to_samples(span_hi),
                                ),
                            ),
                        )
                    )
        return entries

    def _build_curves(
        self,
        tl: Timeline,
        total: int,
        source_cache: dict[str, AudioBuffer] | None = None,
        entries: list[tuple[str | None, str | None, ModulationRoute]] | None = None,
        post_master_fx: FXChain | None = None,
        *,
        rendered_post_fx: Mapping[str, AudioBuffer] | None = None,
        rendered_buses: Mapping[str, AudioBuffer] | None = None,
        rendered_stems: Mapping[str, AudioBuffer] | None = None,
        sidechain_trigger_accum: Mapping[str, AudioBuffer] | None = None,
        target_nodes: set[tuple[str, str]] | None = None,
    ) -> tuple[
        dict[tuple[Any, ...], np.ndarray],
        dict[tuple[str, str, int], dict[str, np.ndarray]],
    ]:
        """Evaluate all session/Track/Bus modulation and AutomationClip routes."""
        if entries is None:
            entries = self._collect_modulation_entries(
                tl, post_master_fx=post_master_fx
            )
        cache = source_cache if source_cache is not None else {}

        # 1. Partition modulator-targeted routes vs audio-node routes.
        mod_routes: list[ModulatorRoute] = []
        mod_route_meta: list[tuple[str | None, str | None, ModulationRoute]] = []
        audio_entries: list[
            tuple[str | None, str | None, ModulationRoute, tuple[str, str, str, Any]]
        ] = []
        for ctx_kind, ctx_owner, route in entries:
            if not route.enabled:
                continue
            if route.source is None:
                raise ValueError(f"Modulation route for '{route.target}' has no source")
            resolved = self._resolve_target(
                route.target,
                default_owner_kind=ctx_kind,
                default_owner=ctx_owner,
                post_master_fx=post_master_fx,
            )
            owner_kind, owner, category, extra = resolved
            if owner_kind == "mod":
                mr_gate: np.ndarray | None = None
                if isinstance(route.source, ADSRModulator) or (
                    isinstance(route.source, LFO) and route.source.retrigger
                ):
                    mr_gate, _ = self._resolve_gate_for_route(
                        route.trigger,
                        None,
                        None,
                        ctx_kind,
                        ctx_owner,
                        tl,
                        total,
                        trigger_tap=route.trigger_tap,
                    )
                mod_routes.append(
                    ModulatorRoute(
                        source=route.source,
                        target=owner,
                        param=str(extra),
                        depth=float(route.depth),
                        base=route.base,
                        mode=route.mode,
                        enabled=route.enabled,
                        min_value=route.min_value,
                        max_value=route.max_value,
                        target_key=route.target,
                        trigger=self._trigger_buffer(
                            route.trigger,
                            total,
                            source_cache=cache,
                            tl=tl,
                            rendered_post_fx=rendered_post_fx,
                            rendered_buses=rendered_buses,
                            rendered_stems=rendered_stems,
                            sidechain_trigger_accum=sidechain_trigger_accum,
                            trigger_tap=route.trigger_tap,
                        ),
                        gate=mr_gate,
                    )
                )
                mod_route_meta.append((ctx_kind, ctx_owner, route))
            else:
                audio_entries.append((ctx_kind, ctx_owner, route, resolved))

        # 2. Evaluate registered modulator graph topologically (with cycle detection).
        mod_curves: dict[str, np.ndarray] = {}
        mod_param_curves: dict[str, dict[str, np.ndarray]] = {}
        mod_by_id: dict[int, str] = {}
        if self.modulators or mod_routes:
            mod_registry: dict[str, Any] = dict(self.modulators)
            mod_triggers: dict[str, AudioBuffer | None] = {}
            mod_gates: dict[str, np.ndarray | None] = {}
            mod_note_contexts: dict[
                str,
                tuple[
                    Sequence[NoteEvent] | None,
                    Sequence[CCEvent] | None,
                    Sequence[PitchBendEvent] | None,
                ],
            ] = {}

            def _bind_mod_note_context(
                mname: str,
                mod_obj: Any,
                route_obj: ModulationRoute,
                okind: str | None,
                oowner: str | None,
                ckind: str | None,
                cowner: str | None,
            ) -> None:
                needs_gate = isinstance(mod_obj, ADSRModulator) or (
                    isinstance(mod_obj, LFO) and mod_obj.retrigger
                )
                needs_notes = isinstance(mod_obj, _NOTE_MOD_TYPES)
                if not needs_gate and not needs_notes:
                    return
                if needs_gate and mname not in mod_gates:
                    g_arr, _ = self._resolve_gate_for_route(
                        route_obj.trigger,
                        okind,
                        oowner,
                        ckind,
                        cowner,
                        tl,
                        total,
                        trigger_tap=route_obj.trigger_tap,
                    )
                    if g_arr is not None:
                        mod_gates[mname] = g_arr
                if needs_notes and mname not in mod_note_contexts:
                    src_track = self._resolve_note_source_track(
                        route_obj.trigger,
                        okind,
                        oowner,
                        ckind,
                        cowner,
                        trigger_tap=route_obj.trigger_tap,
                    )
                    if src_track is not None:
                        n_ev, cc_ev, pb_ev = self._track_note_context(
                            src_track, tl, total
                        )
                        mod_note_contexts[mname] = (n_ev, cc_ev, pb_ev)

            # Scan upstream ModulatorRoute sources so EnvelopeFollowers and note
            # modulators used only upstream in a ModulatorRoute still receive
            # their trigger / gate / note context.
            for mr, (ckind, cowner, raw_route) in zip(
                mod_routes, mod_route_meta, strict=True
            ):
                for mname, mod_obj in mod_registry.items():
                    if mr.source is mod_obj:
                        if (
                            isinstance(mod_obj, EnvelopeFollower)
                            and mr.trigger is not None
                            and mname not in mod_triggers
                        ):
                            mod_triggers[mname] = mr.trigger
                        _bind_mod_note_context(
                            mname, mod_obj, raw_route, None, None, ckind, cowner
                        )
            for ckind, cowner, route, (okind, owner, _, _) in audio_entries:
                for mname, mod_obj in mod_registry.items():
                    if route.source is mod_obj:
                        if (
                            isinstance(mod_obj, EnvelopeFollower)
                            and route.trigger is not None
                            and mname not in mod_triggers
                        ):
                            mod_triggers[mname] = self._trigger_buffer(
                                route.trigger,
                                total,
                                source_cache=cache,
                                tl=tl,
                                rendered_post_fx=rendered_post_fx,
                                rendered_buses=rendered_buses,
                                rendered_stems=rendered_stems,
                                sidechain_trigger_accum=sidechain_trigger_accum,
                                trigger_tap=route.trigger_tap,
                            )
                        _bind_mod_note_context(
                            mname, mod_obj, route, okind, owner, ckind, cowner
                        )
            mod_curves, mod_param_curves = evaluate_modulation_graph_with_params(
                mod_registry,
                mod_routes,
                tl,
                total,
                triggers=mod_triggers,
                gates=mod_gates,
                note_contexts=mod_note_contexts,
            )
            mod_by_id = {id(mod_obj): mname for mname, mod_obj in mod_registry.items()}

        per_route_mod_cache: dict[tuple[str, Any], np.ndarray] = {}
        curves: dict[tuple[Any, ...], np.ndarray] = {}
        for ctx_kind, ctx_owner, route, (
            owner_kind,
            owner,
            category,
            extra,
        ) in audio_entries:
            if target_nodes is not None and (owner_kind, owner) not in target_nodes:
                continue
            if category == "fx":
                if owner_kind == "track":
                    fx_chain = self.tracks[owner].fx
                elif owner_kind == "bus":
                    fx_chain = self.buses[owner].fx
                elif owner_kind == "post_master":
                    fx_chain = (
                        post_master_fx
                        if post_master_fx is not None
                        else self.post_master_fx
                    )
                else:
                    fx_chain = self.master_fx
                stage_index = int(extra[0])
                stage_param = str(extra[1])
                if (
                    fx_chain is not None
                    and 0 <= stage_index < len(fx_chain._stages)
                    and not fx_chain._stages[stage_index].enabled
                    and stage_param != "enabled"
                ):
                    continue
            key = (owner_kind, owner, category, extra)
            trigger_buf: AudioBuffer | None = None
            if not (
                isinstance(route.source, (ADSRModulator, *_NOTE_MOD_TYPES))
                or (isinstance(route.source, LFO) and route.source.retrigger)
            ):
                trigger_buf = self._trigger_buffer(
                    route.trigger,
                    total,
                    source_cache=cache,
                    tl=tl,
                    rendered_post_fx=rendered_post_fx,
                    rendered_buses=rendered_buses,
                    rendered_stems=rendered_stems,
                    sidechain_trigger_accum=sidechain_trigger_accum,
                    trigger_tap=route.trigger_tap,
                )
            gate_arr: np.ndarray | Sequence[float] | None = None
            gate_key: Any = ("none",)
            note_ev: Sequence[NoteEvent] | None = None
            cc_ev: Sequence[CCEvent] | None = None
            pb_ev: Sequence[PitchBendEvent] | None = None
            if isinstance(route.source, ADSRModulator) or (
                isinstance(route.source, LFO) and route.source.retrigger
            ):
                gate_arr, gate_key = self._resolve_gate_for_route(
                    route.trigger,
                    owner_kind,
                    owner,
                    ctx_kind,
                    ctx_owner,
                    tl,
                    total,
                    trigger_tap=route.trigger_tap,
                )
            if isinstance(route.source, _NOTE_MOD_TYPES):
                src_track = self._resolve_note_source_track(
                    route.trigger,
                    owner_kind,
                    owner,
                    ctx_kind,
                    ctx_owner,
                    trigger_tap=route.trigger_tap,
                )
                if src_track is not None:
                    note_ev, cc_ev, pb_ev = self._track_note_context(
                        src_track, tl, total
                    )
            mode = route.mode
            if mode is None:
                from vibewhl.core.automation import AutomationLane as _AL
                from vibewhl.core.modulation import MacroKnob as _MK

                mode = "replace" if isinstance(route.source, (_AL, _MK)) else "add"
            if mode not in ("add", "replace", "multiply"):
                raise ValueError(
                    f"Unknown modulation mode '{mode}'. Valid: add, replace, multiply"
                )
            src_mod_name = mod_by_id.get(id(route.source))
            if src_mod_name is not None and src_mod_name in mod_curves:
                if isinstance(route.source, EnvelopeFollower):
                    trig_key = (
                        ("buf", id(trigger_buf))
                        if trigger_buf is not None
                        else ("default",)
                    )
                    ck = (src_mod_name, trig_key)
                    if ck not in per_route_mod_cache:
                        if trigger_buf is not None:
                            per_route_mod_cache[ck] = route.source.evaluate(
                                tl,
                                total,
                                trigger=trigger_buf,
                                param_curves=mod_param_curves.get(src_mod_name) or None,
                            )
                        else:
                            per_route_mod_cache[ck] = mod_curves[src_mod_name]
                    ctrl = per_route_mod_cache[ck]
                elif isinstance(route.source, ADSRModulator) or (
                    isinstance(route.source, LFO) and route.source.retrigger
                ):
                    ck = (src_mod_name, gate_key)
                    if ck not in per_route_mod_cache:
                        if gate_arr is not None:
                            per_route_mod_cache[ck] = evaluate_modulator(
                                route.source,
                                tl,
                                total,
                                gate=gate_arr,
                                param_curves=mod_param_curves.get(src_mod_name) or None,
                            )
                        else:
                            per_route_mod_cache[ck] = mod_curves[src_mod_name]
                    ctrl = per_route_mod_cache[ck]
                elif isinstance(route.source, MacroKnob):
                    if not route.source.routes:
                        ctrl = mod_curves[src_mod_name]
                    else:
                        try:
                            ctrl = route.source.evaluate(
                                tl,
                                total,
                                target=route.target,
                                curve=mod_curves[src_mod_name],
                            )
                        except MacroRouteDisabledError:
                            continue
                else:
                    ctrl = mod_curves[src_mod_name]
            else:
                eval_target = (
                    None
                    if isinstance(route.source, MacroKnob) and not route.source.routes
                    else route.target
                )
                try:
                    ctrl = evaluate_modulator(
                        route.source,
                        tl,
                        total,
                        trigger=trigger_buf,
                        target=eval_target,
                        gate=gate_arr,
                        notes=note_ev,
                        cc_events=cc_ev,
                        pitch_bends=pb_ev,
                    )
                except MacroRouteDisabledError:
                    # Explicit disabled MacroKnob route skips this modulation.
                    continue
            ctrl_arr = np.asarray(ctrl, dtype=np.float64).reshape(-1)
            if ctrl_arr.size < total:
                ctrl_arr = np.pad(ctrl_arr, (0, total - ctrl_arr.size))
            ctrl_arr = ctrl_arr[:total]
            sample_range = route.sample_range
            if sample_range is not None:
                start, end = (max(0, min(total, int(x))) for x in sample_range)
                clip_mask = np.zeros(total, dtype=bool)
                clip_mask[start:end] = True
            else:
                clip_mask = None
            depth = float(route.depth)
            base_default = self._target_base(
                owner_kind,
                owner,
                category,
                extra,
                post_master_fx=post_master_fx,
            )
            if mode == "replace":
                if route.base is not None:
                    vals = float(route.base) + depth * ctrl_arr
                else:
                    vals = depth * ctrl_arr
            elif mode == "multiply":
                if key in curves:
                    prev = curves[key]
                else:
                    base_v = base_default if route.base is None else float(route.base)
                    prev = np.full(total, base_v, dtype=np.float64)
                vals = prev * (1.0 + depth * ctrl_arr)
            else:  # add
                if key in curves:
                    prev = curves[key]
                else:
                    base_v = base_default if route.base is None else float(route.base)
                    prev = np.full(total, base_v, dtype=np.float64)
                vals = prev + depth * ctrl_arr
            if route.min_value is not None:
                vals = np.maximum(vals, float(route.min_value))
            if route.max_value is not None:
                vals = np.minimum(vals, float(route.max_value))
            if clip_mask is not None:
                send_unconfigured = False
                if category == "send":
                    owner_obj = (
                        self.tracks.get(owner)
                        if owner_kind == "track"
                        else self.buses.get(owner)
                    )
                    configured_sends = (
                        _normalize_sends(owner_obj.sends)
                        if owner_obj is not None
                        else {}
                    )
                    send_unconfigured = str(extra) not in configured_sends and not any(
                        k.lower() == str(extra).lower() for k in configured_sends
                    )
                if send_unconfigured and key not in curves and not np.any(clip_mask):
                    # Out-of-session clip on an unconfigured send creates no effective send.
                    continue
                if mode == "add":
                    # Additive gain automation has no effect outside the clip.
                    vals = np.where(clip_mask, vals, prev)
                else:
                    # Replacing automation restores the underlying target curve
                    # outside the clip's placed range. Unconfigured sends stay
                    # silent (-inf dB) outside their clip.
                    default_outside = -np.inf if send_unconfigured else base_default
                    baseline = curves.get(
                        key, np.full(total, default_outside, dtype=np.float64)
                    )
                    vals = np.where(clip_mask, vals, baseline)
            curves[key] = np.asarray(vals, dtype=np.float64)

        param_curves: dict[tuple[Any, ...], np.ndarray] = {}
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}
        for key, arr in curves.items():
            owner_kind, owner, category, extra = key
            if category == "fx":
                stage_idx, param = extra
                fx_curves.setdefault((owner_kind, owner, int(stage_idx)), {})[
                    str(param)
                ] = arr.astype(np.float32)
            else:
                param_curves[key] = arr.astype(np.float32)
        return param_curves, fx_curves
