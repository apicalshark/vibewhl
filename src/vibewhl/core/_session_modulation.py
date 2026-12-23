"""Curve building, sidechain evaluation, and modulation route maintenance for Session."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

import numpy as np

from vibewhl.core._session_models import (
    ModulationRoute,
    SidechainRoute,
    _normalize_sends,
)
from vibewhl.core.automation import (
    AutomationPoint,
)
from vibewhl.core.buffer import (
    AudioBuffer,
)
from vibewhl.core.modulation import (
    ADSRModulator,
    EnvelopeFollower,
    MacroKnob,
    MacroRouteDisabledError,
    ModulatorRoute,
    evaluate_modulation_graph,
    evaluate_modulator,
    notes_to_gate_array,
)
from vibewhl.core.playlist import (
    AutomationClip,
    PatternClip,
    expand_pattern_clip,
)
from vibewhl.core.timeline import NoteEvent, Timeline
from vibewhl.fx.chain import FXChain
from vibewhl.fx.effects import dynamic_eq
from vibewhl.fx.routing import multiband_sidechain_duck, sidechain_duck


class _SessionModulationMixin:
    """Curve building, sidechain evaluation, and modulation route maintenance for Session."""

    def _routes_matching(
        self,
        routes: Sequence[ModulationRoute],
        *,
        owner_kind: str | None = None,
        owner: str | None = None,
        send_target: str | None = None,
        trigger_name: str | None = None,
        default_owner_kind: str | None = None,
        default_owner: str | None = None,
    ) -> set[int]:
        """Return object ids of routes matching the given owner, send destination, or trigger."""
        matched: set[int] = set()
        for r in routes:
            if (
                trigger_name is not None
                and isinstance(r.trigger, str)
                and r.trigger == trigger_name
            ):
                matched.add(id(r))
                continue
            try:
                okind, own, cat, extra = self._resolve_target(
                    r.target,
                    default_owner_kind=default_owner_kind,
                    default_owner=default_owner,
                )
            except ValueError:
                continue
            if (
                owner_kind is not None
                and owner is not None
                and okind == owner_kind
                and own == owner
            ):
                matched.add(id(r))
                continue
            if send_target is not None and cat == "send" and str(extra) == send_target:
                matched.add(id(r))
        return matched

    def _automation_clips_matching(
        self,
        *,
        owner_kind: str | None = None,
        owner: str | None = None,
        send_target: str | None = None,
    ) -> dict[str, set[int]]:
        """Return `{track_name: {id(clip), ...}}` for AutomationClips resolving to owner/send."""
        matched: dict[str, set[int]] = {}
        for tname, clips in self.playlist.clips_by_track.items():
            for c in clips:
                if not isinstance(c, AutomationClip):
                    continue
                target_raw = c.target.strip()
                if not target_raw:
                    continue
                try:
                    okind, own, cat, extra = self._resolve_target(
                        target_raw,
                        default_owner_kind="track",
                        default_owner=tname,
                    )
                except ValueError:
                    continue
                hit = False
                if (
                    owner_kind is not None
                    and owner is not None
                    and okind == owner_kind
                    and own == owner
                ):
                    hit = True
                if (
                    send_target is not None
                    and cat == "send"
                    and str(extra) == send_target
                ):
                    hit = True
                if hit:
                    matched.setdefault(tname, set()).add(id(c))
        return matched

    def _prune_invalid_modulations(self) -> None:
        """Drop any modulation routes whose targets no longer resolve."""

        def _is_valid(
            route: ModulationRoute,
            ctx_kind: str | None = None,
            ctx_owner: str | None = None,
        ) -> bool:
            try:
                self._resolve_target(
                    route.target,
                    default_owner_kind=ctx_kind,
                    default_owner=ctx_owner,
                )
                return True
            except ValueError:
                return False

        self.modulations = [r for r in self.modulations if _is_valid(r)]
        for track in self.tracks.values():
            track.modulations = [
                r for r in track.modulations if _is_valid(r, "track", track.name)
            ]
        for bus in self.buses.values():
            bus.modulations = [
                r for r in bus.modulations if _is_valid(r, "bus", bus.name)
            ]

    @staticmethod
    def _rewrite_owner_target(
        raw_target: str, old_name: str, new_name: str, *, owner_kind: str
    ) -> str:
        raw = str(raw_target).strip()
        prefix = ""
        body = raw
        m = re.match(r"^(track|bus|aux):", raw, flags=re.IGNORECASE)
        if m:
            tag = m.group(1).lower()
            tag_kind = "bus" if tag in ("bus", "aux") else "track"
            if tag_kind != owner_kind:
                return raw_target
            prefix = raw[: m.end()]
            body = raw[m.end() :]
        if body == old_name:
            return f"{prefix}{new_name}"
        if body.startswith((old_name + ".", old_name + ":")):
            return f"{prefix}{new_name}{body[len(old_name) :]}"
        return raw_target

    @staticmethod
    def _rewrite_send_target(raw_target: str, old_name: str, new_name: str) -> str:
        pattern = re.compile(
            r"((?:^|[.:])(?:send|sends)[.:])" + re.escape(old_name) + r"$",
            flags=re.IGNORECASE,
        )
        return pattern.sub(lambda m: f"{m.group(1)}{new_name}", str(raw_target).strip())

    # ------------------------------------------------------------------ Universal routing helpers
    _PARAM_GAIN: ClassVar[frozenset[str]] = frozenset({"gain_db", "gain"})
    _PARAM_TRIM: ClassVar[frozenset[str]] = frozenset({"trim_db", "trim"})
    _PARAM_FADER: ClassVar[frozenset[str]] = frozenset(
        {"fader_db", "fader", "volume", "volume_db", "level"}
    )
    _PARAM_PAN: ClassVar[frozenset[str]] = frozenset({"pan"})
    _PARAM_WIDTH: ClassVar[frozenset[str]] = frozenset({"width", "stereo_width"})

    def _track_note_gate(
        self, track_name: str, tl: Timeline, total: int
    ) -> np.ndarray | None:
        """Build a sample-rate note gate array from live PatternClips on ``track_name``."""
        track = self.tracks.get(track_name)
        if track is None or total <= 0:
            return None
        total_beats = float(self.bars) * float(tl.beats_per_bar)
        pattern_clips = [
            c
            for c in self._merged_clips(track)
            if isinstance(c, PatternClip)
            and not c.mute
            and not self.playlist.sections.is_muted_at(float(c.start_beat))
            and float(c.start_beat) < total_beats
        ]
        if not pattern_clips:
            return None
        notes: list[NoteEvent] = []
        for pc in pattern_clips:
            follow = bool(pc.follow_chords or track.follow_chords)
            n_ev, _, _ = expand_pattern_clip(
                pc,
                chord_lane=self.playlist.chord_lane if follow else None,
                follow_chords=follow,
                track_name=track.name,
                meter_map=tl.meter_map,
            )
            notes.extend(e for e in n_ev if float(e.start_beat) < total_beats)
        if not notes:
            return None
        return notes_to_gate_array(notes, tl, total)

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
        for tname, track in self.tracks.items():
            for ac in self._merged_clips(track):
                if not isinstance(ac, AutomationClip) or ac.mute:
                    continue
                if self.playlist.sections.is_muted_at(float(ac.start_beat)):
                    continue
                target_raw = ac.target.strip()
                if self._legacy_clip_category(tname, target_raw) is not None:
                    continue
                lane = ac.lane.slice(0.0, float(ac.length_beats), tl)
                lane.points = [
                    AutomationPoint(beat=p.beat + float(ac.start_beat), value=p.value)
                    for p in lane.points
                ]
                if not lane.points:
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
                                tl.beats_to_samples(float(ac.start_beat)),
                                tl.beats_to_samples(
                                    float(ac.start_beat) + float(ac.length_beats)
                                ),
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
            entries = self._collect_modulation_entries(tl, post_master_fx=post_master_fx)
        cache = source_cache if source_cache is not None else {}

        # 1. Partition modulator-targeted routes vs audio-node routes.
        mod_routes: list[ModulatorRoute] = []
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
                    )
                )
            else:
                audio_entries.append((ctx_kind, ctx_owner, route, resolved))

        # 2. Evaluate registered modulator graph topologically (with cycle detection).
        mod_curves: dict[str, np.ndarray] = {}
        mod_by_id: dict[int, str] = {}
        if self.modulators or mod_routes:
            mod_registry: dict[str, Any] = dict(self.modulators)
            mod_triggers: dict[str, AudioBuffer | None] = {}
            mod_gates: dict[str, np.ndarray | None] = {}
            # Scan upstream ModulatorRoute sources so EnvelopeFollowers used only
            # upstream in a ModulatorRoute still receive their trigger buffer.
            for mr in mod_routes:
                for mname, mod_obj in mod_registry.items():
                    if (
                        mr.source is mod_obj
                        and isinstance(mod_obj, EnvelopeFollower)
                        and mr.trigger is not None
                        and mname not in mod_triggers
                    ):
                        mod_triggers[mname] = mr.trigger
            for _, _, route, (okind, owner, _, _) in audio_entries:
                for mname, mod_obj in mod_registry.items():
                    if route.source is mod_obj:
                        if isinstance(mod_obj, EnvelopeFollower) and route.trigger is not None:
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
                        if (
                            isinstance(mod_obj, ADSRModulator)
                            and mname not in mod_gates
                            and okind == "track"
                        ):
                            mod_gates[mname] = self._track_note_gate(owner, tl, total)
            mod_curves = evaluate_modulation_graph(
                mod_registry,
                mod_routes,
                tl,
                total,
                triggers=mod_triggers,
                gates=mod_gates,
            )
            mod_by_id = {id(mod_obj): mname for mname, mod_obj in mod_registry.items()}

        curves: dict[tuple[Any, ...], np.ndarray] = {}
        for ctx_kind, ctx_owner, route, (owner_kind, owner, category, extra) in audio_entries:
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
            if isinstance(route.source, ADSRModulator):
                trig_kind, trig_val = self._parse_trigger_spec(
                    route.trigger, trigger_tap=route.trigger_tap
                )
                if trig_kind == "array":
                    gate_arr = trig_val
                elif isinstance(route.trigger, str) and route.trigger in self.tracks:
                    gate_arr = self._track_note_gate(route.trigger, tl, total)
                elif owner_kind == "track":
                    gate_arr = self._track_note_gate(owner, tl, total)
                elif ctx_kind == "track" and ctx_owner is not None:
                    gate_arr = self._track_note_gate(ctx_owner, tl, total)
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
                if isinstance(route.source, MacroKnob):
                    try:
                        ctrl = route.source.evaluate(
                            tl,
                            total,
                            target=route.target,
                            curve=mod_curves[src_mod_name],
                        )
                    except MacroRouteDisabledError:
                        continue
                    except KeyError:
                        ctrl = mod_curves[src_mod_name]
                else:
                    ctrl = mod_curves[src_mod_name]
            else:
                try:
                    ctrl = evaluate_modulator(
                        route.source,
                        tl,
                        total,
                        trigger=trigger_buf,
                        target=route.target,
                        gate=gate_arr,
                    )
                except MacroRouteDisabledError:
                    # Explicit disabled MacroKnob route skips this modulation.
                    continue
                except KeyError:
                    # MacroKnob route string may differ from the session target string.
                    ctrl = evaluate_modulator(
                        route.source,
                        tl,
                        total,
                        trigger=trigger_buf,
                        target=None,
                        gate=gate_arr,
                    )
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

    def _fx_curves_for(
        self,
        fx_curves: dict[tuple[str, str, int], dict[str, np.ndarray]],
        owner_kind: str,
        owner: str,
    ) -> dict[Any, dict[str, Any]] | None:
        out: dict[Any, dict[str, Any]] = {}
        for (kind, name, stage_idx), pmap in fx_curves.items():
            if kind == owner_kind and name == owner and pmap:
                out[stage_idx] = pmap
        return out or None

