"""Session mixin: _SessionInspectViewsMixin."""

import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._session_models import (
    _normalize_sends,
)
from vibewhl.core.midi_fx_rack import MidiFXRack
from vibewhl.core.modulation import (
    _modulator_params,
)
from vibewhl.core.playlist import (
    clip_summary,
)
from vibewhl.core.validation import ValidationIssue, ValidationReport  # noqa: F401

if TYPE_CHECKING:
    from vibewhl.assembly._session_typing import _SessionMixinHost
else:
    _SessionMixinHost = object


class _SessionInspectViewsMixin(_SessionMixinHost):
    """Internal Session mixin."""

    def list_targets(
        self,
        owner: str | None = None,
        include_aliases: bool = False,
        *,
        category: str | Sequence[str] | None = None,
        search: str | None = None,
        compact: bool = False,
        offset: int = 0,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Enumerate valid canonical modulation targets for tracks, buses, master, post-master FX, and modulators.

        Every returned ``target`` string resolves cleanly in ``Session._resolve_target()``.
        Pass ``owner`` (e.g. ``"lead"``, ``"track:lead"``, ``"bus:drums"``, ``"master"``,
        ``"post_master"``, ``"post_master_fx"``, ``"mod"``, ``"mod:lfo1"``),
        ``category``, or ``search`` to filter results, ``compact=True`` for minimal
        ``{target, base}`` dicts, and ``offset``/``limit`` to paginate.
        """
        filter_kind: str | None = None
        filter_name: str | None = None
        if owner is not None:
            raw_owner = str(owner).strip()
            m = re.match(
                r"^(track|bus|aux|vca|post_master_fx|post_master|master|mod|modulator):(.*)$",
                raw_owner,
                flags=re.IGNORECASE,
            )
            if m:
                tag = m.group(1).lower()
                tail = m.group(2).strip()
                if tag == "master":
                    filter_kind, filter_name = "master", "master"
                elif tag in ("post_master", "post_master_fx"):
                    filter_kind, filter_name = "post_master", "post_master"
                elif tag in ("mod", "modulator"):
                    filter_kind = "mod"
                    filter_name = tail if tail else None
                else:
                    filter_kind = "bus" if tag == "aux" else tag
                    filter_name = tail
            elif raw_owner.lower() == "master":
                filter_kind, filter_name = "master", "master"
            elif raw_owner.lower() in ("post_master", "post_master_fx"):
                filter_kind, filter_name = "post_master", "post_master"
            elif raw_owner.lower() in ("mod", "modulator"):
                filter_kind, filter_name = "mod", None
            else:
                filter_name = raw_owner

        def _matches(kind: str, name: str) -> bool:
            if filter_kind is None and filter_name is None:
                return True
            if filter_kind is not None and kind != filter_kind:
                return False
            return not (filter_name is not None and name != filter_name)

        targets: list[dict[str, Any]] = []

        def _append_channel_and_sends(
            owner_kind: str, name: str, obj: Any, gain_base: float
        ) -> str:
            prefix = self._canonical_owner_prefix(owner_kind, name)
            channel_specs = (
                ("trim_db", float(obj.trim_db), sorted(self._PARAM_TRIM - {"trim_db"})),
                ("gain_db", gain_base, sorted(self._PARAM_GAIN - {"gain_db"})),
                (
                    "fader_db",
                    float(obj.fader_db),
                    sorted(self._PARAM_FADER - {"fader_db"}),
                ),
                ("pan", float(obj.pan), sorted(self._PARAM_PAN - {"pan"})),
                ("pan_l", float(obj.pan_l), sorted(self._PARAM_PAN_L - {"pan_l"})),
                ("pan_r", float(obj.pan_r), sorted(self._PARAM_PAN_R - {"pan_r"})),
                ("width", float(obj.width), sorted(self._PARAM_WIDTH - {"width"})),
                (
                    "mute",
                    1.0 if bool(obj.mute) else 0.0,
                    sorted(self._PARAM_MUTE - {"mute"}),
                ),
            )
            for cat, base_val, aliases in channel_specs:
                entry: dict[str, Any] = {
                    "target": f"{prefix}.{cat}",
                    "owner_kind": owner_kind,
                    "owner": name,
                    "category": cat,
                    "param": cat,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [f"{prefix}.{a}" for a in aliases]
                targets.append(entry)

            for send_target, route in _normalize_sends(obj.sends).items():
                entry = {
                    "target": f"{prefix}.send:{send_target}",
                    "owner_kind": owner_kind,
                    "owner": name,
                    "category": "send",
                    "param": send_target,
                    "send_target": send_target,
                    "base": self._json_safe(float(route.gain_db)),
                }
                if include_aliases:
                    entry["aliases"] = []
                    entry["target_aliases"] = [
                        f"{prefix}.send.{send_target}",
                        f"{prefix}.sends:{send_target}",
                    ]
                targets.append(entry)
                pan_entry: dict[str, Any] = {
                    "target": f"{prefix}.send_pan:{send_target}",
                    "owner_kind": owner_kind,
                    "owner": name,
                    "category": "send_pan",
                    "param": send_target,
                    "send_target": send_target,
                    "base": self._json_safe(
                        float(route.pan) if route.pan is not None else 0.0
                    ),
                }
                if include_aliases:
                    pan_entry["aliases"] = []
                    pan_entry["target_aliases"] = [f"{prefix}.send_pan.{send_target}"]
                targets.append(pan_entry)
            return prefix

        # 1. Track targets
        for name, track in self.tracks.items():
            if not _matches("track", name):
                continue
            prefix = _append_channel_and_sends(
                "track", name, track, float(track.gain_db)
            )
            targets.extend(
                self._collect_fx_targets(
                    "track", name, track.fx, include_aliases=include_aliases
                )
            )
            targets.extend(
                self._collect_midi_fx_targets(
                    name, track.midi_fx, include_aliases=include_aliases
                )
            )
            synth_defaults = self._synth_parameter_defaults(track)
            if synth_defaults:
                for param_name in synth_defaults:
                    base_val = self._target_base("track", name, "synth", param_name)
                    if not math.isfinite(base_val):
                        continue
                    entry = {
                        "target": f"{prefix}.synth:{param_name}",
                        "owner_kind": "track",
                        "owner": name,
                        "category": "synth",
                        "param": param_name,
                        "base": float(base_val),
                    }
                    if include_aliases:
                        entry["aliases"] = []
                        entry["target_aliases"] = [
                            f"{prefix}.synth.{param_name}",
                            f"{prefix}.inst:{param_name}",
                            f"{prefix}.instrument:{param_name}",
                        ]
                    targets.append(entry)

        # 2. Bus targets
        for name, bus in self.buses.items():
            if not _matches("bus", name):
                continue
            _append_channel_and_sends("bus", name, bus, float(bus.fader_db))
            targets.extend(
                self._collect_fx_targets(
                    "bus", name, bus.fx, include_aliases=include_aliases
                )
            )

        # 3. VCA group targets
        for v_name, vca in self.vca_groups.items():
            if not _matches("vca", v_name):
                continue
            v_entry: dict[str, Any] = {
                "target": f"vca:{v_name}.fader_db",
                "owner_kind": "vca",
                "owner": v_name,
                "category": "fader_db",
                "param": "fader_db",
                "base": self._json_safe(float(vca.fader_db)),
            }
            if include_aliases:
                aliases = sorted(self._PARAM_FADER - {"fader_db"})
                v_entry["aliases"] = aliases
                v_entry["target_aliases"] = [f"vca:{v_name}.{a}" for a in aliases]
            targets.append(v_entry)

        # 4. Master strip & Master FX targets
        if _matches("master", "master"):
            master_prefix = self._canonical_owner_prefix("master", "master")
            master_sep = "" if master_prefix.endswith(":") else "."
            master_specs = (
                (
                    "gain_db",
                    float(self.master_gain_db),
                    sorted(self._PARAM_GAIN - {"gain_db"}),
                ),
                (
                    "width",
                    float(self.master_width),
                    sorted(self._PARAM_WIDTH - {"width"}),
                ),
            )
            for cat, base_val, aliases in master_specs:
                if not math.isfinite(base_val):
                    continue
                entry = {
                    "target": f"{master_prefix}{master_sep}{cat}",
                    "owner_kind": "master",
                    "owner": "master",
                    "category": cat,
                    "param": cat,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [
                        f"{master_prefix}{master_sep}{a}" for a in aliases
                    ]
                targets.append(entry)
            targets.extend(
                self._collect_fx_targets(
                    "master", "master", self.master_fx, include_aliases=include_aliases
                )
            )

        # 4. Post-master FX targets
        if _matches("post_master", "post_master"):
            targets.extend(
                self._collect_fx_targets(
                    "post_master",
                    "post_master",
                    self.post_master_fx,
                    include_aliases=include_aliases,
                )
            )

        # 5. Registered modulator parameter targets
        for mod_name, mod in self.modulators.items():
            if not _matches("mod", mod_name):
                continue
            for param_name, base_val, aliases in _modulator_params(mod):
                entry = {
                    "target": f"mod:{mod_name}.{param_name}",
                    "owner_kind": "mod",
                    "owner": mod_name,
                    "category": "param",
                    "param": param_name,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [f"mod:{mod_name}.{a}" for a in aliases]
                targets.append(entry)

        if category is not None:
            cats = (
                {category.strip().lower()}
                if isinstance(category, str)
                else {str(c).strip().lower() for c in category}
            )
            targets = [t for t in targets if str(t.get("category", "")).lower() in cats]
        if search is not None and str(search).strip():
            needle = str(search).strip().lower()
            targets = [
                t
                for t in targets
                if needle in str(t.get("target", "")).lower()
                or needle in str(t.get("param", "")).lower()
                or needle in str(t.get("owner", "")).lower()
            ]
        start = max(0, int(offset))
        if limit is not None:
            targets = targets[start : start + max(0, int(limit))]
        elif start > 0:
            targets = targets[start:]
        if compact:
            return [{"target": t["target"], "base": t["base"]} for t in targets]
        return targets

    def inspect(
        self,
        include_targets: bool = False,
        *,
        sections: Sequence[str] | None = None,
        tracks: Sequence[str] | None = None,
        buses: Sequence[str] | None = None,
        compact: bool = False,
        offset: int = 0,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Return a structured, read-only session summary (ADR 0008 introspection).

        Covers Timeline/tempo, Meter Map, Tuning System, Tracks with
        instruments/clips/FX stages and structured details, Playlist
        clips/Sections/Chord Lane/Key Map, Control Room, Reference, and Bus/Aux
        routing. Pass ``compact=True``, ``sections=[...]``, ``tracks=[...]``,
        ``buses=[...]``, or ``offset``/``limit`` for targeted or < 2 KB views.
        """
        from vibewhl.assembly._session_multiout import is_live_multiout_track

        track_filter = (
            {tracks}
            if isinstance(tracks, str)
            else ({str(x) for x in tracks} if tracks is not None else None)
        )
        bus_filter = (
            {buses}
            if isinstance(buses, str)
            else ({str(x) for x in buses} if buses is not None else None)
        )
        tl = self.timeline
        tracks_out: dict[str, Any] = {}
        for name, t in self.tracks.items():
            if track_filter is not None and name not in track_filter:
                continue
            multiout_info: dict[str, Any] | None = None
            if is_live_multiout_track(t) and t.instrument is not None:
                inst_mo = t.instrument
                multiout_info = {
                    "targets": list(inst_mo.multiout_targets()),
                    "sends": self._json_safe(inst_mo.multiout_sends()),
                }
            tracks_out[name] = {
                "trim_db": self._json_safe(t.trim_db),
                "gain_db": self._json_safe(t.gain_db),
                "fader_db": self._json_safe(t.fader_db),
                "pan": self._json_safe(t.pan),
                "pan_mode": t.pan_mode,
                "pan_law": t.pan_law,
                "pan_l": self._json_safe(t.pan_l),
                "pan_r": self._json_safe(t.pan_r),
                "width": self._json_safe(t.width),
                "bus": t.bus,
                "sends": self._json_safe(self._sends_for_inspect(t.sends)),
                "mute": t.mute,
                "solo": t.solo,
                "has_volume_automation": t.volume_automation is not None,
                "has_pan_automation": t.pan_automation is not None,
                "has_width_automation": t.width_automation is not None,
                "has_mute_automation": t.mute_automation is not None,
                "has_modulations": bool(t.modulations),
                "offset_samples": t.offset_samples,
                "delay_ms": self._json_safe(t.delay_ms),
                "phase_invert": t.phase_invert,
                "fx_stages": self._fx_stage_names(t.fx),
                "fx_stage_details": self._fx_stage_details(t.fx),
                "midi_fx_stages": self._fx_stage_names(t.midi_fx),
                "midi_fx_stage_details": self._midi_fx_stage_details(t.midi_fx),
                "midi_fx_rack": self._json_safe(t.midi_fx.inspect())
                if isinstance(t.midi_fx, MidiFXRack)
                else None,
                "instrument": type(t.instrument).__name__
                if t.instrument is not None
                else None,
                "instrument_details": self._instrument_details(t),
                "multiout": multiout_info,
                "has_audio": t.audio is not None,
                "freeze_mode": t.freeze_mode,
                "follow_chords": t.follow_chords,
                "follow_key": t.follow_key,
                "key_mode": t.key_mode,
                "overlap_mode": t.overlap_mode,
                "tuning": self._tuning_for_inspect(t.tuning)["name"]
                if t.tuning is not None
                else None,
                "articulation_map": (
                    {
                        "name": t.articulation_map.name,
                        "default_articulation": t.articulation_map.default_articulation,
                        "rules": sorted(t.articulation_map.rules.keys()),
                    }
                    if t.articulation_map is not None
                    else None
                ),
                "is_frozen": t.is_frozen,
                "freeze_include_fx": t.freeze_include_fx if t.is_frozen else None,
                "freeze_hash": t.freeze_hash,
                "clips": [
                    self._json_safe(clip_summary(c, tl)) for c in self._merged_clips(t)
                ],
            }
        playlist_clips: dict[str, Any] = {
            track_name: [self._json_safe(clip_summary(c, tl)) for c in clips]
            for track_name, clips in self.playlist.clips_by_track.items()
        }
        # Tracks may own clips not registered on the playlist (direct Track.clips appends).
        for name, t in self.tracks.items():
            merged = [
                self._json_safe(clip_summary(c, tl)) for c in self._merged_clips(t)
            ]
            if merged:
                playlist_clips[name] = merged
        mod_name_by_id: dict[int, str] = {
            id(mod): mname for mname, mod in self.modulators.items()
        }

        def _mod_route_entry(owner_label: str, r: Any) -> dict[str, Any]:
            src = r.source
            src_name: str | None = None
            if isinstance(src, str):
                src_name = src
                resolved = self.modulators.get(src)
                src_type = type(resolved).__name__ if resolved is not None else "str"
            elif src is not None:
                src_name = mod_name_by_id.get(id(src)) or (
                    getattr(src, "name", None)
                    if isinstance(getattr(src, "name", None), str)
                    else None
                )
                src_type = type(src).__name__
            else:
                src_type = None
            return {
                "owner": owner_label,
                "target": r.target,
                "source": src_type,
                "source_name": src_name,
                "depth": self._json_safe(r.depth),
                "mode": r.mode or "auto",
                "enabled": r.enabled,
            }

        modulators_info = self._modulators_for_inspect(self.modulators)
        take_lanes_info = {
            t_name: {
                "name": ln.name,
                "mute": bool(ln.mute),
                "takes": len(ln.takes),
                "comp_regions": len(ln.comp_regions),
            }
            for t_name, ln in getattr(self.playlist, "take_lanes", {}).items()
        }

        summary: dict[str, Any] = {
            "title": self.title,
            "bpm": self._json_safe(self.bpm),
            "bars": self._json_safe(self.bars),
            "beats_per_bar": self.beats_per_bar,
            "pan_law": self.pan_law,
            "duration_seconds": self._json_safe(tl.bars_to_seconds(self.bars)),
            "tempo_points": [
                [self._json_safe(p[0]), self._json_safe(p[1])]
                for p in self.tempo_points
            ],
            "total_samples": self.total_samples,
            "timeline": {
                "bpm": self._json_safe(self.bpm),
                "beats_per_bar": self.beats_per_bar,
                "tempo_points": [
                    [self._json_safe(p[0]), self._json_safe(p[1])]
                    for p in self.tempo_points
                ],
                "duration_seconds": self._json_safe(tl.bars_to_seconds(self.bars)),
                "total_samples": self.total_samples,
            },
            "meter_map": (
                {
                    "beats_per_bar": self.beats_per_bar,
                    "changes": [
                        {
                            "bar": int(mc.bar),
                            "numerator": int(mc.numerator),
                            "denominator": int(mc.denominator),
                            "label": mc.label,
                            "beats_per_bar": self._json_safe(float(mc.beats_per_bar)),
                            "accent_grouping": list(mc.accent_grouping)
                            if mc.accent_grouping is not None
                            else None,
                        }
                        for mc in tl.meter_map.changes
                    ],
                }
                if tl.meter_map is not None
                else {"beats_per_bar": self.beats_per_bar, "changes": []}
            ),
            "tuning_system": self._tuning_for_inspect(self.tuning),
            "tracks": tracks_out,
            "buses": {
                name: {
                    "is_aux": b.is_aux,
                    "trim_db": self._json_safe(b.trim_db),
                    "gain_db": self._json_safe(b.fader_db),
                    "fader_db": self._json_safe(b.fader_db),
                    "pan": self._json_safe(b.pan),
                    "pan_mode": b.pan_mode,
                    "pan_law": b.pan_law,
                    "pan_l": self._json_safe(b.pan_l),
                    "pan_r": self._json_safe(b.pan_r),
                    "width": self._json_safe(b.width),
                    "phase_invert": b.phase_invert,
                    "delay_ms": self._json_safe(b.delay_ms),
                    "sends": self._json_safe(self._sends_for_inspect(b.sends)),
                    "output_bus": b.output_bus,
                    "mute": b.mute,
                    "solo": b.solo,
                    "has_volume_automation": b.volume_automation is not None,
                    "has_pan_automation": b.pan_automation is not None,
                    "has_width_automation": b.width_automation is not None,
                    "has_mute_automation": b.mute_automation is not None,
                    "has_modulations": bool(b.modulations),
                    "fx_stages": self._fx_stage_names(b.fx),
                    "fx_stage_details": self._fx_stage_details(b.fx),
                }
                for name, b in self.buses.items()
                if bus_filter is None or name in bus_filter
            },
            "vca_groups": {
                name: {
                    "members": list(v.members),
                    "fader_db": self._json_safe(v.fader_db),
                    "mute": v.mute,
                    "solo": v.solo,
                    "has_volume_automation": v.volume_automation is not None,
                }
                for name, v in self.vca_groups.items()
            },
            "link_groups": {
                name: {
                    "members": list(lg.members),
                    "enabled": bool(lg.enabled),
                    "link_pan": bool(lg.link_pan),
                    "link_width": bool(lg.link_width),
                    "link_phase": bool(lg.link_phase),
                    "link_mute": bool(lg.link_mute),
                    "link_solo": bool(lg.link_solo),
                    "link_sends": bool(lg.link_sends),
                }
                for name, lg in self.link_groups.items()
            },
            "mix_snapshots": {
                name: {
                    "name": snap.name,
                    "tracks": sorted(snap.tracks.keys()),
                    "buses": sorted(snap.buses.keys()),
                    "vca_groups": sorted(snap.vca_groups.keys()),
                    "has_master": bool(snap.master),
                }
                for name, snap in self._snapshots_store().items()
            },
            "sidechains": [
                {
                    "target": s.target,
                    "trigger": s.trigger,
                    "ratio": self._json_safe(s.ratio),
                    "mode": s.mode,
                }
                for s in self.sidechains
            ],
            "modulators": modulators_info,
            "modulations": [
                *[_mod_route_entry("session", r) for r in self.modulations],
                *[
                    _mod_route_entry(f"track:{t.name}", r)
                    for t in self.tracks.values()
                    for r in t.modulations
                ],
                *[
                    _mod_route_entry(f"bus:{b.name}", r)
                    for b in self.buses.values()
                    for r in b.modulations
                ],
            ],
            "master_gain_db": self._json_safe(self.master_gain_db),
            "master_width": self._json_safe(self.master_width),
            "master_fx_stages": self._fx_stage_names(self.master_fx),
            "master_fx_stage_details": self._fx_stage_details(self.master_fx),
            "post_master_fx_stages": self._fx_stage_names(self.post_master_fx),
            "post_master_fx_stage_details": self._fx_stage_details(self.post_master_fx),
            "control_room": {
                "enabled": bool(self.control_room.enabled),
                "dim_db": self._json_safe(self.control_room.dim_db),
                "mono": bool(self.control_room.mono),
                "speaker_profile": self.control_room.speaker_profile,
                "channel_mode": self.control_room.channel_mode,
                "crossfeed": bool(self.control_room.crossfeed),
                "crossfeed_cutoff_hz": self._json_safe(
                    self.control_room.crossfeed_cutoff_hz
                ),
                "crossfeed_feed_db": self._json_safe(
                    self.control_room.crossfeed_feed_db
                ),
                "headphone_cal": (
                    [
                        {
                            "freq_hz": self._json_safe(b.freq_hz),
                            "gain_db": self._json_safe(b.gain_db),
                            "q": self._json_safe(b.q),
                        }
                        for b in self.control_room.headphone_cal
                    ]
                    if self.control_room.headphone_cal is not None
                    else None
                ),
                "fx_stages": self._fx_stage_names(self.control_room.fx),
                "fx_stage_details": self._fx_stage_details(self.control_room.fx),
            },
            "cue_mixes": {
                cname: {
                    "name": cm.name,
                    "fader_db": self._json_safe(cm.fader_db),
                    "muted": bool(cm.muted),
                    "sends": self._json_safe(self._sends_for_inspect(cm.sends)),
                    "fx_stages": self._fx_stage_names(cm.fx),
                    "fx_stage_details": self._fx_stage_details(cm.fx),
                }
                for cname, cm in getattr(self, "_cue_mixes", {}).items()
            },
            "listen_config": (
                {
                    "target": lc.target,
                    "mode": lc.mode,
                    "dim_others_db": self._json_safe(lc.dim_others_db),
                }
                if (lc := getattr(self, "_listen_config", None)) is not None
                else None
            ),
            "reference": {
                "loaded": self.reference_audio is not None,
                "name": self.reference_name,
            },
            "take_lanes": take_lanes_info,
            "playlist": {
                "clips": playlist_clips,
                "take_lanes": take_lanes_info,
                "sections": [
                    {
                        "name": s.name,
                        "start_beat": self._json_safe(float(s.start_beat)),
                        "length_beats": self._json_safe(float(s.length_beats)),
                        "end_beat": self._json_safe(float(s.end_beat)),
                        "mute": bool(s.mute),
                    }
                    for s in self.playlist.sections.sections
                ],
                "markers": [
                    {
                        "beat": self._json_safe(float(m.beat)),
                        "name": m.name,
                        "color": m.color,
                        "comment": m.comment,
                    }
                    for m in getattr(
                        getattr(self.playlist, "markers", None), "markers", ()
                    )
                ],
                "key_map": [
                    {
                        "start_beat": self._json_safe(float(km.start_beat)),
                        "tonic": km.tonic,
                        "mode": km.mode,
                        "label": km.label,
                    }
                    for km in getattr(
                        getattr(self.playlist, "key_map", None), "markers", ()
                    )
                ],
                "chord_lane": [
                    {
                        "start_beat": self._json_safe(float(b.start_beat)),
                        "duration_beats": self._json_safe(float(b.duration_beats)),
                        "end_beat": self._json_safe(float(b.end_beat)),
                        "chord": b.chord.symbol
                        if hasattr(b.chord, "symbol")
                        else str(b.chord),
                    }
                    for b in self.playlist.chord_lane.blocks
                ],
            },
        }
        start = max(0, int(offset))
        if limit is not None or start > 0:
            t_items = list(summary["tracks"].items())
            total_t = len(t_items)
            end = start + max(0, int(limit)) if limit is not None else total_t
            paged = dict(t_items[start:end])
            summary["tracks"] = paged
            summary["pagination"] = {
                "offset": start,
                "limit": int(limit) if limit is not None else None,
                "total_tracks": total_t,
                "returned_tracks": len(paged),
                "has_more": end < total_t,
            }
        if include_targets:
            summary["targets"] = self.list_targets(
                compact=compact,
                offset=start if (limit is not None or start > 0) else 0,
                limit=limit,
            )
        if compact:
            summary = self._compact_inspect_summary(summary)
        if sections is not None:
            want = (
                {sections} if isinstance(sections, str) else {str(s) for s in sections}
            )
            summary = {
                k: v for k, v in summary.items() if k in want or k == "pagination"
            }
        return summary

    @staticmethod
    def _format_fx_stages_text(
        stage_names: list[str],
        stage_details: list[dict[str, Any]],
    ) -> list[str]:
        if not stage_details:
            return stage_names
        return [
            f"{st['name']}(bypassed)"
            if not st.get("enabled", True)
            else str(st["name"])
            for st in stage_details
        ]

    def _collect_midi_fx_targets(
        self,
        owner: str,
        chain: Any,
        *,
        include_aliases: bool,
    ) -> list[dict[str, Any]]:
        if chain is None:
            return []
        stages = getattr(chain, "stages", None)
        if stages is None:
            return []
        from vibewhl.assembly._session_targets import _midi_fx_numeric_params

        prefix = self._canonical_owner_prefix("track", owner)
        sep = "" if prefix.endswith(":") else "."
        midi_fx_prefix = f"{prefix}{sep}midi_fx:"
        midi_fx_dot_prefix = f"{prefix}{sep}midi_fx."
        stage_list = list(stages)
        entries: list[dict[str, Any]] = []
        for stage_idx, stage in enumerate(stage_list):
            numeric_params = _midi_fx_numeric_params(stage)
            stage_name = str(getattr(stage, "name", f"stage_{stage_idx}"))
            method_name = getattr(stage, "method_name", None)
            first_for_name = next(
                (
                    i
                    for i, st in enumerate(stage_list)
                    if st.name == stage_name or st.method_name == stage_name
                ),
                None,
            )
            first_for_method = (
                next(
                    (
                        i
                        for i, st in enumerate(stage_list)
                        if st.name == method_name or st.method_name == method_name
                    ),
                    None,
                )
                if isinstance(method_name, str) and method_name
                else None
            )
            for param, base_val in numeric_params.items():
                target_str = f"{midi_fx_prefix}{stage_idx}.{param}"
                entry: dict[str, Any] = {
                    "target": target_str,
                    "owner_kind": "track",
                    "owner": owner,
                    "category": "midi_fx",
                    "param": param,
                    "stage_index": int(stage_idx),
                    "stage_name": stage_name,
                    "base": base_val,
                }
                if include_aliases:
                    target_aliases: list[str] = [
                        f"{midi_fx_dot_prefix}{stage_idx}.{param}",
                    ]
                    if first_for_name == stage_idx and stage_name:
                        target_aliases.append(f"{midi_fx_prefix}{stage_name}.{param}")
                        target_aliases.append(
                            f"{midi_fx_dot_prefix}{stage_name}.{param}"
                        )
                    if (
                        isinstance(method_name, str)
                        and method_name
                        and method_name != stage_name
                        and first_for_method == stage_idx
                    ):
                        target_aliases.append(f"{midi_fx_prefix}{method_name}.{param}")
                        target_aliases.append(
                            f"{midi_fx_dot_prefix}{method_name}.{param}"
                        )
                    entry["aliases"] = []
                    entry["target_aliases"] = list(dict.fromkeys(target_aliases))
                entries.append(entry)
        return entries

    def inspect_text(self) -> str:
        """Return a compact, human-readable text summary of ``self.inspect()``."""
        from vibewhl.assembly._session_inspect_text import format_session_inspect_text

        return format_session_inspect_text(
            self.inspect(),
            format_fx_stages=self._format_fx_stages_text,
            format_track_line=self._format_track_line_text,
            format_bus_line=self._format_bus_line_text,
        )
