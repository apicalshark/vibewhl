"""Session mixin: _SessionInspectViewsMixin."""

import math
import re
from typing import TYPE_CHECKING, Any

from vibewhl.assembly._session_models import (
    _normalize_sends,
)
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
    ) -> list[dict[str, Any]]:
        """Enumerate valid canonical modulation targets for tracks, buses, master, post-master FX, and modulators.

        Every returned ``target`` string resolves cleanly in ``Session._resolve_target()``.
        Pass ``owner`` (e.g. ``"lead"``, ``"track:lead"``, ``"bus:drums"``, ``"master"``,
        ``"post_master"``, ``"post_master_fx"``, ``"mod"``, ``"mod:lfo1"``)
        to filter results to a specific owner, and ``include_aliases=True`` to include
        accepted parameter aliases.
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

        # 1. Track targets
        for name, track in self.tracks.items():
            if not _matches("track", name):
                continue
            prefix = self._canonical_owner_prefix("track", name)
            channel_specs = (
                (
                    "trim_db",
                    float(track.trim_db),
                    sorted(self._PARAM_TRIM - {"trim_db"}),
                ),
                (
                    "gain_db",
                    float(track.gain_db),
                    sorted(self._PARAM_GAIN - {"gain_db"}),
                ),
                (
                    "fader_db",
                    float(track.fader_db),
                    sorted(self._PARAM_FADER - {"fader_db"}),
                ),
                ("pan", float(track.pan), sorted(self._PARAM_PAN - {"pan"})),
                ("width", float(track.width), sorted(self._PARAM_WIDTH - {"width"})),
            )
            for cat, base_val, aliases in channel_specs:
                entry: dict[str, Any] = {
                    "target": f"{prefix}.{cat}",
                    "owner_kind": "track",
                    "owner": name,
                    "category": cat,
                    "param": cat,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [f"{prefix}.{a}" for a in aliases]
                targets.append(entry)

            for send_target, route in _normalize_sends(track.sends).items():
                entry = {
                    "target": f"{prefix}.send:{send_target}",
                    "owner_kind": "track",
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
                    "owner_kind": "track",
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

            targets.extend(
                self._collect_fx_targets(
                    "track", name, track.fx, include_aliases=include_aliases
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
            prefix = self._canonical_owner_prefix("bus", name)
            channel_specs = (
                ("trim_db", float(bus.trim_db), sorted(self._PARAM_TRIM - {"trim_db"})),
                (
                    "gain_db",
                    float(bus.fader_db),
                    sorted(self._PARAM_GAIN - {"gain_db"}),
                ),
                (
                    "fader_db",
                    float(bus.fader_db),
                    sorted(self._PARAM_FADER - {"fader_db"}),
                ),
                ("pan", float(bus.pan), sorted(self._PARAM_PAN - {"pan"})),
                ("width", float(bus.width), sorted(self._PARAM_WIDTH - {"width"})),
            )
            for cat, base_val, aliases in channel_specs:
                entry = {
                    "target": f"{prefix}.{cat}",
                    "owner_kind": "bus",
                    "owner": name,
                    "category": cat,
                    "param": cat,
                    "base": self._json_safe(base_val),
                }
                if include_aliases:
                    entry["aliases"] = aliases
                    entry["target_aliases"] = [f"{prefix}.{a}" for a in aliases]
                targets.append(entry)

            for send_target, route in _normalize_sends(bus.sends).items():
                entry = {
                    "target": f"{prefix}.send:{send_target}",
                    "owner_kind": "bus",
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
                pan_entry = {
                    "target": f"{prefix}.send_pan:{send_target}",
                    "owner_kind": "bus",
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

        return targets

    def inspect(self, include_targets: bool = False) -> dict[str, Any]:
        """Return a structured, read-only session summary (ADR 0008 introspection).

        Covers Timeline/tempo, Meter Map, Tuning System, Tracks with
        instruments/clips/FX stages and structured details, Playlist
        clips/Sections/Chord Lane, and Bus/Aux routing with sidechains.
        Existing keys and types are preserved; pass ``include_targets=True``
        to embed ``self.list_targets()``.
        """
        tl = self.timeline
        tracks: dict[str, Any] = {}
        for name, t in self.tracks.items():
            tracks[name] = {
                "trim_db": self._json_safe(t.trim_db),
                "gain_db": self._json_safe(t.gain_db),
                "fader_db": self._json_safe(t.fader_db),
                "pan": self._json_safe(t.pan),
                "width": self._json_safe(t.width),
                "bus": t.bus,
                "sends": self._json_safe(self._sends_for_inspect(t.sends)),
                "mute": t.mute,
                "solo": t.solo,
                "has_volume_automation": t.volume_automation is not None,
                "has_pan_automation": t.pan_automation is not None,
                "has_width_automation": t.width_automation is not None,
                "has_modulations": bool(t.modulations),
                "offset_samples": t.offset_samples,
                "phase_invert": t.phase_invert,
                "fx_stages": self._fx_stage_names(t.fx),
                "fx_stage_details": self._fx_stage_details(t.fx),
                "midi_fx_stages": self._fx_stage_names(t.midi_fx),
                "midi_fx_stage_details": self._midi_fx_stage_details(t.midi_fx),
                "instrument": type(t.instrument).__name__
                if t.instrument is not None
                else None,
                "instrument_details": self._instrument_details(t),
                "has_audio": t.audio is not None,
                "freeze_mode": t.freeze_mode,
                "follow_chords": t.follow_chords,
                "tuning": self._tuning_for_inspect(t.tuning)["name"]
                if t.tuning is not None
                else None,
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

        summary: dict[str, Any] = {
            "title": self.title,
            "bpm": self._json_safe(self.bpm),
            "bars": self._json_safe(self.bars),
            "beats_per_bar": self.beats_per_bar,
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
            "tracks": tracks,
            "buses": {
                name: {
                    "is_aux": b.is_aux,
                    "trim_db": self._json_safe(b.trim_db),
                    "gain_db": self._json_safe(b.fader_db),
                    "fader_db": self._json_safe(b.fader_db),
                    "pan": self._json_safe(b.pan),
                    "width": self._json_safe(b.width),
                    "phase_invert": b.phase_invert,
                    "sends": self._json_safe(self._sends_for_inspect(b.sends)),
                    "output_bus": b.output_bus,
                    "mute": b.mute,
                    "solo": b.solo,
                    "has_volume_automation": b.volume_automation is not None,
                    "has_pan_automation": b.pan_automation is not None,
                    "has_width_automation": b.width_automation is not None,
                    "has_modulations": bool(b.modulations),
                    "fx_stages": self._fx_stage_names(b.fx),
                    "fx_stage_details": self._fx_stage_details(b.fx),
                }
                for name, b in self.buses.items()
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
            "vca_groups": {
                v_name: {
                    "members": list(v.members),
                    "fader_db": self._json_safe(v.fader_db),
                    "mute": bool(v.mute),
                    "solo": bool(v.solo),
                }
                for v_name, v in self.vca_groups.items()
            },
            "control_room": {
                "enabled": bool(self.control_room.enabled),
                "dim_db": self._json_safe(self.control_room.dim_db),
                "mono": bool(self.control_room.mono),
                "fx_stages": self._fx_stage_names(self.control_room.fx),
            },
            "reference": {
                "loaded": self.reference_audio is not None,
                "name": self.reference_name,
            },
            "take_lanes": {
                t_name: {
                    "name": ln.name,
                    "mute": bool(ln.mute),
                    "takes": len(ln.takes),
                    "comp_regions": len(ln.comp_regions),
                }
                for t_name, ln in getattr(self.playlist, "take_lanes", {}).items()
            },
            "playlist": {
                "clips": playlist_clips,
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
        if include_targets:
            summary["targets"] = self.list_targets()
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

    def inspect_text(self) -> str:
        """Return a compact, human-readable text summary of ``self.inspect()``."""
        info = self.inspect()
        meter_changes = info["meter_map"]["changes"]
        if not meter_changes:
            meter_s = f"{info['beats_per_bar']}/4"
        elif len(meter_changes) == 1 and meter_changes[0]["bar"] == 0:
            mc = meter_changes[0]
            meter_s = f"{mc['numerator']}/{mc['denominator']}"
        else:
            meter_s = ", ".join(
                f"{mc['numerator']}/{mc['denominator']}@bar{mc['bar']}"
                for mc in meter_changes
            )
        lines = [
            (
                f"Session '{info['title']}' | {info['bpm']:.1f} BPM | {info['bars']} bars "
                f"({meter_s}, {info['duration_seconds']:.2f}s)"
            )
        ]
        tuning_info = info["tuning_system"]
        if tuning_info.get("status") != "default":
            details = []
            if "scale_size" in tuning_info:
                details.append(f"{tuning_info['scale_size']}-note")
            if "reference_hz" in tuning_info:
                details.append(f"ref={tuning_info['reference_hz']:.1f}Hz")
            detail_s = f" ({', '.join(details)})" if details else ""
            lines.append(f"Tuning: {tuning_info['name']}{detail_s}")
        tempo_pts = info.get("tempo_points") or []
        if len(tempo_pts) > 1 or (
            len(tempo_pts) == 1
            and abs(float(tempo_pts[0][1]) - float(info["bpm"])) > 1e-6
        ):
            tempo_s = ", ".join(
                f"{float(b):.1f}->{float(bpm_v):.1f}" for b, bpm_v in tempo_pts
            )
            lines.append(f"Tempo changes: {tempo_s}")
        if info["tracks"]:
            lines.append(f"Tracks ({len(info['tracks'])}):")
            for name, t in info["tracks"].items():
                flags = []
                if t["mute"]:
                    flags.append("M")
                if t["solo"]:
                    flags.append("S")
                if t.get("phase_invert"):
                    flags.append("phase_inv")
                if t.get("is_frozen"):
                    flags.append(
                        "F:pre" if t.get("freeze_mode") == "pre_fader" else "F"
                    )
                flag_s = f" [{','.join(flags)}]" if flags else ""
                width_val = t.get("width", 1.0)
                width_s = (
                    f" width={float(width_val):.2f}"
                    if width_val is not None and abs(float(width_val) - 1.0) > 1e-6
                    else ""
                )
                inst_s = self._format_instrument_text(t)
                sends_s = self._format_sends_text(t.get("sends"))
                auto_s = self._format_automation_flags_text(t)
                fx_labels = self._format_fx_stages_text(
                    t["fx_stages"], t.get("fx_stage_details", [])
                )
                fx_s = f" fx={fx_labels}" if fx_labels else ""
                tuning_s = f" tuning={t['tuning']}" if t.get("tuning") else ""
                midi_fx_labels = self._format_fx_stages_text(
                    t.get("midi_fx_stages", []), t.get("midi_fx_stage_details", [])
                )
                midi_fx_s = f" midi_fx={midi_fx_labels}" if midi_fx_labels else ""
                lines.append(
                    f"  - {name}: bus={t['bus']} trim={t['trim_db']:+.1f}dB "
                    f"fader={t['fader_db']:+.1f}dB pan={t['pan']:+.2f}{width_s}"
                    f"{flag_s}{inst_s}{sends_s}{auto_s}{tuning_s}{fx_s}{midi_fx_s}"
                )
        if info["buses"]:
            lines.append(f"Buses ({len(info['buses'])}):")
            for name, b in info["buses"].items():
                kind = "aux" if b["is_aux"] else "bus"
                out_b = b["output_bus"] or "master"
                bflags = []
                if b.get("mute"):
                    bflags.append("M")
                if b.get("solo"):
                    bflags.append("S")
                if b.get("phase_invert"):
                    bflags.append("phase_inv")
                bflag_s = f" [{','.join(bflags)}]" if bflags else ""
                bwidth = b.get("width", 1.0)
                bwidth_s = (
                    f" width={float(bwidth):.2f}"
                    if bwidth is not None and abs(float(bwidth) - 1.0) > 1e-6
                    else ""
                )
                bsends_s = self._format_sends_text(b.get("sends"))
                bauto_s = self._format_automation_flags_text(b)
                fx_labels = self._format_fx_stages_text(
                    b["fx_stages"], b.get("fx_stage_details", [])
                )
                fx_s = f" fx={fx_labels}" if fx_labels else ""
                lines.append(
                    f"  - {name} ({kind} -> {out_b}): trim={b['trim_db']:+.1f}dB "
                    f"fader={b['fader_db']:+.1f}dB pan={b['pan']:+.2f}{bwidth_s}"
                    f"{bflag_s}{bsends_s}{bauto_s}{fx_s}"
                )
        if info.get("vca_groups"):
            lines.append(f"VCA Groups ({len(info['vca_groups'])}):")
            for vname, v in info["vca_groups"].items():
                vflags = []
                if v["mute"]:
                    vflags.append("M")
                if v["solo"]:
                    vflags.append("S")
                vflag_s = f" [{','.join(vflags)}]" if vflags else ""
                lines.append(
                    f"  - {vname}: fader={v['fader_db']:+.1f}dB "
                    f"members={v['members']}{vflag_s}"
                )
        if info["sidechains"]:
            lines.append(
                "Sidechains: "
                + ", ".join(
                    f"{s['trigger']}->{s['target']} ({s['ratio']}:1)"
                    for s in info["sidechains"]
                )
            )
        if info.get("modulators"):
            lines.append(
                "Modulators: "
                + ", ".join(
                    f"{mname}({mdata['class']})"
                    for mname, mdata in info["modulators"].items()
                )
            )
        if info["modulations"]:
            lines.append(f"Modulations ({len(info['modulations'])}):")
            for m in info["modulations"]:
                src_lbl = (
                    f"{m['source_name']}:{m['source']}"
                    if m.get("source_name")
                    else str(m["source"])
                )
                dis_s = " [disabled]" if not m.get("enabled", True) else ""
                lines.append(
                    f"  - [{m['owner']}] {src_lbl} -> {m['target']} "
                    f"(depth={m['depth']}, mode={m['mode']}){dis_s}"
                )
        if info["playlist"]["sections"]:
            lines.append(
                "Sections: "
                + ", ".join(
                    f"{s['name']}@{s['start_beat']:.1f}..{s['end_beat']:.1f}"
                    + (" [M]" if s.get("mute") else "")
                    for s in info["playlist"]["sections"]
                )
            )
        if info["playlist"]["chord_lane"]:
            lines.append(
                "Chords: "
                + ", ".join(
                    f"{c['chord']}@{c['start_beat']:.1f}..{c['end_beat']:.1f}"
                    for c in info["playlist"]["chord_lane"]
                )
            )
        lines.append(
            f"Master: gain={info['master_gain_db']:+.1f} dB, width={info['master_width']:.2f}"
        )
        if info["master_fx_stages"]:
            master_labels = self._format_fx_stages_text(
                info["master_fx_stages"], info.get("master_fx_stage_details", [])
            )
            lines.append(f"Master FX: {master_labels}")
        if info["post_master_fx_stages"]:
            post_labels = self._format_fx_stages_text(
                info["post_master_fx_stages"],
                info.get("post_master_fx_stage_details", []),
            )
            lines.append(f"Post-Master FX: {post_labels}")
        return "\n".join(lines)
