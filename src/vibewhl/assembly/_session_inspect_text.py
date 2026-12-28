"""Human-readable text formatter for ``Session.inspect_text()``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def format_session_inspect_text(
    info: dict[str, Any],
    *,
    format_fx_stages: Callable[[list[str], list[dict[str, Any]]], list[str]],
    format_track_line: Callable[
        [str, dict[str, Any], Callable[[list[str], list[dict[str, Any]]], list[str]]],
        str,
    ],
    format_bus_line: Callable[
        [str, dict[str, Any], Callable[[list[str], list[dict[str, Any]]], list[str]]],
        str,
    ],
) -> str:
    """Format a ``Session.inspect()`` dictionary into a concise multi-line text summary."""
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
    pan_law_s = (
        f" | pan_law={info['pan_law']}"
        if info.get("pan_law") and info["pan_law"] != "-3db_compensated"
        else ""
    )
    pdc_s = " | PDC=off" if info.get("delay_compensation") is False else ""
    lines = [
        (
            f"Session '{info['title']}' | {info['bpm']:.1f} BPM | {info['bars']} bars "
            f"({meter_s}, {info['duration_seconds']:.2f}s){pan_law_s}{pdc_s}"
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
        len(tempo_pts) == 1 and abs(float(tempo_pts[0][1]) - float(info["bpm"])) > 1e-6
    ):
        tempo_s = ", ".join(
            f"{float(b):.1f}->{float(bpm_v):.1f}" for b, bpm_v in tempo_pts
        )
        lines.append(f"Tempo changes: {tempo_s}")
    if info["tracks"]:
        lines.append(f"Tracks ({len(info['tracks'])}):")
        for name, t in info["tracks"].items():
            lines.append(format_track_line(name, t, format_fx_stages))
    if info.get("folder_tree"):
        from vibewhl.assembly._session_folders import format_folder_tree_lines

        lines.append(f"Folders ({len(info['folder_tree'])}):")
        lines.extend(format_folder_tree_lines(info["folder_tree"]))
    if info["buses"]:
        lines.append(f"Buses ({len(info['buses'])}):")
        for name, b in info["buses"].items():
            lines.append(format_bus_line(name, b, format_fx_stages))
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
    if info.get("link_groups"):
        lines.append(f"Link Groups ({len(info['link_groups'])}):")
        for lg_name, lg in info["link_groups"].items():
            dis_s = " [disabled]" if not lg.get("enabled", True) else ""
            lines.append(f"  - {lg_name}: members={lg['members']}{dis_s}")
    if info.get("mix_snapshots"):
        lines.append(
            "Mix Snapshots: " + ", ".join(sorted(info["mix_snapshots"].keys()))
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
    if info["playlist"].get("markers"):
        lines.append(
            "Markers: "
            + ", ".join(
                f"{m['name']}@{float(m['beat']):.1f}"
                for m in info["playlist"]["markers"]
            )
        )
    if info["playlist"].get("take_lanes"):
        lines.append(
            "Take Lanes: "
            + ", ".join(
                f"{tname}({ln['takes']} takes, {ln['comp_regions']} regions"
                + (", M" if ln.get("mute") else "")
                + ")"
                for tname, ln in info["playlist"]["take_lanes"].items()
            )
        )
    if info["playlist"].get("key_map"):
        lines.append(
            "Key Map: "
            + ", ".join(
                f"{km['tonic']} {km['mode']}@{km['start_beat']:.1f}"
                + (f" ({km['label']})" if km.get("label") else "")
                for km in info["playlist"]["key_map"]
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
        master_labels = format_fx_stages(
            info["master_fx_stages"], info.get("master_fx_stage_details", [])
        )
        lines.append(f"Master FX: {master_labels}")
    if info["post_master_fx_stages"]:
        post_labels = format_fx_stages(
            info["post_master_fx_stages"],
            info.get("post_master_fx_stage_details", []),
        )
        lines.append(f"Post-Master FX: {post_labels}")
    cr = info.get("control_room", {})
    if (
        not cr.get("enabled", True)
        or abs(float(cr.get("dim_db") or 0.0)) > 1e-9
        or cr.get("mono")
        or cr.get("fx_stages")
        or (cr.get("speaker_profile") and cr.get("speaker_profile") != "nearfield")
        or (cr.get("channel_mode") and cr.get("channel_mode") != "stereo")
        or cr.get("crossfeed")
        or cr.get("codec_preview")
        or cr.get("loudness_target")
        or (cr.get("spatial_folddown") and cr.get("spatial_folddown") != "none")
    ):
        cr_parts = [
            f"enabled={cr.get('enabled', True)}",
            f"dim={float(cr.get('dim_db') or 0.0):+.1f}dB",
        ]
        if cr.get("mono"):
            cr_parts.append("mono")
        if cr.get("speaker_profile") and cr.get("speaker_profile") != "nearfield":
            cr_parts.append(f"speaker={cr['speaker_profile']}")
        if cr.get("channel_mode") and cr.get("channel_mode") != "stereo":
            cr_parts.append(f"channel={cr['channel_mode']}")
        if cr.get("crossfeed"):
            cr_parts.append("crossfeed")
        if cr.get("codec_preview"):
            art_s = " (artifacts)" if cr.get("codec_artifacts_only") else ""
            cr_parts.append(
                f"codec={cr['codec_preview']}@{cr.get('codec_bitrate', '128k')}{art_s}"
            )
        if cr.get("loudness_target"):
            cr_parts.append(f"loudness={cr['loudness_target']}")
        if cr.get("spatial_folddown") and cr.get("spatial_folddown") != "none":
            cr_parts.append(f"folddown={cr['spatial_folddown']}")
        if cr.get("fx_stages"):
            cr_labels = format_fx_stages(
                cr["fx_stages"], cr.get("fx_stage_details", [])
            )
            cr_parts.append(f"fx={cr_labels}")
        lines.append("Control Room: " + ", ".join(cr_parts))
    sp_map = info.get("spatial_placements") or {}
    if sp_map:
        lines.append(
            "Spatial Placements: "
            + ", ".join(
                f"{tn}(az={float(sp['azimuth_deg']):+.0f}deg, el={float(sp['elevation_deg']):+.0f}deg, d={float(sp['distance_m']):.1f}m, {sp['role']})"
                for tn, sp in sp_map.items()
            )
        )
    ref = info.get("reference", {})
    if ref.get("loaded"):
        ref_name = ref.get("name") or "reference"
        lines.append(f"Reference: loaded ({ref_name})")
    return "\n".join(lines)


def collect_midi_fx_targets(
    prefix: str,
    owner: str,
    chain: Any,
    *,
    include_aliases: bool,
) -> list[dict[str, Any]]:
    """Collect inspectable numeric MIDI FX stage parameter targets for a track."""
    if chain is None:
        return []
    from vibewhl.core.midi_fx_rack import MidiFXRack

    sep = "" if prefix.endswith(":") else "."
    midi_fx_prefix = f"{prefix}{sep}midi_fx:"
    midi_fx_dot_prefix = f"{prefix}{sep}midi_fx."
    if isinstance(chain, MidiFXRack):
        from vibewhl.assembly._session_targets import _midi_fx_numeric_params

        rack_entries: list[dict[str, Any]] = []
        for mi in range(8):
            m_name = f"macro_{mi + 1}"
            rec: dict[str, Any] = {
                "target": f"{midi_fx_prefix}{m_name}",
                "owner_kind": "track",
                "owner": owner,
                "category": "midi_fx",
                "param": m_name,
                "current": float(chain.macros[mi]),
            }
            if include_aliases:
                rec["aliases"] = [f"{midi_fx_dot_prefix}{m_name}"]
            rack_entries.append(rec)
        sel_rec: dict[str, Any] = {
            "target": f"{midi_fx_prefix}chain_selector",
            "owner_kind": "track",
            "owner": owner,
            "category": "midi_fx",
            "param": "chain_selector",
            "current": float(chain.chain_selector),
        }
        if include_aliases:
            sel_rec["aliases"] = [f"{midi_fx_dot_prefix}chain_selector"]
        rack_entries.append(sel_rec)
        for ch in chain.chains:
            for s_idx, st in enumerate(list(ch.midi_fx.stages)):
                s_name = str(getattr(st, "name", f"stage_{s_idx}"))
                for p_name, p_val in sorted(_midi_fx_numeric_params(st).items()):
                    t_str = f"{midi_fx_prefix}{ch.name}.{s_name}.{p_name}"
                    p_rec: dict[str, Any] = {
                        "target": t_str,
                        "owner_kind": "track",
                        "owner": owner,
                        "category": "midi_fx",
                        "chain": ch.name,
                        "stage": s_name,
                        "param": p_name,
                        "current": float(p_val),
                    }
                    if include_aliases:
                        p_rec["aliases"] = [
                            f"{midi_fx_prefix}{ch.name}.{s_idx}.{p_name}",
                            f"{midi_fx_dot_prefix}{ch.name}.{s_name}.{p_name}",
                        ]
                    rack_entries.append(p_rec)
        return rack_entries
    stages = getattr(chain, "stages", None)
    if stages is None:
        return []
    from vibewhl.assembly._session_targets import _midi_fx_numeric_params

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
                    target_aliases.append(f"{midi_fx_dot_prefix}{stage_name}.{param}")
                if (
                    isinstance(method_name, str)
                    and method_name
                    and method_name != stage_name
                    and first_for_method == stage_idx
                ):
                    target_aliases.append(f"{midi_fx_prefix}{method_name}.{param}")
                    target_aliases.append(f"{midi_fx_dot_prefix}{method_name}.{param}")
                entry["aliases"] = []
                entry["target_aliases"] = list(dict.fromkeys(target_aliases))
            entries.append(entry)
    return entries


def serialize_control_room_view(
    control_room: Any,
    *,
    json_safe: Callable[[Any], Any],
    fx_stage_names: Callable[[Any], list[str]],
    fx_stage_details: Callable[[Any], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Serialize ``Session.control_room`` for ``Session.inspect()``."""
    return {
        "enabled": bool(control_room.enabled),
        "dim_db": json_safe(control_room.dim_db),
        "mono": bool(control_room.mono),
        "speaker_profile": control_room.speaker_profile,
        "channel_mode": control_room.channel_mode,
        "crossfeed": bool(control_room.crossfeed),
        "crossfeed_cutoff_hz": json_safe(control_room.crossfeed_cutoff_hz),
        "crossfeed_feed_db": json_safe(control_room.crossfeed_feed_db),
        "codec_preview": control_room.codec_preview,
        "codec_bitrate": control_room.codec_bitrate,
        "codec_artifacts_only": bool(control_room.codec_artifacts_only),
        "loudness_target": (
            control_room.loudness_target.name
            if control_room.loudness_target is not None
            and not isinstance(control_room.loudness_target, str)
            else control_room.loudness_target
        ),
        "loudness_allow_boost": bool(control_room.loudness_allow_boost),
        "spatial_folddown": str(control_room.spatial_folddown),
        "gain_match": bool(control_room.gain_match),
        "headphone_cal": (
            [
                {
                    "freq_hz": json_safe(b.freq_hz),
                    "gain_db": json_safe(b.gain_db),
                    "q": json_safe(b.q),
                }
                for b in control_room.headphone_cal
            ]
            if control_room.headphone_cal is not None
            else None
        ),
        "fx_stages": fx_stage_names(control_room.fx),
        "fx_stage_details": fx_stage_details(control_room.fx),
    }
