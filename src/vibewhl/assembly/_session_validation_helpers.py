"""Validation helper functions extracted from session validation and mix-helpers modules."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from vibewhl.core.analysis import _validate_curve_options
from vibewhl.core.buffer import (
    _validate_wav_export_options,
    validate_pan_law,
    validate_pan_mode,
)
from vibewhl.core.dither import normalize_dither_mode
from vibewhl.core.errors import (
    ParameterValidationError,
    validate_finite_float,
    validate_optional_finite_float,
)
from vibewhl.core.routing_types import _normalize_sends


def validate_take_lanes(
    playlist: Any,
    report: Any,
    *,
    track_names: Any = None,
    tracks: Mapping[str, Any] | None = None,
    link_groups: Mapping[str, Any] | None = None,
) -> None:
    """Validate any TakeLanes registered on the Session playlist."""
    take_lanes = getattr(playlist, "take_lanes", None)
    if not isinstance(take_lanes, dict):
        return
    known_tracks = set(track_names) if track_names is not None else None
    for track_name, lane in take_lanes.items():
        if known_tracks is not None and track_name not in known_tracks:
            report.add_warning(
                code="orphan_take_lane",
                location=f"playlist.take_lanes[{track_name!r}]",
                message=(
                    f"TakeLane '{track_name}' does not match any Track in Session.tracks."
                ),
                hint=(
                    f"Add a track named '{track_name}' or remove the orphan take lane "
                    "from Session.playlist.take_lanes."
                ),
            )
        if (
            tracks is not None
            and track_name in tracks
            and getattr(lane, "is_midi", False)
            and getattr(tracks[track_name], "instrument", None) is None
        ):
            report.add_error(
                code="midi_take_lane_without_instrument",
                location=f"playlist.take_lanes[{track_name!r}]",
                message=(
                    f"MIDI TakeLane '{track_name}' is attached to a track with no instrument."
                ),
                hint=f"Attach an instrument to Track '{track_name}' so its MIDI takes can render.",
            )
        val_fn = getattr(lane, "validate", None)
        if callable(val_fn):
            report.extend(val_fn(location=f"playlist.take_lanes[{track_name!r}]"))

    if link_groups:
        for lg_name, lg in link_groups.items():
            if not getattr(lg, "enabled", True) or not getattr(
                lg, "link_comping", False
            ):
                continue
            member_counts: dict[str, int] = {}
            for raw_m in getattr(lg, "members", ()):
                m_str = str(raw_m).strip()
                if m_str.startswith("bus:"):
                    continue
                t_name = m_str[6:].strip() if m_str.startswith("track:") else m_str
                if tracks is not None and t_name not in tracks:
                    continue
                if t_name in take_lanes:
                    member_counts[t_name] = len(
                        getattr(take_lanes[t_name], "takes", ())
                    )
            if len(set(member_counts.values())) > 1:
                summary = ", ".join(
                    f"{k}={v}" for k, v in sorted(member_counts.items())
                )
                report.add_error(
                    code="incompatible_linked_comp_takes",
                    location=f"link_groups[{lg_name!r}]",
                    message=(
                        f"Comp-linked MixLinkGroup '{lg_name}' has incompatible take counts "
                        f"across member tracks: {summary}."
                    ),
                    hint="Ensure all comp-linked tracks in the group have the same number of takes.",
                )


def validate_session_mix_params_helper(session: Any, report: Any) -> None:
    """Defensively validate finiteness & bounds of Session/Track/Bus/VCA/Send/Sidechain mix params."""

    def _chk(
        location: str,
        name: str,
        value: Any,
        *,
        min_value: float | None = None,
        max_value: float | None = None,
        strictly_positive: bool = False,
        optional: bool = False,
    ) -> None:
        try:
            fn = validate_optional_finite_float if optional else validate_finite_float
            fn(
                name,
                value,
                min_value=min_value,
                max_value=max_value,
                strictly_positive=strictly_positive,
                location=location,
            )
        except ParameterValidationError as exc:
            report.add_error(
                code="invalid_mix_parameter",
                location=location,
                message=str(exc),
                hint=exc.hint or f"Set {name} to a valid finite number.",
            )

    def _chk_pan_law(location: str, val: Any) -> None:
        try:
            validate_pan_law(val)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_pan_law",
                location=location,
                message=str(exc),
                hint="Use a valid PanLaw (e.g. '-3db_compensated', '-3db', '-4.5db', '-6db', '0db').",
            )

    def _chk_pan_mode(location: str, val: Any) -> None:
        try:
            validate_pan_mode(val)
        except (ValueError, TypeError) as exc:
            report.add_error(
                code="invalid_pan_mode",
                location=location,
                message=str(exc),
                hint="Use one of: balance, stereo, dual.",
            )

    _chk_pan_law("session.pan_law", getattr(session, "pan_law", "-3db_compensated"))
    _chk("session.master_gain_db", "Session.master_gain_db", session.master_gain_db)
    _chk(
        "session.master_width",
        "Session.master_width",
        session.master_width,
        min_value=0.0,
    )
    for v_name, vca in session.vca_groups.items():
        _chk(f"vca:{v_name}.fader_db", "VCAGroup.fader_db", vca.fader_db)

    from vibewhl.assembly._session_folders import validate_folders_helper

    validate_folders_helper(session, report)

    for kind, mapping in (("track", session.tracks), ("bus", session.buses)):
        label = "Track" if kind == "track" else "Bus"
        for name, obj in mapping.items():
            _chk(f"{kind}:{name}.trim_db", f"{label}.trim_db", obj.trim_db)
            _chk(f"{kind}:{name}.fader_db", f"{label}.fader_db", obj.fader_db)
            _chk(f"{kind}:{name}.width", f"{label}.width", obj.width, min_value=0.0)
            _chk_pan_mode(
                f"{kind}:{name}.pan_mode", getattr(obj, "pan_mode", "balance")
            )
            if getattr(obj, "pan_law", None) is not None:
                _chk_pan_law(f"{kind}:{name}.pan_law", obj.pan_law)
            for pan_attr in ("pan", "pan_l", "pan_r"):
                _chk(
                    f"{kind}:{name}.{pan_attr}",
                    f"{label}.{pan_attr}",
                    getattr(obj, pan_attr),
                    min_value=-1.0,
                    max_value=1.0,
                )
            try:
                sends = _normalize_sends(obj.sends)
            except (TypeError, ValueError):
                sends = {}
            for send in sends.values():
                _chk(
                    f"{kind}:{name}.sends.{send.target}.gain_db",
                    "SendRoute.gain_db",
                    send.gain_db,
                )
                _chk_pan_mode(
                    f"{kind}:{name}.sends.{send.target}.pan_mode",
                    getattr(send, "pan_mode", "balance"),
                )
                send_pan_law = getattr(send, "pan_law", None)
                if send_pan_law is not None:
                    _chk_pan_law(
                        f"{kind}:{name}.sends.{send.target}.pan_law",
                        send_pan_law,
                    )

    for idx, route in enumerate(session.sidechains):
        if route.mode not in (
            "fullband",
            "multiband",
            "dynamic_eq",
            "spectral",
            "vocal_rider",
        ):
            report.add_error(
                code="invalid_sidechain_mode",
                location=f"sidechain[{idx}].mode",
                message=f"Unknown SidechainRoute mode '{route.mode}'.",
                hint="Use one of: fullband, multiband, dynamic_eq, spectral, vocal_rider.",
            )
        if route.trigger_tap is not None and route.trigger_tap not in (
            "pre_fx",
            "post_fx",
            "bus",
        ):
            report.add_error(
                code="invalid_sidechain_trigger_tap",
                location=f"sidechain[{idx}].trigger_tap",
                message=f"Unknown SidechainRoute trigger_tap '{route.trigger_tap}'.",
                hint="Use one of: pre_fx, post_fx, bus, or None.",
            )
        _chk(
            f"sidechain[{idx}].threshold_db",
            "SidechainRoute.threshold_db",
            route.threshold_db,
        )
        for pos_attr in ("ratio", "attack_ms", "release_ms", "freq_hz", "q"):
            _chk(
                f"sidechain[{idx}].{pos_attr}",
                f"SidechainRoute.{pos_attr}",
                getattr(route, pos_attr),
                strictly_positive=True,
            )
        for nn_attr in ("max_depth_db", "max_cut_db"):
            _chk(
                f"sidechain[{idx}].{nn_attr}",
                f"SidechainRoute.{nn_attr}",
                getattr(route, nn_attr),
                min_value=0.0,
            )
        for opt_hz in ("low_hz", "high_hz", "key_hp_hz", "key_lp_hz"):
            _chk(
                f"sidechain[{idx}].{opt_hz}",
                f"SidechainRoute.{opt_hz}",
                getattr(route, opt_hz),
                strictly_positive=True,
                optional=True,
            )
        if (
            route.low_hz is not None
            and route.high_hz is not None
            and isinstance(route.low_hz, (int, float))
            and isinstance(route.high_hz, (int, float))
            and float(route.low_hz) >= float(route.high_hz)
        ):
            report.add_error(
                code="invalid_sidechain_band",
                location=f"sidechain[{idx}].low_hz",
                message=(
                    f"SidechainRoute.low_hz ({route.low_hz}) must be strictly less than "
                    f"high_hz ({route.high_hz})."
                ),
                hint="Set low_hz < high_hz for multiband sidechain ducking.",
            )
        if (
            route.key_hp_hz is not None
            and route.key_lp_hz is not None
            and isinstance(route.key_hp_hz, (int, float))
            and isinstance(route.key_lp_hz, (int, float))
            and float(route.key_hp_hz) >= float(route.key_lp_hz)
        ):
            report.add_error(
                code="invalid_sidechain_key_filter",
                location=f"sidechain[{idx}].key_hp_hz",
                message=(
                    f"SidechainRoute.key_hp_hz ({route.key_hp_hz}) must be strictly less than "
                    f"key_lp_hz ({route.key_lp_hz})."
                ),
                hint="Set key_hp_hz < key_lp_hz for the sidechain detector bandpass filter.",
            )

    from vibewhl.fx._stage_ops import collect_fx_sidechain_keys

    fx_owners: list[tuple[str, Any]] = [
        *((f"track:{tname}.fx", trk.fx) for tname, trk in session.tracks.items()),
        *((f"bus:{bname}.fx", bus.fx) for bname, bus in session.buses.items()),
    ]
    if getattr(session, "master_fx", None) is not None:
        fx_owners.append(("master_fx", session.master_fx))
    for loc, fx_obj in fx_owners:
        for sc_key in collect_fx_sidechain_keys(fx_obj):
            kind, val = session._parse_trigger_spec(sc_key, default_track_tap="post_fx")
            if kind == "bus":
                if str(val) not in session.buses:
                    report.add_error(
                        code="unknown_fx_sidechain_key",
                        location=loc,
                        message=f"FX stage references unknown sidechain bus '{sc_key}'.",
                        hint=f"Add bus '{val}' or update the symbolic sidechain key.",
                    )
            elif kind in ("pre_fx", "post_fx"):
                if str(val) not in session.tracks:
                    report.add_error(
                        code="unknown_fx_sidechain_key",
                        location=loc,
                        message=f"FX stage references unknown sidechain track '{sc_key}'.",
                        hint=f"Add track '{val}' or update the symbolic sidechain key.",
                    )
            else:
                report.add_error(
                    code="unknown_fx_sidechain_key",
                    location=loc,
                    message=f"FX stage references unknown sidechain key '{sc_key}'.",
                    hint="Use a valid track name, 'pre_fx:<track>', 'post_fx:<track>', or 'bus:<bus>'.",
                )


def validate_export_options_helper(
    report: Any,
    *,
    clip_guard: Any,
    dither: Any,
    report_curve_mode: Any,
) -> None:
    """Validate WAV clip_guard, dither, and report_curve_mode options."""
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


def validate_channel_delays_and_offsets_helper(session: Any, report: Any) -> None:
    """Validate finite channel delay_ms on tracks/buses and integer offset_samples on tracks."""
    for kind, mapping in (("track", session.tracks), ("bus", session.buses)):
        label = "Track" if kind == "track" else "Bus"
        for name, obj in mapping.items():
            delay_val = getattr(obj, "delay_ms", 0.0)
            try:
                validate_finite_float(
                    f"{label}.delay_ms",
                    delay_val,
                    location=f"{kind}:{name}.delay_ms",
                )
            except ParameterValidationError as exc:
                report.add_error(
                    code="invalid_channel_delay",
                    location=f"{kind}:{name}.delay_ms",
                    message=str(exc),
                    hint=f"Set {label}.delay_ms to a finite float in milliseconds.",
                )
            if kind == "track":
                off = getattr(obj, "offset_samples", 0)
                if isinstance(off, bool) or not isinstance(off, int):
                    report.add_error(
                        code="invalid_offset_samples",
                        location=f"track:{name}.offset_samples",
                        message=f"Track '{name}'.offset_samples must be an int, got {off!r}.",
                        hint="Set Track.offset_samples to an integer sample offset.",
                    )


def validate_control_room_helper(session: Any, report: Any) -> None:
    """Validate Session.control_room, cue_mixes, and listen_config."""
    from vibewhl.fx.chain import FXChain

    cr = getattr(session, "_control_room", None)
    if cr is not None:
        try:
            validate_finite_float(
                "ControlRoomConfig.dim_db",
                cr.dim_db,
                location="control_room.dim_db",
            )
        except ParameterValidationError as exc:
            report.add_error(
                code="invalid_control_room_dim_db",
                location="control_room.dim_db",
                message=str(exc),
                hint="Set control_room.dim_db to a finite dB value (e.g. -12.0 or 0.0).",
            )
        if cr.fx is not None:
            if isinstance(cr.fx, FXChain):
                report.extend(cr.fx.validate(location="control_room.fx"))
            else:
                report.add_error(
                    code="invalid_control_room_fx",
                    location="control_room.fx",
                    message=(
                        "ControlRoomConfig.fx must be an FXChain or None, "
                        f"got {type(cr.fx).__name__}."
                    ),
                    hint="Pass an FXChain instance or None for control_room.fx.",
                )

    # Validate Cue Mixes (send targets and FX chains)
    cue_mixes = getattr(session, "_cue_mixes", None)
    if isinstance(cue_mixes, dict):
        all_sources = sorted(set(session.tracks.keys()) | set(session.buses.keys()))
        for cname, cm in cue_mixes.items():
            for src_name in cm.sends:
                if src_name not in session.tracks and src_name not in session.buses:
                    avail = ", ".join(all_sources) or "(none)"
                    report.add_error(
                        code="unknown_cue_send_target",
                        location=f"cue_mix:{cname}.sends.{src_name}",
                        message=(
                            f"CueMix '{cname}' references unknown track/bus '{src_name}'."
                        ),
                        hint=f"Choose an existing track or bus: {avail}.",
                    )
            if cm.fx is not None:
                if isinstance(cm.fx, FXChain):
                    report.extend(cm.fx.validate(location=f"cue_mix:{cname}.fx"))
                else:
                    report.add_error(
                        code="invalid_cue_mix_fx",
                        location=f"cue_mix:{cname}.fx",
                        message=(
                            f"CueMix '{cname}' fx must be an FXChain or None, "
                            f"got {type(cm.fx).__name__}."
                        ),
                        hint="Pass an FXChain instance or None for CueMix.fx.",
                    )

    # Validate ListenConfig target
    lc = getattr(session, "_listen_config", None)
    if lc is not None and lc.target is not None:
        tgt = str(lc.target)
        valid_target = False
        if tgt.startswith("track:"):
            valid_target = tgt[6:] in session.tracks
        elif tgt.startswith("bus:"):
            valid_target = tgt[4:] in session.buses
        else:
            valid_target = tgt in session.tracks or tgt in session.buses
        if not valid_target:
            avail_list = sorted(set(session.tracks.keys()) | set(session.buses.keys()))
            avail = ", ".join(avail_list) or "(none)"
            report.add_error(
                code="unknown_listen_target",
                location="listen_config.target",
                message=f"ListenConfig target '{tgt}' does not match any track or bus.",
                hint=f"Set listen target to an existing track or bus ({avail}) or None.",
            )


def validate_audio_clips_helper(
    track_name: str,
    clips: Any,
    report: Any,
) -> None:
    """Preflight-validate AudioClip numeric fields, file sources, and per-clip FXChains."""
    from pathlib import Path

    from vibewhl.core._asset_resolver import resolve_asset_path
    from vibewhl.core.playlist import AudioClip
    from vibewhl.fx.chain import FXChain

    for idx, clip in enumerate(clips):
        if not isinstance(clip, AudioClip) or clip.mute:
            continue
        loc = f"track:{track_name}.clips[{idx}]"
        checks: tuple[tuple[str, Any, float | None, float | None, bool, bool], ...] = (
            ("start_beat", clip.start_beat, 0.0, None, False, False),
            ("trim_start_sec", clip.trim_start_sec, 0.0, None, False, False),
            ("trim_end_sec", clip.trim_end_sec, 0.0, None, False, True),
            ("gain_db", clip.gain_db, None, None, False, False),
            ("pan", clip.pan, -1.0, 1.0, False, False),
            ("fade_in_ms", clip.fade_in_ms, 0.0, None, False, False),
            ("fade_out_ms", clip.fade_out_ms, 0.0, None, False, False),
            ("stretch_rate", clip.stretch_rate, None, None, True, False),
            ("pitch_semitones", clip.pitch_semitones, None, None, False, False),
            ("fx_tail_sec", clip.fx_tail_sec, 0.0, None, False, False),
            ("length_beats", clip.length_beats, None, None, True, True),
        )
        for field_name, val, min_v, max_v, pos, opt in checks:
            try:
                fn = validate_optional_finite_float if opt else validate_finite_float
                fn(
                    f"AudioClip.{field_name}",
                    val,
                    min_value=min_v,
                    max_value=max_v,
                    strictly_positive=pos,
                    location=f"{loc}.{field_name}",
                )
            except ParameterValidationError as exc:
                report.add_error(
                    code="invalid_audio_clip",
                    location=f"{loc}.{field_name}",
                    message=str(exc),
                    hint=f"Set AudioClip.{field_name} to a valid finite number.",
                )
        if (
            clip.trim_end_sec is not None
            and isinstance(clip.trim_start_sec, (int, float))
            and isinstance(clip.trim_end_sec, (int, float))
            and float(clip.trim_end_sec) <= float(clip.trim_start_sec)
        ):
            report.add_error(
                code="invalid_audio_clip",
                location=f"{loc}.trim_end_sec",
                message=(
                    f"AudioClip trim_end_sec ({clip.trim_end_sec}) must be greater than "
                    f"trim_start_sec ({clip.trim_start_sec})."
                ),
                hint="Set trim_end_sec > trim_start_sec or leave trim_end_sec=None.",
            )
        if isinstance(clip.source, (str, Path)):
            src_path = Path(clip.source)
            if not src_path.is_file():
                try:
                    resolve_asset_path(src_path, must_exist=True)
                except Exception as exc:  # noqa: BLE001 - asset resolution error
                    report.add_error(
                        code="missing_audio_clip_source",
                        location=f"{loc}.source",
                        message=f"AudioClip source file not found: {clip.source!r} ({exc}).",
                        hint="Provide an existing audio file path or an AudioBuffer.",
                    )
        if isinstance(clip.fx, FXChain):
            report.extend(clip.fx.validate(location=f"{loc}.fx"))


def validate_wildcard_template_helper(
    template: Any,
    *,
    location: str,
    report: Any,
) -> None:
    """Validate a wildcard export filename template via resolve_wildcard_template."""
    from vibewhl.core._wildcards import WildcardContext, resolve_wildcard_template

    if template is None:
        return
    ctx = WildcardContext(
        project="project",
        track="track",
        bus="bus",
        region="region",
        variant="variant",
        tempo=120.0,
        date="2026-01-01",
        format="wav",
        samplerate=48000,
        bitdepth="24bit",
    )
    try:
        resolve_wildcard_template(template, ctx)
    except ParameterValidationError as exc:
        report.add_error(
            code="invalid_wildcard_template",
            location=location,
            message=str(exc),
            hint="Use only allowed wildcard tokens ($project, $track, $bus, $region, $variant, $tempo, $date, $format, $samplerate, $bitdepth) without path traversal.",
        )


def validate_link_groups_helper(
    link_groups: Mapping[str, Any],
    tracks: Mapping[str, Any],
    buses: Mapping[str, Any],
    *,
    sc_candidates: list[str],
    valid_sc_names: str,
    report: Any,
) -> None:
    """Validate that all MixLinkGroup members reference existing tracks or buses."""
    from vibewhl.theory._suggestions import format_unknown_name_error

    for lg_name, lg in link_groups.items():
        for member in lg.members:
            if member not in tracks and member not in buses:
                report.add_error(
                    code="unknown_link_group_member",
                    location=f"link_group:{lg_name}.members",
                    message=format_unknown_name_error(
                        f"MixLinkGroup '{lg_name}' member",
                        member,
                        sc_candidates,
                    ),
                    hint=f"Use an existing Track or Bus name: {valid_sc_names}.",
                )


def _midi_fx_numeric_params(stage: Any) -> dict[str, float]:
    """Return modulatable finite numeric parameters (excluding bools) on a MidiFXStage."""
    stage_params = getattr(stage, "params", None)
    if not isinstance(stage_params, Mapping):
        return {}
    out: dict[str, float] = {}
    for raw_param, raw_val in stage_params.items():
        if isinstance(raw_val, bool):
            continue
        if not isinstance(raw_val, (int, float)):
            continue
        val = float(raw_val)
        if not math.isfinite(val):
            continue
        out[str(raw_param)] = val
    return out


def _resolve_midi_fx_target(
    owner: str,
    mchain: Any,
    tail: str,
    raw_target: str,
) -> tuple[Any, ...]:
    """Resolve and validate a MIDI FX target on ``MidiFXChain`` or ``MidiFXRack``."""
    from vibewhl.core.midi_fx_rack import MidiFXRack

    if isinstance(mchain, MidiFXRack):
        cleaned = tail.strip()
        low = cleaned.lower()
        if low == "chain_selector":
            return ("chain_selector", "chain_selector")
        if low.startswith("macro_") and low[6:].isdigit():
            m_idx = int(low[6:]) - 1
            if 0 <= m_idx < 8:
                return ("macro", m_idx)
            raise ParameterValidationError(
                f"MIDI FX rack macro '{cleaned}' out of range on track '{owner}' (expected macro_1..macro_8)"
            )
        parts = [p.strip() for p in cleaned.replace(":", ".").split(".") if p.strip()]
        if len(parts) < 3:
            raise ParameterValidationError(
                f"MidiFXRack target '{raw_target}' on track '{owner}' must be "
                "'macro_1..8', 'chain_selector', or '<chain>.<stage>.<param>'"
            )
        c_spec, s_spec, p_name = parts[0], parts[1], ".".join(parts[2:])
        c_idx: int | None = None
        if c_spec.lstrip("-").isdigit():
            ci = int(c_spec)
            if -len(mchain.chains) <= ci < len(mchain.chains):
                c_idx = ci if ci >= 0 else len(mchain.chains) + ci
        else:
            for i, ch in enumerate(mchain.chains):
                if ch.name == c_spec:
                    c_idx = i
                    break
        if c_idx is None:
            raise ParameterValidationError(
                f"MidiFXRack chain '{c_spec}' not found on track '{owner}'"
            )
        st_idx, st_param = _resolve_midi_fx_target(
            owner, mchain.chains[c_idx].midi_fx, f"{s_spec}.{p_name}", raw_target
        )
        return ("chain_stage", c_idx, int(st_idx), str(st_param))

    sep_idxs = [idx for idx, ch in enumerate(tail) if ch in ".:"]
    if not sep_idxs:
        raise ParameterValidationError(
            f"MIDI FX target '{raw_target}' must include stage and parameter, e.g. 'midi_fx:0.rate'"
        )
    s_idx = sep_idxs[0]
    m_stage_spec = tail[:s_idx].strip()
    m_param = tail[s_idx + 1 :].strip()
    stages = list(mchain.stages)
    resolved_idx: int | None = None
    if m_stage_spec.lstrip("-").isdigit():
        ci = int(m_stage_spec)
        if -len(stages) <= ci < len(stages):
            resolved_idx = ci if ci >= 0 else len(stages) + ci
    else:
        for i, st in enumerate(stages):
            if st.name == m_stage_spec or st.method_name == m_stage_spec:
                resolved_idx = i
                break
    if resolved_idx is None:
        raise ParameterValidationError(
            f"MIDI FX stage '{m_stage_spec}' not found on track '{owner}'"
        )
    stage = stages[resolved_idx]
    numeric_params = _midi_fx_numeric_params(stage)
    avail_hint = ", ".join(sorted(numeric_params)) or "(none)"
    if not m_param:
        raise ParameterValidationError(
            f"MIDI FX target '{raw_target}' is missing a parameter name for stage "
            f"'{stage.name}' on track '{owner}'. Available numeric parameters: {avail_hint}"
        )
    if m_param not in numeric_params:
        stage_params = getattr(stage, "params", None)
        if isinstance(stage_params, Mapping) and m_param in stage_params:
            raise ParameterValidationError(
                f"MIDI FX stage '{stage.name}' parameter '{m_param}' on track '{owner}' "
                f"is not a finite numeric modulatable parameter. Available: {avail_hint}"
            )
        raise ParameterValidationError(
            f"MIDI FX stage '{stage.name}' on track '{owner}' has no numeric parameter "
            f"'{m_param}'. Available: {avail_hint}"
        )
    return resolved_idx, m_param


def validate_session_hygiene_helper(session: Any, report: Any) -> None:
    """Emit non-breaking warnings for unused/empty tracks and orphan buses."""
    playlist = getattr(session, "playlist", None)
    take_lanes = getattr(playlist, "take_lanes", None)
    take_lane_names = (
        set(take_lanes.keys()) if isinstance(take_lanes, Mapping) else set()
    )

    # 1. Unused / empty tracks
    for t_name, track in session.tracks.items():
        has_audio = getattr(track, "audio", None) is not None
        has_clips = bool(getattr(track, "clips", None))
        has_freeze = getattr(track, "freeze_state", None) is not None
        has_take_lane = t_name in take_lane_names
        if not (has_audio or has_clips or has_freeze or has_take_lane):
            report.add_warning(
                code="empty_track",
                location=f"track:{t_name}",
                message=(
                    f"Track '{t_name}' has no audio buffer, clips, take lane, or frozen audio."
                ),
                hint=(
                    f"Add audio/clips to track '{t_name}' or remove it via "
                    f"session.remove_track({t_name!r})."
                ),
            )

    # 2. Orphan buses (buses with zero incoming track/bus/send/multi-out/folder-child routes)
    if not session.buses:
        return
    used_buses: set[str] = set()
    for track in session.tracks.values():
        t_bus = getattr(track, "bus", "master")
        if t_bus in session.buses:
            used_buses.add(t_bus)
        for send_target in _normalize_sends(getattr(track, "sends", None)):
            if send_target in session.buses:
                used_buses.add(send_target)
        inst = getattr(track, "instrument", None)
        if inst is not None:
            targets_fn = getattr(inst, "multiout_targets", None)
            if callable(targets_fn):
                for tgt in targets_fn() or ():
                    if tgt in session.buses:
                        used_buses.add(tgt)
            sends_fn = getattr(inst, "multiout_sends", None)
            if callable(sends_fn):
                for s_tgt in sends_fn() or ():
                    if s_tgt in session.buses:
                        used_buses.add(s_tgt)
    for bus in session.buses.values():
        out_bus = getattr(bus, "output_bus", "master")
        if out_bus in session.buses:
            used_buses.add(out_bus)
        for send_target in _normalize_sends(getattr(bus, "sends", None)):
            if send_target in session.buses:
                used_buses.add(send_target)
    for folder in getattr(session, "folders", {}).values():
        f_bus = getattr(folder, "bus", None)
        if (
            isinstance(f_bus, str)
            and f_bus in session.buses
            and getattr(folder, "children", None)
        ):
            used_buses.add(f_bus)

    for b_name in session.buses:
        if b_name not in used_buses:
            report.add_warning(
                code="orphan_bus",
                location=f"bus:{b_name}",
                message=(
                    f"Bus '{b_name}' has no tracks, buses, or sends routed into it."
                ),
                hint=(
                    f"Route a track or send to bus '{b_name}' or remove it via "
                    f"session.remove_bus({b_name!r})."
                ),
            )

    from vibewhl.assembly._session_render_matrix import validate_session_render_matrix

    validate_session_render_matrix(session, report)
