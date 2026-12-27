"""Pre-fader track freeze sidechain-only send dependency & trigger assembly helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from vibewhl.assembly._session_mix_helpers import (
    apply_mute_gate_helper,
    apply_send_gain_helper,
)
from vibewhl.assembly._session_models import SendRoute, _normalize_sends
from vibewhl.core.automation import apply_volume_automation
from vibewhl.core.buffer import CHANNELS, AudioBuffer, PanLaw
from vibewhl.core.errors import ParameterValidationError
from vibewhl.core.freeze import FreezeMode, _serialize_value
from vibewhl.core.timeline import Timeline


def collect_incoming_sidechain_sends(
    session: Any,
    track_name: str,
    *,
    reject_bus_senders: bool = True,
) -> list[tuple[str, SendRoute]]:
    """Return active ``(sender_track_name, SendRoute)`` pairs sending ``sidechain_only=True`` into ``track_name``.

    Ignores muted sends (``send.mute == True``) and self-sends. When
    ``reject_bus_senders=True``, raises :class:`ParameterValidationError` if any
    bus has an active ``sidechain_only=True`` send targeting ``track_name``,
    since buses cannot be frozen independently.
    """
    if reject_bus_senders:
        for bname, bus in session.buses.items():
            for send in _normalize_sends(bus.sends).values():
                if (
                    send.sidechain_only
                    and not getattr(send, "mute", False)
                    and send.target == track_name
                ):
                    raise ParameterValidationError(
                        f"Cannot freeze track '{track_name}' in 'pre_fader' mode because "
                        f"bus '{bname}' sends sidechain_only=True trigger audio into it, "
                        "and buses cannot be frozen. Use mode='source_only' or route the "
                        "sidechain trigger from a freezable track instead.",
                        parameter="mode",
                        value="pre_fader",
                        location=f"track:{track_name}",
                    )

    incoming: list[tuple[str, SendRoute]] = []
    for tname, other in session.tracks.items():
        if tname == track_name:
            continue
        for send in _normalize_sends(other.sends).values():
            if (
                send.sidechain_only
                and not getattr(send, "mute", False)
                and send.target == track_name
            ):
                incoming.append((tname, send))
    return incoming


def serialize_incoming_sidechain_sends(
    session: Any,
    track_name: str,
) -> tuple[list[dict[str, Any]], dict[str, FreezeMode]]:
    """Serialize active incoming ``sidechain_only=True`` sends for freeze fingerprinting.

    Returns ``(serialized_sends, trigger_track_modes)`` where
    ``trigger_track_modes`` maps each sender track name to the minimum
    :type:`FreezeMode` required for its send tap.
    """
    incoming = collect_incoming_sidechain_sends(
        session, track_name, reject_bus_senders=False
    )
    serialized: list[dict[str, Any]] = []
    dep_modes: dict[str, FreezeMode] = {}

    for sender_name, send in sorted(incoming, key=lambda item: item[0]):
        sender = session.tracks[sender_name]
        tap = getattr(send, "tap", None)
        if tap is None:
            tap = "pre_fader" if send.pre_fader else "post_fader"
        dep_mode: FreezeMode = "source_only" if tap == "pre_fx" else "pre_fader"
        if dep_modes.get(sender_name) != "pre_fader":
            dep_modes[sender_name] = dep_mode

        entry: dict[str, Any] = {
            "sender": sender_name,
            "gain_db": _serialize_value(send.gain_db),
            "tap": str(tap),
            "pre_fader": bool(send.pre_fader),
            "pan": _serialize_value(send.pan),
            "pan_mode": str(send.pan_mode),
            "pan_law": _serialize_value(send.pan_law),
            "pan_l": _serialize_value(send.pan_l),
            "pan_r": _serialize_value(send.pan_r),
        }
        if tap == "post_fader":
            entry["sender_strip"] = {
                "fader_db": _serialize_value(sender.fader_db),
                "width": _serialize_value(sender.width),
                "pan": _serialize_value(sender.pan),
                "pan_mode": str(sender.pan_mode),
                "pan_law": _serialize_value(sender.pan_law),
                "pan_l": _serialize_value(sender.pan_l),
                "pan_r": _serialize_value(sender.pan_r),
                "volume_automation": _serialize_value(sender.volume_automation),
                "mute_automation": _serialize_value(sender.mute_automation),
            }
        serialized.append(entry)

    # Also track symbolic sidechain keys inside track.fx stages.
    from vibewhl.fx._stage_ops import collect_fx_sidechain_keys

    trk = session.tracks.get(track_name)
    if trk is not None and trk.fx is not None:
        for sc_key in collect_fx_sidechain_keys(trk.fx):
            kind, val = session._parse_trigger_spec(sc_key, default_track_tap="post_fx")
            if kind in ("pre_fx", "post_fx") and str(val) in session.tracks:
                s_name = str(val)
                dep_m: FreezeMode = "source_only" if kind == "pre_fx" else "pre_fader"
                if dep_modes.get(s_name) != "pre_fader":
                    dep_modes[s_name] = dep_m
                serialized.append(
                    {"fx_symbolic_key": sc_key, "sender": s_name, "tap": kind}
                )

    return serialized, dep_modes


def _extract_sender_tap_buffer(
    session: Any,
    sender_name: str,
    send: SendRoute,
    tl: Timeline,
    render_samples: int,
) -> AudioBuffer:
    """Resolve the sender track's frozen buffer at the send's tap point."""
    sender = session.tracks[sender_name]
    if not sender.is_frozen or sender.frozen_audio is None:
        raise ParameterValidationError(
            f"Upstream sidechain_only sender track '{sender_name}' must be frozen "
            "before freezing a downstream track in 'pre_fader' mode.",
            parameter="track",
            value=sender_name,
            location=f"track:{sender_name}",
        )
    buf = sender.frozen_audio.pad_or_trim(render_samples)
    tap = getattr(send, "tap", None)
    if tap is None:
        tap = "pre_fader" if send.pre_fader else "post_fader"

    if tap == "pre_fx":
        if sender.freeze_mode == "source_only" and abs(float(sender.trim_db)) > 1e-12:
            buf = buf.apply_gain_db(float(sender.trim_db))
        return buf

    # pre_fader / post_fader: if sender was frozen source_only, apply trim/FX/phase_invert.
    if sender.freeze_mode == "source_only":
        if abs(float(sender.trim_db)) > 1e-12:
            buf = buf.apply_gain_db(float(sender.trim_db))
        if sender.fx is not None:
            buf = sender.fx.process(buf, timeline=tl).pad_or_trim(render_samples)
        if sender.phase_invert:
            buf = AudioBuffer(-buf.data)

    if tap == "pre_fader" or send.pre_fader:
        return buf

    # post_fader tap: apply sender fader, width/pan (respecting independent send pan), and automation.
    if abs(float(sender.fader_db)) > 1e-12:
        buf = buf.apply_gain_db(float(sender.fader_db))
    if abs(float(sender.width) - 1.0) > 1e-12:
        buf = buf.apply_stereo_width(float(sender.width))
    has_indep_pan = send.pan is not None or (
        send.pan_mode == "dual" and (send.pan_l is not None or send.pan_r is not None)
    )
    if not has_indep_pan:
        eff_law: PanLaw = (
            sender.pan_law if sender.pan_law is not None else session.pan_law
        )
        if (
            abs(float(sender.pan)) > 1e-12
            or sender.pan_mode == "dual"
            and (
                abs(float(sender.pan_l) + 1.0) > 1e-12
                or abs(float(sender.pan_r) - 1.0) > 1e-12
            )
        ):
            buf = buf.apply_pan(
                float(sender.pan),
                mode=sender.pan_mode,
                pan_law=eff_law,
                pan_l=float(sender.pan_l),
                pan_r=float(sender.pan_r),
            )
    if sender.volume_automation is not None:
        buf = apply_volume_automation(buf, sender.volume_automation, tl)
    if sender.mute_automation is not None:
        buf = apply_mute_gate_helper(
            buf, sender.mute_automation, None, tl, render_samples
        )
    return buf.pad_or_trim(render_samples)


def assemble_freeze_sidechain_trigger(
    session: Any,
    track_name: str,
    tl: Timeline,
    render_samples: int,
) -> AudioBuffer | None:
    """Assemble summed stereo ``sidechain_trigger`` from active incoming ``sidechain_only`` sends."""
    incoming = collect_incoming_sidechain_sends(
        session, track_name, reject_bus_senders=True
    )
    if not incoming:
        return None

    accum = np.zeros((CHANNELS, render_samples), dtype=np.float32)
    for sender_name, send in incoming:
        tap_buf = _extract_sender_tap_buffer(
            session, sender_name, send, tl, render_samples
        )
        scaled = apply_send_gain_helper(
            tap_buf,
            None,
            None,
            send,
            session.pan_law,
        ).pad_or_trim(render_samples)
        accum += scaled.data

    return AudioBuffer._from_trusted(accum)


def make_freeze_sidechain_resolver(
    session: Any,
    track_name: str,
    tl: Timeline,
    render_samples: int,
) -> Any:
    """Build a sidechain_resolver for freezing ``track_name`` in ``pre_fader`` mode."""
    from vibewhl.fx._stage_ops import collect_fx_sidechain_keys

    trk = session.tracks.get(track_name)
    if trk is None or trk.fx is None or not collect_fx_sidechain_keys(trk.fx):
        return None

    def _resolve(key: str) -> AudioBuffer | None:
        raw = str(key).strip()
        if not raw:
            return None
        kind, val = session._parse_trigger_spec(raw, default_track_tap="post_fx")
        if kind == "bus":
            raise ParameterValidationError(
                f"Cannot freeze track '{track_name}' in 'pre_fader' mode because "
                f"its FX references bus sidechain '{raw}', and buses cannot be frozen.",
                parameter="mode",
                value="pre_fader",
                location=f"track:{track_name}",
            )
        s_name = str(val)
        if s_name not in session.tracks:
            return None
        tap: Any = "pre_fx" if kind == "pre_fx" else "pre_fader"
        dummy_send = SendRoute(
            target=track_name, gain_db=0.0, pre_fader=True, tap=tap, sidechain_only=True
        )
        return _extract_sender_tap_buffer(
            session, s_name, dummy_send, tl, render_samples
        )

    return _resolve
