"""Tests for skipping unused pre-fader sidechain processing in Session.render."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vibewhl.assembly.session import SendRoute, Session
from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer


def _sine(freq_hz: float, duration_sec: float, amp: float = 0.4) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    wave = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


def _pulse(duration_sec: float, freq_hz: float = 80.0, amp: float = 0.8) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    env = np.exp(-((t % 0.5) * 18.0)).astype(np.float32)
    wave = (amp * env * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.stack([wave, wave], axis=0))


def _count_sidechain_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    orig = Session._apply_sidechain_route

    def wrapped(
        target_buf: AudioBuffer,
        trigger_buf: AudioBuffer,
        route: Any,
        total: int,
    ) -> AudioBuffer:
        calls.append((route.target, route.mode))
        return orig(target_buf, trigger_buf, route, total)

    monkeypatch.setattr(Session, "_apply_sidechain_route", staticmethod(wrapped))
    return calls


@pytest.mark.parametrize(
    "sends_config",
    [
        {},
        {"rev": -6.0},
        {"rev": SendRoute("rev", -6.0, pre_fader=False)},
        [SendRoute("rev", -6.0, pre_fader=False)],
    ],
    ids=["no_sends", "dict_float_post", "dict_route_post", "list_route_post"],
)
def test_sidechain_skips_pre_fader_pass_when_no_pre_fader_sends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sends_config: Any,
) -> None:
    """Track sidechain routes invoke _apply_sidechain_route once per route without pre-fader sends."""
    calls = _count_sidechain_calls(monkeypatch)

    kick = _pulse(1.0)
    pad = _sine(220.0, 1.0, amp=0.4)

    session = Session(bpm=120.0, bars=0.5)
    session.add_aux("rev")
    session.add_track("kick", kick)
    session.add_track("pad", pad, fader_db=-6.0, sends=sends_config)
    session.add_sidechain(
        target="pad",
        trigger="kick",
        threshold_db=-30.0,
        ratio=6.0,
        attack_ms=2.0,
        release_ms=50.0,
    )
    session.add_sidechain(
        target="pad",
        trigger="kick",
        mode="multiband",
        threshold_db=-30.0,
        ratio=4.0,
        attack_ms=2.0,
        release_ms=50.0,
    )

    bundle = session.render(tmp_path / "no_prefader", target_lufs=-14.0)

    assert len(calls) == 2
    assert calls == [("pad", "fullband"), ("pad", "multiband")]

    # Output must be bit-identical to directly applying the two sidechain routes in order.
    total = bundle.stems["pad"].num_samples
    expected = pad.apply_gain_db(-6.0).pad_or_trim(total)
    trig = bundle.stems["kick"]
    for route in session.sidechains:
        expected = Session._apply_sidechain_route(expected, trig, route, total)
    np.testing.assert_array_equal(bundle.stems["pad"].data, expected.data)


def test_sidechain_skips_pre_fader_pass_for_automation_synthesized_send(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Automation-synthesized sends default to pre_fader=False and skip the pre-fader sidechain pass."""
    calls = _count_sidechain_calls(monkeypatch)

    session = Session(bpm=120.0, bars=0.5)
    session.add_aux("rev")
    session.add_track("kick", _pulse(1.0))
    session.add_track("pad", _sine(220.0, 1.0, amp=0.4), fader_db=-6.0)
    session.add_modulation(
        "pad.send:rev",
        AutomationLane.from_pairs([(0.0, -6.0), (2.0, -6.0)]),
    )
    session.add_sidechain(
        target="pad",
        trigger="kick",
        threshold_db=-30.0,
        ratio=6.0,
        attack_ms=2.0,
        release_ms=50.0,
    )

    bundle = session.render(tmp_path / "auto_send", target_lufs=-14.0)

    assert len(calls) == 1
    assert bundle.bus_stems["rev"].rms_dbfs() > -60.0


@pytest.mark.parametrize(
    "sends_config",
    [
        [SendRoute("tap", 0.0, pre_fader=True)],
        {"tap": SendRoute("tap", 0.0, pre_fader=True)},
        {"tap": (0.0, True)},
    ],
    ids=["list_route_pre", "dict_route_pre", "dict_tuple_pre"],
)
def test_sidechain_applies_to_both_main_and_pre_fader_buffers_when_pre_fader_send_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sends_config: Any,
) -> None:
    """Tracks with any pre_fader=True send still apply sidechain ducking to both buffers."""
    calls = _count_sidechain_calls(monkeypatch)

    kick = _pulse(1.0)
    pad = _sine(220.0, 1.0, amp=0.4)

    session = Session(bpm=120.0, bars=0.5)
    session.add_aux("tap")
    session.add_track("kick", kick)
    session.add_track("pad", pad, fader_db=-18.0, sends=sends_config)
    session.add_sidechain(
        target="pad",
        trigger="kick",
        threshold_db=-32.0,
        ratio=8.0,
        attack_ms=2.0,
        release_ms=50.0,
    )

    bundle = session.render(tmp_path / "with_prefader", target_lufs=-14.0)

    assert len(calls) == 2

    # Reference render without sidechain to confirm both main and pre-fader aux were ducked.
    clean = Session(bpm=120.0, bars=0.5)
    clean.add_aux("tap")
    clean.add_track("kick", kick)
    clean.add_track("pad", pad, fader_db=-18.0, sends=sends_config)
    clean_bundle = clean.render(tmp_path / "clean_prefader", target_lufs=-14.0)

    assert bundle.stems["pad"].rms_dbfs() < clean_bundle.stems["pad"].rms_dbfs() - 1.0
    assert (
        bundle.bus_stems["tap"].rms_dbfs()
        < clean_bundle.bus_stems["tap"].rms_dbfs() - 1.0
    )
    # Pre-fader tap remains significantly louder than the -18 dB post-fader main stem.
    assert bundle.bus_stems["tap"].rms_dbfs() > bundle.stems["pad"].rms_dbfs() + 15.0


def test_pre_fader_send_muted_and_unknown_bus_edge_cases(tmp_path: Path) -> None:
    """Muted target bus succeeds safely; unknown target bus still raises ValueError."""
    kick = _pulse(1.0)
    pad = _sine(220.0, 1.0, amp=0.4)

    muted_session = Session(bpm=120.0, bars=0.5)
    muted_session.add_aux("muted_tap", mute=True)
    muted_session.add_track("kick", kick)
    muted_session.add_track(
        "pad",
        pad,
        sends={"muted_tap": SendRoute("muted_tap", 0.0, pre_fader=True)},
    )
    muted_session.add_sidechain(
        target="pad",
        trigger="kick",
        threshold_db=-30.0,
        ratio=6.0,
    )
    bundle = muted_session.render(tmp_path / "muted_tap", target_lufs=-14.0)
    assert bundle.stems["pad"].num_samples > 0

    unknown_session = Session(bpm=120.0, bars=0.5)
    unknown_session.add_track("kick", kick)
    unknown_session.add_track(
        "pad",
        pad,
        sends={"nonexistent": SendRoute("nonexistent", 0.0, pre_fader=True)},
    )
    unknown_session.add_sidechain(
        target="pad",
        trigger="kick",
        threshold_db=-30.0,
        ratio=6.0,
    )
    with pytest.raises(ValueError, match="unknown bus 'nonexistent'"):
        unknown_session.render(tmp_path / "unknown_tap", target_lufs=-14.0)
