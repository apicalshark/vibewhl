"""Tests for the studio console-inspired mixing console (Buses, Aux sends, Automation, Pan, Solo)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vibewhl.core.automation import AutomationLane
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.session import Session
from vibewhl.fx.chain import FXChain


def _sine_buf(freq_hz: float, duration_sec: float, amp: float = 0.35) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    s = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return AudioBuffer(np.vstack([s, s]))


def test_session_buses_aux_sends_pan_and_automation(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=2.0, title="console test")
    dur = session.timeline.bars_to_seconds(2.0)

    # Submix bus + Shared Convolution Hall Aux
    session.add_bus("inst", fx=FXChain().highpass(60.0), gain_db=-1.0)
    session.add_aux(
        "hall",
        fx=FXChain().convolution_reverb("concert_hall", wet=1.0, dry=0.0, hp_hz=300.0),
        gain_db=-6.0,
    )

    # Track panned left with volume crescendo automation and send to hall
    vol_auto = AutomationLane.from_pairs([(0.0, -12.0), (8.0, 0.0)], curve="smooth")
    session.add_track(
        "pad_l",
        _sine_buf(330.0, dur),
        pan=-0.8,
        bus="inst",
        sends={"hall": -6.0},
        volume_automation=vol_auto,
    )
    session.add_track(
        "pad_r",
        _sine_buf(440.0, dur),
        pan=0.8,
        bus="inst",
        sends={"hall": -6.0},
    )

    info = session.inspect()
    assert "inst" in info["buses"]
    assert info["buses"]["hall"]["is_aux"] is True
    assert info["tracks"]["pad_l"]["has_volume_automation"] is True

    bundle = session.render(tmp_path / "out", target_lufs=-14.0, ceiling_dbtp=-1.0)
    assert "inst" in bundle.bus_stems
    assert "hall" in bundle.bus_stems
    assert bundle.bus_stems["hall"].rms_dbfs() > -60.0

    # Verify volume automation made the second half of pad_l louder than the first half
    pad_l = bundle.stems["pad_l"]
    half = pad_l.num_samples // 2
    rms_first = float(np.sqrt(np.mean(pad_l.data[:, :half] ** 2)))
    rms_second = float(np.sqrt(np.mean(pad_l.data[:, half:] ** 2)))
    assert rms_second > rms_first * 1.5

    # Verify panning put more energy in Left channel of pad_l
    l_energy = float(np.mean(pad_l.data[0] ** 2))
    r_energy = float(np.mean(pad_l.data[1] ** 2))
    assert l_energy > r_energy * 4.0


def test_session_solo_in_place(tmp_path: Path) -> None:
    session = Session(bpm=120.0, bars=1.0)
    dur = session.timeline.bars_to_seconds(1.0)
    session.add_track("a", _sine_buf(220.0, dur), solo=True)
    session.add_track("b", _sine_buf(880.0, dur), solo=False)

    bundle = session.render(tmp_path / "solo", target_lufs=-14.0)
    assert "a" in bundle.stems
    assert "b" not in bundle.stems
