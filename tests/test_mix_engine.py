"""Tests for the studio console-inspired mixing console (Buses, Aux sends, Automation, Pan, Solo)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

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
    session.add_bus("inst", fx=FXChain().highpass(60.0), fader_db=-1.0)
    session.add_aux(
        "hall",
        fx=FXChain().convolution_reverb("concert_hall", wet=1.0, dry=0.0, hp_hz=300.0),
        fader_db=-6.0,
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


def test_session_render_fails_fast_on_invalid_routing(tmp_path: Path) -> None:
    dur = 0.5
    buf = _sine_buf(220.0, dur)

    # 1. Unknown Track.bus raises ValueError with close match before creating out_dir
    s_bus = Session(bpm=120.0, bars=0.25)
    s_bus.add_bus("drums")
    s_bus.add_track("kick", buf, bus="drims")
    out_bus = tmp_path / "invalid_bus"
    with pytest.raises(
        ValueError, match=r"unknown bus 'drims'.*Did you mean:.*'drums'"
    ):
        s_bus.render(out_bus)
    assert not out_bus.exists()

    # 2. Track.bus pointing to an aux bus raises ValueError advising sends=
    s_aux = Session(bpm=120.0, bars=0.25)
    s_aux.add_aux("hall")
    s_aux.add_track("pad", buf, bus="hall")
    with pytest.raises(ValueError, match=r"aux bus 'hall'.*sends="):
        s_aux.render(tmp_path / "aux_as_bus")

    # 3. Unknown Track.sends target raises ValueError with close match
    s_tsend = Session(bpm=120.0, bars=0.25)
    s_tsend.add_aux("reverb")
    s_tsend.add_track("lead", buf, sends={"revrb": -6.0})
    with pytest.raises(
        ValueError, match=r"unknown bus 'revrb'.*Did you mean:.*'reverb'"
    ):
        s_tsend.render(tmp_path / "bad_track_send")

    # 4. Unknown Bus.sends target raises ValueError with close match
    s_bsend = Session(bpm=120.0, bars=0.25)
    s_bsend.add_aux("delay")
    s_bsend.add_bus("inst", sends={"delai": -6.0})
    s_bsend.add_track("lead", buf, bus="inst")
    with pytest.raises(
        ValueError, match=r"unknown Bus 'delai'.*Did you mean:.*'delay'"
    ):
        s_bsend.render(tmp_path / "bad_bus_send")

    # 5. Unknown SidechainRoute target and trigger raise ValueError with close matches
    s_sc_target = Session(bpm=120.0, bars=0.25)
    s_sc_target.add_track("kick", buf)
    s_sc_target.add_track("bass", buf)
    s_sc_target.add_sidechain(target="bas", trigger="kick")
    with pytest.raises(
        ValueError, match=r"Sidechain target 'bas'.*Did you mean:.*'bass'"
    ):
        s_sc_target.render(tmp_path / "bad_sc_target")

    s_sc_trig = Session(bpm=120.0, bars=0.25)
    s_sc_trig.add_track("kick", buf)
    s_sc_trig.add_track("bass", buf)
    s_sc_trig.add_sidechain(target="bass", trigger="kic")
    with pytest.raises(
        ValueError, match=r"Sidechain trigger 'kic'.*Did you mean:.*'kick'"
    ):
        s_sc_trig.render(tmp_path / "bad_sc_trig")

    # 6. Track-level sidechain triggered by an upstream bus is supported in the unified DAG (PR #91),
    # while a cyclic bus->track->bus sidechain is rejected.
    s_sc_bus = Session(bpm=120.0, bars=0.25)
    s_sc_bus.add_bus("drums")
    s_sc_bus.add_track("kick", buf, bus="drums")
    s_sc_bus.add_track("bass", buf)
    s_sc_bus.add_sidechain(target="bass", trigger="drums")
    res_bus_sc = s_sc_bus.render(tmp_path / "track_sc_from_bus")
    assert res_bus_sc.mix_path.exists()

    s_sc_cycle = Session(bpm=120.0, bars=0.25)
    s_sc_cycle.add_bus("drums")
    s_sc_cycle.add_track("kick", buf, bus="drums")
    s_sc_cycle.add_sidechain(target="kick", trigger="drums")
    with pytest.raises(ValueError, match=r"cycle"):
        s_sc_cycle.render(tmp_path / "track_sc_bus_cycle")


def test_session_sidechain_allows_muted_or_non_soloed_tracks_and_bus_send_master(
    tmp_path: Path,
) -> None:
    dur = 0.5
    buf = _sine_buf(220.0, dur)

    # Muted trigger track and non-soloed target track remain valid sidechain names
    s_muted = Session(bpm=120.0, bars=0.25)
    s_muted.add_track("kick", buf, mute=True)
    s_muted.add_track("bass", buf, solo=True)
    s_muted.add_track("pad", buf, solo=False)
    s_muted.add_sidechain(target="bass", trigger="kick")
    s_muted.add_sidechain(target="pad", trigger="bass")
    # Bus send to "master" stays permitted
    s_muted.add_bus("inst", sends={"master": -6.0})
    bundle = s_muted.render(tmp_path / "muted_sc", target_lufs=-14.0)
    assert "bass" in bundle.stems
    assert "kick" not in bundle.stems
    assert "pad" not in bundle.stems


def test_session_sanitizes_track_stem_filenames_and_case_collisions(
    tmp_path: Path,
) -> None:
    dur = 0.5
    s = Session(bpm=120.0, bars=0.25)
    hex_ab = b"a/b".hex()
    s.add_track("a/b", _sine_buf(220.0, dur, 0.2))
    s.add_track("../escape", _sine_buf(330.0, dur, 0.2))
    s.add_track(f"track-{hex_ab}", _sine_buf(440.0, dur, 0.2))
    s.add_track("Lead", _sine_buf(550.0, dur, 0.2))
    s.add_track("lead", _sine_buf(660.0, dur, 0.2))
    s.add_track("clean_kick", _sine_buf(110.0, dur, 0.2))

    out_dir = tmp_path / "sanitized_tracks"
    bundle = s.render(out_dir, target_lufs=-14.0)
    stems_dir = out_dir / "stems"
    wavs = sorted(p.name for p in stems_dir.glob("*.wav"))
    assert len(wavs) == 6
    assert len({w.lower() for w in wavs}) == 6
    assert "clean_kick.wav" in wavs
    assert all(
        p.resolve().parent == stems_dir.resolve() for p in stems_dir.glob("*.wav")
    )
    assert not (out_dir / "escape.wav").exists()
    assert set(bundle.stems) == {
        "a/b",
        "../escape",
        f"track-{hex_ab}",
        "Lead",
        "lead",
        "clean_kick",
    }
