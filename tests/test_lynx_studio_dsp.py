"""Tests for LYNX-inspired smooth studio synths, Goal Knobs, Channel Chains, Mastering Looks, and Workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
from scipy import signal

from vibewhl import (
    CHANNEL_CHAIN_PRESETS,
    MASTER_LOOKS,
    SAMPLE_RATE,
    AudioBuffer,
    NoteEvent,
    Synth,
    Timeline,
    chop_notes,
    create_studio_session,
    de_harsh_eq,
    ducked_dark_echo,
    flam_notes,
    get_channel_chain,
    goal_knob,
    humanize_notes,
    master_bus,
    measure_true_peak_dbtp,
    preset_for_role,
    transient_shaper,
)

LYNX_SYNTHS = [
    "lynx_supersaw",
    "lynx_lead",
    "lynx_pad",
    "lynx_pluck",
    "lynx_reese",
    "lynx_bell",
    "modal_mallet",
    "juno_chorus_pad",
]


@pytest.mark.parametrize("preset", LYNX_SYNTHS)
def test_lynx_smooth_synths_render_cleanly_without_hf_harshness(preset: str) -> None:
    tl = Timeline(bpm=140.0)
    pitch = 45 if "reese" in preset else 64
    notes = [
        NoteEvent(pitch=pitch, start_beat=0.0, duration_beats=1.0, velocity=105),
        NoteEvent(pitch=pitch + 4, start_beat=1.0, duration_beats=1.0, velocity=108),
    ]
    buf = Synth(preset).render(notes, timeline=tl, duration_beats=2.5)
    assert buf.shape == (2, tl.beats_to_samples(2.5))
    assert buf.rms_dbfs() > -42.0
    # Verify smooth anti-harshness: 3-8 kHz energy must not dominate total signal energy
    mono = 0.5 * (buf.data[0] + buf.data[1])
    f, pxx = signal.welch(mono, fs=SAMPLE_RATE, nperseg=4096)
    tot = float(np.trapezoid(pxx, f)) + 1e-18
    harsh = float(np.trapezoid(pxx[(f >= 3000) & (f <= 8000)], f[(f >= 3000) & (f <= 8000)]))
    assert (harsh / tot) < 0.25, f"{preset} has excessive 3-8kHz energy: {harsh / tot:.2%}"


@pytest.mark.parametrize(
    "knob", ["warm", "brighter", "bass", "punch", "level", "dirty", "room", "echo", "de_harsh"]
)
def test_all_goal_knobs(knob: str) -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.2 * np.sin(2.0 * np.pi * 2800.0 * t)).astype(
        np.float32
    )
    src = AudioBuffer(np.vstack([sig, sig]))
    out = goal_knob(knob, 0.65, bpm=185.0).process(src)
    assert out.shape == src.shape
    assert out.rms_dbfs() > -40.0


@pytest.mark.parametrize("chain_name", sorted(CHANNEL_CHAIN_PRESETS))
def test_all_12_channel_chain_presets(chain_name: str) -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig = (0.25 * np.sin(2.0 * np.pi * 110.0 * t) + 0.2 * np.sin(2.0 * np.pi * 880.0 * t)).astype(
        np.float32
    )
    src = AudioBuffer(np.vstack([sig, sig]))
    out = get_channel_chain(chain_name, bpm=185.0).process(src)
    assert out.shape == src.shape
    assert out.rms_dbfs() > -45.0


def test_primitives_transient_shaper_ducked_echo_and_de_harsh() -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # 2.8 kHz harsh sine + 200 Hz fundamental
    sig = (0.35 * np.sin(2.0 * np.pi * 200.0 * t) + 0.35 * np.sin(2.0 * np.pi * 2800.0 * t)).astype(
        np.float32
    )
    src = AudioBuffer(np.vstack([sig, sig]))

    dehar = de_harsh_eq(src, harsh_cut_db=-4.0)
    assert dehar.rms_dbfs() < src.rms_dbfs()

    punched = transient_shaper(src, attack=0.6, sustain=-0.2)
    assert punched.peak_dbfs() <= -2.8

    echoed = ducked_dark_echo(src, bpm=185.0, note="4n", mix=0.35, duck_amount=0.5)
    assert echoed.shape == src.shape


@pytest.mark.parametrize("look_name", sorted(MASTER_LOOKS))
def test_all_8_master_looks_hit_lufs_and_true_peak(look_name: str) -> None:
    tl = Timeline(bpm=185.0)
    notes = [
        NoteEvent(pitch=p, start_beat=b, duration_beats=0.9, velocity=110)
        for b in range(8)
        for p in (60, 64, 67, 72)
    ]
    raw = Synth("lynx_supersaw").render(notes, timeline=tl, duration_beats=8.0)
    mastered = master_bus(raw, target_lufs=-6.0, ceiling_dbtp=-1.0, look=look_name)
    lufs = float(pyln.Meter(SAMPLE_RATE).integrated_loudness(mastered.to_frames_channels()))
    tp = measure_true_peak_dbtp(mastered)
    assert abs(lufs - (-6.0)) <= 0.25, f"look={look_name}: got {lufs:.2f} LUFS"
    assert tp <= -1.0, f"look={look_name}: got {tp:.2f} dBTP"


def test_studio_workflow_session_and_piano_roll_tools(tmp_path: Path) -> None:
    spec = preset_for_role("Lead_Main_R")
    assert spec.synth_preset == "lynx_lead"
    assert spec.bus == "leads"

    base_notes = [NoteEvent(pitch=62, start_beat=0.0, duration_beats=2.0, velocity=100)]
    chopped = chop_notes(base_notes, step_beats=0.5, gate=0.8)
    assert len(chopped) == 4

    flammed = flam_notes(base_notes, offset_beats=0.05)
    assert len(flammed) == 2 and flammed[0].velocity < flammed[1].velocity

    hum = humanize_notes(chopped, timing_beats=0.01, velocity_range=6, seed=7)
    assert len(hum) == len(chopped)

    session = create_studio_session(bpm=140.0, bars=2.0, title="studio test")
    tl = session.timeline
    lead_buf = Synth("lynx_lead").render(chopped, timeline=tl, duration_beats=8.0)
    bass_buf = Synth("lynx_reese").render(
        [NoteEvent(pitch=38, start_beat=0.0, duration_beats=8.0, velocity=100)],
        timeline=tl,
        duration_beats=8.0,
    )
    session.add_track("lead", lead_buf, bus="leads", sends={"aux_room": -10.0, "aux_echo": -12.0})
    session.add_track("bass", bass_buf, bus="bass")
    bundle = session.render(tmp_path / "out", target_lufs=-8.0, ceiling_dbtp=-1.0, master_look="warm_tape")
    assert bundle.mix_path.exists()
    assert measure_true_peak_dbtp(bundle.mix) <= -1.0


@pytest.mark.parametrize(
    "kind,kw",
    [
        ("metal_friction_riser", {"duration_seconds": 0.5}),
        ("pitch_up_sweep", {"duration_seconds": 1.2}),
        ("slide_whistle", {"duration_seconds": 0.45, "direction": "up"}),
        ("squeaky_toy", {"duration_seconds": 0.22}),
        ("quiz_correct", {"duration_seconds": 0.9}),
        ("quiz_wrong", {"duration_seconds": 0.6, "mode": "siren"}),
        ("coin_pendulum", {"duration_seconds": 1.2}),
    ],
)
def test_foley_sfx_have_no_piercing_high_frequency_dominance(kind: str, kw: dict[str, object]) -> None:
    from vibewhl import render_foley

    buf = render_foley(kind, **kw)
    mono = 0.5 * (buf.data[0] + buf.data[1])
    f, pxx = signal.welch(mono, fs=SAMPLE_RATE, nperseg=min(4096, len(mono)))
    tot = float(np.trapezoid(pxx, f)) + 1e-18
    shrill = float(np.trapezoid(pxx[(f >= 3000) & (f <= 10000)], f[(f >= 3000) & (f <= 10000)]))
    assert (shrill / tot) < 0.20, f"{kind} has excessive 3-10kHz energy: {shrill / tot:.2%}"
