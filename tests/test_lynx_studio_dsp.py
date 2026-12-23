"""Tests for LYNX-inspired smooth studio synths, Goal Knobs, Channel Chains, Mastering Looks, and Workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
from scipy import signal

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    NoteEvent,
    Pattern,
    Synth,
    Timeline,
    create_studio_session,
    master_bus,
    measure_true_peak_dbtp,
)
from vibewhl.core.workflow import chop_notes, flam_notes, preset_for_role
from vibewhl.fx.master import MASTER_LOOKS
from vibewhl.fx.studio_chains import (
    CHANNEL_CHAIN_PRESETS,
    de_harsh_eq,
    ducked_dark_echo,
    get_channel_chain,
    goal_knob,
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
    harsh = float(
        np.trapezoid(pxx[(f >= 3000) & (f <= 8000)], f[(f >= 3000) & (f <= 8000)])
    )
    assert (harsh / tot) < 0.25, (
        f"{preset} has excessive 3-8kHz energy: {harsh / tot:.2%}"
    )


@pytest.mark.parametrize(
    "knob",
    ["warm", "brighter", "bass", "punch", "level", "dirty", "room", "echo", "de_harsh"],
)
def test_all_goal_knobs(knob: str) -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig = (
        0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.2 * np.sin(2.0 * np.pi * 2800.0 * t)
    ).astype(np.float32)
    src = AudioBuffer(np.vstack([sig, sig]))
    out = goal_knob(knob, 0.65, bpm=185.0).process(src)
    assert out.shape == src.shape
    assert out.rms_dbfs() > -40.0


@pytest.mark.parametrize("chain_name", sorted(CHANNEL_CHAIN_PRESETS))
def test_all_12_channel_chain_presets(chain_name: str) -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig = (
        0.25 * np.sin(2.0 * np.pi * 110.0 * t) + 0.2 * np.sin(2.0 * np.pi * 880.0 * t)
    ).astype(np.float32)
    src = AudioBuffer(np.vstack([sig, sig]))
    out = get_channel_chain(chain_name, bpm=185.0).process(src)
    assert out.shape == src.shape
    assert out.rms_dbfs() > -45.0


def test_primitives_transient_shaper_ducked_echo_and_de_harsh() -> None:
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # 2.8 kHz harsh sine + 200 Hz fundamental
    sig = (
        0.35 * np.sin(2.0 * np.pi * 200.0 * t) + 0.35 * np.sin(2.0 * np.pi * 2800.0 * t)
    ).astype(np.float32)
    src = AudioBuffer(np.vstack([sig, sig]))

    # 1. de_harsh_eq attenuates 2.8 kHz substantially more than 200 Hz
    dehar = de_harsh_eq(src, harsh_cut_db=-6.0, mud_cut_db=0.0, cymbal_tame_db=0.0)
    assert dehar.rms_dbfs() < src.rms_dbfs()
    f, p_in = signal.welch(src.data[0], fs=SAMPLE_RATE, nperseg=4096)
    _, p_out = signal.welch(dehar.data[0], fs=SAMPLE_RATE, nperseg=4096)
    i200 = int(np.argmin(np.abs(f - 200.0)))
    i2800 = int(np.argmin(np.abs(f - 2800.0)))
    gain_200_db = 10.0 * np.log10((p_out[i200] + 1e-18) / (p_in[i200] + 1e-18))
    gain_2800_db = 10.0 * np.log10((p_out[i2800] + 1e-18) / (p_in[i2800] + 1e-18))
    assert gain_2800_db < gain_200_db - 4.0

    # 2. transient_shaper boosts attack transient vs control and shapes sustain tail
    burst = np.zeros(n, dtype=np.float32)
    b_start = SAMPLE_RATE // 4
    b_len = SAMPLE_RATE // 4
    bt = np.arange(b_len, dtype=np.float32) / SAMPLE_RATE
    burst[b_start : b_start + b_len] = (
        0.25 * np.sin(2.0 * np.pi * 300.0 * bt) * np.exp(-bt / 0.12)
    )
    perc_src = AudioBuffer(np.vstack([burst, burst]))
    ctrl = transient_shaper(perc_src, attack=0.0, sustain=0.0)
    punched = transient_shaper(perc_src, attack=0.8, sustain=-0.6)
    assert punched.peak_dbfs() <= -2.8
    att_win = slice(b_start, b_start + round(0.015 * SAMPLE_RATE))
    tail_win = slice(
        b_start + round(0.08 * SAMPLE_RATE), b_start + round(0.20 * SAMPLE_RATE)
    )
    assert float(np.max(np.abs(punched.data[:, att_win]))) > float(
        np.max(np.abs(ctrl.data[:, att_win]))
    )
    assert float(np.sqrt(np.mean(punched.data[:, tail_win] ** 2))) < float(
        np.sqrt(np.mean(ctrl.data[:, tail_win] ** 2))
    )

    # 3. ducked_dark_echo produces impulse at tempo-derived delay & ducks when dry is active
    bpm = 120.0  # 4n = 0.5s = 24000 samples
    imp = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    imp[:512] = 0.6 * np.sin(2.0 * np.pi * 1000.0 * np.arange(512) / SAMPLE_RATE)
    # Continuous dry signal starting right at the 0.5s echo arrival to test ducking
    imp_with_dry = imp.copy()
    d_idx = round(0.5 * SAMPLE_RATE)
    imp_with_dry[d_idx : d_idx + 4096] += 0.5 * np.sin(
        2.0 * np.pi * 1000.0 * np.arange(4096) / SAMPLE_RATE
    )
    wet_only_buf = ducked_dark_echo(
        AudioBuffer(np.vstack([imp, imp])),
        bpm=bpm,
        note="4n",
        mix=1.0,
        duck_amount=0.0,
        wet_only=True,
    )
    assert wet_only_buf.shape == (2, SAMPLE_RATE * 2)
    # Zero dry bleed at t=0, clear echo at 0.5s
    assert float(np.max(np.abs(wet_only_buf.data[:, :512]))) < 1e-6
    assert float(np.max(np.abs(wet_only_buf.data[:, d_idx : d_idx + 2048]))) > 0.1
    # Ducking enabled vs disabled while dry signal is active at echo time
    no_duck = ducked_dark_echo(
        AudioBuffer(np.vstack([imp_with_dry, imp_with_dry])),
        bpm=bpm,
        note="4n",
        mix=1.0,
        duck_amount=0.0,
        wet_only=True,
    )
    with_duck = ducked_dark_echo(
        AudioBuffer(np.vstack([imp_with_dry, imp_with_dry])),
        bpm=bpm,
        note="4n",
        mix=1.0,
        duck_amount=0.8,
        wet_only=True,
    )
    echo_win = slice(d_idx + 128, d_idx + 2048)
    assert (
        float(np.sqrt(np.mean(with_duck.data[:, echo_win] ** 2)))
        < float(np.sqrt(np.mean(no_duck.data[:, echo_win] ** 2))) * 0.75
    )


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
    lufs = float(
        pyln.Meter(SAMPLE_RATE).integrated_loudness(mastered.to_frames_channels())
    )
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

    hum = (
        Pattern(notes=chopped)
        .humanize(timing_beats=0.01, velocity_range=6, seed=7)
        .notes
    )
    assert len(hum) == len(chopped)

    session = create_studio_session(bpm=140.0, bars=2.0, title="studio test")
    tl = session.timeline
    lead_buf = Synth("lynx_lead").render(chopped, timeline=tl, duration_beats=8.0)
    bass_buf = Synth("lynx_reese").render(
        [NoteEvent(pitch=38, start_beat=0.0, duration_beats=8.0, velocity=100)],
        timeline=tl,
        duration_beats=8.0,
    )
    session.add_track(
        "lead", lead_buf, bus="leads", sends={"aux_room": -10.0, "aux_echo": -12.0}
    )
    session.add_track("bass", bass_buf, bus="bass")
    bundle = session.render(
        tmp_path / "out", target_lufs=-8.0, ceiling_dbtp=-1.0, master_look="warm_tape"
    )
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
def test_foley_sfx_have_no_piercing_high_frequency_dominance(
    kind: str, kw: dict[str, object]
) -> None:
    from vibewhl.instruments import render_foley

    buf = render_foley(kind, **kw)
    mono = 0.5 * (buf.data[0] + buf.data[1])
    f, pxx = signal.welch(mono, fs=SAMPLE_RATE, nperseg=min(4096, len(mono)))
    tot = float(np.trapezoid(pxx, f)) + 1e-18
    shrill = float(
        np.trapezoid(pxx[(f >= 3000) & (f <= 10000)], f[(f >= 3000) & (f <= 10000)])
    )
    assert (shrill / tot) < 0.20, (
        f"{kind} has excessive 3-10kHz energy: {shrill / tot:.2%}"
    )


def test_session_aux_volume_automation_and_early_master_look_validation(
    tmp_path: Path,
) -> None:
    from vibewhl import AutomationLane, FXChain, Session

    # 1. Invalid master_look must fail BEFORE mutating out_dir or writing stems
    s_bad = Session(bpm=120.0, bars=1.0)
    s_bad.add_track("tone", AudioBuffer.silence(s_bad.total_samples))
    bad_dir = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="Unknown master look"):
        s_bad.render(bad_dir, master_look="nonexistent_look")
    assert not bad_dir.exists()

    # 2. Aux bus volume_automation attenuates return & reverb tail during drop
    s = Session(bpm=120.0, bars=2.0)
    tl = s.timeline
    # Short impulse at beat 0 -> long reverb tail across beats 0..8
    imp = np.zeros((2, s.total_samples), dtype=np.float32)
    imp[:, :1024] = 0.5 * np.sin(2.0 * np.pi * 440.0 * np.arange(1024) / SAMPLE_RATE)
    s.add_track("src", AudioBuffer(imp), sends={"verb": 0.0})
    mute_lane = AutomationLane.from_pairs(
        [(0.0, 0.0), (3.95, 0.0), (4.0, -96.0), (8.0, -96.0)], curve="linear"
    )
    s.add_aux(
        "verb",
        fx=FXChain().convolution_reverb("concert_hall", wet=1.0, dry=0.0),
        volume_automation=mute_lane,
    )
    bundle = s.render(tmp_path / "aux_auto", target_lufs=-14.0)
    verb_stem = bundle.bus_stems["verb"]
    early_rms = float(
        np.sqrt(
            np.mean(
                verb_stem.data[:, tl.beats_to_samples(1.0) : tl.beats_to_samples(2.0)]
                ** 2
            )
        )
    )
    drop_rms = float(
        np.sqrt(
            np.mean(
                verb_stem.data[:, tl.beats_to_samples(5.0) : tl.beats_to_samples(7.0)]
                ** 2
            )
        )
    )
    assert early_rms > 1e-3
    assert drop_rms < early_rms * 1e-3


def test_piano_roll_tools_preserve_midi_channel() -> None:
    notes = [
        NoteEvent(pitch=64, start_beat=0.0, duration_beats=1.0, velocity=100, channel=5)
    ]
    assert all(n.channel == 5 for n in chop_notes(notes, step_beats=0.25))
    assert all(n.channel == 5 for n in flam_notes(notes, offset_beats=0.05))
    assert all(n.channel == 5 for n in Pattern(notes=notes).humanize(seed=11).notes)


def test_tape_stop_undersized_window_and_variable_tempo() -> None:
    from vibewhl.fx import tape_stop

    src = AudioBuffer(np.full((2, 1000), 0.25, dtype=np.float32))
    # Only 8 samples remain (< 16) -> must return unchanged without IndexError/ValueError
    unchanged = tape_stop(src, start_sec=992.0 / SAMPLE_RATE, duration_sec=0.5)
    assert np.allclose(unchanged.data, src.data)

    # Variable tempo: beat 0..4 @ 120 BPM (2.0s), beat 4..8 @ 60 BPM (4.0s)
    tl = Timeline(bpm=120.0, tempo_points=[(0.0, 120.0), (4.0, 60.0)])
    n = tl.beats_to_samples(8.0)
    tone = AudioBuffer(np.full((2, n), 0.25, dtype=np.float32))
    stopped = tape_stop(
        tone,
        start_beat=4.0,
        duration_beats=2.0,
        timeline=tl,
        silence_after_beats=1.0,
    )
    # Stop ends at beat 6.0 (4.0s), silence spans beat 6.0..7.0 (4.0s..5.0s)
    s_mid_sil = tl.beats_to_samples(6.5)
    s_resumed = tl.beats_to_samples(7.5)
    assert (
        float(np.max(np.abs(stopped.data[:, s_mid_sil - 64 : s_mid_sil + 64]))) == 0.0
    )
    assert (
        float(np.mean(np.abs(stopped.data[:, s_resumed - 64 : s_resumed + 64]))) > 0.2
    )


def test_automated_filter_state_continuity_no_block_clicks() -> None:
    from vibewhl import AutomationLane
    from vibewhl.fx.effects import automated_filter

    tl = Timeline(bpm=120.0)
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    tone = AudioBuffer(
        np.vstack(
            [np.sin(2.0 * np.pi * 440.0 * t), np.sin(2.0 * np.pi * 440.0 * t)]
        ).astype(np.float32)
    )
    lane = AutomationLane.from_pairs([(0.0, 1200.0), (2.0, 1200.0)], curve="linear")
    out = automated_filter(tone, mode="lowpass", cutoff_lane=lane, timeline=tl, hop=512)
    # Check max sample-to-sample diff across steady-state block boundaries (no reset clicks)
    steady = out.data[0, 2048:]
    max_diff = float(np.max(np.abs(np.diff(steady))))
    assert max_diff < 0.08


def test_automated_filter_orders_1_to_4_passband_and_stopband() -> None:
    from vibewhl import AutomationLane
    from vibewhl.fx.effects import automated_filter

    tl = Timeline(bpm=120.0)
    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    low = np.sin(2.0 * np.pi * 100.0 * t).astype(np.float32) * 0.5
    high = np.sin(2.0 * np.pi * 10000.0 * t).astype(np.float32) * 0.5
    low_buf = AudioBuffer(np.vstack([low, low]))
    high_buf = AudioBuffer(np.vstack([high, high]))
    lane = AutomationLane.from_pairs([(0.0, 1000.0), (2.0, 1000.0)], curve="step")

    low_rms = float(np.sqrt(np.mean(low[12000:] ** 2)))
    high_rms = float(np.sqrt(np.mean(high[12000:] ** 2)))
    for order in (1, 2, 3, 4):
        lp_pass = automated_filter(
            low_buf, mode="lowpass", cutoff_lane=lane, timeline=tl, order=order
        )
        lp_stop = automated_filter(
            high_buf, mode="lowpass", cutoff_lane=lane, timeline=tl, order=order
        )
        assert float(np.sqrt(np.mean(lp_pass.data[0, 12000:] ** 2))) / low_rms > 0.95
        assert float(np.sqrt(np.mean(lp_stop.data[0, 12000:] ** 2))) / high_rms < 0.15

        hp_stop = automated_filter(
            low_buf, mode="highpass", cutoff_lane=lane, timeline=tl, order=order
        )
        hp_pass = automated_filter(
            high_buf, mode="highpass", cutoff_lane=lane, timeline=tl, order=order
        )
        assert float(np.sqrt(np.mean(hp_pass.data[0, 12000:] ** 2))) / high_rms > 0.95
        assert float(np.sqrt(np.mean(hp_stop.data[0, 12000:] ** 2))) / low_rms < 0.15


def test_master_bus_raises_on_non_finite_candidate_and_preserves_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pyloudnorm as pyln_mod

    # Silent zero buffer still returns cleanly without raising
    silent = AudioBuffer.silence(SAMPLE_RATE)
    silent_out = master_bus(silent, target_lufs=-10.0, ceiling_dbtp=-1.0)
    assert silent_out.num_samples == SAMPLE_RATE
    assert float(np.max(np.abs(silent_out.data))) == 0.0

    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    hot = AudioBuffer(
        np.vstack(
            [
                2.0 * np.sin(2.0 * np.pi * 440.0 * t),
                2.0 * np.sin(2.0 * np.pi * 440.0 * t),
            ]
        ).astype(np.float32)
    )
    calls = {"n": 0}
    orig = pyln_mod.Meter.integrated_loudness

    def _fake_lufs(self: pyln_mod.Meter, data: np.ndarray) -> float:
        calls["n"] += 1
        if calls["n"] == 1:
            return float(orig(self, data))
        return float("-inf")

    monkeypatch.setattr(pyln_mod.Meter, "integrated_loudness", _fake_lufs)
    with pytest.raises(RuntimeError, match="finite loudness measurement"):
        master_bus(hot, target_lufs=-10.0, ceiling_dbtp=-1.0)


def test_foley_very_short_durations_and_sfz_huge_release_override() -> None:
    from vibewhl import SFZInstrument
    from vibewhl.assets import get_starter_sfz
    from vibewhl.instruments import slide_whistle, squeaky_toy

    for direction in ("up", "down", "up_down"):
        w = slide_whistle(0.0005, direction=direction)
        assert np.all(np.isfinite(w.data))
    sq = squeaky_toy(0.0005)
    assert np.all(np.isfinite(sq.data))

    tl = Timeline(bpm=120.0)
    piano = SFZInstrument(get_starter_sfz("piano"))
    out = piano.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)],
        timeline=tl,
        duration_beats=1.0,
        tail_seconds=0.0,
        release_override=999.0,
    )
    assert out.num_samples == tl.beats_to_samples(1.0)
    assert np.all(np.isfinite(out.data))


def test_dynamic_eq_threshold_selectivity_and_transparency() -> None:
    from vibewhl import FXChain
    from vibewhl.fx.effects import dynamic_eq

    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE

    # (a) Signal well below threshold passes transparently untouched
    quiet_sig = 0.01 * np.sin(2.0 * np.pi * 3200.0 * t)  # -40 dBFS peak
    quiet_buf = AudioBuffer(np.vstack([quiet_sig, quiet_sig]).astype(np.float32))
    quiet_out = dynamic_eq(
        quiet_buf, freq_hz=3200.0, q=1.8, threshold_db=-24.0, max_cut_db=6.0
    )
    assert quiet_out.shape == quiet_buf.shape
    assert quiet_out.data.dtype == np.float32
    assert quiet_out.sample_rate == SAMPLE_RATE
    assert np.allclose(quiet_out.data, quiet_buf.data, atol=1e-6)

    # (b) Loud narrowband tone at freq_hz is attenuated significantly more than out-of-band tone
    loud_in_band = 0.5 * np.sin(
        2.0 * np.pi * 3200.0 * t
    )  # -6 dBFS peak (> -24 dB threshold)
    loud_out_band = 0.5 * np.sin(2.0 * np.pi * 200.0 * t)
    in_buf = AudioBuffer(np.vstack([loud_in_band, loud_in_band]).astype(np.float32))
    out_buf = AudioBuffer(np.vstack([loud_out_band, loud_out_band]).astype(np.float32))

    chain = FXChain().dynamic_eq(
        freq_hz=3200.0,
        q=1.8,
        threshold_db=-24.0,
        max_cut_db=6.0,
        ratio=4.0,
        attack_ms=5.0,
        release_ms=60.0,
    )
    res_in = chain.process(in_buf)
    res_out = chain.process(out_buf)

    # Measure steady-state RMS reduction (skip first 50ms attack settle)
    sl = slice(round(0.05 * SAMPLE_RATE), n)
    in_cut_db = (
        AudioBuffer(in_buf.data[:, sl]).rms_dbfs()
        - AudioBuffer(res_in.data[:, sl]).rms_dbfs()
    )
    out_cut_db = (
        AudioBuffer(out_buf.data[:, sl]).rms_dbfs()
        - AudioBuffer(res_out.data[:, sl]).rms_dbfs()
    )
    assert in_cut_db > 4.0, f"Expected >4 dB cut at target freq, got {in_cut_db:.2f} dB"
    assert in_cut_db <= 6.5, f"Cut exceeded max_cut_db bound: {in_cut_db:.2f} dB"
    assert out_cut_db < 0.3, (
        f"Out-of-band 200Hz tone should stay untouched, got {out_cut_db:.2f} dB"
    )


def test_ducked_dark_echo_wet_only_and_progressive_hf_rolloff() -> None:
    """ducked_dark_echo(wet_only=True) has zero dry bleed and darkens on successive repeats."""
    n = SAMPLE_RATE * 2
    burst_len = 2048
    t_b = np.arange(burst_len, dtype=np.float32) / SAMPLE_RATE
    win = np.hanning(burst_len).astype(np.float32)
    burst = win * (
        0.4 * np.sin(2.0 * np.pi * 1000.0 * t_b)
        + 0.4 * np.sin(2.0 * np.pi * 8000.0 * t_b)
    )
    sig = np.zeros(n, dtype=np.float32)
    sig[:burst_len] = burst
    src = AudioBuffer(np.vstack([sig, sig]))

    bpm = 120.0  # 8n = 0.25s = 12000 samples
    d_samps = round(0.25 * SAMPLE_RATE)
    out = ducked_dark_echo(
        src,
        bpm=bpm,
        note="8n",
        feedback=0.65,
        mix=1.0,
        hp_hz=280.0,
        lp_hz=3500.0,
        duck_amount=0.0,
        wet_only=True,
    )
    assert out.shape == src.shape
    assert float(np.max(np.abs(out.data[:, :burst_len]))) < 1e-6

    def _hf_lf_ratio(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x.astype(np.float64)))
        freqs = np.fft.rfftfreq(len(x), 1.0 / SAMPLE_RATE)
        lf = (
            float(np.sqrt(np.mean(spec[(freqs >= 700.0) & (freqs <= 1300.0)] ** 2)))
            + 1e-15
        )
        hf = float(np.sqrt(np.mean(spec[(freqs >= 7000.0) & (freqs <= 9000.0)] ** 2)))
        return hf / lf

    tap1 = out.data[0, d_samps : d_samps + burst_len]
    tap2 = out.data[1, 2 * d_samps : 2 * d_samps + burst_len]
    assert _hf_lf_ratio(tap2) < _hf_lf_ratio(tap1) * 0.5
