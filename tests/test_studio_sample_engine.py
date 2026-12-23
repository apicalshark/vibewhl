"""Studio-quality sample, SFZ, BeatSlicer, and SoundFont audio-fidelity regression tests.

All fixtures are generated synthetically in-memory / tmp_path so tests run fast and offline.
"""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

import vibewhl  # noqa: F401  # ADR 0005: dawdreamer imported before librosa/numba
from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import CCEvent, NoteEvent, PitchBendEvent, Timeline
from vibewhl.instruments.sampler import BeatSlicer, SampleInstrument
from vibewhl.instruments.sfz import SFZInstrument, _apply_pitch_bend_resample
from vibewhl.instruments.soundfont import SoundFont


def _write_wav(path: Path, data: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    sf.write(str(path), data, sr, subtype="FLOAT")


def _dominant_freq_hz(x: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x.astype(np.float64) * win))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    return float(freqs[int(np.argmax(spec))])


def _sine_thd_db(x: np.ndarray, target_hz: float, sr: int = SAMPLE_RATE) -> float:
    """Measure non-fundamental spectral distortion / aliasing relative to fundamental (dB)."""
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x.astype(np.float64) * win)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    fund_mask = np.abs(freqs - target_hz) <= 120.0
    fund_pwr = float(np.sum(spec[fund_mask]))
    noise_pwr = float(np.sum(spec[~fund_mask]))
    if fund_pwr <= 1e-18:
        return 0.0
    return float(10.0 * np.log10(max(noise_pwr, 1e-18) / fund_pwr))


# ------------------------------------------------------------------ 1. Anti-Aliased Resampling & Pitch Shifting


def test_sfz_pitch_shift_anti_aliasing_and_low_thd(tmp_path: Path) -> None:
    """SFZ VHQ resampling keeps transposed sines clean and suppresses above-Nyquist foldback."""
    dur = 0.4
    n = round(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # 6 kHz sine shifted +7 semitones (~8989.8 Hz) should have ultra-low THD/aliasing
    sig_6k = (0.7 * np.sin(2.0 * np.pi * 6000.0 * t)).astype(np.float32)
    _write_wav(tmp_path / "s6k.wav", np.column_stack([sig_6k, sig_6k]))
    sfz_6k = tmp_path / "s6k.sfz"
    sfz_6k.write_text(
        "<region> sample=s6k.wav lokey=0 hikey=127 pitch_keycenter=60 ampeg_attack=0.005 ampeg_release=0.01\n",
        encoding="utf-8",
    )
    inst_6k = SFZInstrument(sfz_6k)
    tl = Timeline(bpm=120.0)
    buf = inst_6k.render(
        [NoteEvent(pitch=67, start_beat=0.0, duration_beats=0.5, velocity=127)],
        timeline=tl,
        duration_seconds=0.25,
        tail_seconds=0.0,
        gain=1.0,
    )
    mid = buf.data[0, 2400:9600]
    expected_hz = 6000.0 * (2.0 ** (7.0 / 12.0))
    assert abs(_dominant_freq_hz(mid) - expected_hz) < 15.0
    assert _sine_thd_db(mid, expected_hz) < -55.0

    # 15 kHz sine shifted +12 semitones (30 kHz > 24 kHz Nyquist) must be anti-aliased (not folded to 18 kHz!)
    sig_15k = (0.7 * np.sin(2.0 * np.pi * 15000.0 * t)).astype(np.float32)
    _write_wav(tmp_path / "s15k.wav", np.column_stack([sig_15k, sig_15k]))
    sfz_15k = tmp_path / "s15k.sfz"
    sfz_15k.write_text(
        "<region> sample=s15k.wav lokey=0 hikey=127 pitch_keycenter=60 ampeg_attack=0.005 ampeg_release=0.01\n",
        encoding="utf-8",
    )
    inst_15k = SFZInstrument(sfz_15k)
    buf_hi = inst_15k.render(
        [NoteEvent(pitch=72, start_beat=0.0, duration_beats=0.5, velocity=127)],
        timeline=tl,
        duration_seconds=0.2,
        tail_seconds=0.0,
        gain=1.0,
    )
    # Interior of shifted 30 kHz tone must be silenced by VHQ anti-aliasing filter
    rms_aliased = float(np.sqrt(np.mean(buf_hi.data[:, 1200:7200] ** 2)))
    assert rms_aliased < 1e-3, f"Aliased foldback leaked at RMS={rms_aliased:.4f}"


def test_sfz_time_varying_pitch_bend_beats_linear_interpolation() -> None:
    """Band-limited Kaiser-windowed sinc pitch bend suppresses aliasing vs naive linear interpolation."""
    n_in = SAMPLE_RATE // 2
    t = np.arange(n_in, dtype=np.float64) / SAMPLE_RATE

    # Case A: 16 kHz tone bent upward (+12 -> +14 semitones => 32..36 kHz, wholly above Nyquist)
    sig_16k = (0.7 * np.sin(2.0 * np.pi * 16000.0 * t)).astype(np.float32)
    stereo_16k = np.vstack([sig_16k, sig_16k])
    out_len = 8192
    pb_curve = np.linspace(12.0, 14.0, out_len, dtype=np.float32)

    sinc_out = _apply_pitch_bend_resample(stereo_16k, pb_curve, out_len)
    interior = sinc_out[0, 512:-512]
    rms_sinc = float(np.sqrt(np.mean(interior.astype(np.float64) ** 2)))
    # Naive linear interpolation aliases this to ~12..16 kHz at RMS ~0.25+; windowed sinc must suppress >35 dB
    assert rms_sinc < 0.015, (
        f"Time-varying pitch bend aliased above-Nyquist tone: RMS={rms_sinc:.4f}"
    )

    # Case B: 6 kHz tone bent subtly (+0.0 -> +0.02 semitones) so instantaneous freq is ~6000..6007 Hz
    sig_6k = (0.7 * np.sin(2.0 * np.pi * 6000.0 * t)).astype(np.float32)
    stereo_6k = np.vstack([sig_6k, sig_6k])
    pb_small = np.linspace(0.0, 0.02, out_len, dtype=np.float32)
    sinc_6k = _apply_pitch_bend_resample(stereo_6k, pb_small, out_len)
    thd_sinc = _sine_thd_db(sinc_6k[0, 512:-512], 6003.5)

    # Compare against naive linear interpolation
    ratios = np.power(2.0, pb_small.astype(np.float64) / 12.0)
    pos = np.cumsum(ratios) - ratios[0]
    idx0 = np.floor(pos).astype(np.int64)
    frac = (pos - idx0).astype(np.float32)
    lin_6k = stereo_6k[0, idx0] * (1.0 - frac) + stereo_6k[0, idx0 + 1] * frac
    thd_lin = _sine_thd_db(lin_6k[512:-512], 6003.5)

    assert thd_sinc < -70.0
    assert thd_sinc < thd_lin - 20.0


def test_sample_instrument_vhq_pitch_and_fine_cents() -> None:
    """SampleInstrument uses VHQ exact-rate resampling, supports fine_pitch_cents, and has no 4 kHz clamp."""
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    sig = (0.6 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    buf_src = AudioBuffer(np.vstack([sig, sig]))

    inst = SampleInstrument(buf_src, root_note=69, attack_s=0.002, release_s=0.01)
    tl = Timeline(bpm=120.0)

    # +50 cents detune -> 440 * 2^(0.5/12) ≈ 452.89 Hz
    rendered = inst.render(
        [
            NoteEvent(
                pitch=69,
                start_beat=0.0,
                duration_beats=0.5,
                velocity=127,
                fine_pitch_cents=50.0,
            )
        ],
        timeline=tl,
        duration_seconds=0.3,
    )
    expected_hz = 440.0 * (2.0 ** (50.0 / 1200.0))
    seg = rendered.data[0, 1000:10000]
    assert abs(_dominant_freq_hz(seg) - expected_hz) < 8.0
    assert _sine_thd_db(seg, expected_hz) < -55.0

    # Extreme upward shift (+48 semitones = 4 octaves -> 16x speed, previously clamped at 4 kHz / 12x)
    hi_src = AudioBuffer(
        np.vstack(
            [
                (0.6 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32),
                (0.6 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32),
            ]
        )
    )
    hi_inst = SampleInstrument(
        hi_src, root_note=36, attack_s=0.001, release_s=0.005, one_shot=True
    )
    hi_out = hi_inst.render(
        [NoteEvent(pitch=84, start_beat=0.0, duration_beats=0.25, velocity=127)],
        timeline=tl,
        duration_seconds=0.05,
    )
    # 200 Hz * 16 = 3200 Hz (clamped 12x would be 2400 Hz)
    assert abs(_dominant_freq_hz(hi_out.data[0, 100:1200]) - 3200.0) < 40.0


# ------------------------------------------------------------------ 2. SFZ Velocity, Crossfading, Round-Robin, Loops & Stereo


def test_sfz_velocity_crossfade_power_vs_gain_and_explicit_veltrack(
    tmp_path: Path,
) -> None:
    """Verify equal-power vs linear velocity crossfading and explicit amp_veltrack=0 on narrow layers."""
    tone = np.full((SAMPLE_RATE // 8, 2), 0.5, dtype=np.float32)
    _write_wav(tmp_path / "layer_a.wav", tone)
    _write_wav(tmp_path / "layer_b.wav", tone)

    # Explicit amp_veltrack=0 on a narrow velocity layer (1..64) must keep constant gain across velocities
    sfz_vt0 = tmp_path / "vt0.sfz"
    sfz_vt0.write_text(
        "<region> sample=layer_a.wav key=60 lovel=1 hivel=64 amp_veltrack=0 ampeg_attack=0.001 ampeg_release=0.01\n",
        encoding="utf-8",
    )
    inst_vt0 = SFZInstrument(sfz_vt0)
    tl = Timeline(bpm=120.0)
    b_lo = inst_vt0.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.2, velocity=10)],
        timeline=tl,
        duration_seconds=0.1,
        gain=1.0,
    )
    b_hi = inst_vt0.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.2, velocity=60)],
        timeline=tl,
        duration_seconds=0.1,
        gain=1.0,
    )
    assert float(np.mean(b_lo.data[0, 500:3000])) == pytest.approx(
        float(np.mean(b_hi.data[0, 500:3000])), rel=1e-4
    )

    # Equal-power (default) vs linear (gain) velocity crossfade at midpoint vel=64 (t=0.5)
    sfz_power = tmp_path / "xf_power.sfz"
    sfz_power.write_text(
        "<region> sample=layer_a.wav key=60 lovel=0 hivel=127 amp_veltrack=0 "
        "xfin_lovel=0 xfin_hivel=127 xf_velcurve=power ampeg_attack=0.001\n",
        encoding="utf-8",
    )
    sfz_gain = tmp_path / "xf_gain.sfz"
    sfz_gain.write_text(
        "<region> sample=layer_a.wav key=60 lovel=0 hivel=127 amp_veltrack=0 "
        "xfin_lovel=0 xfin_hivel=127 xf_velcurve=gain ampeg_attack=0.001\n",
        encoding="utf-8",
    )
    note_mid = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.2, velocity=64)]
    val_power = float(
        np.mean(
            SFZInstrument(sfz_power)
            .render(note_mid, timeline=tl, duration_seconds=0.1, gain=1.0)
            .data[0, 500:3000]
        )
    )
    val_gain = float(
        np.mean(
            SFZInstrument(sfz_gain)
            .render(note_mid, timeline=tl, duration_seconds=0.1, gain=1.0)
            .data[0, 500:3000]
        )
    )
    t_mid = 64.0 / 127.0
    assert val_power == pytest.approx(0.5 * math.sqrt(t_mid), abs=1e-3)
    assert val_gain == pytest.approx(0.5 * t_mid, abs=1e-3)


def test_sfz_round_robin_independent_per_velocity_layer(tmp_path: Path) -> None:
    """Alternating soft and loud hits must cycle each velocity layer's round-robin independently."""
    _write_wav(tmp_path / "soft1.wav", np.full((2400, 2), 0.10, dtype=np.float32))
    _write_wav(tmp_path / "soft2.wav", np.full((2400, 2), 0.25, dtype=np.float32))
    _write_wav(tmp_path / "loud1.wav", np.full((2400, 2), 0.50, dtype=np.float32))
    _write_wav(tmp_path / "loud2.wav", np.full((2400, 2), 0.85, dtype=np.float32))

    sfz = tmp_path / "rr_layers.sfz"
    sfz.write_text(
        "<global> amp_veltrack=0 ampeg_attack=0.001 ampeg_release=0.005\n"
        "<region> sample=soft1.wav key=60 lovel=1 hivel=64 seq_length=2 seq_position=1\n"
        "<region> sample=soft2.wav key=60 lovel=1 hivel=64 seq_length=2 seq_position=2\n"
        "<region> sample=loud1.wav key=60 lovel=65 hivel=127 seq_length=2 seq_position=1\n"
        "<region> sample=loud2.wav key=60 lovel=65 hivel=127 seq_length=2 seq_position=2\n",
        encoding="utf-8",
    )
    inst = SFZInstrument(sfz)
    tl = Timeline(bpm=120.0)  # 1 beat = 0.5s = 24000 samples
    notes = [
        NoteEvent(
            pitch=60, start_beat=0.0, duration_beats=0.08, velocity=40
        ),  # soft1 (0.10)
        NoteEvent(
            pitch=60, start_beat=0.5, duration_beats=0.08, velocity=110
        ),  # loud1 (0.50)
        NoteEvent(
            pitch=60, start_beat=1.0, duration_beats=0.08, velocity=40
        ),  # soft2 (0.25)
        NoteEvent(
            pitch=60, start_beat=1.5, duration_beats=0.08, velocity=110
        ),  # loud2 (0.85)
    ]
    buf = inst.render(
        notes, timeline=tl, duration_beats=2.0, tail_seconds=0.0, gain=1.0
    )
    vals = [
        float(buf.data[0, tl.beats_to_samples(b) + 500]) for b in (0.0, 0.5, 1.0, 1.5)
    ]
    assert vals[0] == pytest.approx(0.10, abs=1e-3)
    assert vals[1] == pytest.approx(0.50, abs=1e-3)
    assert vals[2] == pytest.approx(0.25, abs=1e-3)
    assert vals[3] == pytest.approx(0.85, abs=1e-3)


def test_sfz_44100hz_loop_scaling_and_click_free_crossfade(tmp_path: Path) -> None:
    """44.1 kHz SFZ samples scale loop_start/loop_end to 48 kHz and loop smoothly without clicks."""
    orig_sr = 44100
    # Construct a 441 Hz sine (exact period = 100 samples at 44100 Hz)
    n_44k = 8000
    t = np.arange(n_44k, dtype=np.float64) / orig_sr
    sig = (0.6 * np.sin(2.0 * np.pi * 441.0 * t)).astype(np.float32)
    _write_wav(tmp_path / "tone44k.wav", np.column_stack([sig, sig]), sr=orig_sr)

    # Loop from sample 1000 to 6000 (exact multiple of 100-sample period at 44.1 kHz)
    sfz = tmp_path / "loop44k.sfz"
    sfz.write_text(
        "<region> sample=tone44k.wav key=60 loop_mode=loop_continuous "
        "loop_start=1000 loop_end=6000 ampeg_attack=0.005 ampeg_release=0.02\n",
        encoding="utf-8",
    )
    inst = SFZInstrument(sfz)
    tl = Timeline(bpm=120.0)
    buf = inst.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.5, velocity=127)],
        timeline=tl,
        duration_beats=1.5,
        tail_seconds=0.0,
        gain=1.0,
    )
    # Inspect interior across multiple loop wraps: max sample-to-sample diff must match smooth 441 Hz sine
    interior = buf.data[0, 2000:30000]
    max_step = float(np.max(np.abs(np.diff(interior))))
    expected_sine_step = 0.6 * 2.0 * math.pi * 441.0 / SAMPLE_RATE  # ~0.0346
    assert max_step < expected_sine_step * 1.5, (
        f"Loop seam click detected: max_step={max_step:.4f}"
    )


def test_sfz_width_pan_declick_and_per_channel_cc64(tmp_path: Path) -> None:
    """Verify SFZ width opcode, stereo panning, truncation de-click, and per-channel CC64 + inferred duration."""
    n = SAMPLE_RATE // 4
    # Distinct L (+0.5) and R (-0.5) signals so stereo width and pan are directly measurable
    lr = np.column_stack(
        [np.full(n, 0.5, dtype=np.float32), np.full(n, -0.5, dtype=np.float32)]
    )
    _write_wav(tmp_path / "stereo.wav", lr)

    sfz_mono = tmp_path / "mono_w.sfz"
    sfz_mono.write_text(
        "<region> sample=stereo.wav key=60 width=0 ampeg_attack=0.001\n",
        encoding="utf-8",
    )
    tl = Timeline(bpm=120.0)
    b_mono = SFZInstrument(sfz_mono).render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.2, velocity=127)],
        timeline=tl,
        duration_seconds=0.1,
        gain=1.0,
    )
    # With L=+0.5, R=-0.5, width=0 collapses side to 0 -> mid is 0!
    assert float(np.max(np.abs(b_mono.data[:, 200:3000]))) < 1e-5

    # Truncated one-shot must fade smoothly to ~0 at the very last sample (no click)
    sfz_shot = tmp_path / "shot.sfz"
    sfz_shot.write_text(
        "<region> sample=stereo.wav key=60 loop_mode=one_shot\n", encoding="utf-8"
    )
    b_shot = SFZInstrument(sfz_shot).render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.1, velocity=127)],
        timeline=tl,
        duration_seconds=0.05,
        tail_seconds=0.0,
        gain=1.0,
    )
    assert float(np.max(np.abs(b_shot.data[:, -1]))) < 1e-4

    # Per-channel CC64 sustain pedal isolation & inferred duration extension
    _write_wav(
        tmp_path / "const.wav", np.full((SAMPLE_RATE * 2, 2), 0.5, dtype=np.float32)
    )
    sfz_sus = tmp_path / "sus.sfz"
    sfz_sus.write_text(
        "<region> sample=const.wav key=60 ampeg_attack=0.002 ampeg_release=0.02\n",
        encoding="utf-8",
    )
    inst_sus = SFZInstrument(sfz_sus)
    # Note on ch 0 ends at beat 0.5; CC64 held on ch 1 until beat 2.0 -> ch 0 must NOT be held!
    b_iso = inst_sus.render(
        [
            NoteEvent(
                pitch=60, start_beat=0.0, duration_beats=0.5, velocity=127, channel=0
            )
        ],
        timeline=tl,
        cc_events=[
            CCEvent(controller=64, value=127, beat=0.0, channel=1),
            CCEvent(controller=64, value=0, beat=2.0, channel=1),
        ],
        tail_seconds=0.1,
    )
    # Inferred duration extended to >= beat 2.0 (1.0s + 0.1s), and ch 0 note is already silent at 0.6s
    assert b_iso.num_samples >= round(1.09 * SAMPLE_RATE)
    assert float(np.max(np.abs(b_iso.data[:, round(0.6 * SAMPLE_RATE) :]))) < 1e-4


# ------------------------------------------------------------------ 3. SampleInstrument & BeatSlicer Tempo Ramp + Click-Free + Pan


def test_sampler_and_slicer_tempo_ramp_duration_pan_and_declick() -> None:
    """SampleInstrument and BeatSlicer compute exact note duration under tempo ramps, pan cleanly, and avoid clicks."""
    # Constant tone buffer (0.5) so loop seams and truncation clicks are immediately visible
    src = AudioBuffer(np.full((2, SAMPLE_RATE * 2), 0.5, dtype=np.float32))
    # Tempo ramps from 120 BPM at beat 0 down to 60 BPM at beat 4 (stays 60 BPM after beat 4)
    tl = Timeline(bpm=120.0, tempo_points=[(0.0, 120.0), (4.0, 60.0)])

    # A 1-beat note starting at beat 4.0 lasts 1.0s (48000 samples) at 60 BPM, NOT 0.5s (24000 samples)!
    note = NoteEvent(
        pitch=60, start_beat=4.0, duration_beats=1.0, velocity=127, pan=1.0
    )
    inst = SampleInstrument(src, root_note=60, attack_s=0.002, release_s=0.01)
    buf = inst.render([note], timeline=tl, tail_seconds=0.1)

    s_start = tl.beats_to_samples(4.0)
    # At +0.75s into the 1.0s note (well past the buggy 0.5s cutoff!), audio must still be strong on Right channel
    probe = s_start + round(0.75 * SAMPLE_RATE)
    assert float(buf.data[1, probe]) > 0.5
    assert float(abs(buf.data[0, probe])) < 1e-4  # hard-panned right

    # BeatSlicer tempo-ramp duration + truncation de-click + pan
    slicer = BeatSlicer(src, num_slices=2, base_note=48, fade_ms=4.0)
    # Slice 0 is 1.0s long; trigger at beat 4.0 for 0.8 beats (0.8s at 60 BPM -> truncated slice)
    s_note = NoteEvent(
        pitch=48, start_beat=4.0, duration_beats=0.8, velocity=127, pan=-1.0
    )
    s_buf = slicer.render([s_note], timeline=tl, tail_seconds=0.1)
    s_end = tl.beats_to_samples(4.8)
    assert float(s_buf.data[0, s_start + round(0.65 * SAMPLE_RATE)]) > 0.5
    assert (
        float(abs(s_buf.data[1, s_start + round(0.65 * SAMPLE_RATE)])) < 1e-4
    )  # hard-panned left
    # Truncated slice fades smoothly to 0 at s_end - 1 (no hard step click)
    assert float(abs(s_buf.data[0, s_end - 1])) < 1e-3

    # Looped SampleInstrument with discontinuous sine chunk must crossfade smoothly (no hard step)
    t_short = np.arange(1000, dtype=np.float64) / SAMPLE_RATE
    # Non-integer cycles in 1000 samples so naive np.tile creates a ~0.8 jump at sample 1000!
    discont = (0.6 * np.sin(2.0 * np.pi * 220.0 * t_short)).astype(np.float32)
    loop_inst = SampleInstrument(
        AudioBuffer(np.vstack([discont, discont])),
        root_note=60,
        loop=True,
        attack_s=0.001,
        release_s=0.01,
    )
    loop_buf = loop_inst.render(
        [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.2, velocity=127)],
        timeline=Timeline(bpm=120.0),
        duration_seconds=0.1,
    )
    # Check max sample-to-sample diff across loop seam (samples 800..1500)
    seam_step = float(np.max(np.abs(np.diff(loop_buf.data[0, 800:1500]))))
    assert seam_step < 0.05, (
        f"Loop seam discontinuity in SampleInstrument: max_step={seam_step:.4f}"
    )


# ------------------------------------------------------------------ 4. SoundFont Engine Upgrades


def test_soundfont_inferred_cc64_duration_and_meltysynth_bank_bend_range(
    tmp_path: Path,
) -> None:
    """SoundFont extends inferred duration for CC64 and forwards banks & bend_range to both backends."""
    fake_sf2 = tmp_path / "dummy.sf2"
    fake_sf2.write_bytes(b"RIFF0000sfbk")
    sf_inst = SoundFont(fake_sf2, backend="meltysynth")

    captured: dict[str, object] = {}

    def _fake_melty(
        events, total_samples, programs, banks=None, gain=0.65, bend_ranges=None
    ):
        captured["total_samples"] = total_samples
        captured["banks"] = banks
        captured["bend_ranges"] = bend_ranges
        return AudioBuffer.silence(total_samples)

    tl = Timeline(bpm=120.0)
    with patch.object(sf_inst, "_render_meltysynth", side_effect=_fake_melty):
        buf = sf_inst.render(
            [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, channel=0)],
            timeline=tl,
            banks={0: 2},
            cc_events=[
                CCEvent(controller=64, value=127, beat=0.0, channel=0),
                CCEvent(controller=64, value=0, beat=3.0, channel=0),
            ],
            pitch_bends=[
                PitchBendEvent(semitones=7.0, beat=0.25, channel=0, bend_range=12.0)
            ],
            tail_seconds=0.1,
        )

    assert buf.num_samples >= round(1.59 * SAMPLE_RATE)  # beat 3.0 (1.5s) + 0.1s tail
    assert captured["banks"] == {0: 2}
    assert captured["bend_ranges"] == {0: 12.0}
