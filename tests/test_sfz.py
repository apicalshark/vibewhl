"""Tests for the pure-Python SFZ multi-sample engine (velocity, round-robin, loops, CC)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from vibewhl.core.buffer import SAMPLE_RATE
from vibewhl.core.timeline import (
    CCEvent,
    NoteEvent,
    Timeline,
    expression_swell,
    sustain_pedal_events,
)
from vibewhl.instruments.sfz import SFZInstrument, _apply_sfz_filter, parse_sfz


def _write_sine_wav(path: Path, freq_hz: float, dur_sec: float = 0.5, amp: float = 0.5) -> None:
    t = np.arange(round(dur_sec * SAMPLE_RATE), dtype=np.float32) / SAMPLE_RATE
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), np.column_stack([sig, sig]), SAMPLE_RATE)


def test_sfz_velocity_layers_round_robin_and_sustain(tmp_path: Path) -> None:
    _write_sine_wav(tmp_path / "soft_rr1.wav", 440.0, dur_sec=0.4, amp=0.25)
    _write_sine_wav(tmp_path / "soft_rr2.wav", 440.0, dur_sec=0.4, amp=0.35)
    _write_sine_wav(tmp_path / "loud.wav", 440.0, dur_sec=0.4, amp=0.80)

    sfz_file = tmp_path / "piano.sfz"
    sfz_file.write_text(
        """
<global>
ampeg_attack=0.005
ampeg_release=0.12
loop_mode=loop_continuous
loop_start=1000
loop_end=15000

<group>
lokey=c4 hikey=c5 pitch_keycenter=a4
<region> sample=soft_rr1.wav lovel=1 hivel=70 seq_length=2 seq_position=1
<region> sample=soft_rr2.wav lovel=1 hivel=70 seq_length=2 seq_position=2
<region> sample=loud.wav lovel=71 hivel=127
""",
        encoding="utf-8",
    )

    regions = parse_sfz(sfz_file)
    assert len(regions) == 3
    assert regions[0].lokey == 60
    assert regions[0].hikey == 72
    assert regions[0].pitch_keycenter == 69

    inst = SFZInstrument(sfz_file)
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=69, start_beat=0.0, duration_beats=0.5, velocity=50),
        NoteEvent(pitch=69, start_beat=1.0, duration_beats=0.5, velocity=50),
        NoteEvent(pitch=69, start_beat=2.0, duration_beats=1.5, velocity=115),
    ]
    # Add sustain pedal & expression swell
    ccs = sustain_pedal_events([0.0, 2.0]) + expression_swell(0.0, 4.0, start_val=40, peak_val=127)
    buf = inst.render(notes, timeline=tl, duration_beats=4.0, cc_events=ccs)
    assert buf.data.shape[0] == 2
    assert buf.rms_dbfs() > -35.0
    # Loud note at beat 2..3.5 should be clearly louder than soft note at beat 0..0.5
    s0, s1 = tl.beats_to_samples(0.0), tl.beats_to_samples(0.5)
    s2, s3 = tl.beats_to_samples(2.0), tl.beats_to_samples(3.0)
    rms_soft = float(np.sqrt(np.mean(buf.data[:, s0:s1] ** 2)))
    rms_loud = float(np.sqrt(np.mean(buf.data[:, s2:s3] ** 2)))
    assert rms_loud > rms_soft * 2.0


def test_sfz_keyswitch_selection(tmp_path: Path) -> None:
    _write_sine_wav(tmp_path / "sustain.wav", 330.0, dur_sec=0.3, amp=0.4)
    _write_sine_wav(tmp_path / "staccato.wav", 660.0, dur_sec=0.1, amp=0.7)

    sfz_file = tmp_path / "strings.sfz"
    sfz_file.write_text(
        """
<global> sw_lokey=24 sw_hikey=25
<region> sample=sustain.wav lokey=48 hikey=84 pitch_keycenter=60 sw_last=24
<region> sample=staccato.wav lokey=48 hikey=84 pitch_keycenter=60 sw_last=25
""",
        encoding="utf-8",
    )
    inst = SFZInstrument(sfz_file)
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=25, start_beat=0.0, duration_beats=0.1, velocity=100),  # select staccato
        NoteEvent(pitch=60, start_beat=0.1, duration_beats=0.5, velocity=100),
    ]
    buf = inst.render(notes, timeline=tl, duration_beats=1.0, cc_events=[CCEvent(controller=11, value=127, beat=0.0)])
    assert buf.peak_dbfs() > -12.0


def test_sfz_fil_keytrack_and_keytrack_alias(tmp_path: Path) -> None:
    """fil_keytrack (and keytrack alias) shifts filter cutoff with MIDI pitch."""
    sr = 48000
    t = np.arange(int(0.4 * sr), dtype=np.float32) / sr
    # Rich harmonic saw-like signal so lowpass cutoff differences are clearly measurable
    sig = sum((1.0 / k) * np.sin(2.0 * np.pi * 220.0 * k * t) for k in range(1, 25))
    sig = (sig / np.max(np.abs(sig)) * 0.6).astype(np.float32)
    wav_path = tmp_path / "saw.wav"
    sf.write(str(wav_path), np.stack([sig, sig], axis=1), sr)

    sfz_kt = tmp_path / "kt.sfz"
    sfz_kt.write_text(
        "<region> sample=saw.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=1200 fil_keycenter=60 fil_keytrack=100\n",
        encoding="utf-8",
    )
    sfz_alias = tmp_path / "alias.sfz"
    sfz_alias.write_text(
        "<region> sample=saw.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=1200 keytrack=100\n",
        encoding="utf-8",
    )

    inst = SFZInstrument(sfz_kt)
    inst_alias = SFZInstrument(sfz_alias)
    assert inst.regions[0].fil_keytrack == 100.0
    assert inst_alias.regions[0].fil_keytrack == 100.0

    tl = Timeline(bpm=120.0)
    low_buf = inst.render([NoteEvent(pitch=48, start_beat=0.0, duration_beats=0.5, velocity=100)], timeline=tl, tail_seconds=0.05)
    high_buf = inst.render([NoteEvent(pitch=72, start_beat=0.0, duration_beats=0.5, velocity=100)], timeline=tl, tail_seconds=0.05)

    def _centroid(buf: object) -> float:
        spec = np.abs(np.fft.rfft(buf.data[0].astype(np.float64)))
        freqs = np.fft.rfftfreq(len(buf.data[0]), 1.0 / sr)
        return float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))

    # Higher note with positive keytrack must have significantly higher spectral centroid
    assert _centroid(high_buf) > _centroid(low_buf) * 1.6


def test_sfz_fil_veltrack_and_fileg_envelope(tmp_path: Path) -> None:
    """fil_veltrack brightens harder hits; fileg_decay/fileg_depth sweeps cutoff over time."""
    sr = 48000
    t = np.arange(int(0.6 * sr), dtype=np.float32) / sr
    sig = sum((1.0 / k) * np.sin(2.0 * np.pi * 220.0 * k * t) for k in range(1, 30))
    sig = (sig / np.max(np.abs(sig)) * 0.6).astype(np.float32)
    wav_path = tmp_path / "saw.wav"
    sf.write(str(wav_path), np.stack([sig, sig], axis=1), sr)

    sfz_vel = tmp_path / "vel.sfz"
    sfz_vel.write_text(
        "<region> sample=saw.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=500 fil_veltrack=3600\n",
        encoding="utf-8",
    )
    inst_vel = SFZInstrument(sfz_vel)
    tl = Timeline(bpm=120.0)
    soft = inst_vel.render([NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=30)], timeline=tl, tail_seconds=0.05)
    hard = inst_vel.render([NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=127)], timeline=tl, tail_seconds=0.05)

    def _hf_ratio(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
        return float(np.sum(spec[freqs > 1500.0]) / (np.sum(spec) + 1e-12))

    assert _hf_ratio(hard.data[0]) > _hf_ratio(soft.data[0]) * 2.0

    # Filter envelope: bright attack decaying to dark sustain
    sfz_eg = tmp_path / "eg.sfz"
    sfz_eg.write_text(
        "<region> sample=saw.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=450 fileg_attack=0.0 fileg_decay=0.12 fileg_sustain=0 fileg_depth=4800\n",
        encoding="utf-8",
    )
    inst_eg = SFZInstrument(sfz_eg)
    eg_buf = inst_eg.render([NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.0, velocity=120)], timeline=tl, tail_seconds=0.05)
    early_hf = _hf_ratio(eg_buf.data[0, : int(0.05 * sr)])
    late_hf = _hf_ratio(eg_buf.data[0, int(0.25 * sr) : int(0.40 * sr)])
    assert early_hf > late_hf * 3.0


def _sfz_sideband_snr_db(sig: np.ndarray, center_hz: float, *, half_width_hz: float = 10.0, bg_span_hz: float = 50.0) -> float:
    """Measure narrowband peak SNR (dB) around `center_hz` relative to adjacent local floor."""
    n = sig.size
    win = np.hanning(n)
    mag = np.abs(np.fft.rfft(sig.astype(np.float64) * win)) + 1e-15
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    peak_mask = np.abs(freqs - center_hz) <= half_width_hz
    bg_mask = (np.abs(freqs - center_hz) > half_width_hz) & (np.abs(freqs - center_hz) <= bg_span_hz)
    return float(20.0 * np.log10(float(np.max(mag[peak_mask])) / float(np.median(mag[bg_mask]))))


def test_sfz_resonant_filter_sweeps_have_no_zipper_sidebands(tmp_path: Path) -> None:
    """SFZ fileg_depth and cutoff_cc74 resonant sweeps have no 187.5 Hz (256-sample) sidebands."""
    f0 = 1000.0
    _write_sine_wav(tmp_path / "tone.wav", f0, dur_sec=1.2, amp=0.5)
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=2.0, velocity=115)]

    # 1. fileg_depth resonant sweep
    sfz_eg = tmp_path / "sweep_eg.sfz"
    sfz_eg.write_text(
        "<region> sample=tone.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=400 resonance=18 "
        "fileg_attack=0.0 fileg_decay=0.8 fileg_sustain=0 fileg_depth=4200\n",
        encoding="utf-8",
    )
    buf_eg = SFZInstrument(sfz_eg).render(note, timeline=tl, duration_beats=2.0)
    assert np.all(np.isfinite(buf_eg.data))
    assert buf_eg.peak_dbfs() > -25.0
    for sb_hz in (f0 - 187.5, f0 + 187.5):
        snr = _sfz_sideband_snr_db(buf_eg.data[0], sb_hz)
        assert snr < 12.0, f"Detected 187.5 Hz zipper sideband at {sb_hz} Hz (fileg): {snr:.1f} dB SNR"

    # 2. cutoff_cc74 resonant sweep
    sfz_cc = tmp_path / "sweep_cc74.sfz"
    sfz_cc.write_text(
        "<region> sample=tone.wav pitch_keycenter=60 lokey=0 hikey=127 "
        "fil_type=lpf_2p cutoff=400 resonance=18 cutoff_cc74=4200\n",
        encoding="utf-8",
    )
    ccs = [
        CCEvent(controller=74, value=round(127 * (1.0 - i / 40.0)), beat=2.0 * i / 40.0)
        for i in range(41)
    ]
    buf_cc = SFZInstrument(sfz_cc).render(note, timeline=tl, duration_beats=2.0, cc_events=ccs)
    assert np.all(np.isfinite(buf_cc.data))
    assert buf_cc.peak_dbfs() > -25.0
    for sb_hz in (f0 - 187.5, f0 + 187.5):
        snr = _sfz_sideband_snr_db(buf_cc.data[0], sb_hz)
        assert snr < 12.0, f"Detected 187.5 Hz zipper sideband at {sb_hz} Hz (cc74): {snr:.1f} dB SNR"


def test_sfz_all_filter_types_timevarying_and_max_resonance(tmp_path: Path) -> None:
    """All SFZ filter modes (including brf_2p and lpf_4p) run cleanly per-sample up to Q=12."""
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Multi-tone test signal: 250 Hz + 1200 Hz + 6000 Hz
    sig = (
        0.3 * np.sin(2.0 * np.pi * 250.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 6000.0 * t)
    ).astype(np.float32)
    seg = np.vstack([sig, sig])
    fc_curve = np.geomspace(4500.0, 300.0, n)

    for fil_type in ("lpf_1p", "hpf_1p", "lpf_2p", "lpf_4p", "hpf_2p", "hpf_4p", "bpf_2p", "brf_2p"):
        out = _apply_sfz_filter(
            seg,
            fil_type=fil_type,
            cutoff_hz=1200.0,
            resonance_db=30.0,  # clamps to max Q=12.0
            cutoff_curve_hz=fc_curve,
        )
        assert out.shape == seg.shape
        assert out.dtype == np.float32
        assert np.all(np.isfinite(out)), f"Non-finite output for {fil_type}"

    # lpf_4p should attenuate the 6 kHz tone much more strongly than lpf_2p on the tail of the sweep.
    out_2p = _apply_sfz_filter(seg, fil_type="lpf_2p", cutoff_hz=1200.0, resonance_db=0.0, cutoff_curve_hz=fc_curve)
    out_4p = _apply_sfz_filter(seg, fil_type="lpf_4p", cutoff_hz=1200.0, resonance_db=0.0, cutoff_curve_hz=fc_curve)
    tail = slice(n // 2, n)
    win = np.hanning(n // 2)
    freqs = np.fft.rfftfreq(n // 2, 1.0 / SAMPLE_RATE)
    hf_mask = np.abs(freqs - 6000.0) < 40.0
    hf_2p = float(np.max(np.abs(np.fft.rfft(out_2p[0, tail] * win))[hf_mask]))
    hf_4p = float(np.max(np.abs(np.fft.rfft(out_4p[0, tail] * win))[hf_mask]))
    assert hf_4p < hf_2p * 0.25

    # brf_2p swept tightly around 1200 Hz should strongly notch 1200 Hz while passing 250 Hz.
    notch_curve = np.linspace(1195.0, 1205.0, n)
    out_notch = _apply_sfz_filter(
        seg, fil_type="brf_2p", cutoff_hz=1200.0, resonance_db=6.0, cutoff_curve_hz=notch_curve
    )
    assert np.all(np.isfinite(out_notch))
    spec_n = np.abs(np.fft.rfft(out_notch[0, n // 4 :]))
    freqs_n = np.fft.rfftfreq(n - n // 4, 1.0 / SAMPLE_RATE)
    tone_250 = float(np.max(spec_n[np.abs(freqs_n - 250.0) < 30.0]))
    tone_1200 = float(np.max(spec_n[np.abs(freqs_n - 1200.0) < 30.0]))
    assert tone_1200 < tone_250 * 0.15

    # Mismatched cutoff_curve_hz lengths remain finite and preserve shape.
    out_short = _apply_sfz_filter(seg, fil_type="brf_2p", cutoff_hz=1200.0, resonance_db=6.0, cutoff_curve_hz=fc_curve[: n // 2])
    out_long = _apply_sfz_filter(seg, fil_type="lpf_4p", cutoff_hz=1200.0, resonance_db=6.0, cutoff_curve_hz=np.concatenate([fc_curve, fc_curve[:64]]))
    assert out_short.shape == seg.shape and np.all(np.isfinite(out_short))
    assert out_long.shape == seg.shape and np.all(np.isfinite(out_long))

    # End-to-end SFZInstrument render with brf_2p and lpf_4p + fileg_depth.
    _write_sine_wav(tmp_path / "tone_modes.wav", 1000.0, dur_sec=0.8, amp=0.5)
    tl = Timeline(bpm=120.0)
    note = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=1.2, velocity=110)]
    for mode in ("brf_2p", "lpf_4p"):
        sfz_mode = tmp_path / f"mode_{mode}.sfz"
        sfz_mode.write_text(
            f"<region> sample=tone_modes.wav pitch_keycenter=60 lokey=0 hikey=127 "
            f"fil_type={mode} cutoff=450 resonance=14 "
            "fileg_attack=0.0 fileg_decay=0.5 fileg_sustain=0 fileg_depth=3600\n",
            encoding="utf-8",
        )
        buf = SFZInstrument(sfz_mode).render(note, timeline=tl, duration_beats=1.2)
        assert np.all(np.isfinite(buf.data))
        for sb_hz in (1000.0 - 187.5, 1000.0 + 187.5):
            assert _sfz_sideband_snr_db(buf.data[0], sb_hz) < 12.0
