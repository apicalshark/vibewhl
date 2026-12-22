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
from vibewhl.instruments.sfz import SFZInstrument, parse_sfz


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


def test_sfz_modulated_filter_audio_parity() -> None:
    from scipy import signal

    from vibewhl.instruments.sfz import _apply_sfz_filter, _design_sfz_biquad

    n = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig_l = sum((1.0 / k) * np.sin(2.0 * np.pi * 165.0 * k * t) for k in range(1, 25))
    sig_r = sum((1.0 / k) * np.sin(2.0 * np.pi * 166.0 * k * t + 0.5) for k in range(1, 25))
    seg = np.stack([sig_l, sig_r], axis=0).astype(np.float32) * 0.25

    sweep_n = int(0.2 * SAMPLE_RATE)
    cutoff_curve = np.concatenate([np.geomspace(5500.0, 400.0, sweep_n), np.full(n - sweep_n, 400.0)])

    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))

    def _centroid(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x.astype(np.float64)))
        freqs = np.fft.rfftfreq(x.size, 1.0 / SAMPLE_RATE)
        return float(np.sum(freqs * spec) / (np.sum(spec) + 1e-12))

    for fil_type in ("lpf_2p", "lpf_4p"):
        ref = np.zeros_like(seg)
        sos_init = _design_sfz_biquad(fil_type, float(cutoff_curve[0]), 6.0)
        zi_ref = np.zeros((sos_init.shape[0], 2, 2), dtype=np.float64)
        for pos in range(0, n, 256):
            end = min(n, pos + 256)
            fc = float(cutoff_curve[min(pos + (end - pos) // 2, cutoff_curve.size - 1)])
            sos = _design_sfz_biquad(fil_type, fc, 6.0)
            y_l, zi_ref[:, 0, :] = signal.sosfilt(sos, seg[0, pos:end].astype(np.float64), zi=zi_ref[:, 0, :])
            y_r, zi_ref[:, 1, :] = signal.sosfilt(sos, seg[1, pos:end].astype(np.float64), zi=zi_ref[:, 1, :])
            ref[0, pos:end] = y_l.astype(np.float32)
            ref[1, pos:end] = y_r.astype(np.float32)

        actual = _apply_sfz_filter(
            seg,
            fil_type=fil_type,
            cutoff_hz=400.0,
            resonance_db=6.0,
            cutoff_curve_hz=cutoff_curve,
        )
        assert actual.shape == seg.shape
        assert actual.dtype == np.float32
        assert np.all(np.isfinite(actual))
        for ch in (0, 1):
            assert 0.95 <= (_rms(actual[ch]) / _rms(ref[ch])) <= 1.05
            assert 0.95 <= (_centroid(actual[ch]) / _centroid(ref[ch])) <= 1.05


def test_sfz_shared_sample_cache_across_instances_and_mtime_invalidation(
    tmp_path: Path, monkeypatch: object
) -> None:
    import os

    from vibewhl.instruments import sfz as sfz_mod

    sfz_mod._clear_sfz_sample_cache()
    wav_path = tmp_path / "tone.wav"
    _write_sine_wav(wav_path, 440.0, dur_sec=0.2, amp=0.5)
    sfz_file = tmp_path / "tone.sfz"
    sfz_file.write_text("<region> sample=tone.wav pitch_keycenter=69 lokey=0 hikey=127\n", encoding="utf-8")

    read_calls = 0
    orig_read = sf.read

    def _counting_read(*args: object, **kwargs: object) -> object:
        nonlocal read_calls
        read_calls += 1
        return orig_read(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sfz_mod.sf, "read", _counting_read)  # type: ignore[attr-defined]

    inst1 = SFZInstrument(sfz_file)
    inst2 = SFZInstrument(sfz_file)

    arr1 = inst1._load_sample(wav_path)
    arr2 = inst2._load_sample(wav_path)
    assert read_calls == 1
    assert arr1 is arr2
    assert not arr1.flags.writeable

    # Modifying file content and bumping mtime invalidates cache entry
    _write_sine_wav(wav_path, 880.0, dur_sec=0.2, amp=0.5)
    st = wav_path.stat()
    os.utime(wav_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    arr3 = inst2._load_sample(wav_path)
    assert read_calls == 2
    assert arr3 is not arr1
    assert not arr3.flags.writeable


def test_sfz_missing_ffmpeg_raises_clear_runtime_error(tmp_path: Path, monkeypatch: object) -> None:
    import pytest

    from vibewhl.instruments import sfz as sfz_mod

    sfz_mod._clear_sfz_sample_cache()
    bad_sample = tmp_path / "unsupported.m4a"
    bad_sample.write_bytes(b"not a valid libsndfile audio container")
    sfz_file = tmp_path / "bad.sfz"
    sfz_file.write_text("<region> sample=unsupported.m4a pitch_keycenter=60 lokey=0 hikey=127\n", encoding="utf-8")

    monkeypatch.setattr(sfz_mod.shutil, "which", lambda _cmd: None)  # type: ignore[attr-defined]
    inst = SFZInstrument(sfz_file)

    with pytest.raises(RuntimeError, match="ffmpeg"):
        inst._load_sample(bad_sample, allow_ffmpeg=True)

    with pytest.raises(sf.LibsndfileError):
        inst._load_sample(bad_sample, allow_ffmpeg=False)

