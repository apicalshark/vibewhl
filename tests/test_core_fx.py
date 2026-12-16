from pathlib import Path

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline


def test_audio_buffer_enforces_stereo_float32_48khz() -> None:
    mono_44k = np.sin(2.0 * np.pi * 440.0 * np.arange(44100, dtype=np.float64) / 44100.0)
    buf = AudioBuffer.from_array(mono_44k, sample_rate=44100)

    assert buf.sample_rate == SAMPLE_RATE == 48000
    assert buf.data.dtype == np.float32
    assert buf.data.ndim == 2
    assert buf.data.shape[0] == 2
    assert abs(buf.num_samples - 48000) <= 4
    assert np.allclose(buf.data[0], buf.data[1])


def test_audio_buffer_roundtrips_wav_and_mixes(tmp_path: Path) -> None:
    t = np.arange(4800, dtype=np.float32) / SAMPLE_RATE
    left = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.25 * np.sin(2.0 * np.pi * 880.0 * t)
    buf = AudioBuffer(np.vstack([left, right]))

    out_path = tmp_path / "test.wav"
    buf.save_wav(out_path)
    loaded = AudioBuffer.load_wav(out_path)

    assert loaded.shape == buf.shape
    assert np.allclose(loaded.data, buf.data, atol=1e-4)

    mixed = buf.mix(buf, offset_samples=1000)
    assert mixed.num_samples == buf.num_samples + 1000
    assert np.allclose(mixed.data[:, :1000], buf.data[:, :1000])
    assert np.allclose(mixed.data[:, 1000:4800], buf.data[:, 1000:4800] + buf.data[:, :3800])


def test_timeline_converts_bars_beats_and_samples() -> None:
    tl = Timeline(bpm=120.0, beats_per_bar=4, sample_rate=48000)

    # At 120 BPM, 1 beat = 0.5s = 24000 samples; 1 bar (4 beats) = 2.0s = 96000 samples
    assert tl.beats_to_seconds(1.0) == pytest.approx(0.5)
    assert tl.bars_to_seconds(1.0) == pytest.approx(2.0)
    assert tl.beats_to_samples(1.0) == 24000
    assert tl.bars_to_samples(2.0) == 192000
    assert tl.bar_beat_to_samples(bar=1, beat=0.0) == 96000
    assert tl.bar_beat_to_samples(bar=1, beat=2.0) == 144000

    note = NoteEvent(pitch=60, start_beat=4.0, duration_beats=2.0, velocity=100)
    assert tl.note_start_seconds(note) == pytest.approx(2.0)
    assert tl.note_duration_seconds(note) == pytest.approx(1.0)


def test_fx_chain_filters_and_preserves_contract() -> None:
    from vibewhl.fx.chain import FXChain

    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    low_sine = 0.5 * np.sin(2.0 * np.pi * 60.0 * t)
    buf = AudioBuffer(np.vstack([low_sine, low_sine]))

    chain = (
        FXChain()
        .highpass(300.0)
        .peak_eq(1000.0, gain_db=2.0, q=1.0)
        .compressor(threshold_db=-18.0, ratio=3.0)
        .reverb(room_size=0.3, wet_level=0.1, dry_level=0.9)
    )
    out = chain.process(buf)

    assert out.shape == buf.shape
    assert out.data.dtype == np.float32
    rms_in = float(np.sqrt(np.mean(buf.data**2)))
    rms_out = float(np.sqrt(np.mean(out.data**2)))
    assert rms_out < rms_in * 0.5


def test_fx_chain_faust_de_esser_attenuates_sibilance_not_fundamental() -> None:
    from vibewhl.fx.chain import FXChain

    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    sibilant = 0.6 * np.sin(2.0 * np.pi * 7000.0 * t)
    fundamental = 0.6 * np.sin(2.0 * np.pi * 350.0 * t)

    chain = FXChain().de_esser(freq_hz=7000.0, threshold_db=-24.0, ratio=8.0)

    sib_out = chain.process(AudioBuffer(np.vstack([sibilant, sibilant])))
    fun_out = chain.process(AudioBuffer(np.vstack([fundamental, fundamental])))

    sib_in_rms = float(np.sqrt(np.mean(sibilant**2)))
    sib_out_rms = float(np.sqrt(np.mean(sib_out.data**2)))
    fun_in_rms = float(np.sqrt(np.mean(fundamental**2)))
    fun_out_rms = float(np.sqrt(np.mean(fun_out.data**2)))

    # 7 kHz sibilance should be attenuated substantially (> 6 dB), while 350 Hz stays intact (< 1 dB loss)
    sib_reduction_db = 20.0 * np.log10(sib_out_rms / sib_in_rms)
    fun_reduction_db = 20.0 * np.log10(fun_out_rms / fun_in_rms)
    assert sib_reduction_db < -6.0
    assert fun_reduction_db > -1.0


def test_sidechain_ducking_attenuates_target_during_trigger() -> None:
    from vibewhl.fx.routing import sidechain_duck

    n = SAMPLE_RATE * 2  # 2.0 seconds
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    bass_sig = 0.4 * np.sin(2.0 * np.pi * 100.0 * t)
    bass = AudioBuffer(np.vstack([bass_sig, bass_sig]))

    # Loud trigger burst from 0.5s to 0.8s
    trig_sig = np.zeros(n, dtype=np.float32)
    s0, s1 = int(0.5 * SAMPLE_RATE), int(0.8 * SAMPLE_RATE)
    trig_sig[s0:s1] = 0.9 * np.sin(2.0 * np.pi * 60.0 * t[s0:s1])
    trigger = AudioBuffer(np.vstack([trig_sig, trig_sig]))

    ducked = sidechain_duck(
        target=bass,
        trigger=trigger,
        threshold_db=-24.0,
        ratio=10.0,
        attack_ms=3.0,
        release_ms=80.0,
    )

    assert ducked.shape == bass.shape
    quiet_region = ducked.data[:, int(0.1 * SAMPLE_RATE) : int(0.4 * SAMPLE_RATE)]
    ducked_region = ducked.data[:, int(0.55 * SAMPLE_RATE) : int(0.75 * SAMPLE_RATE)]
    rms_open = float(np.sqrt(np.mean(quiet_region**2)))
    rms_ducked = float(np.sqrt(np.mean(ducked_region**2)))
    duck_db = 20.0 * np.log10(rms_ducked / rms_open)
    assert duck_db < -6.0


def test_master_bus_hits_lufs_and_true_peak_ceiling() -> None:
    import pyloudnorm as pyln

    from vibewhl.fx.master import master_bus, measure_true_peak_dbtp

    # 3.0s dynamic stereo mix with chord + sharp transient pulses
    n = SAMPLE_RATE * 3
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    left = 0.12 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 330.0 * t)
    right = 0.12 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t)

    # Inject percussive transients every 0.5s
    for beat_s in (0.5, 1.0, 1.5, 2.0, 2.5):
        idx = int(beat_s * SAMPLE_RATE)
        env = np.exp(-np.arange(2400, dtype=np.float32) / 300.0)
        pulse = 0.75 * env * np.sin(2.0 * np.pi * 80.0 * np.arange(2400, dtype=np.float32) / SAMPLE_RATE)
        left[idx : idx + 2400] += pulse
        right[idx : idx + 2400] += pulse

    raw = AudioBuffer(np.vstack([left, right]))
    mastered = master_bus(raw, target_lufs=-10.5, ceiling_dbtp=-1.0)

    meter = pyln.Meter(SAMPLE_RATE)
    lufs = float(meter.integrated_loudness(mastered.to_frames_channels()))
    tp_dbtp = measure_true_peak_dbtp(mastered)

    assert abs(lufs - (-10.5)) <= 0.2, f"LUFS={lufs:.2f}"
    assert tp_dbtp <= -1.0, f"True peak={tp_dbtp:.2f} dBTP"


