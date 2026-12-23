from pathlib import Path

import numpy as np
import pytest

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline


def test_audio_buffer_enforces_stereo_float32_48khz() -> None:
    mono_44k = np.sin(
        2.0 * np.pi * 440.0 * np.arange(44100, dtype=np.float64) / 44100.0
    )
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
    assert np.allclose(
        mixed.data[:, 1000:4800], buf.data[:, 1000:4800] + buf.data[:, :3800]
    )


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
    left = 0.12 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(
        2.0 * np.pi * 330.0 * t
    )
    right = 0.12 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(
        2.0 * np.pi * 440.0 * t
    )

    # Inject percussive transients every 0.5s
    for beat_s in (0.5, 1.0, 1.5, 2.0, 2.5):
        idx = int(beat_s * SAMPLE_RATE)
        env = np.exp(-np.arange(2400, dtype=np.float32) / 300.0)
        pulse = (
            0.75
            * env
            * np.sin(
                2.0 * np.pi * 80.0 * np.arange(2400, dtype=np.float32) / SAMPLE_RATE
            )
        )
        left[idx : idx + 2400] += pulse
        right[idx : idx + 2400] += pulse

    raw = AudioBuffer(np.vstack([left, right]))
    mastered = master_bus(raw, target_lufs=-10.5, ceiling_dbtp=-1.0)

    meter = pyln.Meter(SAMPLE_RATE)
    lufs = float(meter.integrated_loudness(mastered.to_frames_channels()))
    tp_dbtp = measure_true_peak_dbtp(mastered)

    assert abs(lufs - (-10.5)) <= 0.2, f"LUFS={lufs:.2f}"
    assert tp_dbtp <= -1.0, f"True peak={tp_dbtp:.2f} dBTP"


def test_master_bus_quiet_clip_clamps_early_with_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    import warnings

    import pyloudnorm as pyln

    import vibewhl.fx.master as master_mod
    from vibewhl.fx.master import master_bus, measure_true_peak_dbtp

    # Quiet ~-68 LUFS stereo signal that cannot reach -10.5 LUFS even at the +54.0 dB gain clamp.
    n = SAMPLE_RATE * 2
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sig_l = (4.5e-4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    sig_r = (4.5e-4 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    quiet = AudioBuffer(np.vstack([sig_l, sig_r]))

    orig_lufs = pyln.Meter.integrated_loudness
    orig_tp = measure_true_peak_dbtp
    lufs_calls = 0
    tp_calls: list[int] = []

    def _counted_lufs(self: pyln.Meter, data: np.ndarray) -> float:
        nonlocal lufs_calls
        lufs_calls += 1
        return float(orig_lufs(self, data))

    def _counted_tp(
        buf: AudioBuffer, oversample: int = 4, quality: str = "VHQ"
    ) -> float:
        tp_calls.append(oversample)
        return orig_tp(buf, oversample=oversample, quality=quality)

    monkeypatch.setattr(pyln.Meter, "integrated_loudness", _counted_lufs)
    monkeypatch.setattr(master_mod, "measure_true_peak_dbtp", _counted_tp)

    # Default behavior logs tolerance miss at DEBUG level without emitting UserWarning.
    with (
        caplog.at_level(logging.DEBUG, logger="vibewhl.fx.master"),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", UserWarning)
        out = master_bus(quiet, target_lufs=-10.5, ceiling_dbtp=-1.0)
    assert caught == []
    assert any(
        "could not reach target -10.5 LUFS" in rec.getMessage()
        for rec in caplog.records
    )

    # 1 initial LUFS check + at most 2 solver evaluations (instead of 16).
    assert lufs_calls <= 3, (
        f"Expected <= 3 LUFS calls (initial + <=2 solver evals), got {lufs_calls}"
    )
    # Only a single 4x VHQ verification; 8x VHQ skipped because peak is well below ceiling.
    assert tp_calls == [4], f"Expected single 4x VHQ check, got {tp_calls}"

    # Opt-in warn_on_tolerance_miss=True emits UserWarning attributed to caller, and matches +54 dB ref.
    monkeypatch.undo()
    with pytest.warns(UserWarning, match="could not reach target -10.5 LUFS") as record:
        ref = master_bus(
            quiet,
            target_lufs=-10.5,
            ceiling_dbtp=-1.0,
            max_iters=1,
            warn_on_tolerance_miss=True,
        )
    assert record[0].filename == __file__
    meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")
    out_lufs = float(meter.integrated_loudness(out.to_frames_channels()))
    ref_lufs = float(meter.integrated_loudness(ref.to_frames_channels()))
    out_tp = measure_true_peak_dbtp(out, oversample=4, quality="VHQ")
    ref_tp = measure_true_peak_dbtp(ref, oversample=4, quality="VHQ")
    assert abs(out_lufs - ref_lufs) <= 0.05
    assert abs(out_tp - ref_tp) <= 0.05
    assert out_tp <= -1.0


@pytest.mark.parametrize("target_lufs", [-14.0, -6.5])
def test_master_bus_normal_hyper_loud_and_hf_synthetic_compliance(
    target_lufs: float,
) -> None:
    import pyloudnorm as pyln

    from vibewhl.fx.master import master_bus, measure_true_peak_dbtp

    n = SAMPLE_RATE * 3
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Dense signal with high-frequency content (12 kHz + 16 kHz) and sharp transients
    left = (
        0.10 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 12000.0 * t)
        + 0.06 * np.sin(2.0 * np.pi * 16000.0 * t)
    ).astype(np.float32)
    right = (
        0.10 * np.sin(2.0 * np.pi * 277.2 * t)
        + 0.08 * np.sin(2.0 * np.pi * 12000.0 * t + 0.6)
        + 0.06 * np.sin(2.0 * np.pi * 16000.0 * t + 1.1)
    ).astype(np.float32)
    for beat_s in (0.5, 1.0, 1.5, 2.0, 2.5):
        idx = int(beat_s * SAMPLE_RATE)
        env = np.exp(-np.arange(1200, dtype=np.float32) / 180.0)
        pulse = (
            0.7
            * env
            * np.sin(
                2.0 * np.pi * 90.0 * np.arange(1200, dtype=np.float32) / SAMPLE_RATE
            )
        )
        left[idx : idx + 1200] += pulse
        right[idx : idx + 1200] += pulse

    raw = AudioBuffer(np.vstack([left, right]))
    tolerance = 0.15
    ceiling = -1.0
    out1 = master_bus(
        raw, target_lufs=target_lufs, ceiling_dbtp=ceiling, tolerance_lufs=tolerance
    )
    out2 = master_bus(
        raw, target_lufs=target_lufs, ceiling_dbtp=ceiling, tolerance_lufs=tolerance
    )

    # Reused Pedalboard chains must be deterministic with zero state leakage.
    assert np.array_equal(out1.data, out2.data)

    meter = pyln.Meter(SAMPLE_RATE, filter_class="DeMan")
    lufs = float(meter.integrated_loudness(out1.to_frames_channels()))
    tp4 = measure_true_peak_dbtp(out1, oversample=4, quality="VHQ")
    assert abs(lufs - target_lufs) <= tolerance, (
        f"target={target_lufs}: got {lufs:.3f} LUFS"
    )
    assert tp4 <= ceiling, f"target={target_lufs}: got {tp4:.3f} dBTP"


def test_multiband_sidechain_duck_preserves_out_of_band() -> None:
    """multiband_sidechain_duck ducks only the targeted frequency band on trigger hits."""
    from vibewhl import AudioBuffer
    from vibewhl.fx.routing import multiband_sidechain_duck

    sr = 48000
    n = sr  # 1.0 s
    t = np.arange(n, dtype=np.float32) / sr
    # Target: 80 Hz sub + 4000 Hz high tone
    target_sig = 0.4 * np.sin(2.0 * np.pi * 80.0 * t) + 0.4 * np.sin(
        2.0 * np.pi * 4000.0 * t
    )
    target = AudioBuffer(np.stack([target_sig, target_sig], axis=0))

    # Trigger: loud pulse in [0.25s, 0.35s]
    trig = np.zeros(n, dtype=np.float32)
    trig[int(0.25 * sr) : int(0.35 * sr)] = 0.8 * np.sin(
        2.0 * np.pi * 60.0 * t[: int(0.10 * sr)]
    )
    trigger = AudioBuffer(np.stack([trig, trig], axis=0))

    ducked = multiband_sidechain_duck(
        target,
        trigger,
        threshold_db=-20.0,
        ratio=8.0,
        max_depth_db=12.0,
        attack_ms=2.0,
        release_ms=40.0,
        low_hz=None,
        high_hz=250.0,
    )
    assert ducked.data.shape == target.data.shape

    def _band_rms(x: np.ndarray, f0: float, f1: float) -> float:
        spec = np.fft.rfft(x.astype(np.float64))
        freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
        m = (freqs >= f0) & (freqs <= f1)
        return float(np.sqrt(np.mean(np.abs(spec[m]) ** 2)))

    s0, s1 = int(0.27 * sr), int(0.34 * sr)
    sub_before = _band_rms(target.data[0, s0:s1], 50.0, 120.0)
    sub_after = _band_rms(ducked.data[0, s0:s1], 50.0, 120.0)
    hi_before = _band_rms(target.data[0, s0:s1], 3500.0, 4500.0)
    hi_after = _band_rms(ducked.data[0, s0:s1], 3500.0, 4500.0)

    # Low band must be noticeably ducked while 4 kHz band stays intact
    assert sub_after < sub_before * 0.6
    assert abs(hi_after - hi_before) / hi_before < 0.05


@pytest.mark.parametrize("num_samples", [0, 1, 2])
def test_short_stereo_buffers_safe_across_pedalboard_call_sites(
    num_samples: int,
) -> None:
    """(2, 0), (2, 1), and square (2, 2) stereo buffers must not crash Pedalboard call sites."""
    from vibewhl.fx.chain import FXChain
    from vibewhl.fx.master import master_bus
    from vibewhl.fx.routing import parallel_saturate

    data = np.full((2, num_samples), 0.25, dtype=np.float32)
    buf = AudioBuffer(data)

    # 1. Batched Pedalboard plugins via FXChain._flush_pb
    out_batch = FXChain().highpass(100.0).reverb(room_size=0.5).process(buf)
    # 2. Single-stage FXStage.process_wet (partial mix avoids batching)
    out_wet = FXChain().distortion(drive_db=12.0, mix=0.5).process(buf)
    # 3. Modulated Pedalboard stage on short buffer
    curve = np.linspace(0.2, 0.8, max(1, num_samples), dtype=np.float32)
    out_mod = (
        FXChain()
        .reverb(room_size=0.5)
        .modulate_param(0, "room_size", curve, mode="replace")
        .process(buf)
    )
    # 4. parallel_saturate
    out_sat = parallel_saturate(buf, drive_db=14.0, mix=0.3)
    # 5. master_bus (standard, with MasterLook, and hyper-loud > -8 LUFS)
    out_mb = master_bus(buf, target_lufs=-14.0)
    out_mb_look = master_bus(buf, target_lufs=-14.0, look="warm_tape")
    out_mb_hyper = master_bus(buf, target_lufs=-6.0)

    for label, out in (
        ("fx_batch", out_batch),
        ("fx_wet", out_wet),
        ("fx_mod", out_mod),
        ("parallel_saturate", out_sat),
        ("master_bus", out_mb),
        ("master_bus_look", out_mb_look),
        ("master_bus_hyper", out_mb_hyper),
    ):
        assert out.shape == (2, num_samples), f"{label} changed shape to {out.shape}"
        assert out.data.dtype == np.float32, f"{label} dtype {out.data.dtype}"
        assert np.all(np.isfinite(out.data)), f"{label} produced non-finite samples"


def test_ping_pong_delay_true_wet_mix_progressive_darkening_and_edge_cutoffs() -> None:
    """ping_pong_delay has zero dry bleed at mix=1.0 and darkens progressively per repeat."""
    from vibewhl.fx.reverb import ping_pong_delay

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

    delay_sec = 0.25  # 12000 samples
    d_samps = round(delay_sec * SAMPLE_RATE)
    wet = ping_pong_delay(
        src,
        delay_seconds=delay_sec,
        feedback=0.65,
        mix=1.0,
        hp_hz=250.0,
        lp_hz=3500.0,
    )
    assert wet.shape == src.shape
    assert wet.data.dtype == np.float32
    # Zero dry bleed at mix=1.0 before the first tap arrives
    assert float(np.max(np.abs(wet.data[:, :burst_len]))) < 1e-6

    def _hf_lf_ratio(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x.astype(np.float64)))
        freqs = np.fft.rfftfreq(len(x), 1.0 / SAMPLE_RATE)
        lf = (
            float(np.sqrt(np.mean(spec[(freqs >= 700.0) & (freqs <= 1300.0)] ** 2)))
            + 1e-15
        )
        hf = float(np.sqrt(np.mean(spec[(freqs >= 7000.0) & (freqs <= 9000.0)] ** 2)))
        return hf / lf

    # Tap 1 on Left, Tap 2 on Right, Tap 3 on Left — each repeat must be darker than the last
    tap1 = wet.data[0, d_samps : d_samps + burst_len]
    tap2 = wet.data[1, 2 * d_samps : 2 * d_samps + burst_len]
    tap3 = wet.data[0, 3 * d_samps : 3 * d_samps + burst_len]
    r1, r2, r3 = _hf_lf_ratio(tap1), _hf_lf_ratio(tap2), _hf_lf_ratio(tap3)
    assert r2 < r1 * 0.5, (
        f"Expected progressive HF darkening from tap 1 to 2: r1={r1:.4f}, r2={r2:.4f}"
    )
    assert r3 < r2 * 0.5, (
        f"Expected progressive HF darkening from tap 2 to 3: r2={r2:.4f}, r3={r3:.4f}"
    )

    # Edge-case cutoffs (hp_hz >= lp_hz, near-Nyquist, very low lp_hz) must not crash or emit NaNs
    for hp_hz, lp_hz in (
        (6000.0, 4000.0),
        (5000.0, 5000.0),
        (23000.0, 23999.0),
        (300.0, 10.0),
    ):
        edge = ping_pong_delay(
            src, delay_seconds=0.1, feedback=0.4, mix=0.5, hp_hz=hp_hz, lp_hz=lp_hz
        )
        assert edge.shape == src.shape
        assert np.all(np.isfinite(edge.data))


def test_multiband_sidechain_duck_no_fft_wraparound_or_false_initial_ducking() -> None:
    """Zero-padded FFT splits prevent sample-0 wrap-around and false initial ducking."""
    from vibewhl.fx.routing import multiband_sidechain_duck

    n = SAMPLE_RATE
    tail_len = 4800  # 100 ms at end of buffer
    t_tail = np.arange(tail_len, dtype=np.float32) / SAMPLE_RATE

    # 1. Target silent at start, loud at the very end; trigger loud only at the very end
    t_silent_start = np.zeros(n, dtype=np.float32)
    t_silent_start[-tail_len:] = 0.8 * np.sin(2.0 * np.pi * 120.0 * t_tail)
    trig_end = np.zeros(n, dtype=np.float32)
    trig_end[-tail_len:] = 0.9 * np.sin(2.0 * np.pi * 80.0 * t_tail)

    out_wrap = multiband_sidechain_duck(
        AudioBuffer(np.vstack([t_silent_start, t_silent_start])),
        AudioBuffer(np.vstack([trig_end, trig_end])),
        threshold_db=-24.0,
        ratio=8.0,
        max_depth_db=12.0,
        low_hz=None,
        high_hz=250.0,
        key_lp_hz=180.0,
    )
    start_peak = float(np.max(np.abs(out_wrap.data[:, :2400])))
    start_dbfs = 20.0 * np.log10(max(start_peak, 1e-12))
    assert start_dbfs < -100.0, (
        f"Unexpected FFT wrap-around at start: {start_dbfs:.2f} dBFS"
    )

    # 2. Steady target with trigger burst only at the very end must not duck at sample 0
    t_all = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    steady = 0.4 * np.sin(2.0 * np.pi * 120.0 * t_all)
    steady_buf = AudioBuffer(np.vstack([steady, steady]))
    out_steady = multiband_sidechain_duck(
        steady_buf,
        AudioBuffer(np.vstack([trig_end, trig_end])),
        threshold_db=-24.0,
        ratio=8.0,
        max_depth_db=12.0,
        low_hz=None,
        high_hz=250.0,
        key_lp_hz=180.0,
    )
    rms_in_start = float(np.sqrt(np.mean(steady_buf.data[:, :4800] ** 2)))
    rms_out_start = float(np.sqrt(np.mean(out_steady.data[:, :4800] ** 2)))
    initial_delta_db = 20.0 * np.log10(rms_out_start / rms_in_start)
    assert abs(initial_delta_db) < 0.1, (
        f"False initial ducking detected: {initial_delta_db:+.2f} dB"
    )

    # 3. Short buffers (n < 64) and full-band mode (low_hz=None, high_hz=None) work cleanly
    short_t = AudioBuffer(np.full((2, 32), 0.25, dtype=np.float32))
    short_k = AudioBuffer(np.full((2, 32), 0.5, dtype=np.float32))
    res_mb = multiband_sidechain_duck(
        short_t, short_k, low_hz=100.0, high_hz=2000.0, key_lp_hz=250.0
    )
    res_fb = multiband_sidechain_duck(short_t, short_k, low_hz=None, high_hz=None)
    assert res_mb.shape == (2, 32) and np.all(np.isfinite(res_mb.data))
    assert res_fb.shape == (2, 32) and np.all(np.isfinite(res_fb.data))


def test_fx_chain_faust_de_esser_flat_passband_and_no_crossover_phase_notch() -> None:
    """LR4 crossover in de_esser sums flat at 0 dB GR and avoids phase notches under GR."""
    from vibewhl.fx.chain import FXChain

    # 1. Flat magnitude response at 0 dB gain reduction across 2000..10000 Hz crossovers
    imp = np.zeros((2, SAMPLE_RATE), dtype=np.float32)
    imp[:, 128] = 1.0
    imp_buf = AudioBuffer(imp)

    for split_hz in (2000.0, 4500.0, 10000.0):
        # _run_faust_de_esser sets split_hz = clip(freq_hz * 0.65, 2000, 10000)
        freq_hz = split_hz / 0.65
        out = (
            FXChain()
            .de_esser(freq_hz=freq_hz, threshold_db=0.0, ratio=1.0)
            .process(imp_buf)
        )
        spec = np.abs(np.fft.rfft(out.data[0].astype(np.float64)))
        freqs = np.fft.rfftfreq(out.num_samples, 1.0 / SAMPLE_RATE)
        band = (freqs >= 100.0) & (freqs <= 18000.0)
        mag_db = 20.0 * np.log10(np.maximum(spec[band], 1e-12))
        assert float(np.max(np.abs(mag_db))) < 0.1, (
            f"Non-flat de-esser passband at split={split_hz} Hz: "
            f"[{float(mag_db.min()):+.3f}, {float(mag_db.max()):+.3f}] dB"
        )

    # 2. Under heavy gain reduction, crossover frequency must not suffer a deep phase notch
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    chain = FXChain().de_esser(freq_hz=7000.0, threshold_db=-24.0, ratio=8.0)
    split_hz = 7000.0 * 0.65  # 4550 Hz
    sl = slice(SAMPLE_RATE // 4, SAMPLE_RATE)

    def _gain_db(freq: float) -> float:
        sig = 0.6 * np.sin(2.0 * np.pi * freq * t)
        out = chain.process(AudioBuffer(np.vstack([sig, sig])))
        rms_in = float(np.sqrt(np.mean(sig[sl] ** 2)))
        rms_out = float(np.sqrt(np.mean(out.data[0, sl] ** 2)))
        return 20.0 * np.log10(rms_out / rms_in)

    g_low = _gain_db(350.0)
    g_split = _gain_db(split_hz)
    g_high = _gain_db(7000.0)
    assert abs(g_low) < 0.2
    assert g_high < -6.0
    # Phase-aligned LR4 crossover stays monotonically between low and high band gains
    assert g_high < g_split < g_low + 0.1, (
        f"Unexpected crossover response: low={g_low:+.2f} dB, split={g_split:+.2f} dB, high={g_high:+.2f} dB"
    )
