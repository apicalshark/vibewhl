"""Tests for modular mastering chains, mastering bypass, post-master modulation, and TPDF dither."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf

from vibewhl import (
    SAMPLE_RATE,
    AudioBuffer,
    AutomationLane,
    FXChain,
    Session,
    master_bus,
    measure_true_peak_dbtp,
)
from vibewhl.core.dither import apply_dither
from vibewhl.fx.master import MASTER_LOOKS, build_master_chain, build_master_look_chain


def _musical_mix(duration_sec: float = 2.0, amp: float = 0.18) -> AudioBuffer:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    left = (
        amp * np.sin(2.0 * np.pi * 80.0 * t)
        + (amp * 0.65) * np.sin(2.0 * np.pi * 261.63 * t)
        + (amp * 0.45) * np.sin(2.0 * np.pi * 1100.0 * t)
        + (amp * 0.30) * np.sin(2.0 * np.pi * 5200.0 * t)
    ).astype(np.float32)
    right = (
        amp * np.sin(2.0 * np.pi * 80.0 * t)
        + (amp * 0.65) * np.sin(2.0 * np.pi * 329.63 * t)
        + (amp * 0.45) * np.sin(2.0 * np.pi * 1350.0 * t)
        + (amp * 0.30) * np.sin(2.0 * np.pi * 5600.0 * t)
    ).astype(np.float32)
    return AudioBuffer(np.vstack([left, right]))


def test_build_master_look_chain_inspect_modify_disable_reorder_and_determinism(
    tmp_path: Path,
) -> None:
    chain = build_master_look_chain("warm_tape")
    via_method = MASTER_LOOKS["warm_tape"].to_fx_chain()

    expected_names = [
        "eq_highpass",
        "eq_low_shelf",
        "eq_mud_peak",
        "eq_mid_peak",
        "eq_deharsh_peak",
        "eq_presence_peak",
        "eq_air_shelf",
        "multiband_comp",
        "tape_warmth",
        "stereo_width",
    ]
    assert [s.name for s in chain.stages] == expected_names
    assert [s.name for s in via_method.stages] == expected_names

    # Inspect and edit parameters
    assert chain.get_stage("eq_low_shelf").get_param("gain_db") == pytest.approx(2.4)
    assert chain.get_stage("multiband_comp").get_param("ratio_hi") == pytest.approx(3.0)
    assert chain.get_stage("tape_warmth").get_param("warmth") == pytest.approx(0.45)
    assert chain.get_stage("stereo_width").get_param("width") == pytest.approx(1.04)

    src = _musical_mix(duration_sec=2.0, amp=0.22)
    out_default_1 = chain.process(src)
    out_default_2 = chain.process(src)
    assert np.array_equal(out_default_1.data, out_default_2.data)

    # Disable multiband_comp and modify tape_warmth -> output must change deterministically
    chain_edited = build_master_look_chain("warm_tape")
    chain_edited.set_enabled("multiband_comp", False)
    chain_edited.set_stage_param("tape_warmth", "warmth", 0.0)
    chain_edited.set_stage_param("eq_low_shelf", "gain_db", -2.0)
    out_edited = chain_edited.process(src)
    assert not np.allclose(out_default_1.data, out_edited.data)

    # Reorder stages: move stereo_width before tape_warmth
    sw_stage = chain_edited.stages.pop()
    chain_edited.stages.insert(-1, sw_stage)
    assert chain_edited.stages[-2].name == "stereo_width"

    # Pass customized chain into master_bus and Session.render (both master_chain and master_look)
    mastered_a = master_bus(
        src, target_lufs=-11.0, ceiling_dbtp=-1.0, master_chain=chain_edited
    )
    mastered_b = master_bus(
        src, target_lufs=-11.0, ceiling_dbtp=-1.0, look=chain_edited
    )
    assert np.array_equal(mastered_a.data, mastered_b.data)
    lufs = float(
        pyln.Meter(SAMPLE_RATE).integrated_loudness(mastered_a.to_frames_channels())
    )
    assert abs(lufs - (-11.0)) <= 0.25
    assert measure_true_peak_dbtp(mastered_a) <= -1.0

    sess = Session(bpm=120.0, bars=1.0, title="custom_look_chain")
    sess.add_track("mix", src.pad_or_trim(sess.total_samples))
    b1 = sess.render(
        tmp_path / "r1", target_lufs=-11.0, ceiling_dbtp=-1.0, master_chain=chain_edited
    )
    b2 = sess.render(
        tmp_path / "r2", target_lufs=-11.0, ceiling_dbtp=-1.0, master_look=chain_edited
    )
    assert np.array_equal(b1.mix.data, b2.mix.data)
    assert measure_true_peak_dbtp(b1.mix) <= -1.0


def test_build_master_chain_glue_and_hyper_loud_stages_optional_and_inspectable() -> (
    None
):
    std_chain = build_master_chain("balanced", target_lufs=-10.5, ceiling_dbtp=-1.0)
    std_names = [s.name for s in std_chain.stages]
    assert "glue_compressor" in std_names
    assert "ultrasonic_lowpass" not in std_names
    assert "soft_clipper" not in std_names

    no_glue = build_master_chain("balanced", target_lufs=-10.5, include_glue=False)
    assert "glue_compressor" not in [s.name for s in no_glue.stages]

    hyper_chain = build_master_chain("loud", target_lufs=-6.0, ceiling_dbtp=-1.0)
    hyper_names = [s.name for s in hyper_chain.stages]
    assert "ultrasonic_lowpass" in hyper_names
    assert "glue_compressor" in hyper_names
    assert "soft_clipper" in hyper_names
    assert hyper_names[-1] == "soft_clipper"

    src = _musical_mix(duration_sec=2.0, amp=0.25)
    out_with_clipper = master_bus(
        src, target_lufs=-6.5, ceiling_dbtp=-1.0, master_chain=hyper_chain
    )
    hyper_no_clip = build_master_chain("loud", target_lufs=-6.0, ceiling_dbtp=-1.0)
    hyper_no_clip.set_enabled("soft_clipper", False)
    hyper_no_clip.set_enabled("ultrasonic_lowpass", False)
    out_no_clipper = master_bus(
        src, target_lufs=-6.5, ceiling_dbtp=-1.0, master_chain=hyper_no_clip
    )

    assert not np.allclose(out_with_clipper.data, out_no_clipper.data)
    assert measure_true_peak_dbtp(out_with_clipper) <= -1.0
    assert measure_true_peak_dbtp(out_no_clipper) <= -1.0

    # Quiet dynamic mix: trailing glue_compressor must run after makeup gain inside the
    # LUFS solver so threshold-dependent bus compression engages and hits target LUFS.
    quiet_dynamic = src.apply_gain_db(-18.0)
    out_glue_full = master_bus(
        quiet_dynamic, target_lufs=-10.5, ceiling_dbtp=-1.0, master_chain=std_chain
    )
    out_glue_off = master_bus(
        quiet_dynamic, target_lufs=-10.5, ceiling_dbtp=-1.0, master_chain=no_glue
    )
    std_half_glue = build_master_chain("balanced", target_lufs=-10.5, ceiling_dbtp=-1.0)
    std_half_glue.set_mix("glue_compressor", 0.5)
    out_glue_half = master_bus(
        quiet_dynamic, target_lufs=-10.5, ceiling_dbtp=-1.0, master_chain=std_half_glue
    )
    lufs_full = float(
        pyln.Meter(SAMPLE_RATE).integrated_loudness(out_glue_full.to_frames_channels())
    )
    assert abs(lufs_full - (-10.5)) <= 0.2
    assert measure_true_peak_dbtp(out_glue_full) <= -1.0
    assert measure_true_peak_dbtp(out_glue_half) <= -1.0
    assert not np.allclose(out_glue_full.data, out_glue_off.data)
    assert not np.allclose(out_glue_full.data, out_glue_half.data)

    with pytest.raises(ValueError, match="either 'look' or 'master_chain'"):
        master_bus(src, look="balanced", master_chain=std_chain)


def test_session_render_bypass_mastering_skips_master_bus_and_preserves_artifacts(
    tmp_path: Path,
) -> None:
    sess = Session(bpm=120.0, bars=1.0, title="raw_export")
    n = sess.total_samples
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Deliberately quiet mix (~-29 LUFS) so mastering would apply huge gain if NOT bypassed.
    quiet = AudioBuffer(np.vstack([0.04 * np.sin(2.0 * np.pi * 220.0 * t)] * 2))
    sess.add_bus("music", fader_db=0.0)
    sess.add_track("tone", quiet, bus="music")
    sess.master_fx = FXChain().gain(-3.0)

    out_dir = tmp_path / "raw_out"
    bundle = sess.render(
        out_dir,
        target_lufs=-9.0,
        ceiling_dbtp=-1.0,
        bypass_mastering=True,
        save_bus_stems=True,
        write_report=True,
    )

    expected = quiet.apply_gain_db(-3.0)
    assert np.allclose(bundle.mix.data, expected.data, atol=1e-5)
    assert bundle.mix_path.exists()
    assert (out_dir / "stems" / "tone.wav").exists()
    assert (out_dir / "bus_stems" / "music.wav").exists()
    assert bundle.report is not None
    assert bundle.report_path is not None and bundle.report_path.exists()
    assert not [p for p in out_dir.iterdir() if p.name.startswith(".mix-")]


def test_session_render_master_strip_and_post_master_fx_modulation_enforces_ceiling(
    tmp_path: Path,
) -> None:
    sess = Session(bpm=120.0, bars=2.0, title="post_master_mod")
    n = sess.total_samples
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    # Distinct L/R frequencies so width modulation changes side energy;
    # low (300 Hz) + high (5000 Hz) so post-master lowpass sweep is clearly measurable.
    left = (
        0.22 * np.sin(2.0 * np.pi * 300.0 * t) + 0.18 * np.sin(2.0 * np.pi * 5000.0 * t)
    ).astype(np.float32)
    right = (
        0.22 * np.sin(2.0 * np.pi * 360.0 * t) + 0.18 * np.sin(2.0 * np.pi * 5500.0 * t)
    ).astype(np.float32)
    sess.add_track("synth", AudioBuffer(np.vstack([left, right])))
    sess.post_master_fx = FXChain().lowpass(8000.0)

    # 1. Master gain ramp (-8 dB -> +5 dB; +5 dB pushes above ceiling to test ceiling enforcement)
    sess.add_modulation(
        "master.gain_db",
        AutomationLane.from_pairs([(0.0, -8.0), (8.0, 5.0)]),
        mode="replace",
    )
    # 2. Master stereo width ramp (0.0 mono -> 1.8 wide)
    sess.add_modulation(
        "master.width",
        AutomationLane.from_pairs([(0.0, 0.0), (8.0, 1.8)]),
        mode="replace",
    )
    # 3. Post-master lowpass cutoff sweep (600 Hz -> 12000 Hz)
    sess.add_modulation(
        "post_master.fx:0.cutoff_hz",
        AutomationLane.from_pairs([(0.0, 600.0), (8.0, 12000.0)]),
        mode="replace",
    )

    bundle = sess.render(tmp_path / "mod_out", target_lufs=-11.0, ceiling_dbtp=-1.0)
    assert measure_true_peak_dbtp(bundle.mix) <= -1.0

    q1 = bundle.mix.data[:, int(0.05 * n) : int(0.25 * n)]
    q4 = bundle.mix.data[:, int(0.75 * n) : int(0.95 * n)]

    # Gain ramp: last quarter is clearly louder than first quarter
    rms_q1 = float(np.sqrt(np.mean(q1**2)))
    rms_q4 = float(np.sqrt(np.mean(q4**2)))
    assert rms_q4 > rms_q1 * 1.8

    # Width ramp: side/mid ratio grows dramatically from near-mono to wide
    side_q1 = float(np.sqrt(np.mean((0.5 * (q1[0] - q1[1])) ** 2)))
    mid_q1 = float(np.sqrt(np.mean((0.5 * (q1[0] + q1[1])) ** 2))) + 1e-12
    side_q4 = float(np.sqrt(np.mean((0.5 * (q4[0] - q4[1])) ** 2)))
    mid_q4 = float(np.sqrt(np.mean((0.5 * (q4[0] + q4[1])) ** 2))) + 1e-12
    assert (side_q4 / mid_q4) > (side_q1 / mid_q1) * 3.0

    # Post-master lowpass sweep: 4-7 kHz energy ratio grows dramatically from q1 to q4
    def _hf_ratio(seg: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(seg[0].astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(seg.shape[1], 1.0 / SAMPLE_RATE)
        hf = float(np.sum(spec[(freqs >= 4000.0) & (freqs <= 7000.0)]))
        tot = float(np.sum(spec)) + 1e-18
        return hf / tot

    assert _hf_ratio(q4) > _hf_ratio(q1) * 5.0


def test_save_wav_tpdf_and_noise_shaped_dither_pcm16_removes_harmonic_distortion(
    tmp_path: Path,
) -> None:
    # Low-level -78 dBFS 1 kHz sine wave (~4 LSB in 16-bit PCM)
    n = SAMPLE_RATE  # 1.0 s -> 1 Hz FFT bin resolution
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    amp = 10.0 ** (-78.0 / 20.0)
    sine = (amp * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.vstack([sine, sine]))

    p_none = buf.save_wav(tmp_path / "none.wav", subtype="PCM_16", dither="none")
    p_tpdf = buf.save_wav(
        tmp_path / "tpdf.wav", subtype="PCM_16", dither="tpdf", dither_seed=7
    )
    p_shaped = buf.save_wav(
        tmp_path / "shaped.wav", subtype="PCM_16", dither="noise_shaped", dither_seed=7
    )

    none_arr, _ = sf.read(str(p_none), dtype="float64")
    tpdf_arr, _ = sf.read(str(p_tpdf), dtype="float64")
    shaped_arr, _ = sf.read(str(p_shaped), dtype="float64")

    win = np.hanning(n)

    def _spectrum_db(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        spec = np.abs(np.fft.rfft(x * win)) / (np.sum(win) * 0.5)
        freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
        return freqs, 20.0 * np.log10(np.maximum(spec, 1e-15))

    freqs, db_none = _spectrum_db(none_arr[:, 0])
    _, db_tpdf = _spectrum_db(tpdf_arr[:, 0])

    # Measure peak odd-harmonic distortion spurs at 3 kHz, 5 kHz, 7 kHz, 9 kHz
    def _max_harmonic_db(db_spec: np.ndarray) -> float:
        peaks = []
        for h_hz in (3000.0, 5000.0, 7000.0, 9000.0):
            mask = np.abs(freqs - h_hz) <= 15.0
            peaks.append(float(np.max(db_spec[mask])))
        return max(peaks)

    harm_none = _max_harmonic_db(db_none)
    harm_tpdf = _max_harmonic_db(db_tpdf)
    # TPDF dither must strongly suppress harmonic distortion spurs compared to truncation
    assert harm_tpdf < harm_none - 12.0, (
        f"Expected TPDF to suppress quantization harmonics: none={harm_none:.1f} dB, "
        f"tpdf={harm_tpdf:.1f} dB"
    )

    # Noise shaping must lower in-band (0.5-4 kHz excluding 1 kHz tone) noise vs flat TPDF
    # and shift noise energy above 15 kHz.
    def _band_power(
        x: np.ndarray, f_lo: float, f_hi: float, exclude_1k: bool = False
    ) -> float:
        spec = np.abs(np.fft.rfft(x * win)) ** 2
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if exclude_1k:
            mask &= np.abs(freqs - 1000.0) > 50.0
        return float(np.sum(spec[mask]))

    inband_tpdf = _band_power(tpdf_arr[:, 0], 500.0, 4000.0, exclude_1k=True)
    inband_shaped = _band_power(shaped_arr[:, 0], 500.0, 4000.0, exclude_1k=True)
    hf_tpdf = _band_power(tpdf_arr[:, 0], 15000.0, 23500.0)
    hf_shaped = _band_power(shaped_arr[:, 0], 15000.0, 23500.0)

    assert inband_shaped < inband_tpdf * 0.25
    assert hf_shaped > hf_tpdf * 2.0


def test_dither_pcm24_determinism_float_skip_and_session_export(tmp_path: Path) -> None:
    src = _musical_mix(duration_sec=0.5, amp=0.2)

    # Determinism for PCM_24
    p1 = src.save_wav(
        tmp_path / "d1.wav", subtype="PCM_24", dither="tpdf", dither_seed=99
    )
    p2 = src.save_wav(
        tmp_path / "d2.wav", subtype="PCM_24", dither="tpdf", dither_seed=99
    )
    p3 = src.save_wav(
        tmp_path / "d3.wav", subtype="PCM_24", dither="tpdf", dither_seed=100
    )
    assert p1.read_bytes() == p2.read_bytes()
    assert p1.read_bytes() != p3.read_bytes()

    # Floating-point subtypes automatically skip dither (compare decoded audio,
    # since libsndfile embeds a 1-second wall-clock timestamp in FLOAT/DOUBLE PEAK chunks).
    for fp_sub in ("FLOAT", "DOUBLE"):
        pf_none = src.save_wav(
            tmp_path / f"{fp_sub}_none.wav", subtype=fp_sub, dither="none"
        )
        pf_tpdf = src.save_wav(
            tmp_path / f"{fp_sub}_tpdf.wav",
            subtype=fp_sub,
            dither="tpdf",
            dither_seed=42,
        )
        arr_none, sr_none = sf.read(str(pf_none), dtype="float64")
        arr_tpdf, sr_tpdf = sf.read(str(pf_tpdf), dtype="float64")
        assert sr_none == sr_tpdf
        assert np.array_equal(arr_none, arr_tpdf)

    # Invalid dither mode fails fast
    with pytest.raises(ValueError, match="Unknown dither mode"):
        apply_dither(src.data, bit_depth=16, mode="invalid")  # type: ignore[arg-type]

    # Session.render WAV subtype + dither export arguments
    sess = Session(bpm=120.0, bars=0.5, title="dither_export")
    sess.add_track("mix", src.pad_or_trim(sess.total_samples))
    bad_dir = tmp_path / "bad_dither"
    with pytest.raises(ValueError, match="Unknown dither mode"):
        sess.render(bad_dir, dither="bogus")  # type: ignore[arg-type]
    assert not bad_dir.exists()

    b_a = sess.render(
        tmp_path / "s1",
        wav_subtype="PCM_16",
        dither="tpdf",
        dither_seed=42,
    )
    b_b = sess.render(
        tmp_path / "s2",
        wav_subtype="PCM_16",
        dither="tpdf",
        dither_seed=42,
    )
    assert sf.info(str(b_a.mix_path)).subtype == "PCM_16"
    assert b_a.mix_path.read_bytes() == b_b.mix_path.read_bytes()
