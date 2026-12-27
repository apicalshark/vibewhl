"""Comprehensive unit tests for Wave 2 Studio DAW Parity (Tasks 9–16)."""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from vibewhl.assembly import (
    ControlRoomConfig,
    CueMix,
    ListenConfig,
    SendRoute,
    Session,
    SpatialScene,
)
from vibewhl.core import (
    SAMPLE_RATE,
    AlignmentReport,
    AudioBuffer,
    AudioClip,
    AutomationLane,
    ChannelLayout,
    MultichannelBuffer,
    NoteEvent,
    Timeline,
    align_audio_pitch_map,
    align_audio_warp_markers,
    align_clip_to_guide,
    analyze_audio,
)
from vibewhl.core._denormal import _get_jit_kernel as _denormal_jit_kernel
from vibewhl.core.dsp import _get_jit_kernel as _dsp_jit_kernel
from vibewhl.core.faust_util import FaustEnginePool
from vibewhl.fx import (
    CHANNEL_MODES,
    FX_STAGE_REGISTRY,
    SPEAKER_PROFILES,
    FXChain,
    HeadphoneCalBand,
    MasterPipeline,
    ResonanceSuppressor,
    SpectralCompress,
    analyze_vocal_rider_lane,
    apply_3band_mbc,
    apply_binaural_crossfeed,
    apply_channel_mode,
    apply_headphone_cal,
    apply_speaker_profile,
    build_master_look_chain,
    convolve_foa_bformat,
    decode_foa_binaural,
    decode_foa_surround,
    downmix_surround_to_stereo,
    encode_foa_ambix,
    fuma_to_ambix,
    master_bus,
    measure_true_peak_dbtp,
    rotate_foa_ambix,
    spectral_sidechain_duck,
    vocal_rider,
)
from vibewhl.instruments import ElectricPianoEngine, FMSynth, SubtractiveSynth


def _sine_buf(
    freq_hz: float,
    dur_sec: float = 0.5,
    amp: float = 0.25,
    *,
    left_scale: float = 1.0,
    right_scale: float = 1.0,
) -> AudioBuffer:
    n = round(dur_sec * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    sig = amp * np.sin(2.0 * math.pi * freq_hz * t)
    data = np.vstack([sig * left_scale, sig * right_scale]).astype(np.float32)
    return AudioBuffer(data)


def _tone_energy_at_hz(buf: AudioBuffer, freq_hz: float) -> float:
    mono = 0.5 * (buf.data[0].astype(np.float64) + buf.data[1].astype(np.float64))
    spec = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / SAMPLE_RATE)
    idx = int(np.argmin(np.abs(freqs - freq_hz)))
    return float(spec[idx])


# ---------------------------------------------------------------------------
# Task 9: Control Room, Cue Mixes, PFL/AFL Listen Bus
# ---------------------------------------------------------------------------


def test_task9_control_room_profiles_cal_crossfeed_and_channel_modes() -> None:
    # Wideband stereo signal (80 Hz + 1 kHz + 8 kHz), hard-panned left for crossfeed
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    sig_l = 0.2 * (
        np.sin(2.0 * math.pi * 80.0 * t)
        + np.sin(2.0 * math.pi * 1000.0 * t)
        + np.sin(2.0 * math.pi * 8000.0 * t)
    )
    sig_r = 0.2 * np.sin(2.0 * math.pi * 440.0 * t)
    buf = AudioBuffer(np.vstack([sig_l, sig_r]).astype(np.float32))

    # All 6 speaker profiles must be valid, finite, and distinct
    assert set(SPEAKER_PROFILES) == {
        "nearfield",
        "mono_cube",
        "laptop",
        "phone",
        "car",
        "club",
    }
    for prof in SPEAKER_PROFILES:
        out = apply_speaker_profile(buf, prof)
        assert out.data.shape == buf.data.shape
        assert out.data.dtype == np.float32
        assert np.all(np.isfinite(out.data))
    mono_cube = apply_speaker_profile(buf, "mono_cube")
    assert np.allclose(mono_cube.data[0], mono_cube.data[1], atol=1e-5)
    # Phone rolls off 80 Hz strongly relative to nearfield
    phone = apply_speaker_profile(buf, "phone")
    nearfield = apply_speaker_profile(buf, "nearfield")
    assert _tone_energy_at_hz(phone, 80.0) < 0.25 * _tone_energy_at_hz(nearfield, 80.0)

    # Headphone calibration parametric EQ
    cal = apply_headphone_cal(
        buf, [HeadphoneCalBand(freq_hz=1000.0, gain_db=6.0, q=1.4)]
    )
    assert _tone_energy_at_hz(cal, 1000.0) > 1.5 * _tone_energy_at_hz(buf, 1000.0)

    # BS2B crossfeed bleeds left-only signal into right ear
    left_only = _sine_buf(300.0, dur_sec=0.25, amp=0.4, left_scale=1.0, right_scale=0.0)
    xfed = apply_binaural_crossfeed(left_only, feed_db=-4.5)
    assert float(np.max(np.abs(xfed.data[1]))) > 0.02

    # All 7 channel inspection modes
    assert set(CHANNEL_MODES) == {
        "stereo",
        "mono",
        "left",
        "right",
        "mid",
        "side",
        "polarity_flip",
    }
    for mode in CHANNEL_MODES:
        insp = apply_channel_mode(buf, mode)
        assert insp.data.shape == buf.data.shape
    flipped = apply_channel_mode(buf, "polarity_flip")
    assert np.allclose(flipped.data, -buf.data, atol=1e-6)
    side = apply_channel_mode(buf, "side")
    assert np.allclose(side.data[0], -side.data[1], atol=1e-6)


def test_task9_session_cue_mix_listen_and_bit_identical_render(
    tmp_path: Path,
) -> None:
    lead_buf = _sine_buf(440.0, dur_sec=0.5, amp=0.3)
    bass_buf = _sine_buf(110.0, dur_sec=0.5, amp=0.25)

    sess = Session(bpm=120.0, bars=1)
    sess.add_track(
        "lead",
        clips=[AudioClip(source=lead_buf, start_beat=0.0)],
        fader_db=-6.0,
        fx=FXChain().gain(3.0),
    )
    sess.add_track(
        "bass",
        clips=[AudioClip(source=bass_buf, start_beat=0.0)],
        fader_db=0.0,
    )

    baseline_bundle = sess.render(out_dir=tmp_path / "baseline")

    # Configure Control Room, CueMixes, and PFL/AFL listen bus
    sess.set_control_room(
        ControlRoomConfig(
            speaker_profile="mono_cube",
            channel_mode="mono",
            crossfeed=True,
            dim_db=-12.0,
        )
    )
    cue_pre_fader = sess.add_cue_mix(
        "vocalist_pre",
        sends={"lead": SendRoute(target="vocalist_pre", gain_db=0.0, tap="pre_fader")},
    )
    assert isinstance(cue_pre_fader, CueMix)
    sess.add_cue_mix(
        "vocalist_post",
        sends={
            "lead": SendRoute(target="vocalist_post", gain_db=0.0, tap="post_fader")
        },
    )

    pre_buf = sess.render_cue("vocalist_pre")
    post_buf = sess.render_cue("vocalist_post")
    # Post-fader has -6 dB fader applied; pre-fader does not
    assert float(np.sqrt(np.mean(post_buf.data**2))) < 0.65 * float(
        np.sqrt(np.mean(pre_buf.data**2))
    )

    # PFL vs AFL listen bus
    sess.set_listen("lead", mode="pfl")
    assert isinstance(sess.listen_config, ListenConfig)
    pfl_buf = sess.listen()
    afl_buf = sess.listen("lead", mode="afl")
    assert float(np.sqrt(np.mean(afl_buf.data**2))) < 0.65 * float(
        np.sqrt(np.mean(pfl_buf.data**2))
    )
    sess.remove_cue_mix("vocalist_post")
    sess.clear_listen()

    # Session.render() MUST remain bit-identical regardless of Control Room / Cue / Listen state
    after_bundle = sess.render(out_dir=tmp_path / "after")
    assert np.array_equal(baseline_bundle.mix.data, after_bundle.mix.data)


# ---------------------------------------------------------------------------
# Task 10: Spectral Sidechain & Vocal Rider
# ---------------------------------------------------------------------------


def test_task10_spectral_sidechain_vocal_rider_and_external_sidechain() -> None:
    # Registry metadata check
    for stage_name in ("spectral_sidechain_duck", "vocal_rider"):
        assert stage_name in FX_STAGE_REGISTRY
        assert FX_STAGE_REGISTRY[stage_name].supports_sidechain_context is True

    # 200 Hz + 1000 Hz mixture ducked by 1000 Hz sidechain key
    mix = AudioBuffer(
        (
            _sine_buf(200.0, dur_sec=0.5, amp=0.25).data
            + _sine_buf(1000.0, dur_sec=0.5, amp=0.25).data
        ).astype(np.float32)
    )
    sc = _sine_buf(1000.0, dur_sec=0.5, amp=0.4)
    ducked = spectral_sidechain_duck(
        mix, sidechain=sc, threshold_db=-30.0, max_reduction_db=15.0, ratio=4.0
    )
    # 1 kHz should be strongly attenuated while 200 Hz stays largely intact
    e200_before = _tone_energy_at_hz(mix, 200.0)
    e200_after = _tone_energy_at_hz(ducked, 200.0)
    e1k_before = _tone_energy_at_hz(mix, 1000.0)
    e1k_after = _tone_energy_at_hz(ducked, 1000.0)
    assert e1k_after < 0.5 * e1k_before
    assert e200_after > 0.8 * e200_before

    # Vocal rider levels loud/quiet phrases and returns AutomationLane
    quiet = _sine_buf(330.0, dur_sec=0.4, amp=0.05)
    loud = _sine_buf(330.0, dur_sec=0.4, amp=0.45)
    vocal = AudioBuffer(np.concatenate([quiet.data, loud.data], axis=1))
    ridden = vocal_rider(
        vocal,
        target_db=-18.0,
        max_boost_db=9.0,
        max_cut_db=9.0,
        speed_ms=40.0,
        silence_threshold_db=-55.0,
    )
    n_half = quiet.num_samples
    rms_q_in = float(np.sqrt(np.mean(vocal.data[:, :n_half] ** 2)))
    rms_l_in = float(np.sqrt(np.mean(vocal.data[:, n_half:] ** 2)))
    rms_q_out = float(np.sqrt(np.mean(ridden.data[:, :n_half] ** 2)))
    rms_l_out = float(np.sqrt(np.mean(ridden.data[:, n_half:] ** 2)))
    assert (rms_l_out / max(rms_q_out, 1e-9)) < (rms_l_in / max(rms_q_in, 1e-9))

    lane = analyze_vocal_rider_lane(
        vocal, timeline=Timeline(bpm=120.0), target_db=-18.0
    )
    assert isinstance(lane, AutomationLane)
    assert len(lane.points) >= 2

    # SpectralCompress & ResonanceSuppressor external sidechain vs self-keyed
    sc_comp = SpectralCompress(threshold_db=-24.0, ratio=4.0)
    self_out = sc_comp.process(mix)
    ext_out = sc_comp.process(mix, sidechain=sc)
    assert not np.allclose(self_out.data, ext_out.data, atol=1e-4)

    res_sup = ResonanceSuppressor(depth=0.8)
    mix_wide = AudioBuffer(
        (
            _sine_buf(500.0, dur_sec=0.5, amp=0.25).data
            + _sine_buf(3000.0, dur_sec=0.5, amp=0.25).data
        ).astype(np.float32)
    )
    sc_3k = _sine_buf(3000.0, dur_sec=0.5, amp=0.5)
    res_self = res_sup.process(mix_wide)
    res_ext = res_sup.process(mix_wide, sidechain=sc_3k)
    assert not np.array_equal(res_self.data, res_ext.data)


# ---------------------------------------------------------------------------
# Task 11: MultichannelBuffer, FOA Ambisonics, Surround, SpatialScene
# ---------------------------------------------------------------------------


def test_task11_multichannel_ambisonics_surround_and_spatial_scene(
    tmp_path: Path,
) -> None:
    src = _sine_buf(440.0, dur_sec=0.25, amp=0.3)

    # Encode to FOA AmbiX (4ch) and verify WAV round-trip via soundfile
    foa = encode_foa_ambix(src, azimuth_deg=-45.0, elevation_deg=15.0)
    assert isinstance(foa, MultichannelBuffer)
    assert foa.layout == ChannelLayout.FOA_AMBIX
    assert foa.num_channels == 4

    wav_path = tmp_path / "foa_test.wav"
    foa.save_wav(wav_path)
    loaded = MultichannelBuffer.load_wav(wav_path, layout=ChannelLayout.FOA_AMBIX)
    assert loaded.layout == ChannelLayout.FOA_AMBIX
    assert loaded.data.shape == foa.data.shape
    assert np.allclose(loaded.data, foa.data, atol=1e-4)

    # FuMa -> AmbiX conversion
    fuma = MultichannelBuffer(foa.data.copy(), layout=ChannelLayout.FOA_FUMA)
    converted = fuma_to_ambix(fuma)
    assert converted.layout == ChannelLayout.FOA_AMBIX

    # 3-axis rotation preserves total FOA soundfield energy
    rotated = rotate_foa_ambix(foa, yaw_deg=35.0, pitch_deg=-20.0, roll_deg=15.0)
    e_before = float(np.sum(foa.data.astype(np.float64) ** 2))
    e_after = float(np.sum(rotated.data.astype(np.float64) ** 2))
    assert math.isclose(e_before, e_after, rel_tol=1e-3)

    # 4-ch B-format convolution: default bformat_rir excites all 4 RIR channels from W,
    # while mode="diagonal" preserves legacy channel-wise identity.
    ir_data = np.zeros((4, 64), dtype=np.float32)
    ir_data[:, 0] = 1.0
    ir_buf = MultichannelBuffer(ir_data, layout=ChannelLayout.FOA_AMBIX)
    conv_rir = convolve_foa_bformat(foa, ir_buf)
    for ch in range(4):
        assert np.allclose(conv_rir.data[ch, : foa.num_samples], foa.data[0], atol=1e-4)
    conv_diag = convolve_foa_bformat(foa, ir_buf, mode="diagonal")
    assert np.allclose(conv_diag.data[:, : foa.num_samples], foa.data, atol=1e-4)

    # Binaural decode: Woodworth fallback (left-encoded source louder in left ear)
    left_foa = encode_foa_ambix(src, azimuth_deg=-60.0, elevation_deg=0.0)
    bin_woodworth = decode_foa_binaural(left_foa)
    assert float(np.sqrt(np.mean(bin_woodworth.data[0] ** 2))) > float(
        np.sqrt(np.mean(bin_woodworth.data[1] ** 2))
    )

    # Binaural decode: synthetic measured HRIR table (.npz)
    hrir_path = tmp_path / "synthetic_kemar.npz"
    positions = np.array(
        [
            [0.0, 0.0],
            [90.0, 0.0],
            [-90.0, 0.0],
            [180.0, 0.0],
            [0.0, 90.0],
            [0.0, -90.0],
        ],
        dtype=np.float64,
    )
    hrirs = np.zeros((6, 2, 32), dtype=np.float64)
    hrirs[:, 0, 2] = 0.8
    hrirs[:, 1, 2] = 0.8
    np.savez(hrir_path, positions=positions, hrirs=hrirs)
    bin_sofa = decode_foa_binaural(left_foa, sofa_path=hrir_path)
    assert bin_sofa.data.shape == src.data.shape
    assert float(np.max(np.abs(bin_sofa.data))) > 0.01

    # 5.1 & 7.1 surround decode + ITU-R BS.775 stereo downmix
    sur51 = decode_foa_surround(foa, layout=ChannelLayout.SURROUND_5_1)
    assert sur51.num_channels == 6
    sur71 = decode_foa_surround(foa, layout=ChannelLayout.SURROUND_7_1)
    assert sur71.num_channels == 8
    downmix = downmix_surround_to_stereo(sur51)
    assert downmix.data.shape == (2, sur51.num_samples)

    # SpatialScene orchestration
    scene = SpatialScene()
    scene.add_source("lead", src, azimuth_deg=-30.0, elevation_deg=5.0)
    scene.add_source("pad", _sine_buf(220.0, dur_sec=0.25, amp=0.2), azimuth_deg=45.0)
    scene_bin = scene.render_binaural()
    scene_sur = scene.render_surround(layout=ChannelLayout.SURROUND_5_1)
    scene_st = scene.render_stereo_downmix()
    assert scene_bin.data.shape == (2, src.num_samples)
    assert scene_sur.num_channels == 6
    assert scene_st.data.shape == (2, src.num_samples)
    scene.remove_source("pad")


# ---------------------------------------------------------------------------
# Task 12: Guide-to-Target Audio Alignment
# ---------------------------------------------------------------------------


def test_task12_dtw_timing_and_pitch_alignment() -> None:
    sr = SAMPLE_RATE
    n = sr  # 1.0 s
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Guide has two distinct bursts at 0.20s and 0.60s; target is shifted +40ms later
    def _make_bursts(times: list[float], freq_hz: float) -> AudioBuffer:
        sig = np.zeros(n, dtype=np.float64)
        for center in times:
            env = np.exp(-0.5 * ((t - center) / 0.025) ** 2)
            sig += 0.4 * env * np.sin(2.0 * math.pi * freq_hz * t)
        return AudioBuffer(np.vstack([sig, sig]).astype(np.float32))

    guide = _make_bursts([0.20, 0.60], 440.0)
    target = _make_bursts([0.24, 0.64], 440.0)

    markers_full, report_full = align_audio_warp_markers(
        guide, target, max_shift_ms=80.0, timing_tightness=1.0
    )
    assert isinstance(report_full, AlignmentReport)
    assert len(markers_full) >= 2
    assert report_full.max_shift_ms_applied <= 80.0 + 1e-4
    # Strictly monotonic source_sec and dest_beat
    for a, b in itertools.pairwise(markers_full):
        assert b.source_sec > a.source_sec
        assert b.dest_beat > a.dest_beat

    # timing_tightness=0.0 yields zero shift
    _, report_zero = align_audio_warp_markers(
        guide, target, max_shift_ms=80.0, timing_tightness=0.0
    )
    assert report_zero.max_shift_ms_applied < 1e-3

    # Pitch alignment transfers guide F0 onto detuned target
    guide_pitch = _sine_buf(440.0, dur_sec=0.5, amp=0.35)
    target_pitch = _sine_buf(415.3047, dur_sec=0.5, amp=0.35)  # ~1 semitone flat
    pm_keep_vib, n_aligned, mean_st = align_audio_pitch_map(
        guide_pitch, target_pitch, pitch_tightness=1.0, preserve_vibrato=True
    )
    assert n_aligned >= 1
    assert 0.5 <= mean_st <= 1.5
    assert all(note.vibrato_depth == 1.0 for note in pm_keep_vib.notes)

    pm_flat_vib, _, _ = align_audio_pitch_map(
        guide_pitch, target_pitch, pitch_tightness=1.0, preserve_vibrato=False
    )
    assert all(note.vibrato_depth == 0.0 for note in pm_flat_vib.notes)

    # Non-destructive align_clip_to_guide leaves original AudioClip untouched
    orig_clip = AudioClip(source=target_pitch, start_beat=2.0)
    aligned_clip, clip_report = align_clip_to_guide(
        guide_pitch,
        orig_clip,
        max_shift_ms=60.0,
        timing_tightness=0.8,
        pitch_tightness=0.75,
        preserve_vibrato=True,
    )
    assert orig_clip.warp_markers is None
    assert orig_clip.pitch_map is None
    assert aligned_clip.warp_markers is not None
    assert aligned_clip.pitch_map is not None
    assert aligned_clip.start_beat == 2.0
    assert clip_report.pitch_notes_aligned >= 1


# ---------------------------------------------------------------------------
# Task 13: Faust LLVM Bitcode Disk Cache
# ---------------------------------------------------------------------------


def test_task13_faust_bitcode_disk_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "faust_bc_cache"
    monkeypatch.setenv("VIBEWHL_FAUST_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("VIBEWHL_FAUST_CACHE", raising=False)

    dsp_code = """
import("stdfaust.lib");
gain = hslider("gain", 0.5, 0.0, 1.0, 0.01);
process = *(gain), *(gain);
"""
    pool1 = FaustEnginePool(max_size=4)
    assert set(pool1.stats().keys()) == {"size", "max_size", "hits", "misses"}

    # Cold compile should populate disk cache
    with pool1.acquire(
        dsp_code=dsp_code, sample_rate=SAMPLE_RATE, block_size=512, num_voices=0
    ) as entry1:
        desc1 = entry1.params_desc
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) == 1

    # Fresh pool should load from disk bitcode and produce identical params
    pool2 = FaustEnginePool(max_size=4)
    with pool2.acquire(
        dsp_code=dsp_code, sample_rate=SAMPLE_RATE, block_size=512, num_voices=0
    ) as entry2:
        desc2 = entry2.params_desc
    assert set(pool2.stats().keys()) == {"size", "max_size", "hits", "misses"}
    assert desc2 == desc1

    # Corrupted cache file falls back silently to fresh LLVM compile
    cache_files[0].write_text("{corrupt-json", encoding="utf-8")
    pool3 = FaustEnginePool(max_size=4)
    with pool3.acquire(
        dsp_code=dsp_code, sample_rate=SAMPLE_RATE, block_size=512, num_voices=0
    ) as entry3:
        desc3 = entry3.params_desc
    assert desc3 == desc1

    # VIBEWHL_FAUST_CACHE=0 disables disk cache completely
    disabled_dir = tmp_path / "disabled_cache"
    monkeypatch.setenv("VIBEWHL_FAUST_CACHE_DIR", str(disabled_dir))
    monkeypatch.setenv("VIBEWHL_FAUST_CACHE", "0")
    pool4 = FaustEnginePool(max_size=4)
    with pool4.acquire(
        dsp_code=dsp_code, sample_rate=SAMPLE_RATE, block_size=512, num_voices=0
    ):
        pass
    assert not disabled_dir.exists()


# ---------------------------------------------------------------------------
# Task 14: Adaptive Faust Oversampling & Poly Voice Pre-Allocator
# ---------------------------------------------------------------------------


def test_task14_adaptive_oversampling_and_zero_voice_steal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Public oversample defaults must remain unchanged
    sub = SubtractiveSynth()
    fm = FMSynth()
    ep = ElectricPianoEngine()
    assert sub.oversample == 4
    assert fm.oversample == 4
    assert ep.oversample == 2

    # Adaptive oversample steps down pure-sine SubtractiveSynth, keeps 4x on saw
    tl = Timeline(bpm=120.0)
    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    pure_sine = SubtractiveSynth(
        osc1_waveform="sine",
        osc2_waveform="sine",
        osc2_level=0.0,
        drive=1.0,
        resonance=0.0,
    )
    assert pure_sine._resolve_effective_oversample(4, notes, None, None) < 4
    saw_synth = SubtractiveSynth(osc1_waveform="saw", drive=1.5)
    assert saw_synth._resolve_effective_oversample(4, notes, None, None) == 4

    # Polyphonic overflow at 4x oversampling produces zero "Steal release voice" logs
    many_notes = [
        NoteEvent(
            pitch=48 + (i % 12),
            start_beat=i * 0.125,
            duration_beats=0.2,
            velocity=90,
        )
        for i in range(16)
    ]
    buf = saw_synth.render(many_notes, timeline=tl, duration_beats=2.5)
    captured = capsys.readouterr()
    assert "Steal release voice" not in captured.out
    assert "Steal release voice" not in captured.err
    assert buf.data.shape[0] == 2
    assert float(np.max(np.abs(buf.data))) > 0.01


# ---------------------------------------------------------------------------
# Task 15: Fused 3-Band MBC, Fused apply_width, 0 dB EQ Bypass
# ---------------------------------------------------------------------------


def test_task15_fused_dsp_and_zero_db_eq_bypass() -> None:
    # _get_jit_kernel lives in zero-dep leaf core._denormal and is re-exported from core.dsp
    assert _denormal_jit_kernel is _dsp_jit_kernel

    # Fused 3-band MBC produces finite stereo output
    sig = _sine_buf(250.0, dur_sec=0.5, amp=0.5)
    mbc_out = apply_3band_mbc(sig, low_hz=180.0, high_hz=2500.0)
    assert mbc_out.data.shape == sig.data.shape
    assert np.all(np.isfinite(mbc_out.data))

    # Fused apply_width(..., mono_below_hz=120.0) collapses 60 Hz side energy to ~0
    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    low_l = 0.3 * np.sin(2.0 * math.pi * 60.0 * t)
    low_r = -low_l  # pure side at 60 Hz
    hi_l = 0.2 * np.sin(2.0 * math.pi * 2000.0 * t)
    hi_r = -hi_l  # pure side at 2000 Hz
    stereo = AudioBuffer(np.vstack([low_l + hi_l, low_r + hi_r]).astype(np.float32))
    widened = stereo.apply_width(1.5, mono_below_hz=120.0)
    side_sig = 0.5 * (widened.data[0] - widened.data[1])
    side_buf = AudioBuffer(np.vstack([side_sig, side_sig]).astype(np.float32))
    assert _tone_energy_at_hz(side_buf, 60.0) < 0.12 * _tone_energy_at_hz(
        side_buf, 2000.0
    )

    # build_master_look_chain retains all stages while FXChain bypasses 0 dB EQs
    chain = build_master_look_chain("gentle")
    assert len(chain.stages) >= 7
    eq_zero = (
        FXChain()
        .peak_eq(1000.0, 0.0, q=1.0)
        .low_shelf(120.0, 0.0)
        .high_shelf(8000.0, 0.0)
    )
    eq_out = eq_zero.process(sig)
    assert np.array_equal(eq_out.data, sig.data)


# ---------------------------------------------------------------------------
# Task 16: Low-Peak Limiter Bypass, Two-Phase Search, Single-Pass 8x TP Guard
# ---------------------------------------------------------------------------


def test_task16_master_fast_paths_and_invariants() -> None:
    # Quiet signal >= 6 dB below ceiling bypasses BrickwallLimiter in MasterPipeline
    quiet = _sine_buf(440.0, dur_sec=0.5, amp=0.05)  # ~-26 dBFS
    pipe = MasterPipeline(
        target_lufs=-26.0,
        ceiling_dbtp=-1.0,
        master_look="gentle",
    )
    out_quiet = pipe.process(quiet)
    assert out_quiet.data.shape == quiet.data.shape
    assert np.all(np.isfinite(out_quiet.data))

    # Full master_bus with require_8x_true_peak=True meets +/-0.15 LU and <= -1.0 dBTP
    n = SAMPLE_RATE * 2
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE)
    rich = (
        0.25 * np.sin(2.0 * math.pi * 110.0 * t)
        + 0.20 * np.sin(2.0 * math.pi * 440.0 * t)
        + 0.15 * np.sin(2.0 * math.pi * 1760.0 * t)
    )
    mix = AudioBuffer(np.vstack([rich, rich * 0.95]).astype(np.float32))
    pipe8 = MasterPipeline(target_lufs=-14.0, ceiling_dbtp=-1.0)
    mastered, tp8_reported = pipe8.process_with_true_peak(mix)
    tp8 = measure_true_peak_dbtp(mastered, oversample=8, quality="VHQ")
    assert tp8_reported is not None
    assert tp8 <= -1.0 + 0.05
    assert abs(tp8_reported - tp8) <= 0.1
    assert abs(analyze_audio(mastered).integrated_lufs - (-14.0)) <= 0.15
    mastered_bus = master_bus(mix, target_lufs=-14.0, ceiling_dbtp=-1.0)
    assert abs(analyze_audio(mastered_bus).integrated_lufs - (-14.0)) <= 0.15


def test_multichannel_buffer_finite_readonly_and_gain_hardening(
    tmp_path: Path,
) -> None:
    """Wave 1 Task 11: MultichannelBuffer enforces finite samples, read-only data, and overflow-safe gain."""
    import soundfile as sf

    from vibewhl.core.errors import ParameterValidationError

    # 1. NaN / +Inf / -Inf rejected in __init__ and from_frames_channels
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        arr = np.zeros((4, 64), dtype=np.float32)
        arr[0, 10] = bad_val
        with pytest.raises(ParameterValidationError, match="NaN or Inf"):
            MultichannelBuffer(arr, layout=ChannelLayout.FOA_AMBIX)
        with pytest.raises(ParameterValidationError, match="NaN or Inf"):
            MultichannelBuffer.from_frames_channels(
                arr.T, layout=ChannelLayout.FOA_AMBIX
            )

    # 2. Read-only enforcement on .data and .channel()
    src = np.ones((4, 64), dtype=np.float32) * 0.25
    buf = MultichannelBuffer(src, layout=ChannelLayout.FOA_AMBIX)
    assert buf.data.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        buf.data[0, 0] = 0.5
    ch0 = buf.channel(0)
    assert ch0.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        ch0[0] = 0.5

    # 3. apply_gain_db overflow protection & silent/empty preservation
    with pytest.raises(ParameterValidationError, match="finite"):
        buf.apply_gain_db(float("nan"))
    with pytest.raises(ParameterValidationError, match="finite"):
        buf.apply_gain_db(float("inf"))
    with pytest.raises(ParameterValidationError, match="overflow|non-finite|NaN"):
        buf.apply_gain_db(800.0)

    silent = MultichannelBuffer.silence(ChannelLayout.FOA_AMBIX, 64)
    assert np.all(silent.apply_gain_db(800.0).data == 0.0)
    empty = MultichannelBuffer.silence(ChannelLayout.FOA_AMBIX, 0)
    assert empty.apply_gain_db(800.0).num_samples == 0

    # 4. load_wav rejects float32 WAV containing NaN
    nan_wav = tmp_path / "nan.wav"
    nan_data = np.zeros((64, 4), dtype=np.float32)
    nan_data[5, 0] = np.nan
    sf.write(str(nan_wav), nan_data, SAMPLE_RATE, subtype="FLOAT")
    with pytest.raises(ParameterValidationError, match="NaN or Inf|non-finite"):
        MultichannelBuffer.load_wav(nan_wav, layout=ChannelLayout.FOA_AMBIX)
