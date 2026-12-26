"""Regression and parity tests for the 12 bundled DSP/render performance optimizations."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.signal import lfilter, sosfilt

from vibewhl.core.buffer import SAMPLE_RATE, AudioBuffer
from vibewhl.core.timeline import NoteEvent, Timeline

# ---------------------------------------------------------------------------
# Item 1: Catalog caching & class-level Aquanode specs
# ---------------------------------------------------------------------------


def test_catalog_caching_mutation_isolation_and_invalidation() -> None:
    from vibewhl.assembly.catalog import (
        clear_catalog_caches,
        effect_catalog,
        instrument_catalog,
        midi_fx_catalog,
    )
    from vibewhl.assembly.registry import get_instrument_registry

    clear_catalog_caches()
    reg = get_instrument_registry()
    v0 = reg.catalog_version

    ic1 = instrument_catalog()
    ec1 = effect_catalog()
    mc1 = midi_fx_catalog()

    # Mutate returned dicts/lists and verify cached snapshots remain pristine.
    first_inst = next(iter(ic1))
    ic1[first_inst]["tags"].append("__mutated__")
    ic1["__injected__"] = {}

    first_fx = next(iter(ec1))
    ec1[first_fx]["tags"].append("__mutated__")

    first_midi = next(iter(mc1))
    mc1[first_midi]["tags"].append("__mutated__")

    ic2 = instrument_catalog()
    ec2 = effect_catalog()
    mc2 = midi_fx_catalog()
    assert "__injected__" not in ic2
    assert "__mutated__" not in ic2[first_inst]["tags"]
    assert "__mutated__" not in ec2[first_fx]["tags"]
    assert "__mutated__" not in mc2[first_midi]["tags"]

    reg.invalidate_catalog_cache()
    assert reg.catalog_version == v0 + 1
    clear_catalog_caches()
    assert reg.catalog_version == v0 + 2


def test_instrument_catalog_skips_aquanode_procedural_source() -> None:
    from vibewhl.assembly.catalog import clear_catalog_caches, instrument_catalog

    clear_catalog_caches()
    with patch(
        "vibewhl.instruments.aquanode_drums._default_procedural_source",
        side_effect=AssertionError(
            "should not synthesize default audio during catalog build"
        ),
    ):
        cat = instrument_catalog()
    for name in (
        "GrainFreezeSynth",
        "GranulateSynth",
        "SampleFoundrySynth",
        "MultipartSamplerSynth",
        "SlicerSynth",
        "PhraseMakerSynth",
    ):
        assert name in cat
        assert cat[name]["parameter_specs"]


# ---------------------------------------------------------------------------
# Item 2: Vocal DSP fast paths
# ---------------------------------------------------------------------------


def test_pitch_correct_mono_fast_path_and_f0_cache() -> None:
    from vibewhl.fx.vocal_dsp import (
        _F0_CACHE,
        _track_f0_downsampled,
        pitch_correct,
        vocal_harmonizer,
    )

    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    mono = (0.3 * np.sin(2.0 * np.pi * 225.0 * t)).astype(np.float32)
    stereo_eq = AudioBuffer(np.vstack([mono, mono]))
    stereo_near = AudioBuffer(np.vstack([mono, mono + np.float32(5e-6)]))

    out_eq = pitch_correct(stereo_eq, scale="minor", retune_speed=0.5)
    out_near = pitch_correct(stereo_near, scale="minor", retune_speed=0.5)
    assert out_eq.data.dtype == np.float32
    assert np.all(np.isfinite(out_eq.data))
    assert np.max(np.abs(out_eq.data[0] - out_eq.data[1])) < 1e-6
    assert np.max(np.abs(out_eq.data - out_near.data)) < 5e-3

    # F0 cache hit returns an independent copy without re-invoking pyin.
    _F0_CACHE.clear()
    f0_a, vf_a = _track_f0_downsampled(
        mono, fmin=80.0, fmax=600.0, n_fft=2048, hop_length=512, n_frames=n // 512 + 1
    )
    with patch("librosa.pyin", side_effect=AssertionError("expected F0 cache hit")):
        f0_b, vf_b = _track_f0_downsampled(
            mono,
            fmin=80.0,
            fmax=600.0,
            n_fft=2048,
            hop_length=512,
            n_frames=n // 512 + 1,
        )
    np.testing.assert_allclose(f0_a, f0_b, rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_array_equal(vf_a, vf_b)
    f0_a[0] = -999.0
    assert f0_b[0] != -999.0

    harm = vocal_harmonizer(stereo_eq, voices=[3, 7], mode="chromatic", mix=0.5)
    assert harm.data.shape == (2, n)
    assert np.all(np.isfinite(harm.data))


# ---------------------------------------------------------------------------
# Item 3: Tape delay scalar LFOs & mono octaver
# ---------------------------------------------------------------------------


def test_tape_delay_scalar_lfo_and_octaver_branch_guards() -> None:
    from vibewhl.fx.creative_media import octaver
    from vibewhl.fx.effects import tape_delay

    n = SAMPLE_RATE // 2
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (0.35 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = AudioBuffer(np.vstack([sig, sig * 0.9]))

    td = tape_delay(buf, delay_seconds=0.12, feedback=0.45, wow=0.4, flutter=0.3)
    assert td.data.shape == (2, n)
    assert td.data.dtype == np.float32
    assert np.all(np.isfinite(td.data))
    assert float(np.max(np.abs(td.data))) > 0.05

    for s1, s2, u1 in [
        (0.5, 0.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.4),
        (0.5, 0.3, 0.3),
    ]:
        out = octaver(buf, sub1_level=s1, sub2_level=s2, up1_level=u1, dry_level=0.5)
        assert out.data.shape == (2, n)
        assert out.data.dtype == np.float32
        assert np.all(np.isfinite(out.data))


# ---------------------------------------------------------------------------
# Item 4: Shared chunked float32 STFT helper
# ---------------------------------------------------------------------------


def test_stft_istft_stereo_f32_roundtrip_and_cepstral_self_reuse() -> None:
    from vibewhl.core.dsp import istft_stereo_f32, stft_stereo_f32
    from vibewhl.fx.aquanode_reverb_delay import AudioStretcher
    from vibewhl.fx.aquanode_spectral import CepstralMorph

    rng = np.random.default_rng(7)
    n = 16384
    x = rng.standard_normal((2, n)).astype(np.float32) * 0.25
    spec, _pad = stft_stereo_f32(x, 1024, 256)
    assert spec.dtype == np.complex64
    y = istft_stereo_f32(spec, n, 1024, 256)
    assert y.dtype == np.float32
    assert y.shape == (2, n)
    assert float(np.max(np.abs(x[:, 1024:-1024] - y[:, 1024:-1024]))) < 1e-5

    buf = AudioBuffer(x)
    call_count = 0
    orig_stft = stft_stereo_f32

    def _counting_stft(*args: object, **kwargs: object) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return orig_stft(*args, **kwargs)  # type: ignore[arg-type]

    with patch(
        "vibewhl.fx.aquanode_spectral.stft_stereo_f32", side_effect=_counting_stft
    ):
        cm_out = CepstralMorph(morph=0.5).process(buf, target=None)
    assert call_count == 1
    assert cm_out.data.shape == (2, n)
    assert np.all(np.isfinite(cm_out.data))

    stretched = AudioStretcher(stretch_ratio=1.25).process(buf)
    assert stretched.data.dtype == np.float32
    assert np.all(np.isfinite(stretched.data))


# ---------------------------------------------------------------------------
# Item 5: Stride-D block-recurrence comb & allpass helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("delay", [1, 8, 16, 257, 6322])
def test_stride_d_comb_allpass_fdn_equivalence(delay: int) -> None:
    from vibewhl.core.dsp import (
        damped_fdn_comb_1d,
        feedback_comb_1d,
        schroeder_allpass_1d,
    )

    rng = np.random.default_rng(123 + delay)
    n = max(512, delay + 300) if delay < 1000 else delay + 500
    x = (rng.standard_normal(n) * 0.25).astype(np.float64)
    g = 0.65
    damp = 0.3

    # 1. feedback_comb_1d: y[n] = x[n] + g * y[n - D]
    a_comb = np.zeros(delay + 1, dtype=np.float64)
    a_comb[0] = 1.0
    a_comb[delay] = -g
    ref_comb = lfilter([1.0], a_comb, x)
    got_comb = feedback_comb_1d(x, delay, g)
    assert float(np.max(np.abs(got_comb - ref_comb))) < 1e-5

    # 2. schroeder_allpass_1d: y[n] = -g*x[n] + x[n-D] + g*y[n-D]
    b_ap = np.zeros(delay + 1, dtype=np.float64)
    b_ap[0] = -g
    b_ap[delay] = 1.0
    a_ap = np.zeros(delay + 1, dtype=np.float64)
    a_ap[0] = 1.0
    a_ap[delay] = -g
    ref_ap = lfilter(b_ap, a_ap, x)
    got_ap = schroeder_allpass_1d(x, delay, g)
    assert float(np.max(np.abs(got_ap - ref_ap))) < 1e-5

    # 3. damped_fdn_comb_1d vs reference sample-by-sample loop (test on smaller n for speed)
    n_fdn = min(n, delay + 400)
    x_fdn = x[:n_fdn]
    ref_fdn = np.zeros(n_fdn, dtype=np.float64)
    lp = 0.0
    for i in range(n_fdn):
        delayed = ref_fdn[i - delay] if i >= delay else 0.0
        lp = (1.0 - damp) * delayed + damp * lp
        ref_fdn[i] = x_fdn[i] + g * lp
    got_fdn = damped_fdn_comb_1d(x_fdn, delay, g, damp)
    assert float(np.max(np.abs(got_fdn - ref_fdn))) < 1e-5

    # Empty and short (< delay) inputs
    assert feedback_comb_1d(np.zeros(0), delay, g).size == 0
    assert schroeder_allpass_1d(np.zeros(0), delay, g).size == 0
    assert damped_fdn_comb_1d(np.zeros(0), delay, g, damp).size == 0
    if delay > 4:
        short = x[:4]
        np.testing.assert_allclose(feedback_comb_1d(short, delay, g), short, atol=1e-6)
        np.testing.assert_allclose(
            schroeder_allpass_1d(short, delay, g), -g * short, atol=1e-6
        )
        np.testing.assert_allclose(
            damped_fdn_comb_1d(short, delay, g, damp), short, atol=1e-6
        )


# ---------------------------------------------------------------------------
# Item 6: Multi-threaded SMS resynthesis
# ---------------------------------------------------------------------------


def test_sms_multires_parallel_determinism() -> None:
    from vibewhl.core.sms_synth import analyze_multires_sms, synthesize_multires_sms

    t = np.arange(SAMPLE_RATE // 3, dtype=np.float32) / float(SAMPLE_RATE)
    tone = (
        0.3 * np.sin(2.0 * np.pi * 220.0 * t) + 0.1 * np.sin(2.0 * np.pi * 440.0 * t)
    ).astype(np.float32)
    model = analyze_multires_sms(AudioBuffer(np.vstack([tone, tone])))
    a = synthesize_multires_sms(model, seed=42, low_gl_iters=8, high_gl_iters=6)
    b = synthesize_multires_sms(model, seed=42, low_gl_iters=8, high_gl_iters=6)
    assert a.data.dtype == np.float32
    assert np.all(np.isfinite(a.data))
    np.testing.assert_array_equal(a.data, b.data)


# ---------------------------------------------------------------------------
# Item 7: Parallel mix graph waves
# ---------------------------------------------------------------------------


def test_topological_waves_partitioning_and_cycle_detection() -> None:
    from vibewhl.core._dag import topological_waves_with_cycle

    nodes = ["t1", "t2", "b1", "b2", "aux"]
    adj = {
        "t1": {"b1", "aux"},
        "t2": {"b2", "aux"},
        "b1": set(),
        "b2": set(),
        "aux": set(),
    }
    deps = {
        "t1": set(),
        "t2": set(),
        "b1": {"t1"},
        "b2": {"t2"},
        "aux": {"t1", "t2"},
    }
    res = topological_waves_with_cycle(nodes, adj, deps)
    assert res.cycle is None
    assert res.waves == [["t1", "t2"], ["b1", "b2", "aux"]]

    cyc = topological_waves_with_cycle(
        ["a", "b"], {"a": {"b"}, "b": {"a"}}, {"a": {"b"}, "b": {"a"}}
    )
    assert cyc.cycle is not None
    assert cyc.cycle[0] == cyc.cycle[-1]


def test_parallel_mix_graph_determinism_and_faust_safety(tmp_path: Path) -> None:
    from vibewhl.assembly.session import Session
    from vibewhl.fx.chain import FXChain
    from vibewhl.instruments.faust_synths import Synth
    from vibewhl.instruments.parameterized_synths import SubtractiveSynth

    def _build_session() -> Session:
        s = Session(bpm=120.0, bars=1.0, title="ParallelWaveTest")
        s.add_bus("music", fx=FXChain().lowpass(6000.0))
        s.add_aux("verb", fx=FXChain().reverb(room_size=0.35, mix=0.3))
        notes = [
            NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.8, velocity=96),
            NoteEvent(pitch=67, start_beat=2.0, duration_beats=0.8, velocity=96),
        ]
        s.add_track(
            "sub1",
            instrument=SubtractiveSynth(),
            pattern=notes,
            bus="music",
            fader_db=-6.0,
            sends={"verb": -10.0},
        )
        s.add_track(
            "sub2",
            instrument=SubtractiveSynth(),
            pattern=[
                NoteEvent(pitch=48, start_beat=0.0, duration_beats=1.5, velocity=90)
            ],
            bus="music",
            fader_db=-6.0,
        )
        s.add_track(
            "faust_lead",
            instrument=Synth("pluck"),
            pattern=notes,
            fader_db=-6.0,
        )
        s.add_sidechain(target="sub1", trigger="sub2", threshold_db=-24.0, ratio=4.0)
        return s

    r1 = _build_session().render(tmp_path / "r1", bypass_mastering=True)
    r2 = _build_session().render(tmp_path / "r2", bypass_mastering=True)
    assert np.all(np.isfinite(r1.mix.data))
    assert float(np.max(np.abs(r1.mix.data - r2.mix.data))) < 1e-5


# ---------------------------------------------------------------------------
# Item 8: SampleInstrument LRU pitch cache & parallel pre-warm
# ---------------------------------------------------------------------------


def test_sampler_pitch_cache_reuse_invalidation_and_lru() -> None:
    from vibewhl.instruments.sampler import SampleInstrument

    t = np.arange(SAMPLE_RATE // 4, dtype=np.float32) / float(SAMPLE_RATE)
    tone = (0.3 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
    sampler = SampleInstrument(
        AudioBuffer(np.vstack([tone, tone])),
        root_note=60,
        preserve_duration=True,
    )
    tl = Timeline(bpm=120.0)
    notes = [
        NoteEvent(pitch=62, start_beat=0.0, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=65, start_beat=0.5, duration_beats=0.5, velocity=100),
        NoteEvent(pitch=69, start_beat=1.0, duration_beats=0.5, velocity=100),
    ]
    out1 = sampler.render(notes, timeline=tl, duration_beats=2.0)
    assert len(sampler._pitch_cache) == 3

    # Second render reuses cached shifted buffers without calling _pitch_sample.
    with patch.object(
        SampleInstrument,
        "_pitch_sample",
        side_effect=AssertionError("expected pitch cache hit"),
    ):
        out2 = sampler.render(notes, timeline=tl, duration_beats=2.0)
    np.testing.assert_array_equal(out1.data, out2.data)

    # Changing preserve_duration invalidates cache cleanly.
    sampler.preserve_duration = False
    out3 = sampler.render(notes[:1], timeline=tl, duration_beats=1.0)
    assert np.all(np.isfinite(out3.data))
    assert len(sampler._pitch_cache) <= 32


# ---------------------------------------------------------------------------
# Item 9: Vectorized/JIT Downspout & Aquanode per-sample loops
# ---------------------------------------------------------------------------


def test_aquanode_modular_and_downspout_gate_parity() -> None:
    from vibewhl.core.aquanode_modular import (
        SampleAndHold,
        SlewLimiter,
        _FeedbackStabilizer,
    )
    from vibewhl.fx.downspout_dynamics_mix import GateFX, _envelope_follower

    rng = np.random.default_rng(99)
    x = (rng.standard_normal(512) * 0.6).astype(np.float32)

    # _FeedbackStabilizer multi-block state continuity
    s_full = _FeedbackStabilizer(r=0.995, ceiling=1.2)
    y_full = s_full.process(x)
    s_split = _FeedbackStabilizer(r=0.995, ceiling=1.2)
    y_split = np.concatenate([s_split.process(x[:200]), s_split.process(x[200:])])
    assert float(np.max(np.abs(y_full - y_split))) < 1e-5

    # SampleAndHold continuity
    trig = np.zeros(512, dtype=np.float32)
    trig[::64] = 1.0
    sh = SampleAndHold()
    sh_out = sh.process(x, trigger=trig)
    assert sh_out.shape == x.shape
    assert np.all(np.isfinite(sh_out))
    assert (
        SampleAndHold()
        .process(np.zeros(0, dtype=np.float32), trigger=np.zeros(0, dtype=np.float32))
        .size
        == 0
    )

    # SlewLimiter continuity & 1-sample edge case
    sl_full = SlewLimiter(rise_s=0.005, fall_s=0.01).process(x)
    sl_obj = SlewLimiter(rise_s=0.005, fall_s=0.01)
    sl_split = np.concatenate([sl_obj.process(x[:128]), sl_obj.process(x[128:])])
    assert float(np.max(np.abs(sl_full - sl_split))) < 1e-5
    assert SlewLimiter().process(np.array([0.5], dtype=np.float32)).shape == (1,)

    # _envelope_follower & GateFX
    env = _envelope_follower(x, 2.0, 40.0, SAMPLE_RATE)
    assert env.shape == x.shape and np.all(np.isfinite(env))
    gated = GateFX(threshold_db=-24.0).process(AudioBuffer(np.vstack([x, x])))
    assert gated.data.shape == (2, 512) and np.all(np.isfinite(gated.data))


# ---------------------------------------------------------------------------
# Item 10: Shared float32 Numba-JIT phasor & modal synth kernels
# ---------------------------------------------------------------------------


def test_shared_synth_kernels_jit_vs_numpy_fallback() -> None:
    from vibewhl.core.dsp import (
        synth_decaying_modal_bank,
        synth_harmonic_series_from_phase,
        synth_organ_speech_bank,
        synth_stereo_detuned_bank,
    )
    from vibewhl.instruments.downspout_physical_drums import CanticleSynth
    from vibewhl.instruments.swtd_physical import FluegelschlagSynth

    n = 2048
    freqs = np.array([220.0, 440.0, 661.5, 880.0], dtype=np.float64)
    amps = np.array([0.5, 0.3, 0.15, 0.08], dtype=np.float64)
    decays = np.array([0.2, 0.15, 0.1, 0.05], dtype=np.float64)
    phases = np.array([0.0, 0.4, 1.1, 2.3], dtype=np.float64)
    attacks = np.array([0.01, 0.015, 0.02, 0.025], dtype=np.float64)
    phase_vec = (2.0 * np.pi * 220.0 * np.arange(n, dtype=np.float64)) / float(
        SAMPLE_RATE
    )

    freqs_r = freqs * 1.003
    phases_r = phases + 0.25
    chiff = np.array([0.2, 0.15, 0.1, 0.05], dtype=np.float64)
    m_jit = synth_decaying_modal_bank(n, freqs, amps, decays, phases)
    o_jit = synth_organ_speech_bank(n, freqs, amps, attacks, chiff, phases)
    s_jit = synth_stereo_detuned_bank(n, freqs, freqs_r, amps, phases, phases_r)
    h_jit = synth_harmonic_series_from_phase(phase_vec, amps)

    with patch("vibewhl.core.dsp._get_jit_kernel", side_effect=lambda fn: fn):
        m_np = synth_decaying_modal_bank(n, freqs, amps, decays, phases)
        o_np = synth_organ_speech_bank(n, freqs, amps, attacks, chiff, phases)
        s_np = synth_stereo_detuned_bank(n, freqs, freqs_r, amps, phases, phases_r)
        h_np = synth_harmonic_series_from_phase(phase_vec, amps)

    assert m_jit.dtype == np.float32 and float(np.max(np.abs(m_jit - m_np))) < 1e-4
    assert o_jit.dtype == np.float32 and float(np.max(np.abs(o_jit - o_np))) < 1e-4
    assert s_jit.dtype == np.float32 and float(np.max(np.abs(s_jit - s_np))) < 1e-4
    assert h_jit.dtype == np.float32 and float(np.max(np.abs(h_jit - h_np))) < 1e-4

    notes = [NoteEvent(pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)]
    tl = Timeline(bpm=120.0)
    c1 = CanticleSynth().render(notes, timeline=tl, duration_beats=1.0)
    c2 = CanticleSynth().render(notes, timeline=tl, duration_beats=1.0)
    np.testing.assert_array_equal(c1.data, c2.data)
    f1 = FluegelschlagSynth().render(notes, timeline=tl, duration_beats=1.0)
    assert f1.data.dtype == np.float32 and np.all(np.isfinite(f1.data))


# ---------------------------------------------------------------------------
# Item 11: Decoupled true-peak trim & fused glue stage in master_chain
# ---------------------------------------------------------------------------


def test_master_chain_fast_convergence_and_compliance() -> None:
    from vibewhl.core.dsp import _measure_integrated_lufs, measure_true_peak_dbtp
    from vibewhl.fx.master import master_bus

    rng = np.random.default_rng(11)
    n = SAMPLE_RATE * 2
    t = np.arange(n, dtype=np.float32) / float(SAMPLE_RATE)
    sig = (
        0.18 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.12 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.05 * rng.standard_normal(n).astype(np.float32)
    )
    buf = AudioBuffer(np.vstack([sig, sig * 0.95]))

    out = master_bus(buf, target_lufs=-14.0, ceiling_dbtp=-1.0)
    assert abs(_measure_integrated_lufs(out) - (-14.0)) <= 0.15
    assert measure_true_peak_dbtp(out) <= -1.0 + 1e-3


# ---------------------------------------------------------------------------
# Item 12: Lightweight BS.1770 LUFS measurement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr", [48000, 44100, 11025])
def test_bs1770_lufs_accuracy_across_rates_and_edge_cases(sr: int) -> None:
    from vibewhl.core._loudness import (
        _bs1770_deman_sos,
        _bs1770_integrated_loudness_2d,
    )

    rng = np.random.default_rng(sr)
    n = max(24000, int(sr * 1.5))
    data = (rng.standard_normal((2, n)) * 0.15).astype(np.float32)

    # Float64 reference implementation matching BS.1770 DeMan block boundaries
    sos = _bs1770_deman_sos(sr)
    y = sosfilt(sos, data.astype(np.float64), axis=1)
    t_g = 0.4
    step = 0.25
    num_blocks = int(np.round((n / float(sr) - t_g) / (t_g * step))) + 1
    blocks = []
    for j in range(num_blocks):
        s0 = round(t_g * step * j * sr)
        s1 = round((t_g * step * j + t_g) * sr)
        seg = y[:, s0:s1]
        blocks.append(float(np.sum(np.sum(seg * seg, axis=1) / (t_g * sr))))
    arr = np.asarray(blocks, dtype=np.float64)
    l_blocks = -0.691 + 10.0 * np.log10(np.maximum(arr, 1e-30))
    above_abs = arr[l_blocks > -70.0]
    rel_thresh = -0.691 + 10.0 * np.log10(float(np.mean(above_abs))) - 10.0
    above_rel = arr[(l_blocks > -70.0) & (l_blocks > rel_thresh)]
    ref_lufs = float(-0.691 + 10.0 * np.log10(float(np.mean(above_rel))))

    got_lufs = _bs1770_integrated_loudness_2d(data, sr)
    assert abs(got_lufs - ref_lufs) < 0.01

    # Mono, short (< 400 ms zero-padded), and sub-gate silence edge cases
    got_mono = _bs1770_integrated_loudness_2d(data[:1, :], sr)
    assert np.isfinite(got_mono)
    assert np.isfinite(_bs1770_integrated_loudness_2d(data[:, : int(sr * 0.2)], sr))
    assert _bs1770_integrated_loudness_2d(
        np.zeros((2, n), dtype=np.float32), sr
    ) == float("-inf")
